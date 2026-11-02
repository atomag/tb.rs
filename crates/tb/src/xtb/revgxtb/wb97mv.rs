//! Pure-Rust range-separated hybrid meta-GGA + VV10 ($\omega$B97M-V) external-space
//! matching for model-driven `revgxtb`.
//!
//! Combines:
//! - Short-range ($c_{x,\text{SR}} = 0.15$) and long-range ($c_{x,\text{LR}} = 1.0$,
//!   $\omega = 0.3\text{ Bohr}^{-1}$) exact exchange in the enlarged Gaussian AO space
//! - Libxc 531 semilocal $\omega$B97M-V meta-GGA (`wb97mv_xc`)
//! - Spatially tiled SIMD VV10 nonlocal correlation (`vv10`, $b = 6.0, c = 0.01$)
//! - Treutler–Ahlrichs + Lebedev + Becke molecular quadrature (`dft_grid`)
//!
//! Matched energy functional in the fixed Cayley orbital chart $(p, q)$:
//! $$E(p, q) = E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \text{Tr}[P(p, q) V]$$

use super::dft_grid::MolecularGrid;
use super::external_matching::{minimize_orbital_chart, MatchedExternalEvaluation};
use super::gaussian_integrals::{
    ao_pair_idx, evaluate_shells_on_grid, AoGridEvaluation, EnlargedGaussianBasis,
};
use super::vv10::{Vv10Parameters, Vv10Plan};
use super::wb97mv_xc::{
    evaluate_wb97mv_unpolarized, WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE, WB97M_V_OMEGA,
};
use super::RevGxtbResponse;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use crate::xtb::ScfOptions;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::DMatrix;
use ndarray::Array2;

fn invalid(msg: &str) -> Error {
    Error::InvalidInput(format!("revgxtb wb97mv: {msg}"))
}

fn symmetric(a: &Array2<f64>) -> bool {
    a.iter().all(|x| x.is_finite())
        && a.indexed_iter().all(|((i, j), v)| {
            (*v - a[[j, i]]).abs() <= 1e-10 * (1.0 + v.abs().max(a[[j, i]].abs()))
        })
}

fn matrix(a: &Array2<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]])
}

fn array(a: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn((a.nrows(), a.ncols()), |(i, j)| a[(i, j)])
}

fn density(c: &DMatrix<f64>, nocc: usize) -> Array2<f64> {
    let occ = c.columns(0, nocc);
    array(&(2.0 * occ * occ.transpose()))
}

fn metric_identity(c: &DMatrix<f64>, s: &DMatrix<f64>) -> bool {
    let a = c.transpose() * s * c;
    a.iter().all(|v| v.is_finite())
        && (0..a.nrows()).all(|i| {
            (0..a.ncols()).all(|j| (a[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs() < 2e-9)
        })
}

/// Geometry-owned pure-Rust $\omega$B97M-V Kohn–Sham energy and Fock provider
/// in the enlarged Gaussian AO space ($1 \le Z \le 10$).
#[derive(Clone, Debug)]
pub struct PhysicalWb97mV {
    pub(crate) structure: Structure,
    pub(crate) overlap: Array2<f64>,
    hcore: Array2<f64>,
    g_kernel: Vec<f64>,
    grid: MolecularGrid,
    ao_grid: AoGridEvaluation,
    vv10_indices: Vec<usize>,
    vv10_weights: Vec<f64>,
    vv10_plan: Vv10Plan,
    nuclear: f64,
    valence_electrons: f64,
}

impl PhysicalWb97mV {
    /// Physical AO dimension of this $\omega$B97M-V provider.
    pub fn dimension(&self) -> usize {
        self.overlap.nrows()
    }

    /// Overlap matrix $S$ in the enlarged AO basis.
    pub fn overlap(&self) -> &Array2<f64> {
        &self.overlap
    }

    /// Number of molecular quadrature grid points.
    pub fn grid_points(&self) -> usize {
        self.grid.weights.len()
    }

    /// Evaluate the complete $\omega$B97M-V energy and Kohn–Sham Fock matrix $F = \partial E / \partial P$
    /// for a spin-summed valence density matrix `p`.
    pub fn energy_fock(&self, p: &Array2<f64>) -> Result<(f64, Array2<f64>)> {
        let n = self.dimension();
        if p.dim() != (n, n) || !symmetric(p) {
            return Err(invalid("invalid spin-summed density matrix"));
        }
        let trace: f64 = p.iter().zip(&self.overlap).map(|(p_ij, s_ij)| p_ij * s_ij).sum();
        if (trace - self.valence_electrons).abs() > 1e-7 {
            return Err(invalid("density changes physical valence electron count"));
        }

        // 1. One-electron + Coulomb + range-separated exact exchange (c_SR = 0.15, c_LR = 1.0, omega = 0.3).
        let mut f_1e2e = self.hcore.clone();
        let p_slice = p.as_slice().ok_or_else(|| invalid("non-contiguous density"))?;
        let npairs = n * (n + 1) / 2;
        let mut p_pack = vec![0.0; npairs];
        for k in 0..n {
            let base = k * (k + 1) / 2;
            let p_row = &p_slice[k * n..k * n + k];
            for l in 0..k {
                p_pack[base + l] = 2.0 * p_row[l];
            }
            p_pack[base + k] = p_slice[k * n + k];
        }
        let mut pair_idx = 0;
        for i in 0..n {
            for j in 0..=i {
                let g_row = &self.g_kernel[pair_idx * npairs..(pair_idx + 1) * npairs];
                let val: f64 = g_row.iter().zip(&p_pack).map(|(&g, &pk)| g * pk).sum();
                f_1e2e[[i, j]] += val;
                if i != j {
                    f_1e2e[[j, i]] = f_1e2e[[i, j]];
                }
                pair_idx += 1;
            }
        }
        let e_1e2e = self.nuclear
            + 0.5
                * p.iter()
                    .zip(self.hcore.iter().zip(&f_1e2e))
                    .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                    .sum::<f64>();

        // 2. Evaluate rho, grad_rho, sigma, and tau on the molecular quadrature grid.
        let ngrids = self.ao_grid.ngrids;
        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        for g in 0..ngrids {
            let phi = &self.ao_grid.values[g * n..(g + 1) * n];
            let dphi = &self.ao_grid.gradients[g * n..(g + 1) * n];
            let mut n_val = 0.0;
            let mut gx = 0.0;
            let mut gy = 0.0;
            let mut gz = 0.0;
            let mut tau_val = 0.0;
            for mu in 0..n {
                let p_row = &p_slice[mu * n..(mu + 1) * n];
                let mut f_mu = 0.0;
                let mut g_mux = 0.0;
                let mut g_muy = 0.0;
                let mut g_muz = 0.0;
                for nu in 0..n {
                    let p_mn = p_row[nu];
                    f_mu += p_mn * phi[nu];
                    g_mux += p_mn * dphi[nu][0];
                    g_muy += p_mn * dphi[nu][1];
                    g_muz += p_mn * dphi[nu][2];
                }
                n_val += phi[mu] * f_mu;
                gx += 2.0 * dphi[mu][0] * f_mu;
                gy += 2.0 * dphi[mu][1] * f_mu;
                gz += 2.0 * dphi[mu][2] * f_mu;
                tau_val += 0.5 * (dphi[mu][0] * g_mux + dphi[mu][1] * g_muy + dphi[mu][2] * g_muz);
            }
            let n_clean = n_val.max(0.0);
            rho[g] = n_clean;
            grad_rho[g] = [gx, gy, gz];
            sigma[g] = (gx * gx + gy * gy + gz * gz).max(0.0);
            tau[g] = tau_val.max(0.0);
        }

        // 3. Semilocal Libxc 531 omegaB97M-V MGGA + coarse-grid nonlocal VV10.
        let mut sl = evaluate_wb97mv_unpolarized(&rho, &sigma, &tau).map_err(|e| invalid(&e))?;
        let n_vv = self.vv10_indices.len();
        let mut vv_rho = Vec::with_capacity(n_vv);
        let mut vv_sigma = Vec::with_capacity(n_vv);
        for &idx in &self.vv10_indices {
            vv_rho.push(rho[idx]);
            vv_sigma.push(sigma[idx]);
        }
        let (vv10, _) = self.vv10_plan.evaluate(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho,
            &vv_sigma,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl.vrho[idx] += ratio * vv10.vrho[k];
            sl.vsigma[idx] += ratio * vv10.vsigma[k];
        }

        let mut e_xc = vv10.energy;
        let mut f_ks = f_1e2e;
        let f_ks_slice = f_ks
            .as_slice_mut()
            .ok_or_else(|| invalid("non-contiguous Fock matrix"))?;
        let mut tilde_phi = vec![0.0; n];

        for g in 0..ngrids {
            let w = self.grid.weights[g];
            e_xc += w * rho[g] * sl.exc[g];
            let a_g = w * sl.vrho[g];
            let vsig = 2.0 * w * sl.vsigma[g];
            let bx = vsig * grad_rho[g][0];
            let by = vsig * grad_rho[g][1];
            let bz = vsig * grad_rho[g][2];
            let c_g = 0.5 * w * sl.vtau[g];
            if a_g == 0.0 && bx == 0.0 && by == 0.0 && bz == 0.0 && c_g == 0.0 {
                continue;
            }
            let phi = &self.ao_grid.values[g * n..(g + 1) * n];
            let dphi = &self.ao_grid.gradients[g * n..(g + 1) * n];
            for mu in 0..n {
                tilde_phi[mu] = 0.5 * a_g * phi[mu]
                    + bx * dphi[mu][0]
                    + by * dphi[mu][1]
                    + bz * dphi[mu][2];
            }
            for mu in 0..n {
                let phi_mu = phi[mu];
                let t_mu = tilde_phi[mu];
                let dphi_mu = dphi[mu];
                let row = &mut f_ks_slice[mu * n..mu * n + mu + 1];
                for nu in 0..=mu {
                    let dphi_nu = dphi[nu];
                    row[nu] += t_mu * phi[nu]
                        + phi_mu * tilde_phi[nu]
                        + c_g
                            * (dphi_mu[0] * dphi_nu[0]
                                + dphi_mu[1] * dphi_nu[1]
                                + dphi_mu[2] * dphi_nu[2]);
                }
            }
        }
        for mu in 0..n {
            for nu in 0..mu {
                f_ks_slice[nu * n + mu] = f_ks_slice[mu * n + nu];
            }
        }

        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || !symmetric(&f_ks) {
            return Err(invalid("non-finite or asymmetric omegaB97M-V evaluation"));
        }
        Ok((total_energy, f_ks))
    }

    /// Fast occupied-MO $\omega$B97M-V evaluation returning `(total_energy, probe_energy, (F_KS + V) * C_occ, F_1e2e)`
    /// in $O(N_{\text{grid}} n_{\text{occ}} N_{\text{AO}})$ without building the full $N \times N$ XC matrix.
    pub(crate) fn energy_fock_occ(
        &self,
        c_occ: &DMatrix<f64>,
        p: &Array2<f64>,
        potential: Option<&Array2<f64>>,
    ) -> Result<(f64, f64, DMatrix<f64>, Array2<f64>)> {
        let n = self.dimension();
        let nocc = c_occ.ncols();
        let p_slice = p.as_slice().ok_or_else(|| invalid("non-contiguous density"))?;
        let npairs = n * (n + 1) / 2;
        let mut p_pack = vec![0.0; npairs];
        for k in 0..n {
            let base = k * (k + 1) / 2;
            let p_row = &p_slice[k * n..k * n + k];
            for l in 0..k {
                p_pack[base + l] = 2.0 * p_row[l];
            }
            p_pack[base + k] = p_slice[k * n + k];
        }

        let mut f_1e2e = self.hcore.clone();
        let mut pair_idx = 0;
        for i in 0..n {
            for j in 0..=i {
                let g_row = &self.g_kernel[pair_idx * npairs..(pair_idx + 1) * npairs];
                let val: f64 = g_row.iter().zip(&p_pack).map(|(&g, &pk)| g * pk).sum();
                f_1e2e[[i, j]] += val;
                if i != j {
                    f_1e2e[[j, i]] = f_1e2e[[i, j]];
                }
                pair_idx += 1;
            }
        }
        let e_1e2e = self.nuclear
            + 0.5
                * p.iter()
                    .zip(self.hcore.iter().zip(&f_1e2e))
                    .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                    .sum::<f64>();

        let mut probe = 0.0;
        if let Some(v) = potential {
            probe = p.iter().zip(v).map(|(a, b)| a * b).sum();
            f_1e2e += v;
        }
        let mut fc_occ = matrix(&f_1e2e) * c_occ;

        // 2. Evaluate occupied MOs psi_i(r) and grad psi_i(r) on the quadrature grid in O(N_grid * n_occ * N_AO).
        let ngrids = self.ao_grid.ngrids;
        let c_slice = c_occ.as_slice();
        let mut mo_grid = vec![0.0; ngrids * nocc * 4];
        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        for g in 0..ngrids {
            let base_ao = g * n;
            let phi = &self.ao_grid.values[base_ao..base_ao + n];
            let gx_ao = &self.ao_grid.grad_x[base_ao..base_ao + n];
            let gy_ao = &self.ao_grid.grad_y[base_ao..base_ao + n];
            let gz_ao = &self.ao_grid.grad_z[base_ao..base_ao + n];
            let mut n_val = 0.0;
            let mut gx = 0.0;
            let mut gy = 0.0;
            let mut gz = 0.0;
            let mut tau_val = 0.0;
            for i in 0..nocc {
                let c_col = &c_slice[i * n..(i + 1) * n];
                let mut psi = 0.0;
                let mut dx = 0.0;
                let mut dy = 0.0;
                let mut dz = 0.0;
                for mu in 0..n {
                    let c = c_col[mu];
                    psi += c * phi[mu];
                    dx += c * gx_ao[mu];
                    dy += c * gy_ao[mu];
                    dz += c * gz_ao[mu];
                }
                let m_base = (g * nocc + i) * 4;
                mo_grid[m_base] = psi;
                mo_grid[m_base + 1] = dx;
                mo_grid[m_base + 2] = dy;
                mo_grid[m_base + 3] = dz;
                n_val += 2.0 * psi * psi;
                gx += 4.0 * psi * dx;
                gy += 4.0 * psi * dy;
                gz += 4.0 * psi * dz;
                tau_val += dx * dx + dy * dy + dz * dz;
            }
            let n_clean = n_val.max(0.0);
            rho[g] = n_clean;
            grad_rho[g] = [gx, gy, gz];
            sigma[g] = (gx * gx + gy * gy + gz * gz).max(0.0);
            tau[g] = tau_val.max(0.0);
        }

        // 3. Semilocal Libxc 531 omegaB97M-V MGGA + coarse-grid nonlocal VV10.
        let mut sl = evaluate_wb97mv_unpolarized(&rho, &sigma, &tau).map_err(|e| invalid(&e))?;
        let n_vv = self.vv10_indices.len();
        let mut vv_rho = Vec::with_capacity(n_vv);
        let mut vv_sigma = Vec::with_capacity(n_vv);
        for &idx in &self.vv10_indices {
            vv_rho.push(rho[idx]);
            vv_sigma.push(sigma[idx]);
        }
        let (vv10, _) = self.vv10_plan.evaluate(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho,
            &vv_sigma,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl.vrho[idx] += ratio * vv10.vrho[k];
            sl.vsigma[idx] += ratio * vv10.vsigma[k];
        }

        let mut e_xc = vv10.energy;
        let fc_slice = fc_occ.as_mut_slice();
        for g in 0..ngrids {
            let w = self.grid.weights[g];
            e_xc += w * rho[g] * sl.exc[g];
            let a_g = w * sl.vrho[g];
            let vsig = 2.0 * w * sl.vsigma[g];
            let bx = vsig * grad_rho[g][0];
            let by = vsig * grad_rho[g][1];
            let bz = vsig * grad_rho[g][2];
            let c_g = 0.5 * w * sl.vtau[g];
            if a_g == 0.0 && bx == 0.0 && by == 0.0 && bz == 0.0 && c_g == 0.0 {
                continue;
            }
            let base_ao = g * n;
            let phi = &self.ao_grid.values[base_ao..base_ao + n];
            let gx_ao = &self.ao_grid.grad_x[base_ao..base_ao + n];
            let gy_ao = &self.ao_grid.grad_y[base_ao..base_ao + n];
            let gz_ao = &self.ao_grid.grad_z[base_ao..base_ao + n];
            for i in 0..nocc {
                let m_base = (g * nocc + i) * 4;
                let psi = mo_grid[m_base];
                let dx = mo_grid[m_base + 1];
                let dy = mo_grid[m_base + 2];
                let dz = mo_grid[m_base + 3];
                let coeff_phi = a_g * psi + bx * dx + by * dy + bz * dz;
                let coeff_gx = bx * psi + c_g * dx;
                let coeff_gy = by * psi + c_g * dy;
                let coeff_gz = bz * psi + c_g * dz;
                let fc_col = &mut fc_slice[i * n..(i + 1) * n];
                for mu in 0..n {
                    fc_col[mu] += coeff_phi * phi[mu]
                        + coeff_gx * gx_ao[mu]
                        + coeff_gy * gy_ao[mu]
                        + coeff_gz * gz_ao[mu];
                }
            }
        }

        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || fc_occ.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite omegaB97M-V occupied Fock evaluation"));
        }
        Ok((total_energy, probe, fc_occ, f_1e2e))
    }
}

/// Pure-Rust enlarged Gaussian AO space and $\omega$B97M-V provider for molecules with $1 \le Z \le 10$.
#[derive(Clone, Debug)]
pub struct Wb97mVExternalSpace {
    /// Physical $\omega$B97M-V integral and quadrature provider in the enlarged AO basis.
    pub physical: PhysicalWb97mV,
    /// Embedding matrix `(n, n0)` mapping native `g-xTB` AOs into the enlarged AO basis.
    pub embedding: Array2<f64>,
    /// S-orthonormal external complement `(n, n - n0)` orthogonal to the native span.
    pub external: Array2<f64>,
    /// Coordinate-origin dipole matrices `[Dx, Dy, Dz]` in the enlarged AO basis.
    pub dipoles: [Array2<f64>; 3],
    /// Atom index `(0..natoms)` owning each AO in the enlarged basis.
    pub ao2atom: Vec<usize>,
}

impl Wb97mVExternalSpace {
    /// Construct the enlarged Gaussian AO space, range-separated ERIs ($\omega = 0.3$),
    /// molecular quadrature grid, and spatially tiled VV10 plan directly in Rust.
    /// Supports elements $1 \le Z \le 10$ (`H..Ne`).
    pub fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        grid_level: usize,
    ) -> Result<Self> {
        let structure = native.structure().clone();
        if structure.periodic != PeriodicBoundary::None
            || structure.natoms == 0
            || structure.num_unpaired != 0
            || !structure.total_charge.is_finite()
        {
            return Err(invalid("requires finite non-periodic closed-shell molecule"));
        }
        let enlarged =
            EnlargedGaussianBasis::from_native(native, radial_scales, 10, Some(WB97M_V_OMEGA))?;
        let n = enlarged.overlap.nrows();
        let eri_lr = enlarged
            .eri_lr
            .ok_or_else(|| invalid("missing long-range ERI tensor"))?;

        let valence_electrons = enlarged.valence_charges.iter().sum::<f64>() - structure.total_charge;
        if valence_electrons <= 0.0
            || valence_electrons > 2.0 * n as f64
            || (0.5 * valence_electrons - (0.5 * valence_electrons).round()).abs() > 1e-10
        {
            return Err(invalid("requires positive even closed-shell valence electron count"));
        }

        let mut nuclear = 0.0;
        for i in 0..structure.natoms {
            for j in 0..i {
                let r = (structure.positions[i] - structure.positions[j]).norm();
                if !r.is_finite() || r <= 1e-10 {
                    return Err(invalid("coincident nuclei"));
                }
                nuclear += enlarged.valence_charges[i] * enlarged.valence_charges[j] / r;
            }
        }

        let grid = MolecularGrid::build(&structure, grid_level, true)?;
        let ao_grid = evaluate_shells_on_grid(&enlarged.shells, n, &grid.coords);
        let vv_stride = 6usize;
        let mut vv10_indices = Vec::new();
        let mut vv10_coords = Vec::new();
        let mut vv10_weights = Vec::new();
        for (idx, (&pt, &w)) in grid.coords.iter().zip(&grid.weights).enumerate() {
            if idx % vv_stride == 0 && w > 0.0 {
                vv10_indices.push(idx);
                vv10_coords.push(pt);
                vv10_weights.push(w * vv_stride as f64);
            }
        }
        let vv10_plan = Vv10Plan::new(&vv10_coords)?;

        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let npairs = n * (n + 1) / 2;
        let mut g_kernel = vec![0.0; npairs * npairs];
        for i in 0..n {
            for j in 0..=i {
                let pij = i * (i + 1) / 2 + j;
                let row_out = &mut g_kernel[pij * npairs..(pij + 1) * npairs];
                let row_coul = &enlarged.eri[pij * npairs..(pij + 1) * npairs];
                for k in 0..n {
                    let pik = ao_pair_idx(i, k);
                    let pjk = ao_pair_idx(j, k);
                    for l in 0..=k {
                        let pkl = k * (k + 1) / 2 + l;
                        let pil = ao_pair_idx(i, l);
                        let pjl = ao_pair_idx(j, l);
                        let idx1 = pik * npairs + pjl;
                        let idx2 = pil * npairs + pjk;
                        let ex_sr = enlarged.eri[idx1] + enlarged.eri[idx2];
                        let ex_lr = eri_lr[idx1] + eri_lr[idx2];
                        row_out[pkl] = row_coul[pkl] - 0.25 * (c_sr * ex_sr + c_lr_diff * ex_lr);
                    }
                }
            }
        }

        let physical = PhysicalWb97mV {
            structure,
            overlap: enlarged.overlap,
            hcore: enlarged.hcore,
            g_kernel,
            grid,
            ao_grid,
            vv10_indices,
            vv10_weights,
            vv10_plan,
            nuclear,
            valence_electrons,
        };
        Ok(Self {
            physical,
            embedding: enlarged.embedding,
            external: enlarged.external,
            dipoles: enlarged.dipoles,
            ao2atom: enlarged.ao2atom,
        })
    }
}

struct BipartiteCayleyOcc {
    b: DMatrix<f64>,
    p1: DMatrix<f64>,
    u11: DMatrix<f64>,
    u21: DMatrix<f64>,
}

/// Fast $O(n_{\text{occ}}^3)$ block-Woodbury Cayley retraction for a bipartite occupied-virtual chart
/// coupling `0..nocc` with a virtual subspace of dimension `nvir`.
fn bipartite_cayley_occ(nocc: usize, nvir: usize, x: &[f64]) -> Result<BipartiteCayleyOcc> {
    if nvir == 0 || x.is_empty() {
        let id = DMatrix::<f64>::identity(nocc, nocc);
        return Ok(BipartiteCayleyOcc {
            b: DMatrix::zeros(nvir, nocc),
            p1: id.clone(),
            u11: id,
            u21: DMatrix::zeros(nvir, nocc),
        });
    }
    let mut b = DMatrix::<f64>::zeros(nvir, nocc);
    for i in 0..nocc {
        let row_slice = &x[i * nvir..(i + 1) * nvir];
        for (a_rel, &val) in row_slice.iter().enumerate() {
            b[(a_rel, i)] = val;
        }
    }
    let mut s = DMatrix::<f64>::identity(nocc, nocc);
    s.gemm(0.25, &b.transpose(), &b, 1.0);
    let p1 = if let Some(chol) = s.clone().cholesky() {
        chol.inverse()
    } else {
        s.lu()
            .try_inverse()
            .ok_or_else(|| invalid("singular Cayley retraction"))?
    };
    let mut u11 = 2.0 * &p1;
    for i in 0..nocc {
        u11[(i, i)] -= 1.0;
    }
    let u21 = &b * &p1;
    Ok(BipartiteCayleyOcc { b, p1, u11, u21 })
}

/// Fast $O(n_{\text{occ}}^2 n_{\text{vir}})$ block-Woodbury Cayley pullback for a bipartite occupied-virtual chart.
fn bipartite_cayley_pullback(
    cayley: &BipartiteCayleyOcc,
    m1: &DMatrix<f64>,
    m2: &DMatrix<f64>,
    out: &mut Vec<f64>,
) {
    let nocc = cayley.p1.nrows();
    let nvir = cayley.b.nrows();
    if nvir == 0 {
        return;
    }
    let mut rhs1 = m1.clone();
    rhs1.gemm(0.5, &cayley.b.transpose(), m2, 1.0);
    let w1 = &cayley.p1 * rhs1;
    let mut w2 = m2.clone();
    w2.gemm(-0.5, &cayley.b, &w1, 1.0);
    for i in 0..nocc {
        for a_rel in 0..nvir {
            let mut sum = 0.0;
            for j in 0..nocc {
                sum += w2[(a_rel, j)] * cayley.p1[(i, j)] - 0.5 * cayley.u21[(a_rel, j)] * w1[(i, j)];
            }
            out.push(4.0 * sum);
        }
    }
}

struct PreparedRetainedWb97mV {
    cayley_p: BipartiteCayleyOcc,
    ref_occ: DMatrix<f64>,
    ref_density: Array2<f64>,
    native_density: Array2<f64>,
    native_energy: f64,
    er: f64,
    fc_ref_occ: DMatrix<f64>,
    m_ret_at_q0: DMatrix<f64>,
    base_minus_ref_occ: DMatrix<f64>,
    diag_precond: Vec<f64>,
}

/// Fixed-geometry $\Delta$-matched external-space $\omega$B97M-V variational model:
/// $$E(p, q) = E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \text{Tr}[P(p, q) V]$$
pub struct MatchedExternalWb97mV<'a> {
    native: &'a GxtbCalculation,
    options: &'a ScfOptions,
    physical: &'a PhysicalWb97mV,
    native_coeff: DMatrix<f64>,
    frame: DMatrix<f64>,
    nocc: usize,
    retained: Vec<(usize, usize)>,
    external: Vec<(usize, usize)>,
    retained_cache: std::cell::RefCell<Option<(Vec<f64>, PreparedRetainedWb97mV)>>,
}

impl<'a> MatchedExternalWb97mV<'a> {
    /// Bind a [`Wb97mVExternalSpace`] to a converged native restricted `g-xTB` state.
    pub fn prepare_from_space(
        native: &'a GxtbCalculation,
        options: &'a ScfOptions,
        anchor: &ElectronicState,
        space: &'a Wb97mVExternalSpace,
    ) -> Result<Self> {
        let n0 = native.basis().nao();
        let n = space.physical.dimension();
        let a = native.structure();
        let b = &space.physical.structure;
        if a.elements != b.elements
            || a.positions != b.positions
            || a.total_charge != b.total_charge
            || a.periodic != b.periodic
            || a.num_unpaired != b.num_unpaired
            || anchor.nspin != 1
            || anchor.kt != 0.0
            || anchor.coeff.len() != 1
            || anchor.density.len() != 1
            || n <= n0
            || space.embedding.dim() != (n, n0)
            || space.external.dim() != (n, n - n0)
            || anchor.coeff[0].dim() != (n0, n0)
        {
            return Err(invalid("incompatible geometry, state, or enlarged-space map"));
        }
        let occupations = anchor
            .logical_occupation(0)
            .ok_or_else(|| invalid("missing occupation"))?;
        let nocc = occupations.iter().filter(|v| **v == 2.0).count();
        if nocc == 0
            || nocc > n0
            || occupations.len() != n0
            || (2.0 * nocc as f64 - space.physical.valence_electrons).abs() > 1e-8
            || occupations
                .iter()
                .enumerate()
                .any(|(i, v)| *v != if i < nocc { 2.0 } else { 0.0 })
        {
            return Err(invalid(
                "requires contiguous occupied 0/2 valence orbitals matching valence electron count",
            ));
        }
        let sn = matrix(native.overlap()?);
        let sp = matrix(&space.physical.overlap);
        let e = matrix(&space.embedding);
        let c = matrix(&anchor.coeff[0]);
        if (&e.transpose() * &sp * &e - &sn)
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 2e-9)
            || !metric_identity(&c, &sn)
        {
            return Err(invalid("native embedding changes AO metric"));
        }
        let mut frame = DMatrix::zeros(n, n);
        frame.columns_mut(0, n0).copy_from(&(&e * &c));
        frame.columns_mut(n0, n - n0).copy_from(&matrix(&space.external));
        if !metric_identity(&frame, &sp) {
            return Err(invalid(
                "external orbitals overlap native span or have invalid metric",
            ));
        }
        let retained = (0..nocc)
            .flat_map(|i| (nocc..n0).map(move |j| (i, j)))
            .collect();
        let external = (0..nocc)
            .flat_map(|i| (n0..n).map(move |j| (i, j)))
            .collect();
        Ok(Self {
            native,
            options,
            physical: &space.physical,
            native_coeff: c,
            frame,
            nocc,
            retained,
            external,
            retained_cache: std::cell::RefCell::new(None),
        })
    }

    /// Number of retained native occupied/virtual coordinates.
    pub fn retained_dimension(&self) -> usize {
        self.retained.len()
    }

    /// Number of external occupied/virtual coordinates.
    pub fn external_dimension(&self) -> usize {
        self.external.len()
    }

    /// Total orbital-chart dimension (`retained + external`).
    pub fn dimension(&self) -> usize {
        self.retained.len() + self.external.len()
    }

    fn prepare_retained(&self, xp: &[f64]) -> Result<PreparedRetainedWb97mV> {
        let n0 = self.native_coeff.nrows();
        let n = self.frame.nrows();
        let nvir_p = n0 - self.nocc;
        let cayley_p = bipartite_cayley_occ(self.nocc, nvir_p, xp)?;
        let mut up_occ = DMatrix::<f64>::zeros(n0, self.nocc);
        up_occ.rows_mut(0, self.nocc).copy_from(&cayley_p.u11);
        if nvir_p > 0 {
            up_occ.rows_mut(self.nocc, nvir_p).copy_from(&cayley_p.u21);
        }
        let base_occ = &self.native_coeff * &up_occ;
        let frame0 = self.frame.columns(0, n0);
        let ref_occ = frame0 * &up_occ;
        let native_density = density(&base_occ, self.nocc);
        let ref_density = density(&ref_occ, self.nocc);
        let native = self.native.evaluate_cpu_density(
            std::slice::from_ref(&native_density),
            self.options,
            CpuDensityRequest::EnergyAndFock,
        )?;
        let (er, _, fc_ref_occ, f_1e2e) =
            self.physical.energy_fock_occ(&ref_occ, &ref_density, None)?;
        let fnative = matrix(
            &native
                .fock
                .as_ref()
                .ok_or_else(|| invalid("missing native Fock"))?[0],
        );
        let fc_base_occ = &fnative * &base_occ;
        let m_ret_at_q0 = self.native_coeff.transpose() * &fc_base_occ;
        let base_minus_ref_occ = &m_ret_at_q0 - frame0.transpose() * &fc_ref_occ;

        let mut diag_precond = Vec::with_capacity(self.dimension());
        let f_nat_mo = self.native_coeff.transpose() * &fnative * &self.native_coeff;
        for &(i, a) in &self.retained {
            let curv = 4.0 * (f_nat_mo[(a, a)] - f_nat_mo[(i, i)]);
            diag_precond.push(curv.max(0.5));
        }
        let f_phys_1e2e = matrix(&f_1e2e);
        let mut eps_occ = vec![0.0; self.nocc];
        for i in 0..self.nocc {
            eps_occ[i] = ref_occ.column(i).dot(&fc_ref_occ.column(i));
        }
        let mut eps_ext = vec![0.0; n - n0];
        for a_rel in 0..(n - n0) {
            let col = self.frame.column(n0 + a_rel);
            eps_ext[a_rel] = col.dot(&(&f_phys_1e2e * col));
        }
        for &(i, a) in &self.external {
            let curv = 4.0 * (eps_ext[a - n0] - eps_occ[i]);
            diag_precond.push(curv.max(0.5));
        }

        Ok(PreparedRetainedWb97mV {
            cayley_p,
            ref_occ,
            ref_density,
            native_density,
            native_energy: native.total_energy,
            er,
            fc_ref_occ,
            m_ret_at_q0,
            base_minus_ref_occ,
            diag_precond,
        })
    }

    fn evaluate_with_retained(
        &self,
        retained_state: &PreparedRetainedWb97mV,
        xq: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        let n0 = self.native_coeff.nrows();
        let n = self.frame.nrows();
        let nvir_p = n0 - self.nocc;
        let nvir_q = n - n0;

        if potential.is_none() && xq.iter().all(|&v| v == 0.0) {
            let mut gradient = Vec::with_capacity(self.dimension());
            if nvir_p > 0 {
                let m1_ret = retained_state.m_ret_at_q0.rows(0, self.nocc).into_owned();
                let m2_ret = retained_state
                    .m_ret_at_q0
                    .rows(self.nocc, nvir_p)
                    .into_owned();
                bipartite_cayley_pullback(&retained_state.cayley_p, &m1_ret, &m2_ret, &mut gradient);
            }
            if nvir_q > 0 {
                let frame_ext = self.frame.columns(n0, nvir_q);
                let m2_ext = frame_ext.transpose() * &retained_state.fc_ref_occ;
                for i in 0..self.nocc {
                    for a_rel in 0..nvir_q {
                        gradient.push(4.0 * m2_ext[(a_rel, i)]);
                    }
                }
            }
            return Ok(MatchedExternalEvaluation {
                energy_hartree: retained_state.native_energy,
                native_energy_hartree: retained_state.native_energy,
                external_increment_hartree: 0.0,
                probe_energy_hartree: 0.0,
                gradient,
                density: retained_state.ref_density.clone(),
                native_density: retained_state.native_density.clone(),
            });
        }

        let cayley_q = bipartite_cayley_occ(self.nocc, nvir_q, xq)?;
        let projection_metric = cayley_q.u11.transpose() * &cayley_q.u11;
        let eigenvalues = projection_metric.symmetric_eigen().eigenvalues;
        if eigenvalues.iter().any(|v| !v.is_finite() || *v <= 1e-10) {
            return Err(invalid("occupied projection loses rank in retained AO space"));
        }
        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        let full_density = density(&full_occ, self.nocc);
        let (ef, probe, fc_full_occ, _) =
            self.physical
                .energy_fock_occ(&full_occ, &full_density, potential)?;
        let mut gradient = Vec::with_capacity(self.dimension());
        if nvir_p > 0 {
            let frame0 = self.frame.columns(0, n0);
            let m_ret_occ = (frame0.transpose() * &fc_full_occ) * cayley_q.u11.transpose()
                + &retained_state.base_minus_ref_occ;
            let m1_ret = m_ret_occ.rows(0, self.nocc).into_owned();
            let m2_ret = m_ret_occ.rows(self.nocc, nvir_p).into_owned();
            bipartite_cayley_pullback(&retained_state.cayley_p, &m1_ret, &m2_ret, &mut gradient);
        }
        if nvir_q > 0 {
            let m1_ext = retained_state.ref_occ.transpose() * &fc_full_occ;
            let m2_ext = frame_ext.transpose() * &fc_full_occ;
            bipartite_cayley_pullback(&cayley_q, &m1_ext, &m2_ext, &mut gradient);
        }
        let increment = ef - retained_state.er;
        let energy = retained_state.native_energy + increment + probe;
        if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite matched omegaB97M-V energy/gradient"));
        }
        Ok(MatchedExternalEvaluation {
            energy_hartree: energy,
            native_energy_hartree: retained_state.native_energy,
            external_increment_hartree: increment,
            probe_energy_hartree: probe,
            gradient,
            density: full_density,
            native_density: retained_state.native_density.clone(),
        })
    }

    /// Evaluate $E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \text{Tr}[P(p, q)V]$
    /// and its exact analytical orbital gradient.
    pub fn evaluate(
        &self,
        x: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let n = self.frame.nrows();
        let p = self.retained_dimension();
        if let Some(v) = potential {
            if v.dim() != (n, n)
                || v.iter().any(|v| !v.is_finite())
                || v.indexed_iter()
                    .any(|((i, j), v0)| (*v0 - v[[j, i]]).abs() > 1e-11)
            {
                return Err(invalid("invalid physical one-electron perturbation"));
            }
        }
        if let Some((ref cached_xp, ref cached_state)) = *self.retained_cache.borrow() {
            if cached_xp.as_slice() == &x[..p] {
                return self.evaluate_with_retained(cached_state, &x[p..], potential);
            }
        }
        let retained_state = self.prepare_retained(&x[..p])?;
        let out = self.evaluate_with_retained(&retained_state, &x[p..], potential)?;
        *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        Ok(out)
    }

    /// Differentiate the analytical gradient in this fixed chart using central differences.
    pub fn quadratic_at(
        &self,
        x: &[f64],
        potential: Option<&Array2<f64>>,
        step: f64,
        tolerance: f64,
    ) -> Result<RevGxtbResponse> {
        if !(1e-6..=1e-3).contains(&step) || !(1e-10..=1e-5).contains(&tolerance) {
            return Err(invalid("invalid numerical Hessian controls"));
        }
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let n = x.len();
        let p = self.retained_dimension();
        let retained_center = self.prepare_retained(&x[..p])?;
        let center = self.evaluate_with_retained(&retained_center, &x[p..], potential)?;
        let mut h = vec![0.0; n * n];
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        for j in 0..p {
            plus[j] = x[j] + step;
            minus[j] = x[j] - step;
            let rp = self.prepare_retained(&plus[..p])?;
            let rm = self.prepare_retained(&minus[..p])?;
            let gp = self.evaluate_with_retained(&rp, &x[p..], potential)?.gradient;
            let gm = self.evaluate_with_retained(&rm, &x[p..], potential)?.gradient;
            for i in 0..n {
                h[i * n + j] = (gp[i] - gm[i]) / (2.0 * step);
            }
            plus[j] = x[j];
            minus[j] = x[j];
        }
        for j in p..n {
            plus[j] = x[j] + step;
            minus[j] = x[j] - step;
            let gp = self
                .evaluate_with_retained(&retained_center, &plus[p..], potential)?
                .gradient;
            let gm = self
                .evaluate_with_retained(&retained_center, &minus[p..], potential)?
                .gradient;
            for i in 0..n {
                h[i * n + j] = (gp[i] - gm[i]) / (2.0 * step);
            }
            plus[j] = x[j];
            minus[j] = x[j];
        }
        for i in 0..n {
            for j in 0..i {
                if !h[i * n + j].is_finite()
                    || !h[j * n + i].is_finite()
                    || (h[i * n + j] - h[j * n + i]).abs() > tolerance
                {
                    return Err(invalid("unresolved matched omegaB97M-V Hessian symmetry"));
                }
                let mean = 0.5 * h[i * n + j] + 0.5 * h[j * n + i];
                h[i * n + j] = mean;
                h[j * n + i] = mean;
            }
        }
        RevGxtbResponse::new(center.energy_hartree, center.gradient, h)
    }

    fn diagonal_preconditioner(&self, xp: &[f64]) -> Result<Vec<f64>> {
        if let Some((ref cached_xp, ref cached_state)) = *self.retained_cache.borrow() {
            if cached_xp.as_slice() == xp {
                return Ok(cached_state.diag_precond.clone());
            }
        }
        let retained_state = self.prepare_retained(xp)?;
        let diag = retained_state.diag_precond.clone();
        *self.retained_cache.borrow_mut() = Some((xp.to_vec(), retained_state));
        Ok(diag)
    }

    /// Minimize the $\Delta$-matched $\omega$B97M-V energy in the fixed orbital chart
    /// using Fock-preconditioned BFGS updates on the analytical orbital gradient.
    ///
    /// Exploits the block-decoupled structure of $E(p, q)$:
    /// 1. First relaxes the external polarization coordinates $q$ at fixed $p = p_0$,
    ///    where $E_{\text{g-xTB}}(p_0)$ and $E_{\omega\text{B97M-V}}(p_0, 0)$ are invariant
    ///    and cached (zero `g-xTB` calls and zero reference $\omega$B97M-V calls).
    /// 2. Then performs coupled $(p, q)$ polish iterations if needed to satisfy `grad_tol`.
    pub fn minimize(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        if initial.len() != self.dimension() {
            return Err(invalid("invalid initial orbital chart length"));
        }
        let p = self.retained_dimension();
        let q = self.external_dimension();
        let diag = self.diagonal_preconditioner(&initial[..p])?;
        if p == 0 || q == 0 {
            return minimize_orbital_chart(
                self.dimension(),
                initial,
                &diag,
                grad_tol,
                max_iter,
                |x| self.evaluate(x, potential),
            );
        }

        // Stage 1: Relax external coordinates xq at fixed xp = initial[..p] (100% cache hit on retained state).
        let xp_fixed = &initial[..p];
        let stage1_tol = (grad_tol * 5.0).max(5e-4);
        let last_full_grad = std::cell::RefCell::new(Vec::new());
        let (xq_opt, mut eval_q, iter_q) = minimize_orbital_chart(
            q,
            &initial[p..],
            &diag[p..],
            stage1_tol,
            max_iter,
            |xq| {
                let mut x_full = Vec::with_capacity(p + q);
                x_full.extend_from_slice(xp_fixed);
                x_full.extend_from_slice(xq);
                let mut ev = self.evaluate(&x_full, potential)?;
                *last_full_grad.borrow_mut() = ev.gradient.clone();
                ev.gradient = ev.gradient.split_off(p);
                Ok(ev)
            },
        )?;

        let mut x_stage1 = Vec::with_capacity(p + q);
        x_stage1.extend_from_slice(xp_fixed);
        x_stage1.extend_from_slice(&xq_opt);
        eval_q.gradient = last_full_grad.into_inner();
        let full_gnorm: f64 = eval_q
            .gradient
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt();
        if full_gnorm <= grad_tol {
            return Ok((x_stage1, eval_q, iter_q));
        }

        // Stage 2: Coupled (p, q) polish from the external-relaxed state to reach stationarity.
        let (x_final, eval_final, iter_pq) = minimize_orbital_chart(
            self.dimension(),
            &x_stage1,
            &diag,
            grad_tol,
            max_iter,
            |x| self.evaluate(x, potential),
        )?;
        Ok((x_final, eval_final, iter_q + iter_pq))
    }

    /// Evaluate pure target $\omega$B97M-V energy and analytical orbital gradient in the
    /// same enlarged AO space (without `g-xTB` anchor replacement) for direct benchmark comparison.
    pub fn evaluate_pure_wb97mv(
        &self,
        x: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        let n = self.frame.nrows();
        let nvir = n - self.nocc;
        let expected_len = self.nocc * nvir;
        if x.len() != expected_len || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let p = self.retained_dimension();
        let nvir_p = self.native_coeff.nrows() - self.nocc;
        let nvir_q = n - self.native_coeff.nrows();
        let mut x_bipartite = vec![0.0; expected_len];
        for i in 0..self.nocc {
            for a_rel in 0..nvir_p {
                x_bipartite[i * nvir + a_rel] = x[i * nvir_p + a_rel];
            }
            for a_rel in 0..nvir_q {
                x_bipartite[i * nvir + nvir_p + a_rel] = x[p + i * nvir_q + a_rel];
            }
        }
        let cayley = bipartite_cayley_occ(self.nocc, nvir, &x_bipartite)?;
        let mut u_occ = DMatrix::<f64>::zeros(n, self.nocc);
        u_occ.rows_mut(0, self.nocc).copy_from(&cayley.u11);
        if nvir > 0 {
            u_occ.rows_mut(self.nocc, nvir).copy_from(&cayley.u21);
        }
        let full_occ = &self.frame * &u_occ;
        let full_density = density(&full_occ, self.nocc);
        let (ef, probe, fc_full_occ, _) =
            self.physical
                .energy_fock_occ(&full_occ, &full_density, potential)?;
        let m_all = self.frame.transpose() * &fc_full_occ;
        let m1 = m_all.rows(0, self.nocc).into_owned();
        let m2 = m_all.rows(self.nocc, nvir).into_owned();
        let mut grad_bipartite = Vec::with_capacity(expected_len);
        bipartite_cayley_pullback(&cayley, &m1, &m2, &mut grad_bipartite);
        let mut gradient = vec![0.0; expected_len];
        for i in 0..self.nocc {
            for a_rel in 0..nvir_p {
                gradient[i * nvir_p + a_rel] = grad_bipartite[i * nvir + a_rel];
            }
            for a_rel in 0..nvir_q {
                gradient[p + i * nvir_q + a_rel] = grad_bipartite[i * nvir + nvir_p + a_rel];
            }
        }
        let energy = ef + probe;
        Ok(MatchedExternalEvaluation {
            energy_hartree: energy,
            native_energy_hartree: ef,
            external_increment_hartree: 0.0,
            probe_energy_hartree: probe,
            gradient,
            density: full_density.clone(),
            native_density: full_density,
        })
    }

    /// Minimize pure target $\omega$B97M-V in the same enlarged AO space for direct comparison.
    pub fn minimize_pure_wb97mv(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        let ref_occ = self.frame.columns(0, self.nocc).into_owned();
        let ref_density = density(&ref_occ, self.nocc);
        let (_, _, fc_ref_occ, f_1e2e) =
            self.physical
                .energy_fock_occ(&ref_occ, &ref_density, None)?;
        let f_phys_1e2e = matrix(&f_1e2e);
        let mut eps_occ = vec![0.0; self.nocc];
        for i in 0..self.nocc {
            eps_occ[i] = ref_occ.column(i).dot(&fc_ref_occ.column(i));
        }
        let mut diag = Vec::with_capacity(self.dimension());
        for &(i, a) in self.retained.iter().chain(self.external.iter()) {
            let col = self.frame.column(a);
            let eps_a = col.dot(&(&f_phys_1e2e * col));
            let curv = 4.0 * (eps_a - eps_occ[i]);
            diag.push(curv.max(0.5));
        }
        minimize_orbital_chart(
            self.dimension(),
            initial,
            &diag,
            grad_tol,
            max_iter,
            |x| self.evaluate_pure_wb97mv(x, potential),
        )
    }
}
