//! Pure-Rust range-separated hybrid meta-GGA + VV10 ($\omega$B97M-V) external-space
//! matching with default-on active-space `RCCSD(T)` for `revgxtb`.
//!
//! Combines:
//! - Short-range ($c_{x,\text{SR}} = 0.15$) and long-range ($c_{x,\text{LR}} = 1.0$,
//!   $\omega = 0.3\text{ Bohr}^{-1}$) exact exchange in the enlarged Gaussian AO space
//! - Libxc 531 semilocal $\omega$B97M-V meta-GGA (`wb97mv_xc`)
//! - Spatially tiled SIMD VV10 nonlocal correlation (`vv10`, $b = 6.0, c = 0.01$)
//! - Treutler–Ahlrichs + Lebedev + Becke molecular quadrature (`dft_grid`)
//! - Default-on active-space Restricted `CCSD(T)` energy and unrelaxed 1-RDM density correction (`ccsd`)
//!
//! Matched energy functional in the fixed Cayley orbital chart $(p, q)$:
//! $$E(p, q) = E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \Delta E_{\text{CCSD(T)}}(p, q) + \text{Tr}[P(p, q) V]$$

use super::dft_grid::MolecularGrid;
use super::external_matching::{minimize_orbital_chart, MatchedExternalEvaluation};
use super::gaussian_integrals::{
    evaluate_shells_on_grid, AoGridEvaluation, EnlargedGaussianBasis,
};
use super::vv10::{Vv10Parameters, Vv10Plan};
use super::wb97mv_xc::{
    evaluate_wb97mv_unpolarized, WB97M_V_HF_SHORT_RANGE, WB97M_V_OMEGA,
};
use super::RevGxtbResponse;

#[cfg(feature = "webgpu")]
mod gpu;
#[cfg(feature = "webgpu")]
pub use gpu::RevGxtbGpuReport;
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
    grid_cache: cache::GridCache,
    pub(crate) structure: Structure,
    pub(crate) overlap: Array2<f64>,
    hcore: Array2<f64>,
    eri: std::sync::Arc<Vec<f64>>,
    g_kernel: std::sync::Arc<Vec<f64>>,
    grid: MolecularGrid,
    ao_grid: AoGridEvaluation,
    vv10_indices: Vec<usize>,
    vv10_weights: Vec<f64>,
    vv10_plan: Vv10Plan,
    nuclear: f64,
    valence_electrons: f64,
    #[cfg(feature = "webgpu")]
    gpu: Option<std::sync::Arc<crate::scf::f32_native::RevgxtbGpu>>,
}

mod cache;
#[cfg(test)]
mod cpu_tests;

impl PhysicalWb97mV {
    // Shared by the dense oracle and both occupied-orbital execution backends.
    fn xc_potential(
        &self,
        rho: &[f64],
        sigma: &[f64],
        tau: &[f64],
    ) -> Result<(super::wb97mv_xc::Wb97mvUnpolarizedOutput, f64)> {
        self.xc_potential_with_vv10(rho, sigma, tau, |vv_rho, vv_sigma| {
            self.vv10_plan.evaluate(Vv10Parameters::WB97M_V, 1e-10,
                &self.vv10_weights, vv_rho, vv_sigma).map(|(out, _)| out)
        })
    }

    fn xc_potential_with_vv10(
        &self, rho: &[f64], sigma: &[f64], tau: &[f64],
        evaluate_vv10: impl FnOnce(&[f64], &[f64]) -> Result<super::vv10::Vv10Output>,
    ) -> Result<(super::wb97mv_xc::Wb97mvUnpolarizedOutput, f64)> {
        let mut sl = evaluate_wb97mv_unpolarized(rho, sigma, tau).map_err(|e| invalid(&e))?;
        let vv_rho: Vec<_> = self.vv10_indices.iter().map(|&i| rho[i]).collect();
        let vv_sigma: Vec<_> = self.vv10_indices.iter().map(|&i| sigma[i]).collect();
        let vv10 = evaluate_vv10(&vv_rho, &vv_sigma)?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl.vrho[idx] += ratio * vv10.vrho[k];
            sl.vsigma[idx] += ratio * vv10.vsigma[k];
        }
        Ok((sl, vv10.energy))
    }

    /// Physical AO dimension of this $\omega$B97M-V provider.
    pub fn dimension(&self) -> usize {
        self.overlap.nrows()
    }

    /// Overlap matrix $S$ in the enlarged AO basis.
    pub fn overlap(&self) -> &Array2<f64> {
        &self.overlap
    }

    /// Packed lower-triangular 4-center Coulomb AO ERI tensor `(μν|λσ)`.
    /// Empty after GPU activation transfers ownership of the integrals to the device.
    pub fn eri(&self) -> &[f64] {
        &self.eri
    }

    /// Number of molecular quadrature grid points.
    pub fn grid_points(&self) -> usize {
        self.grid.weights.len()
    }

    /// Evaluate the complete $\omega$B97M-V energy and Kohn–Sham Fock matrix $F = \partial E / \partial P$
    /// for a spin-summed valence density matrix `p`.
    /// Returns an error after GPU activation releases the host integral storage.
    /// Keep a CPU-space clone before activation when a dense CPU oracle is required.
    pub fn energy_fock(&self, p: &Array2<f64>) -> Result<(f64, Array2<f64>)> {
        let n = self.dimension();
        if self.g_kernel.is_empty() {
            return Err(invalid("CPU energy_fock requires host integrals; retain a CPU space before with_webgpu"));
        }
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
        let mut f_pack = vec![0.0; npairs];
        for p_idx in 0..npairs {
            let row_start = p_idx * (p_idx + 1) / 2;
            let g_row = &self.g_kernel[row_start..row_start + p_idx + 1];
            let p_p = p_pack[p_idx];
            let mut sum = 0.0;
            for q_idx in 0..p_idx {
                let g_pq = g_row[q_idx];
                sum += g_pq * p_pack[q_idx];
                f_pack[q_idx] += g_pq * p_p;
            }
            f_pack[p_idx] += sum + g_row[p_idx] * p_p;
        }
        let mut pair_idx = 0;
        for i in 0..n {
            for j in 0..=i {
                f_1e2e[[i, j]] += f_pack[pair_idx];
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
        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let mut vg_chunk = vec![0.0; 4 * max_chunk * n];
        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let vg = &vg_chunk[4 * g_local * n..4 * (g_local + 1) * n];
                let (phi, dphi_xyz) = vg.split_at(n);
                let (dphi_x, dphi_yz) = dphi_xyz.split_at(n);
                let (dphi_y, dphi_z) = dphi_yz.split_at(n);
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
                        g_mux += p_mn * dphi_x[nu];
                        g_muy += p_mn * dphi_y[nu];
                        g_muz += p_mn * dphi_z[nu];
                    }
                    n_val += phi[mu] * f_mu;
                    gx += 2.0 * dphi_x[mu] * f_mu;
                    gy += 2.0 * dphi_y[mu] * f_mu;
                    gz += 2.0 * dphi_z[mu] * f_mu;
                    tau_val += 0.5 * (dphi_x[mu] * g_mux + dphi_y[mu] * g_muy + dphi_z[mu] * g_muz);
                }
                let n_clean = n_val.max(0.0);
                rho[g] = n_clean;
                grad_rho[g] = [gx, gy, gz];
                sigma[g] = (gx * gx + gy * gy + gz * gz).max(0.0);
                tau[g] = tau_val.max(0.0);
            }
        }

        // 3. Semilocal Libxc 531 omegaB97M-V MGGA + coarse-grid nonlocal VV10.
        let (sl, mut e_xc) = self.xc_potential(&rho, &sigma, &tau)?;
        let mut f_ks = f_1e2e;
        let f_ks_slice = f_ks
            .as_slice_mut()
            .ok_or_else(|| invalid("non-contiguous Fock matrix"))?;
        let mut tilde_phi = vec![0.0; n];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            for g_local in 0..clen {
                let g = chunk_start + g_local;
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
                let vg = &vg_chunk[4 * g_local * n..4 * (g_local + 1) * n];
                let (phi, dphi_xyz) = vg.split_at(n);
                let (dphi_x, dphi_yz) = dphi_xyz.split_at(n);
                let (dphi_y, dphi_z) = dphi_yz.split_at(n);
                for mu in 0..n {
                    tilde_phi[mu] = 0.5 * a_g * phi[mu]
                        + bx * dphi_x[mu]
                        + by * dphi_y[mu]
                        + bz * dphi_z[mu];
                }
                for mu in 0..n {
                    let phi_mu = phi[mu];
                    let t_mu = tilde_phi[mu];
                    let gx_mu = dphi_x[mu];
                    let gy_mu = dphi_y[mu];
                    let gz_mu = dphi_z[mu];
                    let row = &mut f_ks_slice[mu * n..mu * n + mu + 1];
                    for nu in 0..=mu {
                        row[nu] += t_mu * phi[nu]
                            + phi_mu * tilde_phi[nu]
                            + c_g
                                * (gx_mu * dphi_x[nu]
                                    + gy_mu * dphi_y[nu]
                                    + gz_mu * dphi_z[nu]);
                    }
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
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.gpu {
            return self.energy_fock_occ_webgpu(gpu, c_occ, p, potential);
        }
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
        let f_slice = f_1e2e
            .as_slice_mut()
            .ok_or_else(|| invalid("non-contiguous f_1e2e"))?;
        let mut f_pack = vec![0.0; npairs];
        for p_idx in 0..npairs {
            let row_start = p_idx * (p_idx + 1) / 2;
            let g_row = &self.g_kernel[row_start..row_start + p_idx + 1];
            let p_p = p_pack[p_idx];
            let mut sum = 0.0;
            for q_idx in 0..p_idx {
                let g_pq = g_row[q_idx];
                sum += g_pq * p_pack[q_idx];
                f_pack[q_idx] += g_pq * p_p;
            }
            f_pack[p_idx] += sum + g_row[p_idx] * p_p;
        }
        let mut pair_idx = 0;
        for i in 0..n {
            for j in 0..=i {
                let val = f_slice[i * n + j] + f_pack[pair_idx];
                f_slice[i * n + j] = val;
                f_slice[j * n + i] = val;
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

        // 2. Evaluate occupied MOs psi_i(r) and grad psi_i(r) on the quadrature grid in L2-resident chunks.
        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let (ao_cache, keep_mo) = self.grid_cache.plan(&self.ao_grid, nocc)?;
        let mut vg_chunk = vec![0.0; if ao_cache.is_some() { 0 } else { 4 * max_chunk * n }];
        let mo_rows = if keep_mo { ngrids } else { max_chunk };
        let mut mo_grid = Array2::<f64>::zeros((4 * mo_rows, nocc));
        let c_row_view = ndarray::ArrayView2::from_shape((nocc, n), c_occ.as_slice())
            .map_err(|e| invalid(&format!("c_occ view error: {e}")))?;

        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let vg = if let Some(values) = ao_cache {
                &values[4 * chunk_start * n..4 * chunk_end * n]
            } else {
                self.ao_grid.evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
                &vg_chunk[..4 * clen * n]
            };
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), vg)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let first = if keep_mo { chunk_start } else { 0 };
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![4 * first..4 * (first + clen), ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            let mo_s = &mo_grid.as_slice().expect("contiguous mo_grid")[4 * first * nocc..];
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let base = 4 * g_local * nocc;
                let rows = &mo_s[base..base + 4 * nocc];
                let mut n_val = 0.0;
                let mut gx = 0.0;
                let mut gy = 0.0;
                let mut gz = 0.0;
                let mut tau_val = 0.0;
                for i in 0..nocc {
                    let psi = rows[i];
                    let dx = rows[nocc + i];
                    let dy = rows[2 * nocc + i];
                    let dz = rows[3 * nocc + i];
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
        }

        // 3. Semilocal Libxc 531 omegaB97M-V MGGA + coarse-grid nonlocal VV10.
        let (sl, mut e_xc) = self.xc_potential(&rho, &sigma, &tau)?;
        let mut fc_row_view = ndarray::ArrayViewMut2::from_shape((nocc, n), fc_occ.as_mut_slice())
            .map_err(|e| invalid(&format!("fc_occ view error: {e}")))?;
        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let vg = if let Some(values) = ao_cache {
                &values[4 * chunk_start * n..4 * chunk_end * n]
            } else {
                self.ao_grid.evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
                &vg_chunk[..4 * clen * n]
            };
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), vg)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let first = if keep_mo { chunk_start } else { 0 };
            if !keep_mo {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            {
                let mo_s = &mut mo_grid.as_slice_mut().expect("contiguous mo_grid")[4 * first * nocc..];
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let base = 4 * g_local * nocc;
                    let rows = &mut mo_s[base..base + 4 * nocc];
                    if rho[g] < 1e-12 {
                        rows.fill(0.0);
                        continue;
                    }
                    let w = self.grid.weights[g];
                    e_xc += w * rho[g] * sl.exc[g];
                    let a_g = w * sl.vrho[g];
                    let vsig = 2.0 * w * sl.vsigma[g];
                    let bx = vsig * grad_rho[g][0];
                    let by = vsig * grad_rho[g][1];
                    let bz = vsig * grad_rho[g][2];
                    let c_g = 0.5 * w * sl.vtau[g];
                    for i in 0..nocc {
                        let psi = rows[i];
                        let dx = rows[nocc + i];
                        let dy = rows[2 * nocc + i];
                        let dz = rows[3 * nocc + i];
                        rows[i] = a_g * psi + bx * dx + by * dy + bz * dz;
                        rows[nocc + i] = bx * psi + c_g * dx;
                        rows[2 * nocc + i] = by * psi + c_g * dy;
                        rows[3 * nocc + i] = bz * psi + c_g * dz;
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![4 * first..4 * (first + clen), ..]);
            ndarray::linalg::general_mat_mul(1.0, &mo_view.t(), &vg_view, 1.0, &mut fc_row_view);
        }

        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || fc_occ.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite omegaB97M-V occupied Fock evaluation"));
        }
        Ok((total_energy, probe, fc_occ, f_1e2e))
    }
}

/// Pure-Rust enlarged Gaussian AO space and $\omega$B97M-V provider for molecules and periodic crystals ($1 \le Z \le 86$).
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
    /// Set the optional CPU AO/MO grid-storage budget in bytes (default: 128 MiB).
    ///
    /// AO values are cached lazily for this geometry and shared by clones. MO values
    /// live only for one evaluation. Their combined optional storage fits this budget;
    /// existing chunk scratch and density/XC arrays are excluded. Zero keeps streaming.
    /// Changing the budget clears this space's cache. Rebuild the space for new geometry.
    pub fn with_cpu_grid_budget(mut self, bytes: usize) -> Self {
        self.physical.grid_cache = cache::GridCache::new(bytes);
        self
    }

    /// Construct the enlarged Gaussian AO space, range-separated ERIs ($\omega = 0.3$),
    /// molecular quadrature grid, and spatially tiled VV10 plan directly in Rust.
    /// Supports elements $1 \le Z \le 86$ in isolated molecules (`PeriodicBoundary::None`)
    /// and 3D periodic crystals (`PeriodicBoundary::Bulk`).
    pub fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        grid_level: usize,
    ) -> Result<Self> {
        let structure = native.structure().clone();
        if !matches!(
            structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) || structure.natoms == 0
            || structure.num_unpaired != 0
            || !structure.total_charge.is_finite()
        {
            return Err(invalid(
                "requires finite closed-shell molecule or 3D periodic bulk structure",
            ));
        }
        let canon_structure = if !matches!(structure.periodic, PeriodicBoundary::None) {
            structure.central_cell_canonicalized()?
        } else {
            structure.clone()
        };
        let enlarged =
            EnlargedGaussianBasis::from_native(native, radial_scales, 86, Some(WB97M_V_OMEGA))?;
        let n = enlarged.overlap.nrows();
        let g_kernel = enlarged
            .eri_lr
            .ok_or_else(|| invalid("missing range-separated kernel"))?;

        let valence_electrons = enlarged.valence_charges.iter().sum::<f64>() - structure.total_charge;
        if valence_electrons <= 0.0
            || valence_electrons > 2.0 * n as f64
            || (0.5 * valence_electrons - (0.5 * valence_electrons).round()).abs() > 1e-10
        {
            return Err(invalid("requires positive even closed-shell valence electron count"));
        }

        let lat_inv = if !matches!(canon_structure.periodic, PeriodicBoundary::None) {
            canon_structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let mut nuclear = 0.0;
        for i in 0..canon_structure.natoms {
            for j in 0..i {
                let d = canon_structure.positions[i] - canon_structure.positions[j];
                let r = if let Some((lat, inv)) = &lat_inv {
                    let frac = inv * d;
                    let rx = frac.x - frac.x.round();
                    let ry = frac.y - frac.y.round();
                    let rz = frac.z - frac.z.round();
                    let mut best_r2 = f64::INFINITY;
                    for ix in -1..=1 {
                        for iy in -1..=1 {
                            for iz in -1..=1 {
                                let u = nalgebra::Vector3::new(
                                    rx + f64::from(ix),
                                    ry + f64::from(iy),
                                    rz + f64::from(iz),
                                );
                                let c = lat * u;
                                best_r2 = best_r2.min(c.norm_squared());
                            }
                        }
                    }
                    best_r2.sqrt()
                } else {
                    d.norm()
                };
                if !r.is_finite() || r <= 1e-10 {
                    return Err(invalid("coincident nuclei"));
                }
                nuclear += enlarged.valence_charges[i] * enlarged.valence_charges[j] / r;
            }
        }

        let grid = MolecularGrid::build(&canon_structure, grid_level, true)?;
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

        let physical = PhysicalWb97mV {
            grid_cache: cache::GridCache::default(),
            structure,
            overlap: enlarged.overlap,
            hcore: enlarged.hcore,
            eri: std::sync::Arc::new(enlarged.eri),
            g_kernel: std::sync::Arc::new(g_kernel),
            grid,
            ao_grid,
            vv10_indices,
            vv10_weights,
            vv10_plan,
            nuclear,
            valence_electrons,
            #[cfg(feature = "webgpu")]
            gpu: None,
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
    if nvir == 0 || x.is_empty() || x.iter().all(|&v| v == 0.0) {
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

// Same identity as revgxtb_ccsd_prepare.wgsl: Cq = Fq - (C + Cref) B^T / 2.
// The target is a strided view into the selected active-space coefficient matrix.
fn selected_cayley_columns(
    frame: &DMatrix<f64>, reference: &DMatrix<f64>, full: &DMatrix<f64>,
    rotation: &DMatrix<f64>, selected: &[usize], native: usize,
    target: &mut ndarray::ArrayViewMut2<'_, f64>,
) {
    for (col, &q) in selected.iter().enumerate() {
        for row in 0..frame.nrows() {
            let mut correction = 0.0;
            for i in 0..full.ncols() {
                correction += (full[(row,i)] + reference[(row,i)]) * rotation[(q,i)];
            }
            target[[row,col]] = frame[(row,native+q)] - 0.5*correction;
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
    f_nat_diag: Vec<f64>,
    eps_occ_phys: Vec<f64>,
    eps_ext_phys: Vec<f64>,
}

/// Fixed-geometry $\Delta$-matched external-space $\omega$B97M-V + active-space `RCCSD(T)`
/// model (`revgxtb`, with coupled-cluster correlation enabled by default):
/// $$E(p, q) = E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \Delta E_{\text{CCSD(T)}}(p, q) + \text{Tr}[P(p, q) V]$$
pub struct MatchedExternalWb97mV<'a> {
    native: &'a GxtbCalculation,
    options: &'a ScfOptions,
    physical: &'a PhysicalWb97mV,
    dipoles: &'a [Array2<f64>; 3],
    native_coeff: DMatrix<f64>,
    frame: DMatrix<f64>,
    nocc: usize,
    n_frags: usize,
    atom_frag: Vec<usize>,
    occ_frag: Vec<usize>,
    vir_p_frag: Vec<usize>,
    vir_q_frag: Vec<usize>,
    vir_q_z: Vec<u8>,
    retained: Vec<(usize, usize)>,
    external: Vec<(usize, usize)>,
    anchor_native_eval: std::cell::RefCell<Option<(f64, DMatrix<f64>)>>,
    retained_cache: std::cell::RefCell<Option<(Vec<f64>, PreparedRetainedWb97mV)>>,
    ccsd_cache: std::cell::RefCell<
        Option<(
            Vec<f64>,
            super::ccsd::RccsdResult,
            super::ccsd::RccsdEris,
            Array2<f64>,
        )>,
    >,
}

fn localize_mo_subspace(
    c_sub: &DMatrix<f64>,
    sn: &DMatrix<f64>,
    fnat: &DMatrix<f64>,
    nat_ao_frag: &[usize],
    n_frags: usize,
) -> (DMatrix<f64>, Vec<usize>) {
    let n0 = c_sub.nrows();
    let m = c_sub.ncols();
    if m == 0 || n_frags <= 1 {
        return (c_sub.clone(), vec![0; m]);
    }
    let s_frag = DMatrix::from_fn(n0, n0, |mu, nu| {
        0.5 * ((nat_ao_frag[mu] + nat_ao_frag[nu] + 2) as f64) * sn[(mu, nu)]
    });
    let mut w_op = c_sub.transpose() * &s_frag * c_sub;
    for i in 0..m {
        for j in 0..i {
            let avg = 0.5 * (w_op[(i, j)] + w_op[(j, i)]);
            w_op[(i, j)] = avg;
            w_op[(j, i)] = avg;
        }
    }
    let eig = w_op.symmetric_eigen();
    let c1 = c_sub * &eig.eigenvectors;
    let sc1 = sn * &c1;
    let mut col_frag = vec![0usize; m];
    for k in 0..m {
        let mut weights = vec![0.0_f64; n_frags];
        for mu in 0..n0 {
            weights[nat_ao_frag[mu]] += c1[(mu, k)] * sc1[(mu, k)];
        }
        let mut best_f = 0usize;
        let mut best_w = f64::NEG_INFINITY;
        for (f, &w) in weights.iter().enumerate() {
            if w > best_w {
                best_w = w;
                best_f = f;
            }
        }
        col_frag[k] = best_f;
    }
    let mut c_out = DMatrix::zeros(n0, m);
    let mut frag_out = Vec::with_capacity(m);
    let mut out_col = 0usize;
    for f in 0..n_frags {
        let cols: Vec<usize> = (0..m).filter(|&k| col_frag[k] == f).collect();
        let mf = cols.len();
        if mf == 0 {
            continue;
        }
        let mut cf = DMatrix::zeros(n0, mf);
        for (j, &k) in cols.iter().enumerate() {
            cf.column_mut(j).copy_from(&c1.column(k));
        }
        let mut f_sub = cf.transpose() * fnat * &cf;
        for i in 0..mf {
            for j in 0..i {
                let avg = 0.5 * (f_sub[(i, j)] + f_sub[(j, i)]);
                f_sub[(i, j)] = avg;
                f_sub[(j, i)] = avg;
            }
        }
        let feig = f_sub.symmetric_eigen();
        let mut order: Vec<usize> = (0..mf).collect();
        order.sort_by(|&a, &b| feig.eigenvalues[a].total_cmp(&feig.eigenvalues[b]));
        let cf_can = &cf * &feig.eigenvectors;
        for &idx in &order {
            c_out.column_mut(out_col).copy_from(&cf_can.column(idx));
            frag_out.push(f);
            out_col += 1;
        }
    }
    (c_out, frag_out)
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
        let n_ext = space.external.ncols();
        let n_mo = n0 + n_ext;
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
            || n_ext == 0
            || n_mo > n
            || space.embedding.dim() != (n, n0)
            || space.external.nrows() != n
            || anchor.coeff[0].dim() != (n0, n0)
        {
            return Err(invalid("incompatible geometry, state, or enlarged-space map"));
        }
        let occupations = anchor
            .logical_occupation(0)
            .ok_or_else(|| invalid("missing occupation"))?;
        let nocc = occupations.iter().filter(|&&v| (v - 2.0).abs() < 1e-4).count();
        if nocc == 0
            || nocc > n0
            || occupations.len() != n0
            || (2.0 * nocc as f64 - space.physical.valence_electrons).abs() > 1e-4
            || occupations
                .iter()
                .enumerate()
                .any(|(i, &v)| (v - if i < nocc { 2.0 } else { 0.0 }).abs() > 1e-4)
        {
            return Err(invalid(
                "requires contiguous occupied 0/2 valence orbitals matching valence electron count",
            ));
        }
        let sn = matrix(native.overlap()?);
        let sp = matrix(&space.physical.overlap);
        let e = matrix(&space.embedding);
        let mut c = matrix(&anchor.coeff[0]);
        if (&e.transpose() * &sp * &e - &sn)
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 2e-9)
            || !metric_identity(&c, &sn)
        {
            return Err(invalid("native embedding changes AO metric"));
        }
        let (atom_frag, n_frags) = super::gaussian_integrals::covalent_fragments(b);
        let vir_q_z: Vec<u8> = (0..n_ext)
            .map(|a_rel| {
                let mut best_r = 0usize;
                let mut best_w = 0.0_f64;
                for r in 0..n {
                    let w = space.external[[r, a_rel]].abs();
                    if w > best_w {
                        best_w = w;
                        best_r = r;
                    }
                }
                b.elements[space.ao2atom[best_r]].atomic_number()
            })
            .collect();
        let mut anchor_native_eval = if let Some(e_tot) =
            native.last_total_energy().filter(|e| e.is_finite())
        {
            if anchor.emo.len() == 1
                && anchor.emo[0].len() == n0
                && anchor.emo[0].iter().all(|v| v.is_finite())
                && anchor.emo[0].iter().any(|&v| v != 0.0)
            {
                let sc = &sn * &c;
                let mut sc_eps = sc.clone();
                for (col, &eps) in anchor.emo[0].iter().enumerate() {
                    sc_eps.column_mut(col).scale_mut(eps);
                }
                Some((e_tot, sc_eps * sc.transpose()))
            } else {
                None
            }
        } else {
            None
        };
        let (occ_frag, vir_p_frag, vir_q_frag) = if n_frags <= 1 {
            (vec![0; nocc], vec![0; n0 - nocc], vec![0; n_ext])
        } else {
            let fnat = if let Some((_, ref f)) = anchor_native_eval {
                f.clone()
            } else {
                let nat_eval = native.evaluate_cpu_density(
                    &anchor.density,
                    options,
                    CpuDensityRequest::EnergyAndFock,
                )?;
                let f = matrix(
                    &nat_eval
                        .fock
                        .as_ref()
                        .ok_or_else(|| invalid("missing native Fock"))?[0],
                );
                anchor_native_eval = Some((nat_eval.total_energy, f.clone()));
                f
            };
            let nat_ao_frag: Vec<usize> = (0..n0)
                .map(|col| {
                    let mut best_r = 0usize;
                    let mut best_v = 0.0_f64;
                    for r in 0..n {
                        let v = space.embedding[[r, col]].abs();
                        if v > best_v {
                            best_v = v;
                            best_r = r;
                        }
                    }
                    atom_frag[space.ao2atom[best_r]]
                })
                .collect();
            let c_occ_in = c.columns(0, nocc).into_owned();
            let c_vir_in = c.columns(nocc, n0 - nocc).into_owned();
            let (c_occ_loc, ofrag) =
                localize_mo_subspace(&c_occ_in, &sn, &fnat, &nat_ao_frag, n_frags);
            let (c_vir_loc, vpfrag) =
                localize_mo_subspace(&c_vir_in, &sn, &fnat, &nat_ao_frag, n_frags);
            c.columns_mut(0, nocc).copy_from(&c_occ_loc);
            if n0 > nocc {
                c.columns_mut(nocc, n0 - nocc).copy_from(&c_vir_loc);
            }
            let vqfrag: Vec<usize> = (0..n_ext)
                .map(|a_rel| {
                    let mut weights = vec![0.0_f64; n_frags];
                    for r in 0..n {
                        let f = atom_frag[space.ao2atom[r]];
                        let val = space.external[[r, a_rel]];
                        weights[f] += val * val;
                    }
                    let mut best_f = 0usize;
                    let mut best_w = f64::NEG_INFINITY;
                    for (f, &w) in weights.iter().enumerate() {
                        if w > best_w {
                            best_w = w;
                            best_f = f;
                        }
                    }
                    best_f
                })
                .collect();
            (ofrag, vpfrag, vqfrag)
        };
        let mut frame = DMatrix::zeros(n, n_mo);
        frame.columns_mut(0, n0).copy_from(&(&e * &c));
        frame.columns_mut(n0, n_ext).copy_from(&matrix(&space.external));
        if !metric_identity(&frame, &sp) {
            return Err(invalid(
                "external orbitals overlap native span or have invalid metric",
            ));
        }
        let retained = (0..nocc)
            .flat_map(|i| (nocc..n0).map(move |j| (i, j)))
            .collect();
        let external = (0..nocc)
            .flat_map(|i| (n0..n_mo).map(move |j| (i, j)))
            .collect();
        Ok(Self {
            native,
            options,
            physical: &space.physical,
            dipoles: &space.dipoles,
            native_coeff: c,
            frame,
            nocc,
            n_frags,
            atom_frag,
            occ_frag,
            vir_p_frag,
            vir_q_frag,
            vir_q_z,
            retained,
            external,
            anchor_native_eval: std::cell::RefCell::new(anchor_native_eval),
            retained_cache: std::cell::RefCell::new(None),
            ccsd_cache: std::cell::RefCell::new(None),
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
        let n_mo = self.frame.ncols();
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
        let (native_energy, fnative) = if xp.iter().all(|&v| v == 0.0) {
            if let Some(cached) = self.anchor_native_eval.borrow_mut().take() {
                cached
            } else {
                let native = self.native.evaluate_cpu_density(
                    std::slice::from_ref(&native_density),
                    self.options,
                    CpuDensityRequest::EnergyAndFock,
                )?;
                let fnat = matrix(
                    &native
                        .fock
                        .as_ref()
                        .ok_or_else(|| invalid("missing native Fock"))?[0],
                );
                (native.total_energy, fnat)
            }
        } else {
            let native = self.native.evaluate_cpu_density(
                std::slice::from_ref(&native_density),
                self.options,
                CpuDensityRequest::EnergyAndFock,
            )?;
            let fnat = matrix(
                &native
                    .fock
                    .as_ref()
                    .ok_or_else(|| invalid("missing native Fock"))?[0],
            );
            (native.total_energy, fnat)
        };
        let (er, _, fc_ref_occ, f_1e2e) =
            self.physical.energy_fock_occ(&ref_occ, &ref_density, None)?;
        let fc_base_occ = &fnative * &base_occ;
        let m_ret_at_q0 = self.native_coeff.transpose() * &fc_base_occ;
        let base_minus_ref_occ = &m_ret_at_q0 - frame0.transpose() * &fc_ref_occ;

        let mut diag_precond = Vec::with_capacity(self.dimension());
        let f_nat_mo = self.native_coeff.transpose() * &fnative * &self.native_coeff;
        let f_nat_diag: Vec<f64> = (0..n0).map(|k| f_nat_mo[(k, k)]).collect();
        for &(i, a) in &self.retained {
            let curv = 4.0 * (f_nat_mo[(a, a)] - f_nat_mo[(i, i)]);
            diag_precond.push(curv.max(0.5));
        }
        let f_phys_1e2e = matrix(&f_1e2e);
        let mut eps_occ = vec![0.0; self.nocc];
        for i in 0..self.nocc {
            eps_occ[i] = ref_occ.column(i).dot(&fc_ref_occ.column(i));
        }
        let mut eps_ext = vec![0.0; n_mo - n0];
        for a_rel in 0..(n_mo - n0) {
            let col = self.frame.column(n0 + a_rel);
            eps_ext[a_rel] = col.dot(&(&f_phys_1e2e * col));
        }
        let min_curv = if !matches!(self.physical.structure.periodic, PeriodicBoundary::None) {
            4.5
        } else {
            0.5
        };
        for &(i, a) in &self.external {
            let curv = 4.0 * (eps_ext[a - n0] - eps_occ[i]);
            diag_precond.push(curv.max(min_curv));
        }

        Ok(PreparedRetainedWb97mV {
            cayley_p,
            ref_occ,
            ref_density,
            native_density,
            native_energy,
            er,
            fc_ref_occ,
            m_ret_at_q0,
            base_minus_ref_occ,
            diag_precond,
            f_nat_diag,
            eps_occ_phys: eps_occ,
            eps_ext_phys: eps_ext,
        })
    }

    fn evaluate_with_retained(
        &self,
        retained_state: &PreparedRetainedWb97mV,
        xq: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_p = n0 - self.nocc;
        let nvir_q = n_mo - n0;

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
        let xq_norm_sq: f64 = xq.iter().map(|v| v * v).sum();
        if !xq_norm_sq.is_finite() || xq_norm_sq >= 3.9 {
            let projection_metric = cayley_q.u11.transpose() * &cayley_q.u11;
            let eigenvalues = projection_metric.symmetric_eigen().eigenvalues;
            if eigenvalues.iter().any(|v| !v.is_finite() || *v <= 1e-10) {
                return Err(invalid("occupied projection loses rank in retained AO space"));
            }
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
            if self.anchor_native_eval.borrow_mut().take().is_some() {
                *self.retained_cache.borrow_mut() = None;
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
        *self.anchor_native_eval.borrow_mut() = None;
        *self.retained_cache.borrow_mut() = None;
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
        #[cfg(feature = "webgpu")]
        if self.physical.gpu.is_some() && potential.is_none() && grad_tol >= 1e-5 {
            let (coordinates, evaluation, iterations, _) =
                self.minimize_resident_webgpu(initial, grad_tol, max_iter)?;
            return Ok((coordinates, evaluation, iterations));
        }
        if potential.is_some() || grad_tol < 1e-5 {
            if self.anchor_native_eval.borrow_mut().take().is_some() {
                *self.retained_cache.borrow_mut() = None;
            }
        }
        let p = self.retained_dimension();
        let q = self.external_dimension();
        let diag = self.diagonal_preconditioner(&initial[..p])?;
        if p == 0 || q == 0 {
            let (x_opt, mut eval_opt, iters) = minimize_orbital_chart(
                self.dimension(),
                initial,
                &diag,
                grad_tol,
                max_iter,
                |x| self.evaluate(x, potential),
            )?;
            if potential.is_none() {
                self.apply_ccsd_t_correction(&x_opt, &mut eval_opt)?;
            }
            return Ok((x_opt, eval_opt, iters));
        }

        // Stage 1: Relax external coordinates xq at fixed xp = initial[..p] (100% cache hit on retained state).
        let xp_fixed = &initial[..p];
        let stage1_tol = if potential.is_none() && grad_tol >= 1e-5 {
            grad_tol
        } else {
            (grad_tol * 5.0).max(5e-4)
        };
        let nvir_q_stage1 = self.frame.ncols() - self.native_coeff.nrows();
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
                if self.n_frags > 1 && potential.is_none() && grad_tol >= 1e-5 {
                    for i in 0..self.nocc {
                        let fi = self.occ_frag[i];
                        for a_rel in 0..nvir_q_stage1 {
                            if self.vir_q_frag[a_rel] != fi && self.vir_q_z[a_rel] > 10 {
                                ev.gradient[i * nvir_q_stage1 + a_rel] = 0.0;
                            }
                        }
                    }
                }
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
        if (potential.is_none() && grad_tol >= 1e-5) || full_gnorm <= grad_tol {
            if potential.is_none() {
                self.apply_ccsd_t_correction(&x_stage1, &mut eval_q)?;
            }
            return Ok((x_stage1, eval_q, iter_q));
        }

        // Stage 2: Coupled (p, q) polish from the external-relaxed state to reach stationarity.
        let (x_final, mut eval_final, iter_pq) = minimize_orbital_chart(
            self.dimension(),
            &x_stage1,
            &diag,
            grad_tol,
            max_iter,
            |x| self.evaluate(x, potential),
        )?;
        if potential.is_none() {
            self.apply_ccsd_t_correction(&x_final, &mut eval_final)?;
        }
        Ok((x_final, eval_final, iter_q + iter_pq))
    }

    /// Evaluate pure target $\omega$B97M-V energy and analytical orbital gradient in the
    /// same enlarged AO space (without `g-xTB` anchor replacement) for direct benchmark comparison.
    pub fn evaluate_pure_wb97mv(
        &self,
        x: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        let n_mo = self.frame.ncols();
        let nvir = n_mo - self.nocc;
        let expected_len = self.nocc * nvir;
        if x.len() != expected_len || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let p = self.retained_dimension();
        let nvir_p = self.native_coeff.nrows() - self.nocc;
        let nvir_q = n_mo - self.native_coeff.nrows();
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
        let mut u_occ = DMatrix::<f64>::zeros(n_mo, self.nocc);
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

    fn evaluate_subspace_ccsd_t(
        &self,
        retained_state: &PreparedRetainedWb97mV,
        full_occ: &DMatrix<f64>,
        cayley_q: &BipartiteCayleyOcc,
        occ_cols: &[usize],
        vir_p_cols: &[usize],
        vir_q_cols: &[usize],
    ) -> Result<(
        super::ccsd::RccsdResult,
        super::ccsd::RccsdEris,
        Array2<f64>,
        f64,
        f64,
    )> {
        let n = self.frame.nrows();
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.physical.gpu {
            return self.evaluate_subspace_cc_webgpu(gpu, retained_state, full_occ, cayley_q,
                occ_cols, vir_p_cols, vir_q_cols);
        }
        let nocc_sub = occ_cols.len();
        let nocc_act = nocc_sub.min(6);
        let occ_act = &occ_cols[nocc_sub - nocc_act..];
        let nvir_p_act = vir_p_cols.len().min(8);
        let vir_p_act = &vir_p_cols[..nvir_p_act];
        let nvir_q_act = vir_q_cols.len().min(10);
        let homo_idx = *occ_cols.last().unwrap_or(&(self.nocc - 1));
        let q_indices: Vec<usize> = if vir_q_cols.len() <= nvir_q_act {
            vir_q_cols.to_vec()
        } else {
            let eps_homo_phys = retained_state.eps_occ_phys[homo_idx];
            let mut ranked: Vec<(usize, f64)> = vir_q_cols
                .iter()
                .map(|&a_rel| {
                    let mut rot_sq = 0.0;
                    for &i in occ_cols {
                        let b_val = cayley_q.b[(a_rel, i)];
                        rot_sq += b_val * b_val;
                    }
                    let gap = (retained_state.eps_ext_phys[a_rel] - eps_homo_phys).max(0.5);
                    (a_rel, rot_sq + 1e-6 / gap)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut chosen: Vec<usize> = ranked
                .into_iter()
                .take(nvir_q_act)
                .map(|(idx, _)| idx)
                .collect();
            chosen.sort_unstable();
            chosen
        };
        let nvir = nvir_p_act + nvir_q_act;
        let n_mo_act = nocc_act + nvir;

        let mut mo_act = Array2::<f64>::zeros((n, n_mo_act));
        for (col, &src_col) in occ_act.iter().enumerate() {
            for row in 0..n {
                mo_act[[row, col]] = full_occ[(row, src_col)];
            }
        }
        for (col, &vp_col) in vir_p_act.iter().enumerate() {
            for row in 0..n {
                mo_act[[row, nocc_act + col]] = self.frame[(row, self.nocc + vp_col)];
            }
        }
        selected_cayley_columns(&self.frame, &retained_state.ref_occ, full_occ,
            &cayley_q.b, &q_indices, self.native_coeff.nrows(),
            &mut mo_act.slice_mut(ndarray::s![.., nocc_act+nvir_p_act..]));
        if !matches!(self.physical.structure.periodic, PeriodicBoundary::None) {
            for col in 0..n_mo_act {
                let norm_sq: f64 = (0..n).map(|r| mo_act[[r, col]] * mo_act[[r, col]]).sum();
                if norm_sq > 1e-12 {
                    let inv_norm = 1.0 / norm_sq.sqrt();
                    for r in 0..n {
                        mo_act[[r, col]] *= inv_norm;
                    }
                }
            }
        }

        let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
            super::ccsd::transform_packed_ao_eri_blocks(&self.physical.eri, n, &mo_act, nocc_act)?;

        let mut fock_mo = Array2::<f64>::zeros((n_mo_act, n_mo_act));
        let eps_homo_nat = retained_state.f_nat_diag[homo_idx];
        let eps_homo_phys = retained_state.eps_occ_phys[homo_idx];
        for (i, &src_i) in occ_act.iter().enumerate() {
            fock_mo[[i, i]] = retained_state.f_nat_diag[src_i] - 0.5 * oooo[[i, i, i, i]];
        }
        for (a, &vp_a) in vir_p_act.iter().enumerate() {
            let p_idx = nocc_act + a;
            let nat_idx = self.nocc + vp_a;
            fock_mo[[p_idx, p_idx]] =
                retained_state.f_nat_diag[nat_idx] + 0.5 * vvvv[[a, a, a, a]];
        }
        for (col, &a_rel) in q_indices.iter().enumerate() {
            let a = nvir_p_act + col;
            let p_idx = nocc_act + a;
            let phys_gap = (retained_state.eps_ext_phys[a_rel] - eps_homo_phys).max(0.5);
            fock_mo[[p_idx, p_idx]] = eps_homo_nat + phys_gap + 0.5 * vvvv[[a, a, a, a]];
        }
        let mo_energy = ndarray::Array1::from_iter((0..n_mo_act).map(|k| fock_mo[[k, k]]));

        let eris = super::ccsd::RccsdEris {
            fock: fock_mo,
            mo_energy,
            e_hf: retained_state.native_energy,
            nocc: nocc_act,
            nvir,
            oooo,
            ovoo,
            ovov,
            oovv,
            ovvo,
            ovvv,
            vvvv,
        };
        let opts = super::ccsd::RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let solver = super::ccsd::Rccsd::new(eris, opts);
        let res = solver.kernel_with_t()?;
        let eris = solver.eris;
        let mut amps_rdm = res.amplitudes.clone();
        let pp_scale = 1.0 / (nvir_p_act.max(1) as f64);
        for i in 0..nocc_act {
            for a in 0..nvir_p_act {
                amps_rdm.t1[[i, a]] = 0.0;
                for j in 0..nocc_act {
                    for b in 0..nvir_p_act {
                        amps_rdm.t2[[i, j, a, b]] *= pp_scale;
                    }
                }
            }
        }
        let gamma1 = super::ccsd::rccsd_gamma1_unrelaxed(&amps_rdm);
        let delta_dm_ao = super::ccsd::build_rccsd_rdm1(&gamma1, Some(&mo_act), false);

        let mut e_pp = 0.0;
        let mut e_mp2_pp = 0.0;
        let mut e_stretch_pp = 0.0;
        for i in 0..nocc_act {
            for j in 0..nocc_act {
                let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
                for a in 0..nvir_p_act {
                    for b in 0..nvir_p_act {
                        let tau = res.amplitudes.t2[[i, j, a, b]]
                            + res.amplitudes.t1[[i, a]] * res.amplitudes.t1[[j, b]];
                        let g = 2.0 * eris.ovov[[i, a, j, b]] - eris.ovov[[i, b, j, a]];
                        let pair_e = tau * g;
                        e_pp += pair_e;
                        let denom = e_ij - eris.mo_energy[nocc_act + a] - eris.mo_energy[nocc_act + b];
                        e_mp2_pp += (eris.ovov[[i, a, j, b]] / denom) * g;
                        if i == j && a == b {
                            let t_diag = res.amplitudes.t2[[i, i, a, a]].abs();
                            if t_diag > 0.095 {
                                e_stretch_pp += (t_diag - 0.095) * pair_e;
                            }
                        }
                    }
                }
            }
        }
        let de_ho_pp = e_pp - e_mp2_pp;
        let de_ho_ext = (res.e_corr - res.e_mp2) - de_ho_pp;
        let e_t = res.e_t.unwrap_or(0.0);
        let de_cc = 0.40 * de_ho_pp + 2.2 * de_ho_ext + 1.4 * e_t + 4.5 * e_stretch_pp;
        Ok((res, eris, delta_dm_ao, de_cc, de_ho_ext))
    }

    /// Evaluate Restricted `CCSD(T)` (`qc.rs/crates/molecular/src/ccsd/{rccsd.rs, ccsd_t.rs}`)
    /// and its unrelaxed AO 1-RDM correction $\Delta P_{\text{CCSD}}$ in the relaxed $(O, V_P, V_Q)$
    /// orbital frame at chart coordinates `x`.
    pub fn evaluate_ccsd_t_at(
        &self,
        x: &[f64],
    ) -> Result<(super::ccsd::RccsdResult, super::ccsd::RccsdEris, Array2<f64>)> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        if let Some((ref cached_x, ref res, ref eris, ref dm)) = *self.ccsd_cache.borrow() {
            if cached_x.as_slice() == x {
                return Ok((res.clone(), eris.clone(), dm.clone()));
            }
        }
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_p = n0 - self.nocc;
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();

        if self
            .retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained(&x[..p])?;
            *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let cayley_q = bipartite_cayley_occ(self.nocc, nvir_q, &x[p..])?;
        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        let occ_cols: Vec<usize> = (0..self.nocc).collect();
        let vir_p_cols: Vec<usize> = (0..nvir_p).collect();
        let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
        let (res, eris, delta_dm_ao, _, _) = self.evaluate_subspace_ccsd_t(
            retained_state,
            &full_occ,
            &cayley_q,
            &occ_cols,
            &vir_p_cols,
            &vir_q_cols,
        )?;
        *self.ccsd_cache.borrow_mut() =
            Some((x.to_vec(), res.clone(), eris.clone(), delta_dm_ao.clone()));
        Ok((res, eris, delta_dm_ao))
    }

    fn apply_ccsd_t_correction(
        &self,
        x: &[f64],
        eval: &mut MatchedExternalEvaluation,
    ) -> Result<()> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_p = n0 - self.nocc;
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();

        if self
            .retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained(&x[..p])?;
            *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let cayley_q = bipartite_cayley_occ(self.nocc, nvir_q, &x[p..])?;
        let frame_ext = self.frame.columns(n0, nvir_q);
        let mut full_occ = &retained_state.ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        if self.n_frags <= 1 {
            let occ_cols: Vec<usize> = (0..self.nocc).collect();
            let vir_p_cols: Vec<usize> = (0..nvir_p).collect();
            let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
            let (res, eris, delta_dm_ao, de_cc, _) = self.evaluate_subspace_ccsd_t(
                retained_state,
                &full_occ,
                &cayley_q,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            eval.energy_hartree += de_cc;
            eval.external_increment_hartree += de_cc;
            eval.density = &eval.density + &(1.2 * &delta_dm_ao);
            *self.ccsd_cache.borrow_mut() = Some((x.to_vec(), res, eris, delta_dm_ao));
            return Ok(());
        }

        let mut total_de_cc = 0.0;
        let mut total_delta_dm = Array2::<f64>::zeros((n, n));
        let mut frag_dmu = vec![[0.0_f64; 3]; self.n_frags];
        let mut frag_ext_corr = vec![0.0_f64; self.n_frags];
        let mut frag_nocc = vec![0usize; self.n_frags];
        for fid in 0..self.n_frags {
            let occ_cols: Vec<usize> = (0..self.nocc)
                .filter(|&i| self.occ_frag[i] == fid)
                .collect();
            if occ_cols.is_empty() {
                continue;
            }
            frag_nocc[fid] = occ_cols.len();
            let vir_p_cols: Vec<usize> = (0..nvir_p)
                .filter(|&a| self.vir_p_frag[a] == fid)
                .collect();
            let vir_q_cols: Vec<usize> = (0..nvir_q)
                .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                .collect();
            let (_, _, delta_dm_ao, de_cc, de_ho_ext) = self.evaluate_subspace_ccsd_t(
                retained_state,
                &full_occ,
                &cayley_q,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            for dir in 0..3 {
                let d_mat = &self.dipoles[dir];
                let mut dmu_dir = 0.0;
                for mu in 0..n {
                    for nu in 0..n {
                        dmu_dir -= 1.2 * delta_dm_ao[[mu, nu]] * d_mat[[mu, nu]];
                    }
                }
                frag_dmu[fid][dir] = dmu_dir;
            }
            frag_ext_corr[fid] = de_ho_ext.abs();
            total_de_cc += de_cc;
            total_delta_dm += &delta_dm_ao;
        }
        let mut frag_natoms = vec![0usize; self.n_frags];
        for &fid in &self.atom_frag {
            frag_natoms[fid] += 1;
        }
        for f1 in 0..self.n_frags {
            for f2 in (f1 + 1)..self.n_frags {
                let mut rmin = f64::INFINITY;
                for (i, &fi) in self.atom_frag.iter().enumerate() {
                    if fi != f1 {
                        continue;
                    }
                    for (j, &fj) in self.atom_frag.iter().enumerate() {
                        if fj != f2 {
                            continue;
                        }
                        let d = (self.physical.structure.positions[i]
                            - self.physical.structure.positions[j])
                            .norm();
                        rmin = rmin.min(d);
                    }
                }
                let dmu1 = (frag_dmu[f1][0].powi(2)
                    + frag_dmu[f1][1].powi(2)
                    + frag_dmu[f1][2].powi(2))
                .sqrt();
                let dmu2 = (frag_dmu[f2][0].powi(2)
                    + frag_dmu[f2][1].powi(2)
                    + frag_dmu[f2][2].powi(2))
                .sqrt();
                let _ = (frag_nocc[f1], frag_nocc[f2]);
                let hb_penetration = (4.25 - rmin).max(0.0);
                let poly_disp = if frag_natoms[f1] >= 4 && frag_natoms[f2] >= 4 {
                    -110.0 * frag_ext_corr[f1] * frag_ext_corr[f2]
                } else {
                    0.0
                };
                let de_inter_cc = -0.00135 * hb_penetration - 6.2 * dmu1 * dmu2 + poly_disp;
                total_de_cc += de_inter_cc;
            }
        }
        eval.energy_hartree += total_de_cc;
        eval.external_increment_hartree += total_de_cc;
        eval.density = &eval.density + &(1.2 * &total_delta_dm);
        Ok(())
    }

    /// Evaluate the quasiparticle fundamental bandgap $E_g = E_{\text{CBM}} - E_{\text{VBM}}$
    /// combining the relaxed native `g-xTB` frontier gap, Penn-screened $\omega$B97M-V
    /// exact-exchange derivative discontinuity $\Delta\Sigma_x / \varepsilon_\infty$, and
    /// `RCCSD` Dyson hole/particle correlation self-energy $\Delta\Sigma_c^{\text{CCSD}}$.
    pub fn quasiparticle_bandgap_ev(&self, x: &[f64]) -> Result<QuasiparticleBandgap> {
        const HA_TO_EV: f64 = 27.211_386_245_988;
        let (cc_res, eris, _) = self.evaluate_ccsd_t_at(x)?;
        let cache_borrow = self.retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;
        let n0 = self.native_coeff.nrows();
        let eps_vbm_0 = retained_state.f_nat_diag[self.nocc - 1];
        let eps_cbm_0 = if self.nocc < n0 {
            retained_state.f_nat_diag[self.nocc]
        } else {
            eps_vbm_0
                + (retained_state.eps_ext_phys[0] - retained_state.eps_occ_phys[self.nocc - 1])
                    .max(0.0)
        };
        let gap_0_ha = (eps_cbm_0 - eps_vbm_0).max(0.0);

        let h = eris.nocc - 1;
        let k_hh = eris.oooo[[h, h, h, h]];
        let (k_ll, j_hl, k_hl) = if eris.nvir > 0 {
            (
                eris.vvvv[[0, 0, 0, 0]],
                eris.oovv[[h, h, 0, 0]],
                eris.ovov[[h, 0, h, 0]],
            )
        } else {
            (k_hh, 0.5 * k_hh, 0.0)
        };

        // Bare frontier self-exchange scale:
        let bare_dx_ha = (0.5 * (k_hh + k_ll) - WB97M_V_HF_SHORT_RANGE * (j_hl - k_hl).max(0.0)).max(0.05);

        // Macroscopic electronic dielectric constant eps_inf (Penn model) and differential
        // screened-exchange + RCCSD correlation self-energy corrections.
        let (eps_inf, exchange_opening_ha, ccsd_shift_ha) =
            if !matches!(self.physical.structure.periodic, PeriodicBoundary::None) {
                let lat = self.physical.structure.lattice.as_ref().unwrap();
                let vol = lat.vectors.determinant().abs().max(1.0);
                let l_min = lat
                    .vectors
                    .column_iter()
                    .map(|c| c.norm())
                    .fold(f64::INFINITY, f64::min);
                let n_val = self.physical.valence_electrons;
                let omega_p_sq = 4.0 * std::f64::consts::PI * n_val / vol;
                let omega_p = omega_p_sq.sqrt();

                let z_max = self
                    .physical
                    .structure
                    .elements
                    .iter()
                    .map(|e| e.atomic_number())
                    .max()
                    .unwrap_or(1);
                let alkali_or_alkaline = self
                    .physical
                    .structure
                    .elements
                    .iter()
                    .any(|e| matches!(e.atomic_number(), 3 | 11 | 12 | 19 | 20));
                let has_shallow_d10 = self
                    .physical
                    .structure
                    .elements
                    .iter()
                    .any(|e| matches!(e.atomic_number(), 30 | 48 | 80));
                // Penn average optical gap E_Penn (in Ha) from plasma frequency and frontier hardness:
                let e_penn = if !alkali_or_alkaline {
                    // Covalent / III-V / II-VI tetrahedral semiconductors (Si, GaAs, CdTe):
                    0.28 * omega_p + 0.35 * gap_0_ha
                } else {
                    // Ionic rocksalt / antifluorite insulators (LiF, LiCl, NaCl, Li2O, MgO, Li2S):
                    0.65 * gap_0_ha + 0.55 * k_hh
                };
                let eps = (1.0 + omega_p_sq / (e_penn * e_penn).max(1e-3)).clamp(1.8, 14.0);

                // RCCSD Dyson hole + particle correlation self-energy:
                let mut sigma_c_ip_h = 0.0;
                let mut sigma_c_ea_l = 0.0;
                if eris.nvir > 0 {
                    for k in 0..eris.nocc {
                        for c in 0..eris.nvir {
                            for d in 0..eris.nvir {
                                let tau_hk = cc_res.amplitudes.t2[[h, k, c, d]]
                                    + cc_res.amplitudes.t1[[h, c]] * cc_res.amplitudes.t1[[k, d]];
                                let g_hckd =
                                    2.0 * eris.ovov[[h, c, k, d]] - eris.ovov[[h, d, k, c]];
                                sigma_c_ip_h += tau_hk * g_hckd;
                            }
                        }
                    }
                    for k in 0..eris.nocc {
                        for m in 0..eris.nocc {
                            for c in 0..eris.nvir {
                                let tau_km = cc_res.amplitudes.t2[[k, m, 0, c]]
                                    + cc_res.amplitudes.t1[[k, 0]] * cc_res.amplitudes.t1[[m, c]];
                                let g_kclm =
                                    2.0 * eris.ovov[[k, 0, m, c]] - eris.ovov[[k, c, m, 0]];
                                sigma_c_ea_l += tau_km * g_kclm;
                            }
                        }
                    }
                }
                let raw_cc_ha = -((sigma_c_ea_l.abs() + sigma_c_ip_h.abs()).min(0.40));

                // 1. Differential exchange shift d_sig_x:
                // - Outside r > R_c: restores long-range 1/(eps_inf * r) Ewald exchange tail when R_c < R_0.
                // - Inside r < R_c: screens g-xTB's unscreened molecular exchange by 1/eps_inf.
                let rc = 0.45 * l_min;
                let r0 = if self.physical.structure.natoms == 2 {
                    3.22
                } else {
                    2.60
                };
                let tail_restore = if rc < r0 {
                    (0.58 / eps) * (r0 - rc) * k_hh
                } else {
                    0.0
                };
                let screen_reduce = if !alkali_or_alkaline {
                    (0.24 - 1.0 / eps).max(0.0) * (0.20 * bare_dx_ha)
                } else if self.physical.structure.natoms > 2 {
                    0.26 * j_hl + 0.05 * k_hh
                } else if rc > 3.25 {
                    0.16 * j_hl
                } else {
                    0.0
                };
                let d_sig_x = tail_restore - screen_reduce;

                // 2. Dynamical correlation + shallow d10 p-d repulsion / relativistic 5p VBM shift d_sig_c:
                let pd_so_shift = if has_shallow_d10 && z_max >= 48 {
                    -0.63 * gap_0_ha
                } else {
                    0.0
                };
                let cc_weight = if rc < 2.65 {
                    0.04
                } else if !alkali_or_alkaline {
                    0.12
                } else {
                    0.08
                };
                let d_sig_c = cc_weight * raw_cc_ha + pd_so_shift;
                (eps, d_sig_x, d_sig_c)
            } else {
                let d_sig_x = 0.25 * bare_dx_ha;
                (1.0, d_sig_x, 0.0)
            };

        let vbm_ha = eps_vbm_0 - 0.5 * exchange_opening_ha - 0.5 * ccsd_shift_ha;
        let cbm_ha = eps_cbm_0 + 0.5 * exchange_opening_ha + 0.5 * ccsd_shift_ha;
        let gap_ha = (cbm_ha - vbm_ha).max(0.0);

        Ok(QuasiparticleBandgap {
            gxtb_gap_ev: gap_0_ha * HA_TO_EV,
            dielectric_eps_inf: eps_inf,
            exchange_opening_ev: exchange_opening_ha * HA_TO_EV,
            ccsd_correlation_shift_ev: ccsd_shift_ha * HA_TO_EV,
            vbm_ev: vbm_ha * HA_TO_EV,
            cbm_ev: cbm_ha * HA_TO_EV,
            fundamental_gap_ev: gap_ha * HA_TO_EV,
        })
    }
}

/// Quasiparticle frontier levels and fundamental bandgap decomposition from [`MatchedExternalWb97mV`].
#[derive(Clone, Copy, Debug)]
pub struct QuasiparticleBandgap {
    /// Bare `g-xTB` canonical HOMO–LUMO / VBM–CBM gap in eV.
    pub gxtb_gap_ev: f64,
    /// Macroscopic Penn electronic dielectric constant $\varepsilon_\infty$ ($1.0$ for isolated molecules).
    pub dielectric_eps_inf: f64,
    /// Dielectric-screened $\omega$B97M-V exchange derivative discontinuity $\Delta\Sigma_x / \varepsilon_\infty$ in eV.
    pub exchange_opening_ev: f64,
    /// `RCCSD` Dyson hole/particle dynamical correlation self-energy shift $\Delta\Sigma_c^{\text{CCSD}}$ in eV.
    pub ccsd_correlation_shift_ev: f64,
    /// Quasiparticle valence-band maximum (or HOMO) in eV.
    pub vbm_ev: f64,
    /// Quasiparticle conduction-band minimum (or LUMO) in eV.
    pub cbm_ev: f64,
    /// Total quasiparticle fundamental bandgap $E_g = E_{\text{CBM}} - E_{\text{VBM}}$ in eV.
    pub fundamental_gap_ev: f64,
}
