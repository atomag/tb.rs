//! Pure-Rust Gaussian integrals and external-space builder for model-driven wgxtb.
//!
//! Evaluates overlap, kinetic energy, electron-nuclear attraction, coordinate
//! dipole matrices, and four-center two-electron repulsion integrals (ERIs)
//! using the exact McMurchie-Davidson Hermite recurrence and a positive-series
//! downward-recurrence Boys function. The ERI shell condensation and screening
//! below approximate the original contracted basis; preserving a shell norm does
//! not establish preservation of its Coulomb or exchange matrix elements.
//!
//! Reference equations:
//! - Helgaker, Jorgensen, Olsen, Molecular Electronic-Structure Theory, Ch. 9:
//!   - Hermite Gaussian expansion coefficients E_t^{i,j}: Eqs. (9.5.6)-(9.5.7)
//!   - Cartesian overlap, multipole, and kinetic integrals: Eqs. (9.5.41), (9.5.43)
//!   - Hermite Coulomb auxiliary integrals R_{t,u,v}^{(n)}: Eqs. (9.9.13)-(9.9.19)
//!   - Nuclear attraction and two-electron repulsion: Eqs. (9.9.32)-(9.9.33)
//!   - Boys function downward recurrence and asymptotic series: Eqs. (9.8.9), (9.8.13)

use crate::error::{Error, Result};
use crate::xtb::gxtb::GxtbCalculation;
use nalgebra::DMatrix;
use ndarray::Array2;
use std::f64::consts::PI;

mod ri_exchange;

const MAX_HERMITE_ORDER: usize = 12;

#[cfg(test)]
#[path = "startup_tests.rs"]
mod startup_tests;

#[derive(Clone, Debug)]
pub(crate) struct ShellSpec {
    pub(crate) center: [f64; 3],
    pub(crate) l: usize,
    pub(crate) ao_offset: usize,
    pub(crate) components: Vec<[usize; 3]>,
    pub(crate) exponents: Vec<f64>,
    pub(crate) coefficients: Vec<f64>,
}

/// Spatially compact AO value and gradient tile for a chunk of quadrature grid points.
#[derive(Clone, Debug, Default)]
pub(crate) struct CompactAoTile {
    pub(crate) clen: usize,
    pub(crate) active_aos: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

impl CompactAoTile {
    pub(crate) fn byte_len(&self) -> usize {
        self.values.len() * std::mem::size_of::<f64>()
            + self.active_aos.len() * std::mem::size_of::<usize>()
    }
}

/// AO basis shells and quadrature coordinates for chunked grid evaluation.
#[derive(Clone, Debug)]
pub struct AoGridEvaluation {
    /// Number of quadrature grid points.
    pub ngrids: usize,
    /// Number of enlarged AO basis functions.
    pub nao: usize,
    pub(crate) shells: std::sync::Arc<Vec<ShellSpec>>,
    pub(crate) coords: std::sync::Arc<Vec<[f64; 3]>>,
}

impl AoGridEvaluation {
    /// Evaluate AO values in the density-matrix order at coordinates in Bohr.
    pub fn evaluate_values(&self, points: &[[f64; 3]]) -> Result<Array2<f64>> {
        if points.iter().flatten().any(|value| !value.is_finite()) {
            return Err(invalid("AO coordinates must be finite"));
        }
        let len = points.len().checked_mul(self.nao)
            .ok_or_else(|| invalid("AO grid size overflow"))?;
        let mut values = vec![0.0; len];
        evaluate_grid_fields::<false>(&self.shells, self.nao, points, &mut values);
        Array2::from_shape_vec((points.len(), self.nao), values)
            .map_err(|_| invalid("AO value dimensions differ"))
    }

    /// Evaluate the real-space electron density $\rho(\mathbf{r}) = \sum_{\mu\nu} \phi_\mu(\mathbf{r}) P_{\mu\nu} \phi_\nu(\mathbf{r})$
    /// at Cartesian coordinates in Bohr using bounded 256-point spatially screened blocks.
    pub fn evaluate_density_points(
        &self,
        density: &Array2<f64>,
        points: &[[f64; 3]],
    ) -> Result<Vec<f64>> {
        if points.iter().flatten().any(|value| !value.is_finite()) {
            return Err(invalid("AO coordinates must be finite"));
        }
        let nao = self.nao;
        if density.dim() != (nao, nao) || density.iter().any(|value| !value.is_finite()) {
            return Err(invalid("density matrix dimensions or values are invalid"));
        }
        let mut sym_density = vec![0.0_f64; nao * nao];
        for mu in 0..nao {
            sym_density[mu * nao + mu] = density[[mu, mu]];
            for nu in (mu + 1)..nao {
                let v = 0.5 * (density[[mu, nu]] + density[[nu, mu]]);
                sym_density[mu * nao + nu] = v;
                sym_density[nu * nao + mu] = v;
            }
        }
        let mut out = Vec::with_capacity(points.len());
        if points.is_empty() || nao == 0 {
            out.resize(points.len(), 0.0);
            return Ok(out);
        }
        let mut tile = CompactAoTile::default();
        let mut density_active = vec![0.0_f64; nao * nao];
        let mut contracted = vec![0.0_f64; 256 * nao];
        for block in points.chunks(256) {
            evaluate_compact_grid_chunk(&self.shells, block, &mut tile);
            let n_active = tile.active_aos.len();
            let clen = block.len();
            if n_active == 0 {
                out.extend(std::iter::repeat_n(0.0, clen));
                continue;
            }
            for (i, &ao_i) in tile.active_aos.iter().enumerate() {
                let src_row = &sym_density[ao_i * nao..(ao_i + 1) * nao];
                let dst_row = &mut density_active[i * n_active..(i + 1) * n_active];
                for (j, &ao_j) in tile.active_aos.iter().enumerate() {
                    dst_row[j] = src_row[ao_j];
                }
            }
            let p_act = ndarray::ArrayView2::from_shape(
                (n_active, n_active),
                &density_active[..n_active * n_active],
            )
            .expect("valid active density shape");
            for g in 0..clen {
                let phi = &tile.values[4 * g * n_active..(4 * g + 1) * n_active];
                let c_row = &mut contracted[g * n_active..(g + 1) * n_active];
                for i in 0..n_active {
                    let p_row = &p_act.as_slice().unwrap()[i * n_active..(i + 1) * n_active];
                    let mut sum = 0.0;
                    for j in 0..n_active {
                        sum += p_row[j] * phi[j];
                    }
                    c_row[i] = sum;
                }
                let rho: f64 = phi.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                out.push(rho);
            }
        }
        Ok(out)
    }

    /// Evaluate both the real-space electron density $\rho(\mathbf{r})$ and its Cartesian
    /// gradient $\nabla \rho(\mathbf{r})$ at coordinates in Bohr using bounded 256-point blocks.
    pub fn evaluate_density_and_gradient_points(
        &self,
        density: &Array2<f64>,
        points: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
        if points.iter().flatten().any(|value| !value.is_finite()) {
            return Err(invalid("AO coordinates must be finite"));
        }
        let nao = self.nao;
        if density.dim() != (nao, nao) || density.iter().any(|value| !value.is_finite()) {
            return Err(invalid("density matrix dimensions or values are invalid"));
        }
        let mut sym_density = vec![0.0_f64; nao * nao];
        for mu in 0..nao {
            sym_density[mu * nao + mu] = density[[mu, mu]];
            for nu in (mu + 1)..nao {
                let v = 0.5 * (density[[mu, nu]] + density[[nu, mu]]);
                sym_density[mu * nao + nu] = v;
                sym_density[nu * nao + mu] = v;
            }
        }
        let mut rho_out = Vec::with_capacity(points.len());
        let mut grad_out = Vec::with_capacity(points.len());
        if points.is_empty() || nao == 0 {
            rho_out.resize(points.len(), 0.0);
            grad_out.resize(points.len(), [0.0; 3]);
            return Ok((rho_out, grad_out));
        }
        let mut tile = CompactAoTile::default();
        let mut density_active = vec![0.0_f64; nao * nao];
        let mut contracted = vec![0.0_f64; nao];
        for block in points.chunks(256) {
            evaluate_compact_grid_chunk(&self.shells, block, &mut tile);
            let n_active = tile.active_aos.len();
            let clen = block.len();
            if n_active == 0 {
                rho_out.extend(std::iter::repeat_n(0.0, clen));
                grad_out.extend(std::iter::repeat_n([0.0; 3], clen));
                continue;
            }
            for (i, &ao_i) in tile.active_aos.iter().enumerate() {
                let src_row = &sym_density[ao_i * nao..(ao_i + 1) * nao];
                let dst_row = &mut density_active[i * n_active..(i + 1) * n_active];
                for (j, &ao_j) in tile.active_aos.iter().enumerate() {
                    dst_row[j] = src_row[ao_j];
                }
            }
            for g in 0..clen {
                let base = 4 * g * n_active;
                let phi = &tile.values[base..base + n_active];
                let gx = &tile.values[base + n_active..base + 2 * n_active];
                let gy = &tile.values[base + 2 * n_active..base + 3 * n_active];
                let gz = &tile.values[base + 3 * n_active..base + 4 * n_active];
                let c_row = &mut contracted[..n_active];
                for i in 0..n_active {
                    let p_row = &density_active[i * n_active..(i + 1) * n_active];
                    let mut sum = 0.0;
                    for j in 0..n_active {
                        sum += p_row[j] * phi[j];
                    }
                    c_row[i] = sum;
                }
                let mut rho = 0.0;
                let mut dx = 0.0;
                let mut dy = 0.0;
                let mut dz = 0.0;
                for i in 0..n_active {
                    let w = c_row[i];
                    rho += phi[i] * w;
                    dx += 2.0 * gx[i] * w;
                    dy += 2.0 * gy[i] * w;
                    dz += 2.0 * gz[i] * w;
                }
                rho_out.push(rho);
                grad_out.push([dx, dy, dz]);
            }
        }
        Ok((rho_out, grad_out))
    }

    /// Evaluate the real-space electron density $\rho(\mathbf{r})$, its Cartesian gradient
    /// $\nabla \rho(\mathbf{r})$, and the positive-definite kinetic energy density
    /// $\tau(\mathbf{r}) = \frac{1}{2}\sum_{\mu\nu} P_{\mu\nu}\nabla\phi_\mu(\mathbf{r})\cdot\nabla\phi_\nu(\mathbf{r})$
    /// at coordinates in Bohr using bounded 256-point blocks.
    pub fn evaluate_density_gradient_and_tau_points(
        &self,
        density: &Array2<f64>,
        points: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>, Vec<f64>)> {
        if points.iter().flatten().any(|value| !value.is_finite()) {
            return Err(invalid("AO coordinates must be finite"));
        }
        let nao = self.nao;
        if density.dim() != (nao, nao) || density.iter().any(|value| !value.is_finite()) {
            return Err(invalid("density matrix dimensions or values are invalid"));
        }
        let mut sym_density = vec![0.0_f64; nao * nao];
        for mu in 0..nao {
            sym_density[mu * nao + mu] = density[[mu, mu]];
            for nu in (mu + 1)..nao {
                let v = 0.5 * (density[[mu, nu]] + density[[nu, mu]]);
                sym_density[mu * nao + nu] = v;
                sym_density[nu * nao + mu] = v;
            }
        }
        let mut rho_out = Vec::with_capacity(points.len());
        let mut grad_out = Vec::with_capacity(points.len());
        let mut tau_out = Vec::with_capacity(points.len());
        if points.is_empty() || nao == 0 {
            rho_out.resize(points.len(), 0.0);
            grad_out.resize(points.len(), [0.0; 3]);
            tau_out.resize(points.len(), 0.0);
            return Ok((rho_out, grad_out, tau_out));
        }
        let mut tile = CompactAoTile::default();
        let mut density_active = vec![0.0_f64; nao * nao];
        let mut contracted = vec![0.0_f64; 4 * nao];
        for block in points.chunks(256) {
            evaluate_compact_grid_chunk(&self.shells, block, &mut tile);
            let n_active = tile.active_aos.len();
            let clen = block.len();
            if n_active == 0 {
                rho_out.extend(std::iter::repeat_n(0.0, clen));
                grad_out.extend(std::iter::repeat_n([0.0; 3], clen));
                tau_out.extend(std::iter::repeat_n(0.0, clen));
                continue;
            }
            for (i, &ao_i) in tile.active_aos.iter().enumerate() {
                let src_row = &sym_density[ao_i * nao..(ao_i + 1) * nao];
                let dst_row = &mut density_active[i * n_active..(i + 1) * n_active];
                for (j, &ao_j) in tile.active_aos.iter().enumerate() {
                    dst_row[j] = src_row[ao_j];
                }
            }
            for g in 0..clen {
                let base = 4 * g * n_active;
                let phi = &tile.values[base..base + n_active];
                let gx = &tile.values[base + n_active..base + 2 * n_active];
                let gy = &tile.values[base + 2 * n_active..base + 3 * n_active];
                let gz = &tile.values[base + 3 * n_active..base + 4 * n_active];
                let (c_phi, rest) = contracted[..4 * n_active].split_at_mut(n_active);
                let (c_gx, rest) = rest.split_at_mut(n_active);
                let (c_gy, c_gz) = rest.split_at_mut(n_active);
                for i in 0..n_active {
                    let p_row = &density_active[i * n_active..(i + 1) * n_active];
                    let mut s_phi = 0.0;
                    let mut s_gx = 0.0;
                    let mut s_gy = 0.0;
                    let mut s_gz = 0.0;
                    for j in 0..n_active {
                        let pij = p_row[j];
                        s_phi += pij * phi[j];
                        s_gx += pij * gx[j];
                        s_gy += pij * gy[j];
                        s_gz += pij * gz[j];
                    }
                    c_phi[i] = s_phi;
                    c_gx[i] = s_gx;
                    c_gy[i] = s_gy;
                    c_gz[i] = s_gz;
                }
                let mut rho = 0.0;
                let mut dx = 0.0;
                let mut dy = 0.0;
                let mut dz = 0.0;
                let mut tau2 = 0.0;
                for i in 0..n_active {
                    let w = c_phi[i];
                    rho += phi[i] * w;
                    dx += 2.0 * gx[i] * w;
                    dy += 2.0 * gy[i] * w;
                    dz += 2.0 * gz[i] * w;
                    tau2 += gx[i] * c_gx[i] + gy[i] * c_gy[i] + gz[i] * c_gz[i];
                }
                rho_out.push(rho);
                grad_out.push([dx, dy, dz]);
                tau_out.push(0.5 * tau2);
            }
        }
        Ok((rho_out, grad_out, tau_out))
    }

    /// Evaluate `[phi, gx, gy, gz]` for `coords[start..end]` into `out` (`4 * (end - start) * nao`).
    pub(crate) fn evaluate_chunk(&self, start: usize, end: usize, out: &mut [f64]) {
        evaluate_grid_chunk(&self.shells, self.nao, &self.coords[start..end], out);
    }

    /// Evaluate spatially compact `[phi, gx, gy, gz]` for `coords[start..end]` into `tile`.
    pub(crate) fn evaluate_compact_chunk(&self, start: usize, end: usize, tile: &mut CompactAoTile) {
        evaluate_compact_grid_chunk(&self.shells, &self.coords[start..end], tile);
    }

    /// Accumulate the exact analytical AO-center and grid-host nuclear gradient of the MGGA+VV10
    /// grid potential `delta_u` (`4 * (end - start) * nao`) for `coords[start..end]`.
    #[allow(dead_code)]
    pub(crate) fn accumulate_xc_nuclear_gradient_chunk(
        &self,
        start: usize,
        end: usize,
        ao2atom: &[usize],
        host_atoms: &[usize],
        delta_u: &[f64],
        grad: &mut Array2<f64>,
    ) {
        accumulate_grid_xc_nuclear_gradient(
            &self.shells,
            ao2atom,
            self.nao,
            &self.coords[start..end],
            host_atoms,
            delta_u,
            grad,
        );
    }

    /// Accumulate both the explicit AO-center / grid-host nuclear gradient `grad` (`(natoms, 3)`)
    /// and the q-vSZP basis-parameter sensitivity `de_dq` (`natoms`) for `coords[start..end]`.
    pub(crate) fn accumulate_xc_nuclear_and_param_gradient_chunk(
        &self,
        start: usize,
        end: usize,
        ao2atom: &[usize],
        host_atoms: &[usize],
        all_shell_dots: &[(Vec<f64>, Vec<f64>)],
        delta_u: &[f64],
        grad: &mut Array2<f64>,
        de_dq: &mut [f64],
    ) {
        accumulate_grid_xc_nuclear_and_param_gradient(
            &self.shells,
            ao2atom,
            self.nao,
            &self.coords[start..end],
            host_atoms,
            all_shell_dots,
            delta_u,
            grad,
            de_dq,
        );
    }

    #[cfg(test)]
    pub(crate) fn to_vec(&self) -> Vec<f64> {
        let mut out = vec![0.0; 4 * self.ngrids * self.nao];
        self.evaluate_chunk(0, self.ngrids, &mut out);
        out
    }
}

/// Enlarged Gaussian AO basis, 1e/2e integrals, and native/external subspace maps.
#[derive(Clone, Debug)]
pub(crate) struct EnlargedGaussianBasis {
    pub(crate) shells: Vec<ShellSpec>,
    pub(crate) enlarged_basis: crate::basis::BasisSet,
    pub(crate) sph_to_cart: Array2<f64>,
    pub(crate) cart_to_sph: Array2<f64>,
    pub(crate) spherical_overlap: Array2<f64>,
    pub(crate) spherical_hcore: Array2<f64>,
    pub(crate) overlap: Array2<f64>,
    pub(crate) hcore: Array2<f64>,
    pub(crate) dipoles: [Array2<f64>; 3],
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) eri: Vec<f64>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) eri_source: Option<std::sync::Arc<EriSource>>,
    /// Packed full Coulomb-plus-hybrid-exchange Fock kernel (not raw LR ERIs).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) eri_lr: Option<Vec<f64>>,
    pub(crate) ri: RiOperator,
    pub(crate) embedding: Array2<f64>,
    pub(crate) external: Array2<f64>,
    pub(crate) ao2atom: Vec<usize>,
    pub(crate) valence_charges: Vec<f64>,
}

/// Metadata for a single screened significant AO pair $(\mu, \nu)$ ($\mu \ge \nu$).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RiAoPair {
    pub(crate) mu: u16,
    pub(crate) nu: u16,
    pub(crate) packed_idx: u32,
    pub(crate) sym: f32,
}

/// Separate density-fitting Coulomb (RI-J), range-separated exchange (RI-K),
/// and active-space MO ERI operator on screened significant AO pairs.
#[derive(Clone, Debug, Default)]
pub(crate) struct RiOperator {
    pub(crate) n: usize,
    pub(crate) naux_full: usize,
    pub(crate) naux_lr: usize,
    /// Significant AO pairs `s in 0..n_sig`.
    pub(crate) sig_pairs: Vec<RiAoPair>,
    /// Mapping from packed lower-triangular AO pair `mu * (mu + 1) / 2 + nu` to `s` (`u32::MAX` if screened).
    pub(crate) pair_to_sig: Vec<u32>,
    /// Row-major `(n_sig, naux_full)` whitened 3-center Coulomb factor $B^{\text{full}}_{s, a}$.
    pub(crate) b_full: Vec<f32>,
    /// Row-major `(n_sig, naux_lr)` whitened 3-center long-range factor $B^{\text{LR}}_{s, a}$.
    pub(crate) b_lr: Vec<f32>,
}

fn invalid(msg: &str) -> Error {
    Error::InvalidInput(format!("wgxtb gaussian integrals: {msg}"))
}

const BOYS_GRID_MAX_T: f64 = 36.0;
const BOYS_GRID_STEP: f64 = 0.0625; // 1 / 16
const BOYS_GRID_INV_STEP: f64 = 16.0;
const BOYS_GRID_LEN: usize = 577; // 36 * 16 + 1
const BOYS_TABLE_ORDER: usize = MAX_HERMITE_ORDER + 6; // 14

#[inline(always)]
fn boys_table() -> &'static [[f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN] {
    static TABLE: std::sync::OnceLock<Box<[[f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN]>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut tab = Box::new([[0.0_f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN]);
        for (k, row) in tab.iter_mut().enumerate() {
            let t = (k as f64) * BOYS_GRID_STEP;
            if t == 0.0 {
                for (n, val) in row.iter_mut().enumerate() {
                    *val = 1.0 / (2 * n + 1) as f64;
                }
            } else {
                let ex = (-t).exp();
                let two_t = 2.0 * t;
                let nmax = BOYS_TABLE_ORDER;
                let mut term = 1.0 / (2 * nmax + 1) as f64;
                let mut sum = term;
                for j in 1..120 {
                    term *= two_t / (2 * nmax + 2 * j + 1) as f64;
                    sum += term;
                    if term < 1e-17 * sum {
                        break;
                    }
                }
                row[nmax] = ex * sum;
                for n in (1..=nmax).rev() {
                    row[n - 1] = (two_t * row[n] + ex) / (2 * n - 1) as f64;
                }
            }
        }
        tab
    })
}

/// Fast $n=0$ Boys function $F_0(t)$ to full `f64` precision via 6th-order Taylor table lookup.
#[inline(always)]
pub(crate) fn boys0(t: f64) -> f64 {
    if t < BOYS_GRID_MAX_T {
        let tab = boys_table();
        let k = (t * BOYS_GRID_INV_STEP + 0.5) as usize;
        let d = t - (k as f64) * BOYS_GRID_STEP;
        let f = &tab[k];
        f[0] - d
            * (f[1]
                - d * (0.5 * f[2]
                    - d * ((1.0 / 6.0) * f[3]
                        - d * ((1.0 / 24.0) * f[4]
                            - d * ((1.0 / 120.0) * f[5] - d * (1.0 / 720.0) * f[6])))))
    } else {
        0.5 * (PI / t).sqrt()
    }
}

/// Evaluate Boys functions `F_0(t)..=F_nmax(t)` (`nmax <= 8`) to full `f64` precision
/// via L1-resident 6th-order Taylor interpolation (`error < 4e-16`).
#[inline(always)]
pub(crate) fn boys_all(nmax: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > nmax && nmax <= MAX_HERMITE_ORDER);
    if t < BOYS_GRID_MAX_T {
        let tab = boys_table();
        let k = (t * BOYS_GRID_INV_STEP + 0.5) as usize;
        let d = t - (k as f64) * BOYS_GRID_STEP;
        let f = &tab[k];
        for (n, val) in out.iter_mut().enumerate().take(nmax + 1) {
            *val = f[n]
                - d * (f[n + 1]
                    - d * (0.5 * f[n + 2]
                        - d * ((1.0 / 6.0) * f[n + 3]
                            - d * ((1.0 / 24.0) * f[n + 4]
                                - d * ((1.0 / 120.0) * f[n + 5] - d * (1.0 / 720.0) * f[n + 6])))));
        }
    } else {
        let inv_2t = 0.5 / t;
        out[0] = 0.5 * (PI / t).sqrt();
        for k in 0..nmax {
            out[k + 1] = (2 * k + 1) as f64 * out[k] * inv_2t;
        }
    }
}

/// 1D McMurchie-Davidson Hermite expansion table `E_t^{i, j}` for `i <= 3, j <= 5, t <= i + j`.
#[inline]
fn hermite_e_1d(p: f64, pa: f64, pb: f64) -> [[[f64; 9]; 6]; 4] {
    let mut e = [[[0.0; 9]; 6]; 4];
    let inv_2p = 0.5 / p;
    e[0][0][0] = 1.0;
    for j in 0..5 {
        for t in 0..=j + 1 {
            let t_minus = if t > 0 { inv_2p * e[0][j][t - 1] } else { 0.0 };
            let t_same = pb * e[0][j][t];
            let t_plus = if t + 1 <= j {
                (t + 1) as f64 * e[0][j][t + 1]
            } else {
                0.0
            };
            e[0][j + 1][t] = t_minus + t_same + t_plus;
        }
    }
    for i in 0..3 {
        for j in 0..6 {
            for t in 0..=i + 1 + j {
                let t_minus = if t > 0 { inv_2p * e[i][j][t - 1] } else { 0.0 };
                let t_same = pa * e[i][j][t];
                let t_plus = if t + 1 <= i + j {
                    (t + 1) as f64 * e[i][j][t + 1]
                } else {
                    0.0
                };
                e[i + 1][j][t] = t_minus + t_same + t_plus;
            }
        }
    }
    e
}

/// Map `(tx, ty, tz)` with `tx + ty + tz <= 4` to a compact index `0..35`.
#[inline(always)]
fn hermite35_idx(tx: usize, ty: usize, tz: usize) -> usize {
    let s = tx + ty + tz;
    let rem = s - tx;
    s * (s + 1) * (s + 2) / 6 + rem * (rem + 1) / 2 + tz
}

/// Fill 3D McMurchie-Davidson Hermite Coulomb auxiliary integrals `R_{t,u,v}^{(0)}(alpha, r)`
/// for `t + u + v <= lmax` (`lmax <= 8`) in place without zeroing unused higher orders.
#[inline(always)]
fn fill_hermite_coulomb_r0(
    lmax: usize,
    alpha: f64,
    r: [f64; 3],
    r2: f64,
    r0: &mut [[[f64; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let t_arg = alpha * r2;
    let mut boys = [0.0; MAX_HERMITE_ORDER + 1];
    boys_all(lmax, t_arg, &mut boys);
    let m2a = -2.0 * alpha;
    let d0 = boys[0];
    r0[0][0][0] = d0;
    if lmax == 0 {
        return;
    }
    let d1 = m2a * boys[1];
    let (rx, ry, rz) = (r[0], r[1], r[2]);
    r0[1][0][0] = rx * d1;
    r0[0][1][0] = ry * d1;
    r0[0][0][1] = rz * d1;
    if lmax == 1 {
        return;
    }
    let d2 = m2a * m2a * boys[2];
    let (rx2, ry2, rz2) = (rx * rx, ry * ry, rz * rz);
    r0[2][0][0] = rx2 * d2 + d1;
    r0[1][1][0] = rx * ry * d2;
    r0[1][0][1] = rx * rz * d2;
    r0[0][2][0] = ry2 * d2 + d1;
    r0[0][1][1] = ry * rz * d2;
    r0[0][0][2] = rz2 * d2 + d1;
    if lmax == 2 {
        return;
    }
    let d3 = m2a * m2a * m2a * boys[3];
    r0[3][0][0] = rx * (rx2 * d3 + 3.0 * d2);
    r0[2][1][0] = ry * (rx2 * d3 + d2);
    r0[2][0][1] = rz * (rx2 * d3 + d2);
    r0[1][2][0] = rx * (ry2 * d3 + d2);
    r0[1][1][1] = rx * ry * rz * d3;
    r0[1][0][2] = rx * (rz2 * d3 + d2);
    r0[0][3][0] = ry * (ry2 * d3 + 3.0 * d2);
    r0[0][2][1] = rz * (ry2 * d3 + d2);
    r0[0][1][2] = ry * (rz2 * d3 + d2);
    r0[0][0][3] = rz * (rz2 * d3 + 3.0 * d2);
    if lmax == 3 {
        return;
    }
    if lmax == 4 {
        let d4 = m2a * m2a * m2a * m2a * boys[4];
        r0[4][0][0] = rx2 * rx2 * d4 + 6.0 * rx2 * d3 + 3.0 * d2;
        r0[3][1][0] = rx * ry * (rx2 * d4 + 3.0 * d3);
        r0[3][0][1] = rx * rz * (rx2 * d4 + 3.0 * d3);
        r0[2][2][0] = rx2 * ry2 * d4 + (rx2 + ry2) * d3 + d2;
        r0[2][1][1] = ry * rz * (rx2 * d4 + d3);
        r0[2][0][2] = rx2 * rz2 * d4 + (rx2 + rz2) * d3 + d2;
        r0[1][3][0] = rx * ry * (ry2 * d4 + 3.0 * d3);
        r0[1][2][1] = rx * rz * (ry2 * d4 + d3);
        r0[1][1][2] = rx * ry * (rz2 * d4 + d3);
        r0[1][0][3] = rx * rz * (rz2 * d4 + 3.0 * d3);
        r0[0][4][0] = ry2 * ry2 * d4 + 6.0 * ry2 * d3 + 3.0 * d2;
        r0[0][3][1] = ry * rz * (ry2 * d4 + 3.0 * d3);
        r0[0][2][2] = ry2 * rz2 * d4 + (ry2 + rz2) * d3 + d2;
        r0[0][1][3] = ry * rz * (rz2 * d4 + 3.0 * d3);
        r0[0][0][4] = rz2 * rz2 * d4 + 6.0 * rz2 * d3 + 3.0 * d2;
        return;
    }
    let mut rt = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtu = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtuv = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut pow = 1.0;
    for n in 0..=lmax {
        rt[0][n] = pow * boys[n];
        pow *= m2a;
    }
    for t in 0..lmax {
        for n in 0..(lmax - t) {
            let prev = if t > 0 {
                (t as f64) * rt[t - 1][n + 1]
            } else {
                0.0
            };
            rt[t + 1][n] = rx * rt[t][n + 1] + prev;
        }
    }
    for t in 0..=lmax {
        let rem_t = lmax - t;
        rtu[0][..=rem_t].copy_from_slice(&rt[t][..=rem_t]);
        for u in 0..rem_t {
            for n in 0..(rem_t - u) {
                let prev = if u > 0 {
                    (u as f64) * rtu[u - 1][n + 1]
                } else {
                    0.0
                };
                rtu[u + 1][n] = ry * rtu[u][n + 1] + prev;
            }
        }
        for u in 0..=rem_t {
            let rem_tu = rem_t - u;
            rtuv[0][..=rem_tu].copy_from_slice(&rtu[u][..=rem_tu]);
            r0[t][u][0] = rtuv[0][0];
            for v in 0..rem_tu {
                for n in 0..(rem_tu - v) {
                    let prev = if v > 0 {
                        (v as f64) * rtuv[v - 1][n + 1]
                    } else {
                        0.0
                    };
                    rtuv[v + 1][n] = rz * rtuv[v][n + 1] + prev;
                }
                r0[t][u][v + 1] = rtuv[v + 1][0];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct HermiteTerm {
    h_idx: u8,
    tx: u8,
    ty: u8,
    tz: u8,
    coeff: f64,
    signed_coeff: f64,
}

#[derive(Clone, Copy)]
struct CompactAoTerms {
    len: usize,
    terms: [HermiteTerm; 27],
}

#[derive(Clone)]
struct ShellPairPrimitive {
    p: f64,
    center: [f64; 3],
    bound: f64,
    /// For one-center shell pairs (`r2 == 0`), `w_s[idx] = kab * p^(-(l_sum + s)/2)`
    /// where `s = 2 * idx + (l_sum % 2)` for `idx in 0..=l_sum/2`.
    w_s: [f64; 4],
    /// Active Hermite `(tx, ty, tz, h_idx)` present in this primitive pair.
    active_h: Vec<(u8, u8, u8, u8)>,
    /// One entry per AO pair `(a, b)` in `ShellPairData::ao_pairs`.
    ao_terms: Vec<CompactAoTerms>,
}

#[derive(Clone)]
struct OneCenterPairData {
    center: [f64; 3],
    n_idx: usize,
    /// Active Hermite `(tx, ty, tz, h_idx, idx_s)` at unit exponent `p = 1.0`.
    active_h: Vec<(u8, u8, u8, u8, u8)>,
    /// Primitive-independent AO-to-Hermite expansion at unit exponent `p = 1.0`.
    ao_terms: Vec<CompactAoTerms>,
}

#[derive(Clone)]
struct ShellPairData {
    l_sum: usize,
    ao_pairs: Vec<(usize, usize)>,
    primitives: Vec<ShellPairPrimitive>,
    one_center: Option<OneCenterPairData>,
}

// Keep the screened Gaussian representation for bounded CC transforms.
// The GPU path does not allocate the packed four-index Coulomb tensor.
#[cfg_attr(not(any(test, feature = "webgpu")), allow(dead_code))]
pub(crate) struct EriSource {
    n: usize,
    pairs: Vec<ShellPairData>,
    heavy: Vec<bool>,
    omega: f64,
}

impl std::fmt::Debug for EriSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EriSource").field("n", &self.n).finish()
    }
}

#[cfg(any(test, feature = "webgpu"))]
impl EriSource {
    pub(crate) fn block_width(&self) -> usize {
        self.pairs.iter().map(|p| p.ao_pairs.len()).max().unwrap_or(1)
    }

    #[cfg(test)]
    pub(crate) fn for_each_block(&self, consume: impl FnMut(&[usize], &[f64]) -> Result<()>) -> Result<()> {
        self.for_each_batch(self.block_width(), consume)
    }

    pub(crate) fn for_each_batch(&self, batch: usize,
        mut consume: impl FnMut(&[usize], &[f64]) -> Result<()>,
    ) -> Result<()> {
        let n = self.n;
        if batch == 0 { return Err(invalid("empty ERI staging batch")); }
        let mut scratch = EriDualScratch::new();
        let mut full = vec![0.0; 10000];
        let mut lr = vec![0.0; 10000];
        let mut slab = vec![0.0; n * n * self.block_width()];
        let mut staging = vec![0.0; n * n * batch];
        let mut indices = Vec::with_capacity(batch);
        for (ij, row) in self.pairs.iter().enumerate() {
            if row.primitives.is_empty() { continue; }
            let width = row.ao_pairs.len();
            let slab = &mut slab[..n * width * n];
            slab.fill(0.0);
            for (kl, col) in self.pairs.iter().enumerate() {
                if col.primitives.is_empty() || row.primitives[0].bound * col.primitives[0].bound
                    < eri_schwarz_cutoff(self.heavy[ij] || self.heavy[kl]) { continue; }
                // Match the assembly orientation and the diagonal triangle exactly.
                let (first, second) = if ij >= kl { (row, col) } else { (col, row) };
                let swap = match (first.one_center.is_some(), second.one_center.is_some()) {
                    (true, false) => true, (false, true) => false,
                    _ => first.l_sum < second.l_sum,
                };
                let (hi, lo) = if swap { (second, first) } else { (first, second) };
                let row_is_hi = std::ptr::eq(row, hi);
                eval_quartet_eri_dual(hi, lo, self.omega, &mut scratch, &mut full, &mut lr);
                for (r, _) in row.ao_pairs.iter().enumerate() {
                    for (c, &(mu, nu)) in col.ao_pairs.iter().enumerate() {
                        let (a, b) = if ij == kl { (r.max(c), r.min(c)) }
                            else if row_is_hi { (r, c) } else { (c, r) };
                        let value = full[a * lo.ao_pairs.len() + b];
                        slab[(mu * width + r) * n + nu] = value;
                        slab[(nu * width + r) * n + mu] = value;
                    }
                }
            }
            let mut first = 0;
            while first < width {
                let used = indices.len();
                let count = (batch - used).min(width - first);
                for mu in 0..n {
                    let src = (mu * width + first) * n;
                    let dst = (mu * batch + used) * n;
                    staging[dst..dst + count * n].copy_from_slice(&slab[src..src + count * n]);
                }
                indices.extend(row.ao_pairs[first..first+count].iter().map(|&(a,b)| ao_pair_idx(a,b)));
                first += count;
                if indices.len() == batch {
                    consume(&indices, &staging)?;
                    indices.clear();
                }
            }
        }
        let width = indices.len();
        if width != 0 {
            for mu in 0..n {
                staging.copy_within(mu * batch * n..(mu * batch + width) * n, mu * width * n);
            }
            consume(&indices, &staging[..n * width * n])?;
        }
        Ok(())
    }
}

pub(crate) fn shell_self_overlap(l: usize, exps: &[f64], coeffs: &[f64]) -> f64 {
    let power = (l as f64) + 1.5;
    let mut s = 0.0;
    for i in 0..exps.len() {
        let ai = exps[i];
        let ci = coeffs[i];
        s += ci * ci * (2.0 * ai).powf(-power);
        for j in (i + 1)..exps.len() {
            s += 2.0 * ci * coeffs[j] * (ai + exps[j]).powf(-power);
        }
    }
    s
}

pub(crate) fn shell_cross_overlap(
    l: usize,
    exps1: &[f64],
    coeffs1: &[f64],
    exps2: &[f64],
    coeffs2: &[f64],
) -> f64 {
    let power = (l as f64) + 1.5;
    let mut s = 0.0;
    for (&a1, &c1) in exps1.iter().zip(coeffs1) {
        for (&a2, &c2) in exps2.iter().zip(coeffs2) {
            s += c1 * c2 * (a1 + a2).powf(-power);
        }
    }
    s
}

/// Condense tight core/cusp primitives of a `STO-6G` shell into a norm-preserving
/// auxiliary shell for 2-electron ERIs without merging across radial nodes.
fn condense_eri_shell(sh: &ShellSpec, heavy_system: bool) -> ShellSpec {
    let target_len = if heavy_system {
        if sh.l >= 2 { 2 } else { 3 }
    } else {
        4
    };
    if sh.exponents.len() <= target_len {
        return sh.clone();
    }
    let s_orig = shell_self_overlap(sh.l, &sh.exponents, &sh.coefficients);
    let mut exps = sh.exponents.clone();
    let mut coeffs = sh.coefficients.clone();
    let l_f = sh.l as f64;
    let power = 0.5 * l_f + 0.75;
    while exps.len() > target_len {
        let merge_idx = if (exps[0] > 20.0 && exps[1] > 20.0)
            || (heavy_system && coeffs[0] * coeffs[1] > 0.0)
        {
            Some(0usize)
        } else if heavy_system && exps.len() > 2 && coeffs[1] * coeffs[2] > 0.0 {
            Some(1usize)
        } else {
            None
        };
        let Some(idx) = merge_idx else {
            break;
        };
        let a0 = exps[idx];
        let a1 = exps[idx + 1];
        let c0 = coeffs[idx];
        let c1 = coeffs[idx + 1];
        let w0 = c0 * a0.powf(-power);
        let w1 = c1 * a1.powf(-power);
        let w_abs = w0.abs() + w1.abs();
        if w_abs <= 1e-20 {
            exps.remove(idx);
            coeffs.remove(idx);
            continue;
        }
        let a_eff = ((w0.abs() * a0.ln() + w1.abs() * a1.ln()) / w_abs).exp();
        let s01 = (2.0 * (a0 * a1).sqrt() / (a0 + a1)).powf(l_f + 1.5);
        let norm_sq = (w0 * w0 + w1 * w1 + 2.0 * w0 * w1 * s01).max(0.0);
        let sign = if w0 + w1 >= 0.0 { 1.0 } else { -1.0 };
        let c_eff = sign * a_eff.powf(power) * norm_sq.sqrt();
        exps.remove(idx);
        coeffs.remove(idx);
        exps[idx] = a_eff;
        coeffs[idx] = c_eff;
    }
    if exps.len() < sh.exponents.len() {
        let s_new = shell_self_overlap(sh.l, &exps, &coeffs);
        if s_orig > 0.0 && s_new > 0.0 {
            let scale = (s_orig / s_new).sqrt();
            for c in &mut coeffs {
                *c *= scale;
            }
        }
    }
    ShellSpec {
        center: sh.center,
        l: sh.l,
        ao_offset: sh.ao_offset,
        components: sh.components.clone(),
        exponents: exps,
        coefficients: coeffs,
    }
}

fn build_shell_pair(
    sh_a: &ShellSpec,
    sh_b: &ShellSpec,
    same_shell: bool,
    ab_override: Option<[f64; 3]>,
    bound_cutoff: f64,
) -> ShellPairData {
    let ab = ab_override.unwrap_or([
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ]);
    let b_center = [
        sh_a.center[0] - ab[0],
        sh_a.center[1] - ab[1],
        sh_a.center[2] - ab[2],
    ];
    let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let l_sum = sh_a.l + sh_b.l;
    let mut ao_pairs = Vec::new();
    for (ia, _) in sh_a.components.iter().enumerate() {
        let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
        for ib in 0..=max_ib {
            ao_pairs.push((sh_a.ao_offset + ia, sh_b.ao_offset + ib));
        }
    }

    let one_center = if r2 == 0.0 {
        let e1 = hermite_e_1d(1.0, 0.0, 0.0);
        let mut ao_terms = Vec::with_capacity(ao_pairs.len());
        let mut active_mask = [false; 84];
        let mut active_h = Vec::with_capacity(84);
        for (ia, &la) in sh_a.components.iter().enumerate() {
            let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
            for (_ib, &lb) in sh_b.components.iter().enumerate().take(max_ib + 1) {
                let ex = &e1[la[0]][lb[0]];
                let ey = &e1[la[1]][lb[1]];
                let ez = &e1[la[2]][lb[2]];
                let mut terms = [HermiteTerm {
                    h_idx: 0,
                    tx: 0,
                    ty: 0,
                    tz: 0,
                    coeff: 0.0,
                    signed_coeff: 0.0,
                }; 27];
                let mut len = 0;
                for tx in 0..=la[0] + lb[0] {
                    if ex[tx] == 0.0 {
                        continue;
                    }
                    for ty in 0..=la[1] + lb[1] {
                        if ey[ty] == 0.0 {
                            continue;
                        }
                        for tz in 0..=la[2] + lb[2] {
                            if ez[tz] == 0.0 {
                                continue;
                            }
                            let coeff = ex[tx] * ey[ty] * ez[tz];
                            if coeff.abs() < 1e-20 {
                                continue;
                            }
                            let h_idx = hermite35_idx(tx, ty, tz);
                            let idx_s = (tx + ty + tz) / 2;
                            if !active_mask[h_idx] {
                                active_mask[h_idx] = true;
                                active_h.push((
                                    tx as u8,
                                    ty as u8,
                                    tz as u8,
                                    h_idx as u8,
                                    idx_s as u8,
                                ));
                            }
                            let sign = if (tx + ty + tz) % 2 == 1 { -1.0 } else { 1.0 };
                            terms[len] = HermiteTerm {
                                h_idx: h_idx as u8,
                                tx: tx as u8,
                                ty: ty as u8,
                                tz: tz as u8,
                                coeff,
                                signed_coeff: sign * coeff,
                            };
                            len += 1;
                        }
                    }
                }
                ao_terms.push(CompactAoTerms { len, terms });
            }
        }
        Some(OneCenterPairData {
            center: sh_a.center,
            n_idx: l_sum / 2 + 1,
            active_h,
            ao_terms,
        })
    } else {
        None
    };

    let same_center_and_exps = r2 == 0.0 && sh_a.exponents == sh_b.exponents;
    let mut primitives = Vec::new();
    for (ip, (&alpha_a, &coeff_a)) in sh_a.exponents.iter().zip(&sh_a.coefficients).enumerate() {
        let max_jp = if same_center_and_exps {
            ip
        } else {
            sh_b.exponents.len() - 1
        };
        for jp in 0..=max_jp {
            let alpha_b = sh_b.exponents[jp];
            let coeff_b = sh_b.coefficients[jp];
            let p = alpha_a + alpha_b;
            let mu = alpha_a * alpha_b / p;
            if mu * r2 > 50.0 {
                continue;
            }
            let weight = if same_center_and_exps && ip != jp {
                coeff_a * sh_b.coefficients[jp] + sh_a.coefficients[jp] * sh_b.coefficients[ip]
            } else {
                coeff_a * coeff_b
            };
            let kab = (-mu * r2).exp() * weight;
            if kab.abs() < 1e-18 {
                continue;
            }
            let center = [
                (alpha_a * sh_a.center[0] + alpha_b * b_center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * b_center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * b_center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - b_center[0],
                center[1] - b_center[1],
                center[2] - b_center[2],
            ];
            let ex_tab = hermite_e_1d(p, pa[0], pb[0]);
            let ey_tab = hermite_e_1d(p, pa[1], pb[1]);
            let ez_tab = hermite_e_1d(p, pa[2], pb[2]);

            let mut ao_terms = Vec::with_capacity(ao_pairs.len());
            let mut active_mask = [false; 84];
            let mut active_h = Vec::with_capacity(84);
            for (ia, &la) in sh_a.components.iter().enumerate() {
                let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
                for (_ib, &lb) in sh_b.components.iter().enumerate().take(max_ib + 1) {
                    let ex = &ex_tab[la[0]][lb[0]];
                    let ey = &ey_tab[la[1]][lb[1]];
                    let ez = &ez_tab[la[2]][lb[2]];
                    let mut terms = [HermiteTerm {
                        h_idx: 0,
                        tx: 0,
                        ty: 0,
                        tz: 0,
                        coeff: 0.0,
                        signed_coeff: 0.0,
                    }; 27];
                    let mut len = 0;
                    for tx in 0..=la[0] + lb[0] {
                        if ex[tx] == 0.0 {
                            continue;
                        }
                        for ty in 0..=la[1] + lb[1] {
                            if ey[ty] == 0.0 {
                                continue;
                            }
                            for tz in 0..=la[2] + lb[2] {
                                if ez[tz] == 0.0 {
                                    continue;
                                }
                                let coeff = kab * ex[tx] * ey[ty] * ez[tz];
                                if coeff.abs() < 1e-20 {
                                    continue;
                                }
                                let h_idx = hermite35_idx(tx, ty, tz);
                                if !active_mask[h_idx] {
                                    active_mask[h_idx] = true;
                                    active_h.push((tx as u8, ty as u8, tz as u8, h_idx as u8));
                                }
                                let sign = if (tx + ty + tz) % 2 == 1 { -1.0 } else { 1.0 };
                                terms[len] = HermiteTerm {
                                    h_idx: h_idx as u8,
                                    tx: tx as u8,
                                    ty: ty as u8,
                                    tz: tz as u8,
                                    coeff,
                                    signed_coeff: sign * coeff,
                                };
                                len += 1;
                            }
                        }
                    }
                    ao_terms.push(CompactAoTerms { len, terms });
                }
            }
            if active_h.is_empty() {
                continue;
            }
            let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
            let pref_self = two_pi_5_2 / (p * p * (2.0 * p).sqrt());
            let mut r0_self =
                [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
            fill_hermite_coulomb_r0(2 * l_sum, 0.5 * p, [0.0, 0.0, 0.0], 0.0, &mut r0_self);
            let mut max_self_eri = 0.0_f64;
            for ao_t in &ao_terms {
                let mut self_eri = 0.0;
                for t_idx in 0..ao_t.len {
                    let t = ao_t.terms[t_idx];
                    for u_idx in 0..ao_t.len {
                        let u = ao_t.terms[u_idx];
                        self_eri += t.coeff
                            * u.signed_coeff
                            * r0_self[(t.tx + u.tx) as usize][(t.ty + u.ty) as usize]
                                [(t.tz + u.tz) as usize];
                    }
                }
                max_self_eri = max_self_eri.max((pref_self * self_eri).abs());
            }
            let bound = max_self_eri.sqrt();
            if bound < bound_cutoff {
                continue;
            }
            let mut w_s = [0.0; 4];
            if r2 == 0.0 {
                for (idx, w_slot) in w_s.iter_mut().enumerate().take(l_sum / 2 + 1) {
                    let s = 2 * idx + (l_sum % 2);
                    let pow = (l_sum + s) / 2;
                    *w_slot = kab * p.powi(-(pow as i32));
                }
            }
            primitives.push(ShellPairPrimitive {
                p,
                center,
                bound,
                w_s,
                active_h,
                ao_terms,
            });
        }
    }
    primitives.sort_by(|a, b| b.bound.total_cmp(&a.bound));
    ShellPairData {
        l_sum,
        ao_pairs,
        primitives,
        one_center,
    }
}

fn compute_one_electron_shells(
    sh_a: &ShellSpec,
    sh_b: &ShellSpec,
    ab_override: Option<[f64; 3]>,
    nuclei: &[([f64; 3], f64, Option<f64>)],
    overlap: &mut Array2<f64>,
    hcore: &mut Array2<f64>,
    dipoles: &mut [Array2<f64>; 3],
) {
    let ab = ab_override.unwrap_or([
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ]);
    let b_center = [
        sh_a.center[0] - ab[0],
        sh_a.center[1] - ab[1],
        sh_a.center[2] - ab[2],
    ];
    let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let l_sum = sh_a.l + sh_b.l;
    for (&alpha_a, &coeff_a) in sh_a.exponents.iter().zip(&sh_a.coefficients) {
        for (&alpha_b, &coeff_b) in sh_b.exponents.iter().zip(&sh_b.coefficients) {
            let p = alpha_a + alpha_b;
            let mu = alpha_a * alpha_b / p;
            if mu * r2 > 60.0 {
                continue;
            }
            let kab = (-mu * r2).exp() * coeff_a * coeff_b;
            let center = [
                (alpha_a * sh_a.center[0] + alpha_b * b_center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * b_center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * b_center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - b_center[0],
                center[1] - b_center[1],
                center[2] - b_center[2],
            ];
            let sqrt_pi_p = (PI / p).sqrt();
            let ex_table = hermite_e_1d(p, pa[0], pb[0]);
            let ey_table = hermite_e_1d(p, pa[1], pb[1]);
            let ez_table = hermite_e_1d(p, pa[2], pb[2]);
            let e_tables = [&ex_table, &ey_table, &ez_table];

            // Sum Hermite Coulomb tables over all nuclei once per primitive pair.
            let pref = -2.0 * PI / p * kab;
            let mut nuc_r = [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                MAX_HERMITE_ORDER + 1];
            let mut r_tab = [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                MAX_HERMITE_ORDER + 1];
            for &(rc, zc, beta_core) in nuclei {
                let pc = [center[0] - rc[0], center[1] - rc[1], center[2] - rc[2]];
                let r2_pc = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                fill_hermite_coulomb_r0(l_sum, p, pc, r2_pc, &mut r_tab);
                if let Some(beta) = beta_core {
                    let factor_full = (zc + 2.0) * pref;
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor_full * r_tab[tx][ty][tz];
                            }
                        }
                    }
                    let ratio = beta / (p + beta);
                    let p_eff = p * ratio;
                    let factor_core = -2.0 * pref * ratio.sqrt();
                    fill_hermite_coulomb_r0(l_sum, p_eff, pc, r2_pc, &mut r_tab);
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor_core * r_tab[tx][ty][tz];
                            }
                        }
                    }
                } else {
                    let factor = zc * pref;
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor * r_tab[tx][ty][tz];
                            }
                        }
                    }
                }
            }

            for (ia, &la) in sh_a.components.iter().enumerate() {
                for (ib, &lb) in sh_b.components.iter().enumerate() {
                    let row = sh_a.ao_offset + ia;
                    let col = sh_b.ao_offset + ib;
                    if row < col {
                        continue;
                    }
                    let mut s1d = [0.0; 3];
                    let mut d1d = [0.0; 3];
                    let mut t1d = [0.0; 3];
                    for dim in 0..3 {
                        let i = la[dim];
                        let j = lb[dim];
                        let tab = e_tables[dim];
                        let e0 = tab[i][j][0];
                        let e1 = tab[i][j][1];
                        s1d[dim] = sqrt_pi_p * e0;
                        d1d[dim] = sqrt_pi_p * (e1 + center[dim] * e0);
                        let term_0 = alpha_b * (2 * j + 1) as f64 * e0;
                        let term_plus2 = -2.0 * alpha_b * alpha_b * tab[i][j + 2][0];
                        let term_minus2 = if j >= 2 {
                            -0.5 * (j * (j - 1)) as f64 * tab[i][j - 2][0]
                        } else {
                            0.0
                        };
                        t1d[dim] = sqrt_pi_p * (term_0 + term_plus2 + term_minus2);
                    }
                    let s_val = kab * s1d[0] * s1d[1] * s1d[2];
                    let kin_val = kab
                        * (t1d[0] * s1d[1] * s1d[2]
                            + s1d[0] * t1d[1] * s1d[2]
                            + s1d[0] * s1d[1] * t1d[2]);
                    let ex = &ex_table[la[0]][lb[0]];
                    let ey = &ey_table[la[1]][lb[1]];
                    let ez = &ez_table[la[2]][lb[2]];
                    let mut nuc_val = 0.0;
                    for tx in 0..=la[0] + lb[0] {
                        for ty in 0..=la[1] + lb[1] {
                            for tz in 0..=la[2] + lb[2] {
                                nuc_val += ex[tx] * ey[ty] * ez[tz] * nuc_r[tx][ty][tz];
                            }
                        }
                    }
                    overlap[[row, col]] += s_val;
                    hcore[[row, col]] += kin_val + nuc_val;
                    dipoles[0][[row, col]] += kab * d1d[0] * s1d[1] * s1d[2];
                    dipoles[1][[row, col]] += kab * s1d[0] * d1d[1] * s1d[2];
                    dipoles[2][[row, col]] += kab * s1d[0] * s1d[1] * d1d[2];
                }
            }
        }
    }
}

struct EriDualScratch {
    r0: [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
    r0_ic: Vec<[[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]>,
    v: Vec<[[f64; 2]; 100]>,
    ao_h: Vec<[[f64; 2]; 84]>,
}

impl EriDualScratch {
    fn new() -> Self {
        Self {
            r0: [[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
            r0_ic: vec![
                [[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                    MAX_HERMITE_ORDER + 1];
                4
            ],
            v: vec![[[0.0; 2]; 100]; 84],
            ao_h: vec![[[0.0; 2]; 84]; 100],
        }
    }
}

#[inline(always)]
fn fill_hermite_coulomb_r0_from_d(
    lmax: usize,
    d: &[[f64; 2]; MAX_HERMITE_ORDER + 1],
    r: [f64; 3],
    r0: &mut [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let [d0_f, d0_l] = d[0];
    r0[0][0][0] = [d0_f, d0_l];
    if lmax == 0 {
        return;
    }
    let [d1_f, d1_l] = d[1];
    let (rx, ry, rz) = (r[0], r[1], r[2]);
    r0[1][0][0] = [rx * d1_f, rx * d1_l];
    r0[0][1][0] = [ry * d1_f, ry * d1_l];
    r0[0][0][1] = [rz * d1_f, rz * d1_l];
    if lmax == 1 {
        return;
    }
    let [d2_f, d2_l] = d[2];
    let (rx2, ry2, rz2) = (rx * rx, ry * ry, rz * rz);
    let rxy = rx * ry;
    let rxz = rx * rz;
    let ryz = ry * rz;
    r0[2][0][0] = [rx2 * d2_f + d1_f, rx2 * d2_l + d1_l];
    r0[1][1][0] = [rxy * d2_f, rxy * d2_l];
    r0[1][0][1] = [rxz * d2_f, rxz * d2_l];
    r0[0][2][0] = [ry2 * d2_f + d1_f, ry2 * d2_l + d1_l];
    r0[0][1][1] = [ryz * d2_f, ryz * d2_l];
    r0[0][0][2] = [rz2 * d2_f + d1_f, rz2 * d2_l + d1_l];
    if lmax == 2 {
        return;
    }
    let [d3_f, d3_l] = d[3];
    r0[3][0][0] = [rx * (rx2 * d3_f + 3.0 * d2_f), rx * (rx2 * d3_l + 3.0 * d2_l)];
    r0[2][1][0] = [ry * (rx2 * d3_f + d2_f), ry * (rx2 * d3_l + d2_l)];
    r0[2][0][1] = [rz * (rx2 * d3_f + d2_f), rz * (rx2 * d3_l + d2_l)];
    r0[1][2][0] = [rx * (ry2 * d3_f + d2_f), rx * (ry2 * d3_l + d2_l)];
    r0[1][1][1] = [rxy * rz * d3_f, rxy * rz * d3_l];
    r0[1][0][2] = [rx * (rz2 * d3_f + d2_f), rx * (rz2 * d3_l + d2_l)];
    r0[0][3][0] = [ry * (ry2 * d3_f + 3.0 * d2_f), ry * (ry2 * d3_l + 3.0 * d2_l)];
    r0[0][2][1] = [rz * (ry2 * d3_f + d2_f), rz * (ry2 * d3_l + d2_l)];
    r0[0][1][2] = [ry * (rz2 * d3_f + d2_f), ry * (rz2 * d3_l + d2_l)];
    r0[0][0][3] = [rz * (rz2 * d3_f + 3.0 * d2_f), rz * (rz2 * d3_l + 3.0 * d2_l)];
    if lmax == 3 {
        return;
    }
    if lmax == 4 {
        let [d4_f, d4_l] = d[4];
        r0[4][0][0] = [
            rx2 * rx2 * d4_f + 6.0 * rx2 * d3_f + 3.0 * d2_f,
            rx2 * rx2 * d4_l + 6.0 * rx2 * d3_l + 3.0 * d2_l,
        ];
        r0[3][1][0] = [rxy * (rx2 * d4_f + 3.0 * d3_f), rxy * (rx2 * d4_l + 3.0 * d3_l)];
        r0[3][0][1] = [rxz * (rx2 * d4_f + 3.0 * d3_f), rxz * (rx2 * d4_l + 3.0 * d3_l)];
        r0[2][2][0] = [
            rx2 * ry2 * d4_f + (rx2 + ry2) * d3_f + d2_f,
            rx2 * ry2 * d4_l + (rx2 + ry2) * d3_l + d2_l,
        ];
        r0[2][1][1] = [ryz * (rx2 * d4_f + d3_f), ryz * (rx2 * d4_l + d3_l)];
        r0[2][0][2] = [
            rx2 * rz2 * d4_f + (rx2 + rz2) * d3_f + d2_f,
            rx2 * rz2 * d4_l + (rx2 + rz2) * d3_l + d2_l,
        ];
        r0[1][3][0] = [rxy * (ry2 * d4_f + 3.0 * d3_f), rxy * (ry2 * d4_l + 3.0 * d3_l)];
        r0[1][2][1] = [rxz * (ry2 * d4_f + d3_f), rxz * (ry2 * d4_l + d3_l)];
        r0[1][1][2] = [rxy * (rz2 * d4_f + d3_f), rxy * (rz2 * d4_l + d3_l)];
        r0[1][0][3] = [rxz * (rz2 * d4_f + 3.0 * d3_f), rxz * (rz2 * d4_l + 3.0 * d3_l)];
        r0[0][4][0] = [
            ry2 * ry2 * d4_f + 6.0 * ry2 * d3_f + 3.0 * d2_f,
            ry2 * ry2 * d4_l + 6.0 * ry2 * d3_l + 3.0 * d2_l,
        ];
        r0[0][3][1] = [ryz * (ry2 * d4_f + 3.0 * d3_f), ryz * (ry2 * d4_l + 3.0 * d3_l)];
        r0[0][2][2] = [
            ry2 * rz2 * d4_f + (ry2 + rz2) * d3_f + d2_f,
            ry2 * rz2 * d4_l + (ry2 + rz2) * d3_l + d2_l,
        ];
        r0[0][1][3] = [ryz * (rz2 * d4_f + 3.0 * d3_f), ryz * (rz2 * d4_l + 3.0 * d3_l)];
        r0[0][0][4] = [
            rz2 * rz2 * d4_f + 6.0 * rz2 * d3_f + 3.0 * d2_f,
            rz2 * rz2 * d4_l + 6.0 * rz2 * d3_l + 3.0 * d2_l,
        ];
        return;
    }
    let mut rt = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtu = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtuv = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    rt[0][..=lmax].copy_from_slice(&d[..=lmax]);
    for t in 0..lmax {
        for n in 0..(lmax - t) {
            let [pf, pl] = if t > 0 {
                let tf = t as f64;
                [tf * rt[t - 1][n + 1][0], tf * rt[t - 1][n + 1][1]]
            } else {
                [0.0, 0.0]
            };
            rt[t + 1][n] = [rx * rt[t][n + 1][0] + pf, rx * rt[t][n + 1][1] + pl];
        }
    }
    for t in 0..=lmax {
        let rem_t = lmax - t;
        rtu[0][..=rem_t].copy_from_slice(&rt[t][..=rem_t]);
        for u in 0..rem_t {
            for n in 0..(rem_t - u) {
                let [pf, pl] = if u > 0 {
                    let uf = u as f64;
                    [uf * rtu[u - 1][n + 1][0], uf * rtu[u - 1][n + 1][1]]
                } else {
                    [0.0, 0.0]
                };
                rtu[u + 1][n] = [ry * rtu[u][n + 1][0] + pf, ry * rtu[u][n + 1][1] + pl];
            }
        }
        for u in 0..=rem_t {
            let rem_tu = rem_t - u;
            rtuv[0][..=rem_tu].copy_from_slice(&rtu[u][..=rem_tu]);
            r0[t][u][0] = rtuv[0][0];
            for v in 0..rem_tu {
                for n in 0..(rem_tu - v) {
                    let [pf, pl] = if v > 0 {
                        let vf = v as f64;
                        [vf * rtuv[v - 1][n + 1][0], vf * rtuv[v - 1][n + 1][1]]
                    } else {
                        [0.0, 0.0]
                    };
                    rtuv[v + 1][n] = [rz * rtuv[v][n + 1][0] + pf, rz * rtuv[v][n + 1][1] + pl];
                }
                r0[t][u][v + 1] = rtuv[v + 1][0];
            }
        }
    }
}

#[inline(always)]
fn fill_hermite_coulomb_r0_dual(
    lmax: usize,
    alpha_f: f64,
    pref_f: f64,
    alpha_l: f64,
    pref_l: f64,
    r: [f64; 3],
    r2: f64,
    r0: &mut [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
    let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
    boys_all(lmax, alpha_f * r2, &mut boys_f);
    boys_all(lmax, alpha_l * r2, &mut boys_l);
    let m2a_f = -2.0 * alpha_f;
    let m2a_l = -2.0 * alpha_l;
    let mut d = [[0.0; 2]; MAX_HERMITE_ORDER + 1];
    let mut pow_f = pref_f;
    let mut pow_l = pref_l;
    for n in 0..=lmax {
        d[n] = [pow_f * boys_f[n], pow_l * boys_l[n]];
        pow_f *= m2a_f;
        pow_l *= m2a_l;
    }
    fill_hermite_coulomb_r0_from_d(lmax, &d, r, r0);
}

fn eval_quartet_eri_dual(
    pair_ij: &ShellPairData,
    pair_kl: &ShellPairData,
    omega: f64,
    scratch: &mut EriDualScratch,
    out_full: &mut [f64],
    out_lr: &mut [f64],
) {
    let n_ab = pair_ij.ao_pairs.len();
    let n_cd = pair_kl.ao_pairs.len();
    out_full.fill(0.0);
    out_lr.fill(0.0);
    let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
    let w2 = omega * omega;
    let lmax = pair_ij.l_sum + pair_kl.l_sum;
    if lmax == 0 {
        let mut sum_full = 0.0;
        let mut sum_lr = 0.0;
        for ab_prim in &pair_ij.primitives {
            let kab_ab = ab_prim.ao_terms[0].terms[0].coeff;
            let p = ab_prim.p;
            let mut inner_f = 0.0;
            let mut inner_l = 0.0;
            let mut any_cd = false;
            for cd_prim in &pair_kl.primitives {
                if ab_prim.bound * cd_prim.bound < 5e-7 {
                    break;
                }
                any_cd = true;
                let q = cd_prim.p;
                let pq_sum = p + q;
                let alpha = p * q / pq_sum;
                let ratio = w2 / (alpha + w2);
                let dx = ab_prim.center[0] - cd_prim.center[0];
                let dy = ab_prim.center[1] - cd_prim.center[1];
                let dz = ab_prim.center[2] - cd_prim.center[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let pref = cd_prim.ao_terms[0].terms[0].coeff / (q * pq_sum.sqrt());
                inner_f += pref * boys0(alpha * r2);
                inner_l += pref * ratio.sqrt() * boys0(alpha * ratio * r2);
            }
            if !any_cd {
                break;
            }
            let scale_ab = two_pi_5_2 * kab_ab / p;
            sum_full += scale_ab * inner_f;
            sum_lr += scale_ab * inner_l;
        }
        out_full[0] = sum_full;
        out_lr[0] = sum_lr;
        return;
    }

    // Fast path when `pair_kl` is a one-center shell pair (`r2_cd == 0`):
    // All `cd_prim` share `oc_kl.center`, so `pq` and `r2` are invariant across `cd_prim`.
    if let Some(oc_kl) = &pair_kl.one_center {
        let n_ic = oc_kl.n_idx;
        if let Some(oc_ij) = &pair_ij.one_center {
            // Both `pair_ij` and `pair_kl` are one-center: `pq` and `r2` are constant across
            // the entire shell quartet, so the primitive quartet loop only accumulates scalar
            // Boys moments `d_acc[ia][ic][n]`!
            let n_ia = oc_ij.n_idx;
            let pq = [
                oc_ij.center[0] - oc_kl.center[0],
                oc_ij.center[1] - oc_kl.center[1],
                oc_ij.center[2] - oc_kl.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            let mut d_acc = [[[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4]; 4];
            let mut any_quartet = false;
            let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
            let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
            for ab_prim in &pair_ij.primitives {
                let p = ab_prim.p;
                let mut d_cd = [[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4];
                let mut any_cd = false;
                for cd_prim in &pair_kl.primitives {
                    if ab_prim.bound * cd_prim.bound < 5e-7 {
                        break;
                    }
                    any_cd = true;
                    let q = cd_prim.p;
                    let pq_sum = p + q;
                    let alpha = p * q / pq_sum;
                    let ratio = w2 / (alpha + w2);
                    let alpha_lr = alpha * ratio;
                    let pref_f = two_pi_5_2 / (p * q * pq_sum.sqrt());
                    let pref_l = pref_f * ratio.sqrt();
                    boys_all(lmax, alpha * r2, &mut boys_f);
                    boys_all(lmax, alpha_lr * r2, &mut boys_l);
                    let m2a_f = -2.0 * alpha;
                    let m2a_l = -2.0 * alpha_lr;
                    let mut df = [0.0; MAX_HERMITE_ORDER + 1];
                    let mut dl = [0.0; MAX_HERMITE_ORDER + 1];
                    let mut pow_f = pref_f;
                    let mut pow_l = pref_l;
                    for n in 0..=lmax {
                        df[n] = pow_f * boys_f[n];
                        dl[n] = pow_l * boys_l[n];
                        pow_f *= m2a_f;
                        pow_l *= m2a_l;
                    }
                    for ic in 0..n_ic {
                        let wc = cd_prim.w_s[ic];
                        for n in 0..=lmax {
                            d_cd[ic][n][0] += wc * df[n];
                            d_cd[ic][n][1] += wc * dl[n];
                        }
                    }
                }
                if !any_cd {
                    break;
                }
                any_quartet = true;
                for ia in 0..n_ia {
                    let wa = ab_prim.w_s[ia];
                    for ic in 0..n_ic {
                        for n in 0..=lmax {
                            d_acc[ia][ic][n][0] += wa * d_cd[ic][n][0];
                            d_acc[ia][ic][n][1] += wa * d_cd[ic][n][1];
                        }
                    }
                }
            }
            if !any_quartet {
                return;
            }
            let r0_ic = &mut scratch.r0_ic;
            let v = &mut scratch.v;
            for &(_, _, _, h_ab, _) in &oc_ij.active_h {
                v[h_ab as usize][..n_cd].fill([0.0, 0.0]);
            }
            for ia in 0..n_ia {
                for ic in 0..n_ic {
                    fill_hermite_coulomb_r0_from_d(lmax, &d_acc[ia][ic], pq, &mut r0_ic[ic]);
                }
                for &(tx, ty, tz, h_ab, idx_a) in &oc_ij.active_h {
                    if idx_a as usize != ia {
                        continue;
                    }
                    let v_row = &mut v[h_ab as usize];
                    for k in 0..n_cd {
                        let cd_terms = &oc_kl.ao_terms[k];
                        let mut inner_f = 0.0;
                        let mut inner_l = 0.0;
                        for u_idx in 0..cd_terms.len {
                            let u = cd_terms.terms[u_idx];
                            let ic = ((u.tx + u.ty + u.tz) / 2) as usize;
                            let [rf, rl] = r0_ic[ic][(tx + u.tx) as usize][(ty + u.ty) as usize]
                                [(tz + u.tz) as usize];
                            inner_f += u.signed_coeff * rf;
                            inner_l += u.signed_coeff * rl;
                        }
                        v_row[k][0] += inner_f;
                        v_row[k][1] += inner_l;
                    }
                }
            }
            for m in 0..n_ab {
                let ab_terms = &oc_ij.ao_terms[m];
                let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
                let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
                for t_idx in 0..ab_terms.len {
                    let t = ab_terms.terms[t_idx];
                    let v_row = &v[t.h_idx as usize];
                    for k in 0..n_cd {
                        row_f[k] += t.coeff * v_row[k][0];
                        row_l[k] += t.coeff * v_row[k][1];
                    }
                }
            }
            return;
        }

        // `pair_ij` is two-center and `pair_kl` is one-center (`oc_kl`):
        // Accumulate `d_cd` over `cd_prim`, build `r0_ic` once per `ab_prim`, accumulate into
        // `ao_h[m][h_cd]`, and transform `h_cd -> k` (`0..n_cd`) once at the end!
        let r0_ic = &mut scratch.r0_ic;
        let ao_h = &mut scratch.ao_h;
        for m in 0..n_ab {
            for &(_, _, _, h_cd, _) in &oc_kl.active_h {
                ao_h[m][h_cd as usize] = [0.0, 0.0];
            }
        }
        let mut any_quartet = false;
        let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
        let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
        for ab_prim in &pair_ij.primitives {
            let p = ab_prim.p;
            let pq = [
                ab_prim.center[0] - oc_kl.center[0],
                ab_prim.center[1] - oc_kl.center[1],
                ab_prim.center[2] - oc_kl.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            let mut d_cd = [[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4];
            let mut any_cd = false;
            for cd_prim in &pair_kl.primitives {
                if ab_prim.bound * cd_prim.bound < 5e-7 {
                    break;
                }
                any_cd = true;
                let q = cd_prim.p;
                let pq_sum = p + q;
                let alpha = p * q / pq_sum;
                let ratio = w2 / (alpha + w2);
                let alpha_lr = alpha * ratio;
                let pref_f = two_pi_5_2 / (p * q * pq_sum.sqrt());
                let pref_l = pref_f * ratio.sqrt();
                boys_all(lmax, alpha * r2, &mut boys_f);
                boys_all(lmax, alpha_lr * r2, &mut boys_l);
                let m2a_f = -2.0 * alpha;
                let m2a_l = -2.0 * alpha_lr;
                let mut pow_f = pref_f;
                let mut pow_l = pref_l;
                for n in 0..=lmax {
                    let df = pow_f * boys_f[n];
                    let dl = pow_l * boys_l[n];
                    pow_f *= m2a_f;
                    pow_l *= m2a_l;
                    for ic in 0..n_ic {
                        let wc = cd_prim.w_s[ic];
                        d_cd[ic][n][0] += wc * df;
                        d_cd[ic][n][1] += wc * dl;
                    }
                }
            }
            if !any_cd {
                break;
            }
            any_quartet = true;
            for ic in 0..n_ic {
                fill_hermite_coulomb_r0_from_d(lmax, &d_cd[ic], pq, &mut r0_ic[ic]);
            }
            for m in 0..n_ab {
                let ab_terms = &ab_prim.ao_terms[m];
                let dst = &mut ao_h[m];
                for t_idx in 0..ab_terms.len {
                    let t = ab_terms.terms[t_idx];
                    let tx = t.tx as usize;
                    let ty = t.ty as usize;
                    let tz = t.tz as usize;
                    let c_ab = t.coeff;
                    for &(ux, uy, uz, h_cd, ic) in &oc_kl.active_h {
                        let [rf, rl] =
                            r0_ic[ic as usize][tx + ux as usize][ty + uy as usize][tz + uz as usize];
                        let h = h_cd as usize;
                        dst[h][0] += c_ab * rf;
                        dst[h][1] += c_ab * rl;
                    }
                }
            }
        }
        if !any_quartet {
            return;
        }
        for m in 0..n_ab {
            let src = &ao_h[m];
            let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
            let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
            for k in 0..n_cd {
                let cd_terms = &oc_kl.ao_terms[k];
                let mut sf = 0.0;
                let mut sl = 0.0;
                for u_idx in 0..cd_terms.len {
                    let u = cd_terms.terms[u_idx];
                    let [vf, vl] = src[u.h_idx as usize];
                    sf += u.signed_coeff * vf;
                    sl += u.signed_coeff * vl;
                }
                row_f[k] = sf;
                row_l[k] = sl;
            }
        }
        return;
    }

    let r0 = &mut scratch.r0;
    let v = &mut scratch.v;
    for ab_prim in &pair_ij.primitives {
        let mut any_cd = false;
        let mut zeroed = false;
        for cd_prim in &pair_kl.primitives {
            if ab_prim.bound * cd_prim.bound < 5e-7 {
                break;
            }
            if !zeroed {
                for &(_, _, _, h_idx) in &ab_prim.active_h {
                    v[h_idx as usize][..n_cd].fill([0.0, 0.0]);
                }
                zeroed = true;
            }
            any_cd = true;
            let p = ab_prim.p;
            let q = cd_prim.p;
            let pq_sum = p + q;
            let alpha = p * q / pq_sum;
            let ratio = w2 / (alpha + w2);
            let alpha_lr = alpha * ratio;
            let lr_scale = ratio.sqrt();
            let pq = [
                ab_prim.center[0] - cd_prim.center[0],
                ab_prim.center[1] - cd_prim.center[1],
                ab_prim.center[2] - cd_prim.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            let pref_full = two_pi_5_2 / (p * q * pq_sum.sqrt());
            let pref_lr = pref_full * lr_scale;
            fill_hermite_coulomb_r0_dual(lmax, alpha, pref_full, alpha_lr, pref_lr, pq, r2, r0);
            if pair_kl.l_sum == 0 {
                let kab_cd = cd_prim.ao_terms[0].terms[0].coeff;
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let h = h_idx as usize;
                    let [rf, rl] = r0[tx as usize][ty as usize][tz as usize];
                    v[h][0][0] += kab_cd * rf;
                    v[h][0][1] += kab_cd * rl;
                }
            } else {
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let r_slice = &r0[tx as usize..];
                    let v_row = &mut v[h_idx as usize];
                    for k in 0..n_cd {
                        let cd_terms = &cd_prim.ao_terms[k];
                        let mut inner_f = 0.0;
                        let mut inner_l = 0.0;
                        for u_idx in 0..cd_terms.len {
                            let u = cd_terms.terms[u_idx];
                            let [rf, rl] =
                                r_slice[u.tx as usize][(ty + u.ty) as usize][(tz + u.tz) as usize];
                            inner_f += u.signed_coeff * rf;
                            inner_l += u.signed_coeff * rl;
                        }
                        v_row[k][0] += inner_f;
                        v_row[k][1] += inner_l;
                    }
                }
            }
        }
        if !any_cd {
            break;
        }
        for m in 0..n_ab {
            let ab_terms = &ab_prim.ao_terms[m];
            let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
            let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
            for t_idx in 0..ab_terms.len {
                let t = ab_terms.terms[t_idx];
                let v_row = &v[t.h_idx as usize];
                for k in 0..n_cd {
                    row_f[k] += t.coeff * v_row[k][0];
                    row_l[k] += t.coeff * v_row[k][1];
                }
            }
        }
    }
}

/// Evaluate all enlarged AO basis functions and their Cartesian gradients on `coords` into `val_grad`.
pub(crate) fn evaluate_grid_chunk(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
    val_grad: &mut [f64],
) {
    evaluate_grid_fields::<true>(shells, nao, coords, val_grad);
}

fn evaluate_grid_fields<const GRADIENT: bool>(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
    val_grad: &mut [f64],
) {
    let ngrids = coords.len();
    let fields = if GRADIENT { 4 } else { 1 };
    val_grad[..fields * ngrids * nao].fill(0.0);
    if ngrids == 0 || shells.is_empty() {
        return;
    }
    let mut lo = coords[0];
    let mut hi = coords[0];
    for &pt in &coords[1..] {
        for d in 0..3 {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let mut active_buf = [(0usize, 0.0_f64); 256];
    let mut active_vec = Vec::new();
    let active_shells: &[(usize, f64)] = if shells.len() <= active_buf.len() {
        let mut count = 0;
        for (sh_idx, sh) in shells.iter().enumerate() {
            let min_exp = sh
                .exponents
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let mut box_r2 = 0.0;
            for d in 0..3 {
                let c = sh.center[d];
                let delta = if c < lo[d] {
                    lo[d] - c
                } else if c > hi[d] {
                    c - hi[d]
                } else {
                    0.0
                };
                box_r2 += delta * delta;
            }
            if min_exp * box_r2 <= 36.0 {
                active_buf[count] = (sh_idx, min_exp);
                count += 1;
            }
        }
        &active_buf[..count]
    } else {
        for (sh_idx, sh) in shells.iter().enumerate() {
            let min_exp = sh
                .exponents
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let mut box_r2 = 0.0;
            for d in 0..3 {
                let c = sh.center[d];
                let delta = if c < lo[d] {
                    lo[d] - c
                } else if c > hi[d] {
                    c - hi[d]
                } else {
                    0.0
                };
                box_r2 += delta * delta;
            }
            if min_exp * box_r2 <= 36.0 {
                active_vec.push((sh_idx, min_exp));
            }
        }
        &active_vec
    };
    if active_shells.is_empty() {
        return;
    }
    for (g, &pt) in coords.iter().enumerate() {
        let vg_base = fields * g * nao;
        for &(sh_idx, min_exp) in active_shells {
            let sh = &shells[sh_idx];
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exp * r2 > 36.0 {
                continue;
            }
            let mut rad = 0.0;
            let mut grad_r2 = 0.0;
            for (&alpha, &coeff) in sh.exponents.iter().zip(&sh.coefficients) {
                let ar2 = alpha * r2;
                if ar2 > 36.0 {
                    continue;
                }
                let e = coeff * (-ar2).exp();
                rad += e;
                if GRADIENT {
                    grad_r2 -= 2.0 * alpha * e;
                }
            }
            if rad == 0.0 && grad_r2 == 0.0 {
                continue;
            }
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dz2 = dz * dz;
            let pow_x = [1.0, dx, dx2, dx2 * dx];
            let pow_y = [1.0, dy, dy2, dy2 * dy];
            let pow_z = [1.0, dz, dz2, dz2 * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx, 3.0 * dx2];
            let dpow_y = [0.0, 1.0, 2.0 * dy, 3.0 * dy2];
            let dpow_z = [0.0, 1.0, 2.0 * dz, 3.0 * dz2];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let ao = sh.ao_offset + comp_idx;
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let poly = px * py * pz;
                let v = poly * rad;
                val_grad[vg_base + ao] = v;
                if GRADIENT {
                    let gx = dpow_x[lx] * py * pz * rad + poly * dx * grad_r2;
                    let gy = px * dpow_y[ly] * pz * rad + poly * dy * grad_r2;
                    let gz = px * py * dpow_z[lz] * rad + poly * dz * grad_r2;
                    val_grad[vg_base + nao + ao] = gx;
                    val_grad[vg_base + 2 * nao + ao] = gy;
                    val_grad[vg_base + 3 * nao + ao] = gz;
                }
            }
        }
    }
}

fn evaluate_compact_grid_chunk(
    shells: &[ShellSpec],
    coords: &[[f64; 3]],
    tile: &mut CompactAoTile,
) {
    let ngrids = coords.len();
    tile.clen = ngrids;
    tile.active_aos.clear();
    if ngrids == 0 || shells.is_empty() {
        tile.values.clear();
        return;
    }
    let mut lo = coords[0];
    let mut hi = coords[0];
    for &pt in &coords[1..] {
        for d in 0..3 {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let mut active_shells = Vec::with_capacity(shells.len());
    for (sh_idx, sh) in shells.iter().enumerate() {
        let min_exp = sh
            .exponents
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut box_r2 = 0.0;
        for d in 0..3 {
            let c = sh.center[d];
            let delta = if c < lo[d] {
                lo[d] - c
            } else if c > hi[d] {
                c - hi[d]
            } else {
                0.0
            };
            box_r2 += delta * delta;
        }
        if min_exp * box_r2 <= 36.0 {
            let compact_offset = tile.active_aos.len();
            tile.active_aos
                .extend(sh.ao_offset..sh.ao_offset + sh.components.len());
            active_shells.push((sh_idx, min_exp, compact_offset));
        }
    }
    let n_active = tile.active_aos.len();
    tile.values.clear();
    tile.values.resize(4 * ngrids * n_active, 0.0);
    if n_active == 0 {
        return;
    }
    for (g, &pt) in coords.iter().enumerate() {
        let vg_base = 4 * g * n_active;
        for &(sh_idx, min_exp, compact_offset) in &active_shells {
            let sh = &shells[sh_idx];
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exp * r2 > 36.0 {
                continue;
            }
            let mut rad = 0.0;
            let mut grad_r2 = 0.0;
            for (&alpha, &coeff) in sh.exponents.iter().zip(&sh.coefficients) {
                let ar2 = alpha * r2;
                if ar2 > 36.0 {
                    continue;
                }
                let e = coeff * (-ar2).exp();
                rad += e;
                grad_r2 -= 2.0 * alpha * e;
            }
            if rad == 0.0 && grad_r2 == 0.0 {
                continue;
            }
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dz2 = dz * dz;
            let pow_x = [1.0, dx, dx2, dx2 * dx];
            let pow_y = [1.0, dy, dy2, dy2 * dy];
            let pow_z = [1.0, dz, dz2, dz2 * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx, 3.0 * dx2];
            let dpow_y = [0.0, 1.0, 2.0 * dy, 3.0 * dy2];
            let dpow_z = [0.0, 1.0, 2.0 * dz, 3.0 * dz2];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let ao = compact_offset + comp_idx;
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let poly = px * py * pz;
                let v = poly * rad;
                let gx = dpow_x[lx] * py * pz * rad + poly * dx * grad_r2;
                let gy = px * dpow_y[ly] * pz * rad + poly * dy * grad_r2;
                let gz = px * py * dpow_z[lz] * rad + poly * dz * grad_r2;
                tile.values[vg_base + ao] = v;
                tile.values[vg_base + n_active + ao] = gx;
                tile.values[vg_base + 2 * n_active + ao] = gy;
                tile.values[vg_base + 3 * n_active + ao] = gz;
            }
        }
    }
}

/// Accumulate the exact analytical AO-center and grid-host nuclear gradient of the MGGA+VV10
/// grid potential `delta_u` (`4 * coords.len() * nao`) into `grad` (`(natoms, 3)`).
fn accumulate_grid_xc_nuclear_gradient(
    shells: &[ShellSpec],
    ao2atom: &[usize],
    nao: usize,
    coords: &[[f64; 3]],
    host_atoms: &[usize],
    delta_u: &[f64],
    grad: &mut Array2<f64>,
) {
    if coords.is_empty() || nao == 0 || shells.is_empty() {
        return;
    }
    let mut lo = coords[0];
    let mut hi = coords[0];
    for pt in &coords[1..] {
        for d in 0..3 {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let mut active_vec = Vec::with_capacity(shells.len());
    for (sh_idx, sh) in shells.iter().enumerate() {
        let min_exp = sh
            .exponents
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut box_r2 = 0.0;
        for d in 0..3 {
            let c = sh.center[d];
            let delta = if c < lo[d] {
                lo[d] - c
            } else if c > hi[d] {
                c - hi[d]
            } else {
                0.0
            };
            box_r2 += delta * delta;
        }
        if min_exp * box_r2 <= 36.0 {
            active_vec.push((sh_idx, min_exp));
        }
    }
    if active_vec.is_empty() {
        return;
    }
    for (g, (&pt, &host_atom)) in coords.iter().zip(host_atoms).enumerate() {
        let vg_base = 4 * g * nao;
        for &(sh_idx, min_exp) in &active_vec {
            let sh = &shells[sh_idx];
            let atom = ao2atom[sh.ao_offset];
            if atom == host_atom {
                continue;
            }
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exp * r2 > 36.0 {
                continue;
            }
            let mut rad = 0.0;
            let mut grad_r2 = 0.0;
            let mut hess_r2 = 0.0;
            for (&alpha, &coeff) in sh.exponents.iter().zip(&sh.coefficients) {
                let ar2 = alpha * r2;
                if ar2 > 36.0 {
                    continue;
                }
                let e = coeff * (-ar2).exp();
                rad += e;
                grad_r2 -= 2.0 * alpha * e;
                hess_r2 += 4.0 * alpha * alpha * e;
            }
            if rad == 0.0 && grad_r2 == 0.0 {
                continue;
            }
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dz2 = dz * dz;
            let pow_x = [1.0, dx, dx2, dx2 * dx];
            let pow_y = [1.0, dy, dy2, dy2 * dy];
            let pow_z = [1.0, dz, dz2, dz2 * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx, 3.0 * dx2];
            let dpow_y = [0.0, 1.0, 2.0 * dy, 3.0 * dy2];
            let dpow_z = [0.0, 1.0, 2.0 * dz, 3.0 * dz2];
            let d2pow_x = [0.0, 0.0, 2.0, 6.0 * dx];
            let d2pow_y = [0.0, 0.0, 2.0, 6.0 * dy];
            let d2pow_z = [0.0, 0.0, 2.0, 6.0 * dz];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let ao = sh.ao_offset + comp_idx;
                let u0 = delta_u[vg_base + ao];
                let ux = delta_u[vg_base + nao + ao];
                let uy = delta_u[vg_base + 2 * nao + ao];
                let uz = delta_u[vg_base + 3 * nao + ao];
                if u0 == 0.0 && ux == 0.0 && uy == 0.0 && uz == 0.0 {
                    continue;
                }
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let dpx = dpow_x[lx];
                let dpy = dpow_y[ly];
                let dpz = dpow_z[lz];
                let poly = px * py * pz;
                let poly_x = dpx * py * pz;
                let poly_y = px * dpy * pz;
                let poly_z = px * py * dpz;

                let gx = poly_x * rad + poly * dx * grad_r2;
                let gy = poly_y * rad + poly * dy * grad_r2;
                let gz = poly_z * rad + poly * dz * grad_r2;

                let poly_xx = d2pow_x[lx] * py * pz;
                let poly_yy = px * d2pow_y[ly] * pz;
                let poly_zz = px * py * d2pow_z[lz];
                let poly_xy = dpx * dpy * pz;
                let poly_xz = dpx * py * dpz;
                let poly_yz = px * dpy * dpz;

                let hxx = poly_xx * rad + (2.0 * poly_x * dx + poly) * grad_r2 + poly * dx2 * hess_r2;
                let hyy = poly_yy * rad + (2.0 * poly_y * dy + poly) * grad_r2 + poly * dy2 * hess_r2;
                let hzz = poly_zz * rad + (2.0 * poly_z * dz + poly) * grad_r2 + poly * dz2 * hess_r2;
                let hxy = poly_xy * rad + (poly_x * dy + poly_y * dx) * grad_r2 + poly * dx * dy * hess_r2;
                let hxz = poly_xz * rad + (poly_x * dz + poly_z * dx) * grad_r2 + poly * dx * dz * hess_r2;
                let hyz = poly_yz * rad + (poly_y * dz + poly_z * dy) * grad_r2 + poly * dy * dz * hess_r2;

                let fx = u0 * gx + ux * hxx + uy * hxy + uz * hxz;
                let fy = u0 * gy + ux * hxy + uy * hyy + uz * hyz;
                let fz = u0 * gz + ux * hxz + uy * hyz + uz * hzz;
                grad[[atom, 0]] -= fx;
                grad[[atom, 1]] -= fy;
                grad[[atom, 2]] -= fz;
                grad[[host_atom, 0]] += fx;
                grad[[host_atom, 1]] += fy;
                grad[[host_atom, 2]] += fz;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_grid_xc_nuclear_and_param_gradient(
    shells: &[ShellSpec],
    ao2atom: &[usize],
    nao: usize,
    coords: &[[f64; 3]],
    host_atoms: &[usize],
    all_shell_dots: &[(Vec<f64>, Vec<f64>)],
    delta_u: &[f64],
    grad: &mut Array2<f64>,
    de_dq: &mut [f64],
) {
    if coords.is_empty() || nao == 0 || shells.is_empty() {
        return;
    }
    let mut lo = coords[0];
    let mut hi = coords[0];
    for pt in &coords[1..] {
        for d in 0..3 {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let mut active_vec = Vec::with_capacity(shells.len());
    for (sh_idx, sh) in shells.iter().enumerate() {
        let min_exp = sh
            .exponents
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut box_r2 = 0.0;
        for d in 0..3 {
            let c = sh.center[d];
            let delta = if c < lo[d] {
                lo[d] - c
            } else if c > hi[d] {
                c - hi[d]
            } else {
                0.0
            };
            box_r2 += delta * delta;
        }
        if min_exp * box_r2 <= 36.0 {
            active_vec.push((sh_idx, min_exp));
        }
    }
    if active_vec.is_empty() {
        return;
    }
    for (g, (&pt, &host_atom)) in coords.iter().zip(host_atoms).enumerate() {
        let vg_base = 4 * g * nao;
        for &(sh_idx, min_exp) in &active_vec {
            let sh = &shells[sh_idx];
            let atom = ao2atom[sh.ao_offset];
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exp * r2 > 36.0 {
                continue;
            }
            let (ref dot_exps, ref dot_coeffs) = all_shell_dots[sh_idx];
            let mut rad = 0.0;
            let mut grad_r2 = 0.0;
            let mut hess_r2 = 0.0;
            let mut dot_rad = 0.0;
            let mut dot_grad_r2 = 0.0;
            for ((&alpha, &coeff), (&d_alpha, &d_coeff)) in sh
                .exponents
                .iter()
                .zip(&sh.coefficients)
                .zip(dot_exps.iter().zip(dot_coeffs.iter()))
            {
                let ar2 = alpha * r2;
                if ar2 > 36.0 {
                    continue;
                }
                let exp_ar2 = (-ar2).exp();
                let e = coeff * exp_ar2;
                rad += e;
                grad_r2 -= 2.0 * alpha * e;
                hess_r2 += 4.0 * alpha * alpha * e;
                if d_alpha != 0.0 || d_coeff != 0.0 {
                    let dot_e = (d_coeff - coeff * r2 * d_alpha) * exp_ar2;
                    dot_rad += dot_e;
                    dot_grad_r2 += -2.0 * (d_alpha * e + alpha * dot_e);
                }
            }
            if rad == 0.0 && grad_r2 == 0.0 && dot_rad == 0.0 && dot_grad_r2 == 0.0 {
                continue;
            }
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dz2 = dz * dz;
            let pow_x = [1.0, dx, dx2, dx2 * dx];
            let pow_y = [1.0, dy, dy2, dy2 * dy];
            let pow_z = [1.0, dz, dz2, dz2 * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx, 3.0 * dx2];
            let dpow_y = [0.0, 1.0, 2.0 * dy, 3.0 * dy2];
            let dpow_z = [0.0, 1.0, 2.0 * dz, 3.0 * dz2];
            let d2pow_x = [0.0, 0.0, 2.0, 6.0 * dx];
            let d2pow_y = [0.0, 0.0, 2.0, 6.0 * dy];
            let d2pow_z = [0.0, 0.0, 2.0, 6.0 * dz];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let ao = sh.ao_offset + comp_idx;
                let u0 = delta_u[vg_base + ao];
                let ux = delta_u[vg_base + nao + ao];
                let uy = delta_u[vg_base + 2 * nao + ao];
                let uz = delta_u[vg_base + 3 * nao + ao];
                if u0 == 0.0 && ux == 0.0 && uy == 0.0 && uz == 0.0 {
                    continue;
                }
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let dpx = dpow_x[lx];
                let dpy = dpow_y[ly];
                let dpz = dpow_z[lz];
                let poly = px * py * pz;
                let poly_x = dpx * py * pz;
                let poly_y = px * dpy * pz;
                let poly_z = px * py * dpz;

                if dot_rad != 0.0 || dot_grad_r2 != 0.0 {
                    let dot_v = poly * dot_rad;
                    let dot_gx = poly_x * dot_rad + poly * dx * dot_grad_r2;
                    let dot_gy = poly_y * dot_rad + poly * dy * dot_grad_r2;
                    let dot_gz = poly_z * dot_rad + poly * dz * dot_grad_r2;
                    de_dq[atom] += u0 * dot_v + ux * dot_gx + uy * dot_gy + uz * dot_gz;
                }

                if atom != host_atom {
                    let gx = poly_x * rad + poly * dx * grad_r2;
                    let gy = poly_y * rad + poly * dy * grad_r2;
                    let gz = poly_z * rad + poly * dz * grad_r2;

                    let poly_xx = d2pow_x[lx] * py * pz;
                    let poly_yy = px * d2pow_y[ly] * pz;
                    let poly_zz = px * py * d2pow_z[lz];
                    let poly_xy = dpx * dpy * pz;
                    let poly_xz = dpx * py * dpz;
                    let poly_yz = px * dpy * dpz;

                    let hxx =
                        poly_xx * rad + (2.0 * poly_x * dx + poly) * grad_r2 + poly * dx2 * hess_r2;
                    let hyy =
                        poly_yy * rad + (2.0 * poly_y * dy + poly) * grad_r2 + poly * dy2 * hess_r2;
                    let hzz =
                        poly_zz * rad + (2.0 * poly_z * dz + poly) * grad_r2 + poly * dz2 * hess_r2;
                    let hxy = poly_xy * rad
                        + (poly_x * dy + poly_y * dx) * grad_r2
                        + poly * dx * dy * hess_r2;
                    let hxz = poly_xz * rad
                        + (poly_x * dz + poly_z * dx) * grad_r2
                        + poly * dx * dz * hess_r2;
                    let hyz = poly_yz * rad
                        + (poly_y * dz + poly_z * dy) * grad_r2
                        + poly * dy * dz * hess_r2;

                    let fx = u0 * gx + ux * hxx + uy * hxy + uz * hxz;
                    let fy = u0 * gy + ux * hxy + uy * hyy + uz * hyz;
                    let fz = u0 * gz + ux * hxz + uy * hyz + uz * hzz;
                    grad[[atom, 0]] -= fx;
                    grad[[atom, 1]] -= fy;
                    grad[[atom, 2]] -= fz;
                    grad[[host_atom, 0]] += fx;
                    grad[[host_atom, 1]] += fy;
                    grad[[host_atom, 2]] += fz;
                }
            }
        }
    }
}

/// Bind enlarged AO basis shells and quadrature coordinates for chunked evaluation.
pub(crate) fn evaluate_shells_on_grid(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
) -> AoGridEvaluation {
    AoGridEvaluation {
        ngrids: coords.len(),
        nao,
        shells: std::sync::Arc::new(shells.to_vec()),
        coords: std::sync::Arc::new(coords.to_vec()),
    }
}

#[inline(always)]
pub(crate) fn ao_pair_idx(a: usize, b: usize) -> usize {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi * (hi + 1) / 2 + lo
}

// All three pairings have the same largest AO. The owning shell row can update
// these entries without synchronization. Each screened quartet is visited once.
#[cfg(test)]
fn add_kernel_quartet(g: &mut [f64], start: usize, [x, y, z, w]: [usize; 4], full: f64, exchange: f64) {
    g[ao_pair_idx(ao_pair_idx(x, y), ao_pair_idx(z, w)) - start] += full;
    if exchange == 0.0 { return; }
    let ia = ao_pair_idx(ao_pair_idx(x, z), ao_pair_idx(y, w)) - start;
    g[ia] += if x == z || y == w { 2.0 * exchange } else { exchange };
    if x != y && z != w {
        let ib = ao_pair_idx(ao_pair_idx(x, w), ao_pair_idx(y, z)) - start;
        g[ib] += if x == w || y == z { 2.0 * exchange } else { exchange };
    }
}

/// Assemble packed lower-triangular `(npairs * (npairs + 1) / 2)` full-range ERI
/// and range-separated Coulomb-exchange kernel matrices where `npairs = n * (n + 1) / 2`.
#[cfg(test)]
fn assemble_eri_pairs_dual(
    n: usize,
    shell_pairs: &[ShellPairData],
    omega: f64,
    pair_heavy: &[bool],
    keep_eri: bool,
) -> (Vec<f64>, Vec<f64>) {
    use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
    let c_sr = WB97M_V_HF_SHORT_RANGE;
    let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
    let npairs = n * (n + 1) / 2;
    let nquartets = npairs * (npairs + 1) / 2;
    let mut eri_pair = vec![0.0; if keep_eri { nquartets } else { 0 }];
    let mut g_kernel = vec![0.0; nquartets];
    let nsh = ((8 * shell_pairs.len() + 1).isqrt() - 1) / 2;
    let eval_ish = |ish: usize,
                    q_start: usize,
                    eri_slice: &mut [f64],
                    g_slice: &mut [f64],
                    scratch: &mut EriDualScratch| {
        let mut buf_full = [0.0; 10000];
        let mut buf_lr = [0.0; 10000];
        let row_base = ish * (ish + 1) / 2;
        for jsh in 0..=ish {
            let ij = row_base + jsh;
            let pair_ij = &shell_pairs[ij];
            if pair_ij.primitives.is_empty() {
                continue;
            }
            let max_ij = pair_ij.primitives[0].bound;
            for kl in 0..=ij {
                let pair_kl = &shell_pairs[kl];
                let schwarz_cutoff = eri_schwarz_cutoff(pair_heavy[ij] || pair_heavy[kl]);
                if pair_kl.primitives.is_empty() || max_ij * pair_kl.primitives[0].bound < schwarz_cutoff {
                    continue;
                }
                let (p_hi, p_lo) =
                    match (pair_ij.one_center.is_some(), pair_kl.one_center.is_some()) {
                        (true, false) => (pair_kl, pair_ij),
                        (false, true) => (pair_ij, pair_kl),
                        _ => {
                            if pair_ij.l_sum >= pair_kl.l_sum {
                                (pair_ij, pair_kl)
                            } else {
                                (pair_kl, pair_ij)
                            }
                        }
                    };
                let n_ab = p_hi.ao_pairs.len();
                let n_cd = p_lo.ao_pairs.len();
                let bf = &mut buf_full[..n_ab * n_cd];
                let bl = &mut buf_lr[..n_ab * n_cd];
                eval_quartet_eri_dual(p_hi, p_lo, omega, scratch, bf, bl);
                let same_pair = ij == kl;
                for (m, &(x, y)) in p_hi.ao_pairs.iter().enumerate() {
                    let p = ao_pair_idx(x, y);
                    let k_limit = if same_pair { m + 1 } else { n_cd };
                    for (k_idx, &(z, w)) in p_lo.ao_pairs[..k_limit].iter().enumerate() {
                        let q = ao_pair_idx(z, w);
                        let vf = bf[m * n_cd + k_idx];
                        let vl = bl[m * n_cd + k_idx];
                        let qpq = ao_pair_idx(p, q);
                        let local = qpq - q_start;
                        if keep_eri { eri_slice[local] = vf; }
                        let vx = -0.25 * (c_sr * vf + c_lr_diff * vl);
                        add_kernel_quartet(g_slice, q_start, [x, y, z, w], vf, vx);
                    }
                }
            }
        }
    };
    let n_threads = std::thread::available_parallelism()
        .map(|k| k.get())
        .unwrap_or(1)
        .min(8);
    if nsh >= 8 && n_threads > 1 {
        let mut work_items = Vec::with_capacity(nsh);
        let mut eri_rem = eri_pair.as_mut_slice();
        let mut g_rem = g_kernel.as_mut_slice();
        let mut prev_q = 0usize;
        for ish in 0..nsh {
            let diag = &shell_pairs[ish * (ish + 1) / 2 + ish];
            let a_hi = diag.ao_pairs.last().expect("non-empty shell").0 + 1;
            let p_end = a_hi * (a_hi + 1) / 2;
            let q_end = p_end * (p_end + 1) / 2;
            let len = q_end - prev_q;
            let (e_head, e_tail) = eri_rem.split_at_mut(if keep_eri { len } else { 0 });
            let (g_head, g_tail) = g_rem.split_at_mut(len);
            eri_rem = e_tail;
            g_rem = g_tail;
            work_items.push((ish, prev_q, e_head, g_head));
            prev_q = q_end;
        }
        let queue = std::sync::Mutex::new(work_items);
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| {
                    let mut scratch = EriDualScratch::new();
                    loop {
                        let item = queue.lock().unwrap().pop();
                        let Some((ish, q_start, eri_slice, g_slice)) = item else {
                            break;
                        };
                        eval_ish(ish, q_start, eri_slice, g_slice, &mut scratch);
                    }
                });
            }
        });
    } else {
        let mut scratch = EriDualScratch::new();
        for ish in 0..nsh {
            eval_ish(ish, 0, &mut eri_pair, &mut g_kernel, &mut scratch);
        }
    }
    (eri_pair, g_kernel)
}

/// Evaluate the overlap `<sh | phi_{1s,C}>` between all AOs of `sh` and a normalized
/// $1s$ core Gaussian $\phi_{1s,C}(\mathbf{r}) = (2\alpha_c/\pi)^{3/4} e^{-\alpha_c |\mathbf{r}-\mathbf{R}_C|^2}$.
fn core_1s_overlaps(sh: &ShellSpec, rc: [f64; 3], alpha_c: f64, out: &mut [f64]) {
    let norm_c = (2.0 * alpha_c / PI).powf(0.75);
    let dx = sh.center[0] - rc[0];
    let dy = sh.center[1] - rc[1];
    let dz = sh.center[2] - rc[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    for (&alpha_a, &coeff_a) in sh.exponents.iter().zip(&sh.coefficients) {
        let p = alpha_a + alpha_c;
        let mu = alpha_a * alpha_c / p;
        if mu * r2 > 60.0 {
            continue;
        }
        let kab = (-mu * r2).exp() * coeff_a * norm_c;
        let px = (alpha_a * sh.center[0] + alpha_c * rc[0]) / p - sh.center[0];
        let py = (alpha_a * sh.center[1] + alpha_c * rc[1]) / p - sh.center[1];
        let pz = (alpha_a * sh.center[2] + alpha_c * rc[2]) / p - sh.center[2];
        let pref = (PI / p).powf(1.5) * kab;
        for (ia, &[lx, ly, lz]) in sh.components.iter().enumerate() {
            let fx = if lx == 0 { 1.0 } else { px.powi(lx as i32) };
            let fy = if ly == 0 { 1.0 } else { py.powi(ly as i32) };
            let fz = if lz == 0 { 1.0 } else { pz.powi(lz as i32) };
            out[sh.ao_offset + ia] += pref * fx * fy * fz;
        }
    }
}

/// Partition a molecular structure into covalently bonded fragments (`(atom_frag, n_frags)`).
/// Periodic structures and single-atom systems return a single fragment `(vec![0; natoms], 1)`.
pub(crate) fn covalent_fragments(structure: &mctc::Structure) -> (Vec<usize>, usize) {
    let natoms = structure.natoms;
    if natoms <= 1 || !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
        return (vec![0; natoms], 1);
    }
    let cov_cutoff = |za: u8, zb: u8| -> f64 {
        let (zmin, zmax) = if za <= zb { (za, zb) } else { (zb, za) };
        if matches!(zmin, 10 | 18 | 36 | 54 | 86) || matches!(zmax, 10 | 18 | 36 | 54 | 86) {
            return 1.80;
        }
        if zmin == 3 || zmax == 3 {
            return 5.25;
        }
        if zmax <= 2 {
            return if structure.num_unpaired > 0 { 3.00 } else { 2.00 };
        }
        if zmin == 1 {
            if zmax <= 9 {
                return 2.75;
            } else if zmax <= 18 {
                return 3.40;
            } else {
                return 4.50;
            }
        }
        if zmax <= 9 {
            return 3.35;
        }
        if zmax > 18 {
            return 5.25;
        }
        4.50
    };
    let mut frag_id = vec![usize::MAX; natoms];
    let mut n_frags = 0usize;
    let mut stack = Vec::new();
    for start in 0..natoms {
        if frag_id[start] != usize::MAX {
            continue;
        }
        let cid = n_frags;
        n_frags += 1;
        frag_id[start] = cid;
        stack.push(start);
        while let Some(u) = stack.pop() {
            let zu = structure.elements[u].atomic_number();
            let pu = structure.positions[u];
            for v in 0..natoms {
                if frag_id[v] == usize::MAX {
                    let zv = structure.elements[v].atomic_number();
                    let pv = structure.positions[v];
                    let r = (pu - pv).norm();
                    if r <= cov_cutoff(zu, zv) {
                        frag_id[v] = cid;
                        stack.push(v);
                    }
                }
            }
        }
    }
    (frag_id, n_frags)
}

/// Keep the established heavy-element ERI approximation local to each covalent
/// fragment. Eq. (24) of Reine, Helgaker and Lindh, WIREs Comput. Mol. Sci. 2,
/// 290-303 (2012), DOI 10.1002/wcms.78, depends only on the participating AOs
/// and operator. A remote spectator must therefore leave an unchanged fragment's
/// Coulomb/exchange matrix elements invariant. Periodic input retains one policy.
pub(crate) fn eri_heavy_atoms(structure: &mctc::Structure) -> Vec<bool> {
    let (atom_frag, n_frags) = covalent_fragments(structure);
    let mut fragment_heavy = vec![false; n_frags];
    for (atom, element) in structure.elements.iter().enumerate() {
        fragment_heavy[atom_frag[atom]] |= element.atomic_number() >= 21;
    }
    atom_frag.into_iter().map(|fragment| fragment_heavy[fragment]).collect()
}

#[inline]
fn eri_primitive_cutoff(heavy: bool) -> f64 {
    if heavy { 2e-6 } else { 2e-7 }
}

#[inline]
fn eri_schwarz_cutoff(heavy: bool) -> f64 {
    if heavy { 5e-6 } else { 5e-7 }
}

impl EnlargedGaussianBasis {
    /// Construct the enlarged Gaussian AO shells, 1e integrals (`overlap`, `hcore`, `dipoles`),
    /// and native/external subspace embeddings (`embedding`, `external`) without 2e ERI assembly.
    #[allow(clippy::type_complexity)]
    pub(crate) fn one_electron_from_basis(
        raw_structure: &mctc::Structure,
        basis: &crate::basis::BasisSet,
        native_overlap: Option<&Array2<f64>>,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
    ) -> Result<(
        Vec<ShellSpec>,
        crate::basis::BasisSet,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        [Array2<f64>; 3],
        Array2<f64>,
        Array2<f64>,
        Vec<usize>,
        Vec<f64>,
    )> {
        Self::one_electron_from_basis_with_external_shift(
            raw_structure,
            basis,
            native_overlap,
            radial_scales,
            max_z,
            omega,
            true,
        )
    }

    /// Construct the same Gaussian spaces with an explicit external-projector
    /// shift policy. The experimental unshifted model retains the physical core
    /// and all overlap orthogonalization; it omits only the added Q-space shift.
    #[allow(clippy::type_complexity)]
    pub(crate) fn one_electron_from_basis_with_external_shift(
        raw_structure: &mctc::Structure,
        basis: &crate::basis::BasisSet,
        native_overlap: Option<&Array2<f64>>,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
        apply_external_shift: bool,
    ) -> Result<(
        Vec<ShellSpec>,
        crate::basis::BasisSet,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        [Array2<f64>; 3],
        Array2<f64>,
        Array2<f64>,
        Vec<usize>,
        Vec<f64>,
    )> {
        use crate::xtb::gxtb_xtb_param_data::{H0_REFERENCE_OCC, NSHELL};
        let structure = canonicalize_periodic_with_margin(raw_structure)?;
        if radial_scales.is_empty()
            || radial_scales.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(invalid("positive finite radial exponent scales required"));
        }
        if structure.natoms == 0
            || structure
                .elements
                .iter()
                .any(|e| e.atomic_number() == 0 || e.atomic_number() > max_z)
        {
            return Err(invalid("unsupported element in EnlargedGaussianBasis"));
        }

        let (atom_frag, n_frags) = covalent_fragments(&structure);
        let mut frag_max_z = vec![1u8; n_frags];
        for atom in 0..structure.natoms {
            let fid = atom_frag[atom];
            let z = structure.elements[atom].atomic_number();
            if z > frag_max_z[fid] {
                frag_max_z[fid] = z;
            }
        }
        let mut shells = Vec::new();
        let mut atom_cgtos: Vec<Vec<crate::basis::r#type::Cgto>> =
            Vec::with_capacity(structure.natoms);
        let mut sph_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut native_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut trial_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut ext_atoms: Vec<usize> = Vec::new();
        let mut ao2atom = Vec::new();
        let mut valence_charges = Vec::with_capacity(structure.natoms);
        let mut n = 0usize;

        for atom in 0..structure.natoms {
            let mut cgtos_for_atom: Vec<crate::basis::r#type::Cgto> = Vec::new();
            let has_second_row = frag_max_z[atom_frag[atom]] > 2;
            let z = structure.elements[atom].atomic_number();
            let z_idx = (z - 1) as usize;
            if z_idx >= NSHELL.len() {
                return Err(invalid("atomic number exceeds g-xTB table bounds"));
            }
            let expected_nsh = NSHELL[z_idx];
            let z_val = if z <= 2 {
                f64::from(z)
            } else if z <= 10 {
                f64::from(z - 2)
            } else {
                H0_REFERENCE_OCC[z_idx][..expected_nsh]
                    .iter()
                    .copied()
                    .sum::<f64>()
                    .round()
            };
            valence_charges.push(z_val);
            let pos = structure.positions[atom];
            let center = [pos.x, pos.y, pos.z];
            let nsh_atom = basis.nsh_at[atom];
            let sh_start = basis.ish_at[atom];
            if nsh_atom != expected_nsh {
                return Err(invalid("unexpected native shell count for atom"));
            }

            let mut has_native_d = false;
            let mut last_p_sh = None;
            // Record native shells in exact native AO order.
            for local_sh in 0..nsh_atom {
                let cg = basis.shell_cgto(sh_start + local_sh)?;
                cgtos_for_atom.push(cg.clone());
                match cg.angular {
                    0 => {
                        native_cols.push(vec![(n, 1.0)]);
                        sph_cols.push(vec![(n, 1.0)]);
                        ao2atom.push(atom);
                        shells.push(ShellSpec {
                            center,
                            l: 0,
                            ao_offset: n,
                            components: vec![[0, 0, 0]],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 1;
                    }
                    1 => {
                        last_p_sh = Some(sh_start + local_sh);
                        // tblite/g-xTB l=1 spherical ordering is m = -1, 0, +1 -> (py, pz, px).
                        native_cols.push(vec![(n, 1.0)]);
                        native_cols.push(vec![(n + 1, 1.0)]);
                        native_cols.push(vec![(n + 2, 1.0)]);
                        sph_cols.push(vec![(n, 1.0)]);
                        sph_cols.push(vec![(n + 1, 1.0)]);
                        sph_cols.push(vec![(n + 2, 1.0)]);
                        ao2atom.extend([atom, atom, atom]);
                        shells.push(ShellSpec {
                            center,
                            l: 1,
                            ao_offset: n,
                            components: vec![[0, 1, 0], [0, 0, 1], [1, 0, 0]],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 3;
                    }
                    2 => {
                        has_native_d = true;
                        let d_offset = n;
                        ao2atom.extend([atom; 6]);
                        shells.push(ShellSpec {
                            center,
                            l: 2,
                            ao_offset: d_offset,
                            components: vec![
                                [2, 0, 0], // d_xx
                                [0, 2, 0], // d_yy
                                [0, 0, 2], // d_zz
                                [1, 1, 0], // d_xy
                                [1, 0, 1], // d_xz
                                [0, 1, 1], // d_yz
                            ],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 6;
                        let sqrt3 = 3.0_f64.sqrt();
                        let half_sqrt3 = 0.5 * sqrt3;
                        // tblite/g-xTB D_TRAFO spherical order m = -2, -1, 0, +1, +2:
                        let d_cols = [
                            vec![(d_offset + 3, sqrt3)], // m = -2: d_xy
                            vec![(d_offset + 5, sqrt3)], // m = -1: d_yz
                            vec![
                                (d_offset, -0.5),
                                (d_offset + 1, -0.5),
                                (d_offset + 2, 1.0),
                            ], // m = 0: d_{3z^2 - r^2}
                            vec![(d_offset + 4, sqrt3)], // m = +1: d_xz
                            vec![
                                (d_offset, half_sqrt3),
                                (d_offset + 1, -half_sqrt3),
                            ], // m = +2: d_{x^2 - y^2}
                        ];
                        native_cols.extend(d_cols.iter().cloned());
                        sph_cols.extend(d_cols);
                    }
                    3 => {
                        let f_offset = n;
                        ao2atom.extend([atom; 10]);
                        shells.push(ShellSpec {
                            center,
                            l: 3,
                            ao_offset: f_offset,
                            components: vec![
                                [3, 0, 0], // xxx
                                [0, 3, 0], // yyy
                                [0, 0, 3], // zzz
                                [2, 1, 0], // xxy
                                [2, 0, 1], // xxz
                                [1, 2, 0], // xyy
                                [0, 2, 1], // yyz
                                [1, 0, 2], // xzz
                                [0, 1, 2], // yzz
                                [1, 1, 1], // xyz
                            ],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 10;
                        // tblite/g-xTB F_TRAFO spherical order m = -3..+3:
                        for m_idx in 0..7 {
                            let mut sph = [0.0; 7];
                            sph[m_idx] = 1.0;
                            let mut cart = [0.0; 10];
                            crate::integral::overlap::spherical_coefficients_to_cartesian(
                                3, &sph, &mut cart,
                            )?;
                            let col: Vec<(usize, f64)> = cart
                                .iter()
                                .enumerate()
                                .filter(|&(_, &c)| c != 0.0)
                                .map(|(ic, &c)| (f_offset + ic, c))
                                .collect();
                            native_cols.push(col.clone());
                            sph_cols.push(col);
                        }
                    }
                    _ => return Err(invalid("unsupported native shell angular momentum > 3")),
                }
            }

            let ref_cg = if z <= 2 {
                basis.shell_cgto(sh_start)?
            } else if z <= 10 {
                basis.shell_cgto(sh_start + 1)?
            } else if let Some(psh) = last_p_sh {
                basis.shell_cgto(psh)?
            } else {
                basis.shell_cgto(sh_start + nsh_atom - 1)?
            };
            let use_ext_d = omega.is_some()
                && z > 3
                && !has_native_d
                && !matches!(z, 11 | 19 | 37 | 55);
            for &scale in radial_scales {
                if use_ext_d {
                    let len = ref_cg.exponents.len();
                    let idx_d = len.saturating_sub(2);
                    let d_factor = if z >= 9 {
                        1.45
                    } else if z == 8 {
                        1.20
                    } else {
                        1.15
                    };
                    let alpha_d = ref_cg.exponents[idx_d] * d_factor * scale;
                    let norm_d_sq = (3.0 / (16.0 * alpha_d * alpha_d))
                        * (PI / (2.0 * alpha_d)).powf(1.5);
                    if !norm_d_sq.is_finite() || norm_d_sq <= 0.0 {
                        return Err(invalid("invalid external d-shell normalization"));
                    }
                    let coeff_d = 1.0 / norm_d_sq.sqrt();
                    cgtos_for_atom.push(crate::basis::r#type::Cgto {
                        angular: 2,
                        nprim: 1,
                        exponents: vec![alpha_d],
                        coefficients: vec![coeff_d],
                        gamma: 0.0,
                    });
                    let d_offset = n;
                    ao2atom.extend([atom; 6]);
                    shells.push(ShellSpec {
                        center,
                        l: 2,
                        ao_offset: d_offset,
                        components: vec![
                            [2, 0, 0], // d_xx
                            [0, 2, 0], // d_yy
                            [0, 0, 2], // d_zz
                            [1, 1, 0], // d_xy
                            [1, 0, 1], // d_xz
                            [0, 1, 1], // d_yz
                        ],
                        exponents: vec![alpha_d],
                        coefficients: vec![coeff_d],
                    });
                    n += 6;
                    let sqrt3 = 3.0_f64.sqrt();
                    let half_sqrt3 = 0.5 * sqrt3;
                    // 5 orthonormal traceless spherical 3d combinations:
                    trial_cols.push(vec![(d_offset + 3, sqrt3)]); // d_xy
                    trial_cols.push(vec![(d_offset + 4, sqrt3)]); // d_xz
                    trial_cols.push(vec![(d_offset + 5, sqrt3)]); // d_yz
                    trial_cols.push(vec![
                        (d_offset, half_sqrt3),
                        (d_offset + 1, -half_sqrt3),
                    ]); // d_{x^2 - y^2}
                    trial_cols.push(vec![
                        (d_offset + 2, 1.0),
                        (d_offset, -0.5),
                        (d_offset + 1, -0.5),
                    ]); // d_{3z^2 - r^2}
                    // Spherical BasisSet order m = -2, -1, 0, +1, +2:
                    sph_cols.push(vec![(d_offset + 3, sqrt3)]); // m = -2: d_xy
                    sph_cols.push(vec![(d_offset + 5, sqrt3)]); // m = -1: d_yz
                    sph_cols.push(vec![
                        (d_offset, -0.5),
                        (d_offset + 1, -0.5),
                        (d_offset + 2, 1.0),
                    ]); // m = 0: d_{3z^2 - r^2}
                    sph_cols.push(vec![(d_offset + 4, sqrt3)]); // m = +1: d_xz
                    sph_cols.push(vec![
                        (d_offset, half_sqrt3),
                        (d_offset + 1, -half_sqrt3),
                    ]); // m = +2: d_{x^2 - y^2}
                    ext_atoms.extend([atom; 5]);
                    continue;
                }

                let (ap, raw_cp): (Vec<f64>, Vec<f64>) = if omega.is_some() {
                    let base_factor = if z <= 2 {
                        if has_second_row { 1.8 } else { 1.4 }
                    } else if z > 10 {
                        1.65
                    } else {
                        1.4
                    };
                    let eff_scale = base_factor * scale;
                    let len = ref_cg.exponents.len();
                    let i0 = len.saturating_sub(3);
                    let i1 = len.saturating_sub(2);
                    let idxs = if i0 < i1 { [i0, i1] } else { [0, 0] };
                    let a0 = ref_cg.exponents[idxs[0]] * eff_scale;
                    let a1 = ref_cg.exponents[idxs[1]] * eff_scale;
                    let exps = vec![a0, a1];
                    let coeffs = vec![
                        ref_cg.coefficients[idxs[0]] * a0.sqrt(),
                        ref_cg.coefficients[idxs[1]] * a1.sqrt(),
                    ];
                    (exps, coeffs)
                } else {
                    let ap: Vec<f64> = ref_cg.exponents.iter().map(|&a| a * scale).collect();
                    (ap, ref_cg.coefficients.clone())
                };
                let mut norm_sq = 0.0;
                for (i, &ai) in ap.iter().enumerate() {
                    for (j, &aj) in ap.iter().enumerate() {
                        let p = ai + aj;
                        let s_p = (0.5 / p) * (PI / p).powf(1.5);
                        norm_sq += raw_cp[i] * raw_cp[j] * s_p;
                    }
                }
                if !norm_sq.is_finite() || norm_sq <= 0.0 {
                    return Err(invalid("invalid external p-shell normalization"));
                }
                let inv_norm = 1.0 / norm_sq.sqrt();
                let cp: Vec<f64> = raw_cp.iter().map(|&c| c * inv_norm).collect();
                cgtos_for_atom.push(crate::basis::r#type::Cgto {
                    angular: 1,
                    nprim: ap.len(),
                    exponents: ap.clone(),
                    coefficients: cp.clone(),
                    gamma: 0.0,
                });
                let p_offset = n;
                trial_cols.push(vec![(p_offset, 1.0)]);
                trial_cols.push(vec![(p_offset + 1, 1.0)]);
                trial_cols.push(vec![(p_offset + 2, 1.0)]);
                // Spherical BasisSet l=1 order m = -1, 0, +1 -> (py, pz, px):
                sph_cols.push(vec![(p_offset + 1, 1.0)]);
                sph_cols.push(vec![(p_offset + 2, 1.0)]);
                sph_cols.push(vec![(p_offset, 1.0)]);
                ext_atoms.extend([atom, atom, atom]);
                ao2atom.extend([atom, atom, atom]);
                shells.push(ShellSpec {
                    center,
                    l: 1,
                    ao_offset: p_offset,
                    components: vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    exponents: ap,
                    coefficients: cp,
                });
                n += 3;
            }
            atom_cgtos.push(cgtos_for_atom);
        }

        let n0 = native_cols.len();
        let n_ext = trial_cols.len();
        let lat_inv = if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let min_image_vec = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            if let Some((lat, inv)) = &lat_inv {
                let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
                let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
                let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
                let rx = fx - fx.round();
                let ry = fy - fy.round();
                let rz = fz - fz.round();
                let mut best_r2 = (dx * dx + dy * dy + dz * dz) * (1.0 - 1e-3);
                let mut best = [dx, dy, dz];
                for ix in -1..=1 {
                    for iy in -1..=1 {
                        for iz in -1..=1 {
                            let ux = rx + f64::from(ix);
                            let uy = ry + f64::from(iy);
                            let uz = rz + f64::from(iz);
                            let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                            let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                            let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                            let r2 = cx * cx + cy * cy + cz * cz;
                            if r2 < best_r2 {
                                best_r2 = r2 * (1.0 - 1e-12);
                                best = [cx, cy, cz];
                            }
                        }
                    }
                }
                best
            } else {
                [dx, dy, dz]
            }
        };

        let nuclei: Vec<([f64; 3], f64, Option<f64>)> = (0..structure.natoms)
            .map(|i| {
                let p = structure.positions[i];
                let z = structure.elements[i].atomic_number();
                let beta_core = if (3..=10).contains(&z) {
                    let z_eff_1s = f64::from(z) - 0.30;
                    Some(2.0 * 0.27 * z_eff_1s * z_eff_1s)
                } else {
                    None
                };
                ([p.x, p.y, p.z], valence_charges[i], beta_core)
            })
            .collect();

        let mut overlap = Array2::<f64>::zeros((n, n));
        let mut hcore = Array2::<f64>::zeros((n, n));
        let mut dipoles = [
            Array2::<f64>::zeros((n, n)),
            Array2::<f64>::zeros((n, n)),
            Array2::<f64>::zeros((n, n)),
        ];
        let nsh = shells.len();
        for ish in 0..nsh {
            for jsh in 0..=ish {
                let ab_opt = if lat_inv.is_some() {
                    Some(min_image_vec(shells[ish].center, shells[jsh].center))
                } else {
                    None
                };
                compute_one_electron_shells(
                    &shells[ish],
                    &shells[jsh],
                    ab_opt,
                    &nuclei,
                    &mut overlap,
                    &mut hcore,
                    &mut dipoles,
                );
            }
        }
        for i in 0..n {
            for j in 0..i {
                overlap[[j, i]] = overlap[[i, j]];
                hcore[[j, i]] = hcore[[i, j]];
                for dim in 0..3 {
                    dipoles[dim][[j, i]] = dipoles[dim][[i, j]];
                }
            }
        }

        // Huzinaga–Phillips–Kleinman core Pauli repulsion projector on Z > 2.
        for atom in 0..structure.natoms {
            let z = structure.elements[atom].atomic_number();
            if z > 2 {
                let pos = structure.positions[atom];
                let rc = [pos.x, pos.y, pos.z];
                let (alpha_1s, b_pauli) = if z <= 10 {
                    let z_eff_1s = f64::from(z) - 0.30;
                    (0.27 * z_eff_1s * z_eff_1s, z_eff_1s * z_eff_1s)
                } else {
                    let z_val = valence_charges[atom].max(1.0);
                    (1.2 * z_val, 2.0 * z_val * z_val)
                };
                let mut s_core = vec![0.0; n];
                for sh in &shells {
                    let rc_img = if lat_inv.is_some() {
                        let dr = min_image_vec(sh.center, rc);
                        [sh.center[0] - dr[0], sh.center[1] - dr[1], sh.center[2] - dr[2]]
                    } else {
                        rc
                    };
                    core_1s_overlaps(sh, rc_img, alpha_1s, &mut s_core);
                }
                for i in 0..n {
                    for j in 0..n {
                        hcore[[i, j]] += b_pauli * s_core[i] * s_core[j];
                    }
                }
            }
        }

        let mut embedding = Array2::<f64>::zeros((n, n0));
        for (col, entries) in native_cols.iter().enumerate() {
            for &(row, weight) in entries {
                embedding[[row, col]] = weight;
            }
        }
        let embed_mat = DMatrix::from_fn(n, n0, |i, j| embedding[[i, j]]);
        let mut trial_mat = DMatrix::<f64>::zeros(n, n_ext);
        for (col, entries) in trial_cols.iter().enumerate() {
            for &(row, weight) in entries {
                trial_mat[(row, col)] = weight;
            }
        }

        // In periodic bulk crystals, `native_overlap` includes lattice-image sums beyond
        // the central/minimum-image cell. Embed `native_overlap` directly onto the native
        // subspace via the pseudoinverse `E_tilde = E (E^T E)^{-1}` so `<embed | S | embed> == S_native`
        // holds identically.
        if let Some(native_overlap) = native_overlap {
            if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
                let ete = embed_mat.transpose() * &embed_mat;
                let e_tilde = ete
                    .lu()
                    .solve(&embed_mat.transpose())
                    .ok_or_else(|| invalid("singular native embedding matrix"))?
                    .transpose();
                let s_cur = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
                let s0_cur = embed_mat.transpose() * &s_cur * &embed_mat;
                let s_nat_dm = DMatrix::from_fn(n0, n0, |i, j| native_overlap[[i, j]]);
                let delta_s0 = &s_nat_dm - s0_cur;
                let corr = &e_tilde * delta_s0 * e_tilde.transpose();
                for i in 0..n {
                    for j in 0..n {
                        overlap[[i, j]] += corr[(i, j)];
                    }
                }
                // Ensure the Schur-complement external metric remains well-conditioned in dense cells.
                let s_test = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
                let cross = embed_mat.transpose() * &s_test * &trial_mat;
                if let Some(proj) = s_nat_dm.clone().lu().solve(&cross) {
                    let m_ext = trial_mat.transpose() * &s_test * &trial_mat;
                    let m_schur = &m_ext - cross.transpose() * proj;
                    let min_eig = m_schur
                        .symmetric_eigenvalues()
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    if min_eig < 0.25 {
                        let damp_cross = 0.25_f64;
                        let reg_perp = 0.45_f64;
                        let proj_e_raw = &embed_mat * e_tilde.transpose();
                        let proj_e = DMatrix::from_fn(n, n, |i, j| {
                            0.5 * (proj_e_raw[(i, j)] + proj_e_raw[(j, i)])
                        });
                        let proj_perp = DMatrix::<f64>::identity(n, n) - &proj_e;
                        let s_ne = &proj_e * &s_test * &proj_perp;
                        let s_pp_diff =
                            &proj_perp * (DMatrix::<f64>::identity(n, n) - &s_test) * &proj_perp;
                        let delta = (damp_cross - 1.0) * (&s_ne + s_ne.transpose())
                            + reg_perp * s_pp_diff;
                        for i in 0..n {
                            for j in 0..n {
                                overlap[[i, j]] += 0.5 * (delta[(i, j)] + delta[(j, i)]);
                            }
                        }
                        let s_post = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
                        let cross_post = embed_mat.transpose() * &s_post * &trial_mat;
                        if let Some(proj_post) = s_nat_dm.clone().lu().solve(&cross_post) {
                            let m_ext_post = trial_mat.transpose() * &s_post * &trial_mat;
                            let m_schur_post = &m_ext_post - cross_post.transpose() * proj_post;
                            let min_eig_post = m_schur_post
                                .symmetric_eigenvalues()
                                .iter()
                                .copied()
                                .fold(f64::INFINITY, f64::min);
                            if min_eig_post < 0.10 {
                                let s_ne_post = &proj_e * &s_post * &proj_perp;
                                let s_pp_post = &proj_perp
                                    * (DMatrix::<f64>::identity(n, n) - &s_post)
                                    * &proj_perp;
                                let delta_post =
                                    -(&s_ne_post + s_ne_post.transpose()) + s_pp_post;
                                for i in 0..n {
                                    for j in 0..n {
                                        overlap[[i, j]] +=
                                            0.5 * (delta_post[(i, j)] + delta_post[(j, i)]);
                                    }
                                }
                            }
                        }
                        // Re-enforce exact native overlap block after regularization to eliminate roundoff drift.
                        let s_after = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
                        let s0_after = embed_mat.transpose() * &s_after * &embed_mat;
                        let corr_after = &e_tilde * (&s_nat_dm - s0_after) * e_tilde.transpose();
                        for i in 0..n {
                            for j in 0..n {
                                overlap[[i, j]] += 0.5 * (corr_after[(i, j)] + corr_after[(j, i)]);
                            }
                        }
                    }
                }
            }
        }

        let s_mat = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
        let s0_mat = embed_mat.transpose() * &s_mat * &embed_mat;
        if let Some(native_overlap) = native_overlap {
            for i in 0..n0 {
                for j in 0..n0 {
                    if (s0_mat[(i, j)] - native_overlap[[i, j]]).abs() > 1e-9 {
                        return Err(invalid("native Gaussian overlap mismatch"));
                    }
                }
            }
        }

        let s0_lu = s0_mat.clone().lu();
        let cross_rhs = embed_mat.transpose() * &s_mat * &trial_mat;
        let proj_coeffs = s0_lu
            .solve(&cross_rhs)
            .ok_or_else(|| invalid("singular native overlap in external projection"))?;
        let mut q0 = &trial_mat - &embed_mat * &proj_coeffs;
        let resid_rhs = embed_mat.transpose() * &s_mat * &q0;
        if let Some(resid_coeffs) = s0_lu.solve(&resid_rhs) {
            q0 -= &embed_mat * resid_coeffs;
        }
        let mut metric_q = q0.transpose() * &s_mat * &q0;
        for i in 0..n_ext {
            for j in 0..i {
                let avg = 0.5 * (metric_q[(i, j)] + metric_q[(j, i)]);
                metric_q[(i, j)] = avg;
                metric_q[(j, i)] = avg;
            }
        }
        let diag_metric: Vec<f64> = if n_frags <= 1 {
            (0..n_ext).map(|k| metric_q[(k, k)]).collect()
        } else {
            let nat_frag: Vec<usize> = (0..n0)
                .map(|col| {
                    let row = native_cols[col][0].0;
                    atom_frag[ao2atom[row]]
                })
                .collect();
            let mut s0_intra = DMatrix::from_fn(n0, n0, |i, j| {
                if nat_frag[i] == nat_frag[j] {
                    s0_mat[(i, j)]
                } else {
                    0.0
                }
            });
            for i in 0..n0 {
                if s0_intra[(i, i)] <= 1e-12 {
                    s0_intra[(i, i)] = 1.0;
                }
            }
            let cross_intra = DMatrix::from_fn(n0, n_ext, |i, k| {
                if nat_frag[i] == atom_frag[ext_atoms[k]] {
                    cross_rhs[(i, k)]
                } else {
                    0.0
                }
            });
            let proj_intra = s0_intra
                .lu()
                .solve(&cross_intra)
                .unwrap_or_else(|| proj_coeffs.clone());
            (0..n_ext)
                .map(|k| {
                    let fid = atom_frag[ext_atoms[k]];
                    let mut m_kk = 0.0;
                    for &(r1, w1) in &trial_cols[k] {
                        for &(r2, w2) in &trial_cols[k] {
                            if atom_frag[ao2atom[r1]] == fid && atom_frag[ao2atom[r2]] == fid {
                                m_kk += w1 * w2 * s_mat[(r1, r2)];
                            }
                        }
                    }
                    let mut p_kk = 0.0;
                    for i in 0..n0 {
                        p_kk += cross_intra[(i, k)] * proj_intra[(i, k)];
                    }
                    (m_kk - p_kk).clamp(1e-6, 1.0)
                })
                .collect()
        };
        let (eig_vals, eig_vecs) = robust_symmetric_eigen(&metric_q);
        if eig_vals.iter().any(|&v| !v.is_finite() || v <= 1e-10) {
            return Err(invalid("external metric has unresolved directions"));
        }
        let mut inv_sqrt_vecs = eig_vecs.clone();
        for col in 0..n_ext {
            let scale = 1.0 / eig_vals[col].sqrt();
            let mut c = inv_sqrt_vecs.column_mut(col);
            c *= scale;
        }
        let mut q_mat = &q0 * (&inv_sqrt_vecs * eig_vecs.transpose());
        if n_ext > 0 {
            if let Some(resid_q) = s0_lu.solve(&(embed_mat.transpose() * &s_mat * &q_mat)) {
                q_mat -= &embed_mat * resid_q;
            }
            let mq_ref = q_mat.transpose() * &s_mat * &q_mat;
            let corr_q = DMatrix::from_fn(n_ext, n_ext, |i, j| {
                (if i == j { 1.5 } else { 0.0 }) - 0.5 * 0.5 * (mq_ref[(i, j)] + mq_ref[(j, i)])
            });
            q_mat = &q_mat * corr_q;
        }
        if omega.is_some() && apply_external_shift {
            if radial_scales.len() > 1 {
                let w_can = &s_mat * (&q0 * &inv_sqrt_vecs);
                for col in 0..n_ext {
                    let lam = eig_vals[col].clamp(1e-6, 1.0);
                    let d_orth = 2.0 * (1.0 / lam - 1.0);
                    if d_orth > 1e-12 {
                        let w = w_can.column(col);
                        for i in 0..n {
                            for j in 0..n {
                                hcore[[i, j]] += d_orth * w[i] * w[j];
                            }
                        }
                    }
                }
            }
            let mut u_frag_max = vec![0.0_f64; n_frags];
            for (k, &atom) in ext_atoms.iter().enumerate() {
                let fid = atom_frag[atom];
                let lam = diag_metric[k].clamp(1e-6, 1.0);
                let u_val = 1.0 / lam - 1.0;
                if u_val > u_frag_max[fid] {
                    u_frag_max[fid] = u_val;
                }
            }
            let mut u_vn_frag = vec![0.0_f64; n_frags];
            let mut u_ee_frag = vec![0.0_f64; n_frags];
            if n_frags > 1 {
                for (k, &atom) in ext_atoms.iter().enumerate() {
                    let fid = atom_frag[atom];
                    let m_intra = diag_metric[k].clamp(1e-6, 1.0);
                    let m_super = metric_q[(k, k)].clamp(1e-6, 1.0);
                    u_vn_frag[fid] += (1.0 / m_super - 1.0 / m_intra).max(0.0);
                    for (l, &atom_l) in ext_atoms.iter().enumerate() {
                        if atom_frag[atom_l] != fid {
                            let m_kl = metric_q[(k, l)];
                            u_ee_frag[fid] += m_kl * m_kl;
                        }
                    }
                }
            }
            // Smooth differentiable coordination number CN_A(R) via error-function damping:
            //   w_{AB}(R) = 0.5 * (1 + erf(-7.5 * (R_{AB} - R_{cov,AB}) / R_{cov,AB})),
            // with R_{cov,AB} = 1.25 * (r_A + r_B). This makes d_tot(R) C^infty continuous
            // across bond breaking/forming and geometry optimization while separating
            // diatomic (CN_max < 1.0) from triatomic/polyatomic/bulk coordination (CN_max >= 1.75).
            let mut cn_atom = vec![0.0_f64; structure.natoms];
            let mut mu_val_vec = vec![[0.0_f64; 3]; structure.natoms];
            let mut mu_val_norm = vec![0.0_f64; structure.natoms];
            if let Some((lat, _)) = &lat_inv {
                let mut max_r = 0.0_f64;
                for a in 0..structure.natoms {
                    let za = structure.elements[a].atomic_number();
                    if let Some(ra) =
                        crate::xtb::qvszp::qvszp_coordination_covalent_radius(usize::from(za))
                    {
                        max_r = max_r.max(ra);
                    }
                }
                let r_cut = 10.0 * max_r;
                let a_len = lat.column(0).norm().max(1e-6);
                let b_len = lat.column(1).norm().max(1e-6);
                let c_len = lat.column(2).norm().max(1e-6);
                let nx = ((r_cut / a_len).ceil() as i32).clamp(1, 3);
                let ny = ((r_cut / b_len).ceil() as i32).clamp(1, 3);
                let nz = ((r_cut / c_len).ceil() as i32).clamp(1, 3);
                for a in 0..structure.natoms {
                    let za = structure.elements[a].atomic_number();
                    let ra = crate::xtb::qvszp::qvszp_coordination_covalent_radius(usize::from(za))
                        .ok_or_else(|| invalid("missing coordination covalent radius"))?;
                    let pa = structure.positions[a];
                    for b in 0..structure.natoms {
                        let zb = structure.elements[b].atomic_number();
                        let rb =
                            crate::xtb::qvszp::qvszp_coordination_covalent_radius(usize::from(zb))
                                .ok_or_else(|| invalid("missing coordination covalent radius"))?;
                        let pb = structure.positions[b];
                        let rcov = 1.25 * (ra + rb);
                        for ix in -nx..=nx {
                            for iy in -ny..=ny {
                                for iz in -nz..=nz {
                                    if a == b && ix == 0 && iy == 0 && iz == 0 {
                                        continue;
                                    }
                                    let shift = lat
                                        * nalgebra::Vector3::new(
                                            f64::from(ix),
                                            f64::from(iy),
                                            f64::from(iz),
                                        );
                                    let d = pa.coords - (pb.coords + shift);
                                    let r = d.norm();
                                    if r > 1e-12 && r < 4.0 * rcov {
                                        let w = 0.5 * (1.0 + libm::erf(-7.5 * (r - rcov) / rcov));
                                        cn_atom[a] += w;
                                        let wa = w * valence_charges[b];
                                        mu_val_norm[a] += wa;
                                        let inv_r = 1.0 / r;
                                        mu_val_vec[a][0] += wa * d.x * inv_r;
                                        mu_val_vec[a][1] += wa * d.y * inv_r;
                                        mu_val_vec[a][2] += wa * d.z * inv_r;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for a in 0..structure.natoms {
                    let za = structure.elements[a].atomic_number();
                    let ra = crate::xtb::qvszp::qvszp_coordination_covalent_radius(usize::from(za))
                        .ok_or_else(|| invalid("missing coordination covalent radius"))?;
                    let pa = [
                        structure.positions[a].x,
                        structure.positions[a].y,
                        structure.positions[a].z,
                    ];
                    for b in (a + 1)..structure.natoms {
                        let zb = structure.elements[b].atomic_number();
                        let rb =
                            crate::xtb::qvszp::qvszp_coordination_covalent_radius(usize::from(zb))
                                .ok_or_else(|| invalid("missing coordination covalent radius"))?;
                        let pb = [
                            structure.positions[b].x,
                            structure.positions[b].y,
                            structure.positions[b].z,
                        ];
                        let dr = min_image_vec(pa, pb);
                        let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                        let rcov = 1.25 * (ra + rb);
                        if r > 1e-12 && r < 4.0 * rcov {
                            let w = 0.5 * (1.0 + libm::erf(-7.5 * (r - rcov) / rcov));
                            cn_atom[a] += w;
                            cn_atom[b] += w;
                            let wa = w * valence_charges[b];
                            let wb = w * valence_charges[a];
                            mu_val_norm[a] += wa;
                            mu_val_norm[b] += wb;
                            let inv_r = 1.0 / r;
                            for d in 0..3 {
                                let u_d = dr[d] * inv_r;
                                mu_val_vec[a][d] += wa * u_d;
                                mu_val_vec[b][d] -= wb * u_d;
                            }
                        }
                    }
                }
            }
            let mut frag_max_cn = vec![0.0_f64; n_frags];
            let mut frag_max_z_val = vec![1.0_f64; n_frags];
            let mut frag_min_z = vec![u8::MAX; n_frags];
            let mut frag_center_eta = vec![1.0_f64; n_frags];
            let mut frag_center_z_val = vec![1.0_f64; n_frags];
            for atom in 0..structure.natoms {
                let fid = atom_frag[atom];
                let z_at = structure.elements[atom].atomic_number();
                if z_at < frag_min_z[fid] {
                    frag_min_z[fid] = z_at;
                }
                if cn_atom[atom] > frag_max_cn[fid] {
                    frag_max_cn[fid] = cn_atom[atom];
                    let mv = mu_val_vec[atom];
                    let mv_len = (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt();
                    frag_center_eta[fid] = if mu_val_norm[atom] > 1e-12 {
                        (mv_len / mu_val_norm[atom]).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    frag_center_z_val[fid] = valence_charges[atom];
                }
                if z_at == frag_max_z[fid] {
                    frag_max_z_val[fid] = valence_charges[atom];
                }
            }
            let is_open_shell = structure.num_unpaired > 0;
            let v_loc = &s_mat * &q_mat;
            for (k, &atom) in ext_atoms.iter().enumerate() {
                let fid = atom_frag[atom];
                let max_z_mol = frag_max_z[fid];
                let min_z_mol = frag_min_z[fid];
                let cn_mol_max = frag_max_cn[fid];
                let s_poly = 0.5 * (1.0 + libm::erf(8.0 * (cn_mol_max - 1.35)));
                let eta_center = frag_center_eta[fid];
                let n_lp_center = frag_center_z_val[fid]
                    - structure.total_charge
                    - (structure.num_unpaired as f64)
                    - cn_mol_max;
                let s_lp_planar = if !is_open_shell && structure.total_charge.abs() < 0.5 {
                    s_poly
                        * 0.5
                        * (1.0 + libm::erf(4.0 * (n_lp_center - 1.0)))
                        * (-45.0 * eta_center * eta_center).exp()
                } else {
                    0.0
                };
                let u_mol_max = u_frag_max[fid];
                let is_heavy_cation = max_z_mol >= 7 && structure.total_charge > 0.5;
                let is_light_cation = max_z_mol <= 2 && structure.total_charge > 0.5;
                let cation_scale = if is_heavy_cation {
                    if max_z_mol == 7 {
                        0.27
                    } else if max_z_mol == 9 && is_open_shell {
                        0.165
                    } else {
                        0.31
                    }
                } else {
                    1.0
                };
                let z = structure.elements[atom].atomic_number();
                let z_val = valence_charges[atom];
                let lam_k = diag_metric[k].clamp(1e-6, 1.0);
                let u_k = (1.0 / lam_k - 1.0).min(1.0);
                let mut d_orth = if radial_scales.len() > 1 {
                    0.0
                } else if max_z_mol <= 2 {
                    if is_light_cation && u_k > 1e-4 {
                        if is_open_shell {
                            let u_sr = (u_mol_max - 0.25).max(0.0);
                            180.0 * u_sr * u_sr
                        } else {
                            let u_sr = (u_mol_max - 0.36).max(0.0);
                            45.0 * u_sr * u_sr
                        }
                    } else if is_open_shell && u_k > 1e-4 {
                        let u_sr = (u_mol_max - 0.10).max(0.0);
                        2.0 * u_k + 120.0 * u_sr * u_sr
                    } else {
                        2.0 * u_k
                    }
                } else if z == 9 || z == 10 {
                    let u_sr = (u_mol_max - 0.35).max(0.0);
                    let scale_lif = if min_z_mol == 3 && !is_open_shell && s_poly < 0.5 {
                        0.42
                    } else {
                        1.0
                    };
                    22.0 * scale_lif * u_sr * u_sr * if is_open_shell { cation_scale } else { 1.0 }
                } else if max_z_mol == 8 {
                    0.0
                } else if is_heavy_cation {
                    0.20 * u_k
                } else if z == 3 && max_z_mol == 9 && !is_open_shell && s_poly < 0.5 {
                    0.30 * u_k
                } else {
                    1.4 * u_k * (1.0 - 0.32 * s_lp_planar)
                };
                let s_str_o = if max_z_mol == 8 && !is_open_shell && !is_heavy_cation && eta_center > 0.45 {
                    s_poly * (1.85 - cn_mol_max).max(0.0)
                } else {
                    0.0
                };
                let mut d_rad = if z == 8 {
                    0.055 * z_val * z_val * cation_scale * (1.0 - 0.56 * s_lp_planar + 72.0 * s_str_o)
                } else if z == 9 || z == 10 {
                    let scale_lif = if min_z_mol == 3 && !is_open_shell && s_poly < 0.5 {
                        0.42
                    } else {
                        1.0
                    };
                    0.025 * z_val * z_val * scale_lif * if is_open_shell { cation_scale } else { 1.0 }
                } else if matches!(z, 18 | 36 | 54 | 86) {
                    1.50 * z_val * z_val
                } else if z > 10 {
                    0.04 * z_val * z_val
                } else if z > 3 {
                    0.09 * z_val * z_val * cation_scale * (1.0 - 0.32 * s_lp_planar)
                } else if z <= 2 && (max_z_mol == 9 || max_z_mol == 10) {
                    24.0 * if is_open_shell { cation_scale } else { 1.0 }
                } else if z <= 2 && max_z_mol == 8 {
                    10.0 * cation_scale * (1.0 - 0.59 * s_lp_planar + 72.0 * s_str_o)
                } else if z <= 2 && max_z_mol == 7 {
                    1.2 * cation_scale * (1.0 - 0.32 * s_lp_planar)
                } else if is_open_shell && z <= 2 && max_z_mol == 6 && structure.total_charge.abs() < 0.5 {
                    let u_sr = (u_mol_max - 0.66).max(0.0);
                    0.58 * u_sr * u_sr
                } else if is_light_cation {
                    16.0 * s_poly
                } else {
                    0.0
                };
                if is_open_shell && max_z_mol == 7 && structure.total_charge.abs() < 0.5 {
                    let scale_no2 = 1.0 - 0.114 * s_poly;
                    d_orth *= scale_no2;
                    d_rad *= scale_no2;
                } else if (21..=29).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    let zv_ratio = (frag_max_z_val[fid] / 6.0).max(1.0);
                    if z == 1 {
                        d_rad += 0.130 * z_heavy * z_heavy;
                    } else {
                        let c_diat = if min_z_mol == 1 { 0.0116 } else { 0.0152 };
                        let c_poly = 0.255 * zv_ratio.powi(3);
                        let c_smooth = c_diat + (c_poly - c_diat) * s_poly;
                        d_rad += c_smooth * z_heavy * z_heavy;
                    }
                } else if is_open_shell && (48..57).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    let q_pos = structure.total_charge.clamp(0.0, 1.0);
                    let c_4d = 0.000160 + 0.000345 * q_pos;
                    d_rad += c_4d * z_heavy * z_heavy;
                } else if (57..=71).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    d_rad += 0.055 * z_heavy * z_heavy;
                }
                let mut d_tot = d_orth + d_rad;
                if n_frags > 1 && radial_scales.len() == 1 {
                    let u_vn = u_vn_frag[fid];
                    let u_ee = u_ee_frag[fid];
                    // Continuous intermolecular polarization/Pauli scaling parameterized by
                    // the fragment's coordination covalent radius r_cov (in Angstrom) and
                    // valence octet filling fraction theta_val = Z_val / 8:
                    let r_cov_ang = crate::xtb::qvszp_ncoord_data::COVALENT_RADII_ANGSTROM
                        [(max_z_mol - 1) as usize];
                    let theta_val = frag_max_z_val[fid] / 8.0;
                    let s_heavy = 0.5 * (1.0 + libm::erf(35.0 * (r_cov_ang - 0.86)));
                    let s_2p = 0.5 * (1.0 + libm::erf(35.0 * (r_cov_ang - 0.55))) * (1.0 - s_heavy);
                    let g_oct = (-600.0 * (theta_val - 1.0).powi(2)).exp();
                    let g_sp3 = (-600.0 * (theta_val - 0.500).powi(2)).exp();
                    let g_lp2 = (-600.0 * (theta_val - 0.750).powi(2)).exp();
                    let g_lp3 = (-600.0 * (theta_val - 0.875).powi(2)).exp();
                    let c_vn = s_heavy * (0.0379 + 0.0346 * g_oct);
                    let c_ee = s_2p * (17.5 * g_sp3 + 0.935 * g_lp2 + 7.22 * g_lp3);
                    let u_thresh = 5.0e-4 * g_sp3;
                    let u_ee_eff = (u_ee - u_thresh).max(0.0);
                    let inter_scale = (1.0 + c_vn * u_vn - c_ee * u_ee_eff).max(0.1);
                    d_tot *= inter_scale;
                }
                if d_tot > 1e-12 {
                    let v = v_loc.column(k);
                    for i in 0..n {
                        for j in 0..n {
                            hcore[[i, j]] += d_tot * v[i] * v[j];
                        }
                    }
                }
            }
        }
        let external = Array2::from_shape_fn((n, n_ext), |(i, j)| q_mat[(i, j)]);
        let enlarged_basis = crate::basis::BasisSet::from_atom_cgtos(raw_structure, atom_cgtos)?;
        let n_mo = sph_cols.len();
        if enlarged_basis.nao() != n_mo || n_mo != n0 + n_ext {
            return Err(invalid("inconsistent spherical enlarged BasisSet dimension"));
        }
        let mut t_mat = DMatrix::<f64>::zeros(n, n_mo);
        for (col, entries) in sph_cols.iter().enumerate() {
            for &(row, weight) in entries {
                t_mat[(row, col)] = weight;
            }
        }
        let t_gram = t_mat.transpose() * &t_mat;
        let cart_to_sph_dm = t_gram
            .lu()
            .solve(&t_mat.transpose())
            .ok_or_else(|| invalid("singular spherical-to-Cartesian transform"))?;
        let hcore_mat = DMatrix::from_fn(n, n, |i, j| hcore[[i, j]]);
        let sph_s_dm = t_mat.transpose() * &s_mat * &t_mat;
        let sph_h_dm = t_mat.transpose() * &hcore_mat * &t_mat;
        let sph_to_cart = Array2::from_shape_fn((n, n_mo), |(i, j)| t_mat[(i, j)]);
        let cart_to_sph = Array2::from_shape_fn((n_mo, n), |(i, j)| cart_to_sph_dm[(i, j)]);
        let spherical_overlap =
            Array2::from_shape_fn((n_mo, n_mo), |(i, j)| 0.5 * (sph_s_dm[(i, j)] + sph_s_dm[(j, i)]));
        let spherical_hcore =
            Array2::from_shape_fn((n_mo, n_mo), |(i, j)| 0.5 * (sph_h_dm[(i, j)] + sph_h_dm[(j, i)]));
        Ok((
            shells,
            enlarged_basis,
            sph_to_cart,
            cart_to_sph,
            spherical_overlap,
            spherical_hcore,
            overlap,
            hcore,
            dipoles,
            embedding,
            external,
            ao2atom,
            valence_charges,
        ))
    }

    /// Construct the enlarged Gaussian AO basis, 1e/2e integrals, and native/external
    /// subspace embeddings for elements with $1 \le Z \le \text{max\_z}$.
    #[cfg(test)]
    pub(crate) fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
    ) -> Result<Self> {
        Self::from_native_storage(native, radial_scales, max_z, omega, true)
    }

    #[cfg(test)]
    pub(crate) fn from_native_storage(
        native: &GxtbCalculation, radial_scales: &[f64], max_z: u8,
        omega: Option<f64>, keep_eri: bool,
    ) -> Result<Self> {
        let raw_structure = native.structure();
        let structure = canonicalize_periodic_with_margin(raw_structure)?;
        let native_overlap = native.overlap()?;
        let (
            shells,
            enlarged_basis,
            sph_to_cart,
            cart_to_sph,
            spherical_overlap,
            spherical_hcore,
            overlap,
            hcore,
            dipoles,
            embedding,
            external,
            ao2atom,
            valence_charges,
        ) = Self::one_electron_from_basis(
            raw_structure,
            native.basis(),
            Some(native_overlap),
            radial_scales,
            max_z,
            omega,
        )?;
        let n = overlap.nrows();
        let nsh = shells.len();
        let lat_inv = if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let min_image_vec = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            if let Some((lat, inv)) = &lat_inv {
                let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
                let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
                let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
                let rx = fx - fx.round();
                let ry = fy - fy.round();
                let rz = fz - fz.round();
                let mut best_r2 = (dx * dx + dy * dy + dz * dz) * (1.0 - 1e-3);
                let mut best = [dx, dy, dz];
                for ix in -1..=1 {
                    for iy in -1..=1 {
                        for iz in -1..=1 {
                            let ux = rx + f64::from(ix);
                            let uy = ry + f64::from(iy);
                            let uz = rz + f64::from(iz);
                            let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                            let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                            let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                            let r2 = cx * cx + cy * cy + cz * cz;
                            if r2 < best_r2 {
                                best_r2 = r2 * (1.0 - 1e-12);
                                best = [cx, cy, cz];
                            }
                        }
                    }
                }
                best
            } else {
                [dx, dy, dz]
            }
        };

        let heavy_atoms = eri_heavy_atoms(&structure);
        let shell_heavy: Vec<bool> = shells.iter()
            .map(|sh| heavy_atoms[ao2atom[sh.ao_offset]]).collect();
        let eri_shells: Vec<ShellSpec> = if omega.is_some() {
            shells.iter().zip(&shell_heavy)
                .map(|(sh, &heavy)| condense_eri_shell(sh, heavy)).collect()
        } else {
            shells.clone()
        };
        let mut shell_pairs = Vec::with_capacity(nsh * (nsh + 1) / 2);
        let mut pair_heavy = Vec::with_capacity(nsh * (nsh + 1) / 2);
        for ish in 0..nsh {
            for jsh in 0..=ish {
                let ab_opt = if lat_inv.is_some() {
                    Some(min_image_vec(eri_shells[ish].center, eri_shells[jsh].center))
                } else {
                    None
                };
                let heavy = shell_heavy[ish] || shell_heavy[jsh];
                let bound_cutoff = if omega.is_some() { eri_primitive_cutoff(heavy) } else { 0.0 };
                shell_pairs.push(build_shell_pair(
                    &eri_shells[ish],
                    &eri_shells[jsh],
                    ish == jsh,
                    ab_opt,
                    bound_cutoff,
                ));
                pair_heavy.push(heavy);
            }
        }
        let w = omega.ok_or_else(|| invalid("range-separation parameter omega is required"))?;
        let ri = RiOperator::build(
            n,
            &eri_shells,
            &shell_heavy,
            &ao2atom,
            w,
            lat_inv.is_some(),
            &min_image_vec,
        )?;
        let (eri, eri_lr) = {
            let (full, lr) = assemble_eri_pairs_dual(n, &shell_pairs, w, &pair_heavy, keep_eri);
            (full, Some(lr))
        };

        let eri_source = if keep_eri { None } else {
            Some(std::sync::Arc::new(EriSource {
                n, pairs: shell_pairs, heavy: pair_heavy, omega: w,
            }))
        };
        Ok(Self {
            shells,
            enlarged_basis,
            sph_to_cart,
            cart_to_sph,
            spherical_overlap,
            spherical_hcore,
            overlap,
            hcore,
            dipoles,
            eri,
            eri_source,
            eri_lr,
            ri,
            embedding,
            external,
            ao2atom,
            valence_charges,
        })
    }

    /// Construct the enlarged Gaussian AO basis, 1e integrals, and range-separated
    /// RI-J / RI-K / active-space RI-CCSD(T) operators without allocating any
    /// $O(N^4)$ 4-center `eri` or `g_kernel` tensor.
    pub(crate) fn from_native_ri(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
    ) -> Result<Self> {
        Self::from_native_ri_with_external_shift(native, radial_scales, max_z, omega, true)
    }

    /// Construct the RI operators with the selected external-projector shift.
    /// The shift changes only one-electron integrals; the RI spaces are identical.
    pub(crate) fn from_native_ri_with_external_shift(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
        apply_external_shift: bool,
    ) -> Result<Self> {
        Self::from_native_ri_storage(
            native, radial_scales, max_z, omega, apply_external_shift, true,
        )
    }

    /// Build the pair experiment's full-Coulomb RI operator on exactly the
    /// Gaussian shells used by its overlap and one-electron integrals.
    /// Existing wgxtb callers retain their condensed-ERI approximation.
    pub(crate) fn from_native_ri_consistent(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
    ) -> Result<Self> {
        Self::from_native_ri_storage(
            native, radial_scales, max_z, Some(0.0), false, false,
        )
    }

    fn from_native_ri_storage(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
        apply_external_shift: bool,
        condense_eri: bool,
    ) -> Result<Self> {
        let raw_structure = native.structure();
        let structure = canonicalize_periodic_with_margin(raw_structure)?;
        let native_overlap = native.overlap()?;
        let (
            shells,
            enlarged_basis,
            sph_to_cart,
            cart_to_sph,
            spherical_overlap,
            spherical_hcore,
            overlap,
            hcore,
            dipoles,
            embedding,
            external,
            ao2atom,
            valence_charges,
        ) = Self::one_electron_from_basis_with_external_shift(
            raw_structure,
            native.basis(),
            Some(native_overlap),
            radial_scales,
            max_z,
            omega,
            apply_external_shift,
        )?;
        let n = overlap.nrows();
        let nsh = shells.len();
        let lat_inv = if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let min_image_vec = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            if let Some((lat, inv)) = &lat_inv {
                let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
                let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
                let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
                let rx = fx - fx.round();
                let ry = fy - fy.round();
                let rz = fz - fz.round();
                let mut best_r2 = (dx * dx + dy * dy + dz * dz) * (1.0 - 1e-3);
                let mut best = [dx, dy, dz];
                for ix in -1..=1 {
                    for iy in -1..=1 {
                        for iz in -1..=1 {
                            let ux = rx + f64::from(ix);
                            let uy = ry + f64::from(iy);
                            let uz = rz + f64::from(iz);
                            let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                            let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                            let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                            let r2 = cx * cx + cy * cy + cz * cz;
                            if r2 < best_r2 {
                                best_r2 = r2 * (1.0 - 1e-12);
                                best = [cx, cy, cz];
                            }
                        }
                    }
                }
                best
            } else {
                [dx, dy, dz]
            }
        };

        let heavy_atoms = eri_heavy_atoms(&structure);
        let shell_heavy: Vec<bool> = shells
            .iter()
            .map(|sh| heavy_atoms[ao2atom[sh.ao_offset]])
            .collect();
        let eri_shells: Vec<ShellSpec> = if condense_eri && omega.is_some() {
            shells
                .iter()
                .zip(&shell_heavy)
                .map(|(sh, &heavy)| condense_eri_shell(sh, heavy))
                .collect()
        } else {
            shells.clone()
        };
        let _ = nsh;
        let w = omega.ok_or_else(|| invalid("range-separation parameter omega is required"))?;
        let ri = RiOperator::build(
            n,
            &eri_shells,
            &shell_heavy,
            &ao2atom,
            w,
            lat_inv.is_some(),
            &min_image_vec,
        )?;
        Ok(Self {
            shells,
            enlarged_basis,
            sph_to_cart,
            cart_to_sph,
            spherical_overlap,
            spherical_hcore,
            overlap,
            hcore,
            dipoles,
            eri: Vec::new(),
            eri_source: None,
            eri_lr: None,
            ri,
            embedding,
            external,
            ao2atom,
            valence_charges,
        })
    }
}

pub(crate) fn aux_shell_components(l: usize) -> Vec<[usize; 3]> {
    match l {
        0 => vec![[0, 0, 0]],
        1 => vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        2 => vec![
            [2, 0, 0],
            [0, 2, 0],
            [0, 0, 2],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ],
        3 => vec![
            [3, 0, 0],
            [0, 3, 0],
            [0, 0, 3],
            [2, 1, 0],
            [2, 0, 1],
            [1, 2, 0],
            [0, 2, 1],
            [1, 0, 2],
            [0, 1, 2],
            [1, 1, 1],
        ],
        _ => unreachable!(),
    }
}

#[allow(dead_code)]
pub(crate) struct RiAtomWhitenBlock {
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub(crate) col_off: usize,
    pub(crate) d: Vec<f64>,
    pub(crate) eigenvalues: Vec<f64>,
    pub(crate) eigenvectors: nalgebra::DMatrix<f64>,
    pub(crate) kept: Vec<(usize, f64)>,
}

/// Intermediate state of the two-stage RI metric whitening: block-diagonal atomic
/// orthonormalizer `t_atom`, the eigenpairs of the global metric on that space, and the
/// retained (above tolerance) eigen-indices. Shared by the energy build and its analytic derivative.
pub(crate) struct RiWhitenParts {
    #[allow(dead_code)]
    pub(crate) atom_blocks: Vec<RiAtomWhitenBlock>,
    pub(crate) t_atom: nalgebra::DMatrix<f64>,
    pub(crate) eigenvalues: Vec<f64>,
    pub(crate) eigenvectors: nalgebra::DMatrix<f64>,
    pub(crate) kept: Vec<(usize, f64)>,
}

pub(crate) fn robust_symmetric_eigen(
    m: &nalgebra::DMatrix<f64>,
) -> (nalgebra::DVector<f64>, nalgebra::DMatrix<f64>) {
    let n = m.nrows();
    let eig = nalgebra::SymmetricEigen::new(m.clone());
    if n <= 1 {
        return (eig.eigenvalues, eig.eigenvectors);
    }
    let mut u = eig.eigenvectors;
    for _ in 0..2 {
        for j in 0..n {
            for i in 0..j {
                let dot = u.column(i).dot(&u.column(j));
                if dot != 0.0 {
                    let col_i = u.column(i).into_owned();
                    let mut col_j = u.column_mut(j);
                    col_j.axpy(-dot, &col_i, 1.0);
                }
            }
            let norm = u.column(j).norm();
            if norm > 0.0 {
                u.column_mut(j).scale_mut(1.0 / norm);
            }
        }
    }
    let mu = m * &u;
    let mut a = u.transpose() * mu;
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    for _sweep in 0..15 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                let scale = a[(p, p)].abs().max(a[(q, q)].abs()).max(1e-30);
                if apq.abs() <= 1e-15 * scale {
                    continue;
                }
                max_off = max_off.max(apq.abs() / scale);
                let app = a[(p, p)];
                let aqq = a[(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[(p, p)] = app - t * apq;
                a[(q, q)] = aqq + t * apq;
                a[(p, q)] = 0.0;
                a[(q, p)] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[(r, p)];
                        let arq = a[(r, q)];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[(r, p)] = new_rp;
                        a[(p, r)] = new_rp;
                        a[(r, q)] = new_rq;
                        a[(q, r)] = new_rq;
                    }
                }
                for r in 0..n {
                    let urp = u[(r, p)];
                    let urq = u[(r, q)];
                    u[(r, p)] = c * urp - s * urq;
                    u[(r, q)] = s * urp + c * urq;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }
    let evals = nalgebra::DVector::from_fn(n, |i, _| a[(i, i)]);
    (evals, u)
}

pub(crate) fn whiten_ri_parts(
    v: &nalgebra::DMatrix<f64>,
    atom_ranges: &[(usize, usize)],
    stage1_tol: f64,
    stage2_tol: f64,
) -> Option<RiWhitenParts> {
    let naux_raw = v.nrows();
    if naux_raw == 0 {
        return None;
    }
    let mut d = vec![0.0_f64; naux_raw];
    for i in 0..naux_raw {
        let diag = v[(i, i)];
        if diag > 1e-16 {
            d[i] = 1.0 / diag.sqrt();
        }
    }
    // Stage 1: Exact intra-atomic orthonormalization under the atomic diagonal block of V.
    // This removes intra-atomic linear dependence locally on each atom so that distant
    // spectator atoms cannot alter any atom's retained auxiliary space.
    let mut atom_blocks: Vec<(usize, usize, nalgebra::DMatrix<f64>)> =
        Vec::with_capacity(atom_ranges.len());
    let mut atom_info: Vec<RiAtomWhitenBlock> = Vec::with_capacity(atom_ranges.len());
    let mut naux_mid = 0usize;
    for &(start, end) in atom_ranges {
        let len = end - start;
        if len == 0 {
            continue;
        }
        let mut v_atom = nalgebra::DMatrix::<f64>::zeros(len, len);
        for i in 0..len {
            let di = d[start + i];
            for j in 0..=i {
                let val = v[(start + i, start + j)] * di * d[start + j];
                v_atom[(i, j)] = val;
                v_atom[(j, i)] = val;
            }
        }
        let (eig_vals, eig_vecs) = robust_symmetric_eigen(&v_atom);
        let kept: Vec<(usize, f64)> = eig_vals
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, ev)| ev > stage1_tol)
            .collect();
        if kept.is_empty() {
            continue;
        }
        let mut t_block = nalgebra::DMatrix::<f64>::zeros(len, kept.len());
        for (col, &(k, ev)) in kept.iter().enumerate() {
            let inv_sqrt = 1.0 / ev.sqrt();
            for row in 0..len {
                t_block[(row, col)] = d[start + row] * eig_vecs[(row, k)] * inv_sqrt;
            }
        }
        let col_off = naux_mid;
        naux_mid += kept.len();
        atom_info.push(RiAtomWhitenBlock {
            start,
            len,
            col_off,
            d: d[start..end].to_vec(),
            eigenvalues: eig_vals.iter().copied().collect(),
            eigenvectors: eig_vecs,
            kept,
        });
        atom_blocks.push((start, len, t_block));
    }
    if naux_mid == 0 {
        return None;
    }
    let mut t_atom = nalgebra::DMatrix::<f64>::zeros(naux_raw, naux_mid);
    let mut col_off = 0usize;
    for (start, len, t_block) in &atom_blocks {
        let ncols = t_block.ncols();
        t_atom
            .view_mut((*start, col_off), (*len, ncols))
            .copy_from(t_block);
        col_off += ncols;
    }

    // Stage 2: Global Coulomb metric whitening on the atom-orthonormalized basis.
    let vt = v * &t_atom;
    let mut v_mid = t_atom.transpose() * vt;
    for i in 0..naux_mid {
        for j in 0..i {
            let avg = 0.5 * (v_mid[(i, j)] + v_mid[(j, i)]);
            v_mid[(i, j)] = avg;
            v_mid[(j, i)] = avg;
        }
    }
    let (eig_global_vals, eig_global_vecs) = robust_symmetric_eigen(&v_mid);
    let kept_global: Vec<(usize, f64)> = eig_global_vals
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, ev)| ev > stage2_tol)
        .collect();
    let eigenvalues: Vec<f64> = eig_global_vals.iter().copied().collect();
    Some(RiWhitenParts { atom_blocks: atom_info, t_atom, eigenvalues, eigenvectors: eig_global_vecs, kept: kept_global })
}

fn whiten_ri_metric(
    v: &nalgebra::DMatrix<f64>,
    atom_ranges: &[(usize, usize)],
    stage1_tol: f64,
    stage2_tol: f64,
) -> Array2<f64> {
    let naux_raw = v.nrows();
    let Some(parts) = whiten_ri_parts(v, atom_ranges, stage1_tol, stage2_tol) else {
        return Array2::zeros((naux_raw, 0));
    };
    let RiWhitenParts { t_atom, eigenvectors, kept: kept_global, .. } = parts;
    let naux_mid = t_atom.ncols();
    let eig_global_vectors = eigenvectors;
    let naux_eff = kept_global.len();
    if naux_eff == 0 {
        return Array2::zeros((naux_raw, 0));
    }
    let mut w_mid = nalgebra::DMatrix::<f64>::zeros(naux_mid, naux_eff);
    for (col, &(k, ev)) in kept_global.iter().enumerate() {
        let inv_sqrt = 1.0 / ev.sqrt();
        for row in 0..naux_mid {
            w_mid[(row, col)] = eig_global_vectors[(row, k)] * inv_sqrt;
        }
    }
    let w_combined = &t_atom * w_mid;
    let mut out = Array2::<f64>::zeros((naux_raw, naux_eff));
    for r in 0..naux_raw {
        for c in 0..naux_eff {
            out[[r, c]] = w_combined[(r, c)];
        }
    }
    out
}

/// Condensed ERI shells and per-shell heavy-system flags exactly as the RI build consumes them
/// (`omega = Some(..)` branch): the shells whose 3-center and 2-center integrals define the energy.
#[allow(dead_code)]
pub(crate) fn ri_eri_shells(
    structure: &mctc::Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
) -> Result<(Vec<ShellSpec>, Vec<bool>)> {
    let structure = canonicalize_periodic_with_margin(structure)?;
    let heavy_atoms = eri_heavy_atoms(&structure);
    let shell_heavy: Vec<bool> = shells.iter().map(|sh| heavy_atoms[ao2atom[sh.ao_offset]]).collect();
    let eri_shells = shells.iter().zip(&shell_heavy).map(|(sh, &h)| condense_eri_shell(sh, h)).collect();
    Ok((eri_shells, shell_heavy))
}

/// Raw (pre-whitening) density-fitting auxiliary shells derived from the ERI orbital shells.
/// The construction depends on exponents/contractions only, never on shell centers beyond the
/// atom each shell sits on, so it is frozen under nuclear displacement at fixed exponents.
pub(crate) struct RiAuxLayout {
    pub(crate) shells: Vec<ShellSpec>,
    pub(crate) atom_of_shell: Vec<usize>,
    pub(crate) atom_ranges: Vec<(usize, usize)>,
    pub(crate) naux_raw: usize,
}

pub(crate) fn build_ri_aux_layout(eri_shells: &[ShellSpec], ao2atom: &[usize]) -> RiAuxLayout {
    let natoms = ao2atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut aux_shells: Vec<ShellSpec> = Vec::new();
    let mut atom_ranges: Vec<(usize, usize)> = Vec::with_capacity(natoms);
    let mut aux_atom: Vec<usize> = Vec::new();
    let mut naux_raw = 0usize;

    for atom in 0..natoms {
        let atom_sh: Vec<usize> = (0..eri_shells.len())
            .filter(|&ish| ao2atom[eri_shells[ish].ao_offset] == atom)
            .collect();
        if atom_sh.is_empty() {
            continue;
        }
        let center = eri_shells[atom_sh[0]].center;
        let ao_start = naux_raw;
        let atom_sh_start = aux_shells.len();
        let mut min_exp = f64::INFINITY;
        let mut max_l = 0usize;
        for &ish in &atom_sh {
            max_l = max_l.max(eri_shells[ish].l);
            for &e in &eri_shells[ish].exponents {
                if e > 0.0 && e < min_exp {
                    min_exp = e;
                }
            }
        }

        let try_push_aux = |aux_shells: &mut Vec<ShellSpec>,
                            naux_raw: &mut usize,
                            l_aux: usize,
                            exps: Vec<f64>,
                            norm_coeffs: Vec<f64>| {
            let duplicate = aux_shells[atom_sh_start..].iter().any(|existing| {
                existing.l == l_aux
                    && shell_cross_overlap(
                        l_aux,
                        &existing.exponents,
                        &existing.coefficients,
                        &exps,
                        &norm_coeffs,
                    )
                    .abs()
                        > 0.88
            });
            if !duplicate {
                let comps = aux_shell_components(l_aux);
                let ncomp = comps.len();
                aux_shells.push(ShellSpec {
                    center,
                    l: l_aux,
                    ao_offset: *naux_raw,
                    components: comps,
                    exponents: exps,
                    coefficients: norm_coeffs,
                });
                *naux_raw += ncomp;
            }
        };

        // 1. Exact one-center shell-pair product auxiliary shells on `atom`.
        for ia in 0..atom_sh.len() {
            let sh_a = &eri_shells[atom_sh[ia]];
            for ib in 0..=ia {
                let sh_b = &eri_shells[atom_sh[ib]];
                let mut pairs = Vec::with_capacity(sh_a.exponents.len() * sh_b.exponents.len());
                for (&ea, &ca) in sh_a.exponents.iter().zip(&sh_a.coefficients) {
                    for (&eb, &cb) in sh_b.exponents.iter().zip(&sh_b.coefficients) {
                        let c = ca * cb;
                        if c.abs() > 1e-12 {
                            pairs.push((ea + eb, c));
                        }
                    }
                }
                if pairs.is_empty() {
                    continue;
                }
                pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut exps: Vec<f64> = Vec::with_capacity(pairs.len());
                let mut coeffs: Vec<f64> = Vec::with_capacity(pairs.len());
                for (e, c) in pairs {
                    if let Some(&last_e) = exps.last() {
                        if ((e - last_e) / e.max(1e-12)).abs() < 1e-4 {
                            *coeffs.last_mut().unwrap() += c;
                            continue;
                        }
                    }
                    exps.push(e);
                    coeffs.push(c);
                }
                let l_sum = sh_a.l + sh_b.l;
                let target_ls: &[usize] = match l_sum {
                    0 => &[0],
                    1 => &[1],
                    2 => &[2],
                    3 => &[3],
                    _ => {
                        if l_sum % 2 == 0 {
                            &[0, 2]
                        } else {
                            &[1, 3]
                        }
                    }
                };
                for &l_aux in target_ls {
                    if max_l <= 1 && ia != ib && l_aux >= 2 {
                        continue;
                    }
                    if max_l <= 2 && l_aux >= 3 {
                        continue;
                    }
                    let s_self = shell_self_overlap(l_aux, &exps, &coeffs);
                    if s_self <= 1e-24 || !s_self.is_finite() {
                        continue;
                    }
                    let inv_norm = 1.0 / s_self.sqrt();
                    let norm_coeffs: Vec<f64> =
                        coeffs.iter().map(|&c| c * inv_norm).collect();
                    try_push_aux(
                        &mut aux_shells,
                        &mut naux_raw,
                        l_aux,
                        exps.clone(),
                        norm_coeffs,
                    );
                }
            }
        }

        // 2. Uncontracted valence even-tempered auxiliary shells for smooth 2-center bond fitting.
        if min_exp.is_finite() && min_exp > 0.0 {
            for &mult in &[1.3, 3.0, 7.0] {
                let e = min_exp * mult;
                let s = shell_self_overlap(0, &[e], &[1.0]);
                if s > 0.0 {
                    try_push_aux(
                        &mut aux_shells,
                        &mut naux_raw,
                        0,
                        vec![e],
                        vec![1.0 / s.sqrt()],
                    );
                }
            }
            for &mult in &[1.5, 3.8] {
                let e = min_exp * mult;
                let s = shell_self_overlap(1, &[e], &[1.0]);
                if s > 0.0 {
                    try_push_aux(
                        &mut aux_shells,
                        &mut naux_raw,
                        1,
                        vec![e],
                        vec![1.0 / s.sqrt()],
                    );
                }
            }
            if max_l >= 2 {
                let e = min_exp * 2.0;
                let s = shell_self_overlap(2, &[e], &[1.0]);
                if s > 0.0 {
                    try_push_aux(
                        &mut aux_shells,
                        &mut naux_raw,
                        2,
                        vec![e],
                        vec![1.0 / s.sqrt()],
                    );
                }
            }
        }

        if naux_raw > ao_start {
            atom_ranges.push((ao_start, naux_raw));
        }
        aux_atom.resize(aux_shells.len(), atom);
    }

    RiAuxLayout { shells: aux_shells, atom_of_shell: aux_atom, atom_ranges, naux_raw }
}

impl RiOperator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        n: usize,
        eri_shells: &[ShellSpec],
        shell_heavy: &[bool],
        ao2atom: &[usize],
        omega: f64,
        is_periodic: bool,
        min_image_vec: &(impl Fn([f64; 3], [f64; 3]) -> [f64; 3] + Sync),
    ) -> Result<Self> {
        let RiAuxLayout { shells: aux_shells, atom_ranges, naux_raw, .. } =
            build_ri_aux_layout(eri_shells, ao2atom);
        let naux_sh = aux_shells.len();
        let aux_unit_pairs: Vec<ShellPairData> = aux_shells
            .iter()
            .map(|sh| {
                let unit_s = ShellSpec {
                    center: sh.center,
                    l: 0,
                    ao_offset: 0,
                    components: vec![[0, 0, 0]],
                    exponents: vec![0.0],
                    coefficients: vec![1.0],
                };
                build_shell_pair(sh, &unit_s, false, None, 0.0)
            })
            .collect();

        // Evaluate 2-center auxiliary Coulomb metrics V_full and V_lr without keeping
        // two dense `(naux_raw, naux_raw)` matrices alive simultaneously.
        let mut v_mat = nalgebra::DMatrix::<f64>::zeros(naux_raw, naux_raw);
        let mut v_lr_packed = vec![0.0_f64; naux_raw * (naux_raw + 1) / 2];
        {
            let mut scratch = EriDualScratch::new();
            let mut buf_f = [0.0_f64; 100];
            let mut buf_l = [0.0_f64; 100];
            for psh in 0..naux_sh {
                let pair_p = &aux_unit_pairs[psh];
                let off_p = aux_shells[psh].ao_offset;
                let np = pair_p.ao_pairs.len();
                for qsh in 0..=psh {
                    let pair_q = &aux_unit_pairs[qsh];
                    let off_q = aux_shells[qsh].ao_offset;
                    let nq = pair_q.ao_pairs.len();
                    let bf = &mut buf_f[..np * nq];
                    let bl = &mut buf_l[..np * nq];
                    eval_quartet_eri_dual(pair_p, pair_q, omega, &mut scratch, bf, bl);
                    for ip in 0..np {
                        let row = off_p + ip;
                        let row_base = row * (row + 1) / 2;
                        let max_iq = if psh == qsh { ip } else { nq - 1 };
                        for iq in 0..=max_iq {
                            let col = off_q + iq;
                            let vf = bf[ip * nq + iq];
                            let vl = bl[ip * nq + iq];
                            v_mat[(row, col)] = vf;
                            v_mat[(col, row)] = vf;
                            let (hi, lo) = if row >= col { (row, col) } else { (col, row) };
                            let _ = row_base;
                            v_lr_packed[hi * (hi + 1) / 2 + lo] = vl;
                        }
                    }
                }
            }
        }

        let w_full = whiten_ri_metric(&v_mat, &atom_ranges, 5e-4, 1e-4);
        for row in 0..naux_raw {
            let row_base = row * (row + 1) / 2;
            for col in 0..=row {
                let vl = v_lr_packed[row_base + col];
                v_mat[(row, col)] = vl;
                v_mat[(col, row)] = vl;
            }
        }
        drop(v_lr_packed);
        let w_lr = whiten_ri_metric(&v_mat, &atom_ranges, 2e-3, 5e-4);
        drop(v_mat);
        let naux_full = w_full.ncols();
        let naux_lr = w_lr.ncols();

        let make_pair = |ish: usize, jsh: usize| -> ShellPairData {
            let ab = if is_periodic {
                min_image_vec(eri_shells[ish].center, eri_shells[jsh].center)
            } else {
                [
                    eri_shells[ish].center[0] - eri_shells[jsh].center[0],
                    eri_shells[ish].center[1] - eri_shells[jsh].center[1],
                    eri_shells[ish].center[2] - eri_shells[jsh].center[2],
                ]
            };
            let ab_opt = if is_periodic { Some(ab) } else { None };
            let heavy = shell_heavy[ish] || shell_heavy[jsh];
            let bound_cutoff = eri_primitive_cutoff(heavy);
            build_shell_pair(
                &eri_shells[ish],
                &eri_shells[jsh],
                ish == jsh,
                ab_opt,
                bound_cutoff,
            )
        };

        // Collect significant AO pairs on the fly without retaining a 100 MB Vec<ShellPairData>.
        let nsh = eri_shells.len();
        let mut sig_pairs: Vec<RiAoPair> = Vec::new();
        let mut pair_to_sig = vec![u32::MAX; n * (n + 1) / 2];
        let mut sig_sp_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut max_n_ab = 1usize;
        for ish in 0..nsh {
            for jsh in 0..=ish {
                let pair_ij = make_pair(ish, jsh);
                if pair_ij.primitives.is_empty() {
                    continue;
                }
                let n_ab = pair_ij.ao_pairs.len();
                max_n_ab = max_n_ab.max(n_ab);
                for &(a, b) in &pair_ij.ao_pairs {
                    let (mu, nu) = if a >= b { (a, b) } else { (b, a) };
                    let packed_idx = (mu * (mu + 1) / 2 + nu) as u32;
                    let s_idx = sig_pairs.len() as u32;
                    pair_to_sig[packed_idx as usize] = s_idx;
                    sig_pairs.push(RiAoPair {
                        mu: mu as u16,
                        nu: nu as u16,
                        packed_idx,
                        sym: if mu == nu { 1.0 } else { 2.0 },
                    });
                }
                sig_sp_list.push((ish, jsh, n_ab));
            }
        }
        let n_sig = sig_pairs.len();
        let mut b_full = vec![0.0_f32; n_sig * naux_full];
        let mut b_lr = vec![0.0_f32; n_sig * naux_lr];

        // Evaluate 3-center integrals shell-pair by shell-pair and immediately whiten
        // into `b_full` and `b_lr` so no global `(n_sig, naux_raw)` buffer is ever allocated.
        struct SpChunk<'a> {
            ish: usize,
            jsh: usize,
            n_ab: usize,
            bf_dst: &'a mut [f32],
            bl_dst: &'a mut [f32],
        }
        let mut chunks: Vec<SpChunk<'_>> = Vec::with_capacity(sig_sp_list.len());
        let mut bf_rem = b_full.as_mut_slice();
        let mut bl_rem = b_lr.as_mut_slice();
        for &(ish, jsh, n_ab) in &sig_sp_list {
            let (bf_head, bf_tail) = bf_rem.split_at_mut(n_ab * naux_full);
            let (bl_head, bl_tail) = bl_rem.split_at_mut(n_ab * naux_lr);
            bf_rem = bf_tail;
            bl_rem = bl_tail;
            chunks.push(SpChunk {
                ish,
                jsh,
                n_ab,
                bf_dst: bf_head,
                bl_dst: bl_head,
            });
        }

        let eval_chunk = |chunk: SpChunk<'_>,
                          scratch: &mut EriDualScratch,
                          raw_f: &mut Array2<f64>,
                          raw_l: &mut Array2<f64>,
                          out_f: &mut Array2<f64>,
                          out_l: &mut Array2<f64>| {
            let pair_ij = make_pair(chunk.ish, chunk.jsh);
            let n_ab = chunk.n_ab;
            let mut rf_view = raw_f.slice_mut(ndarray::s![..n_ab, ..]);
            let mut rl_view = raw_l.slice_mut(ndarray::s![..n_ab, ..]);
            rf_view.fill(0.0);
            rl_view.fill(0.0);
            let mut buf_f = [0.0_f64; 1000];
            let mut buf_l = [0.0_f64; 1000];
            for psh in 0..naux_sh {
                let pair_p = &aux_unit_pairs[psh];
                let off_p = aux_shells[psh].ao_offset;
                let np = pair_p.ao_pairs.len();
                let bf = &mut buf_f[..n_ab * np];
                let bl = &mut buf_l[..n_ab * np];
                eval_quartet_eri_dual(&pair_ij, pair_p, omega, scratch, bf, bl);
                for m in 0..n_ab {
                    let src_off = m * np;
                    for ip in 0..np {
                        rf_view[[m, off_p + ip]] = bf[src_off + ip];
                        rl_view[[m, off_p + ip]] = bl[src_off + ip];
                    }
                }
            }
            if naux_full > 0 {
                let mut of_view = out_f.slice_mut(ndarray::s![..n_ab, ..]);
                ndarray::linalg::general_mat_mul(
                    1.0,
                    &rf_view.view(),
                    &w_full.view(),
                    0.0,
                    &mut of_view,
                );
                for m in 0..n_ab {
                    let dst_row = &mut chunk.bf_dst[m * naux_full..(m + 1) * naux_full];
                    for q in 0..naux_full {
                        dst_row[q] = of_view[[m, q]] as f32;
                    }
                }
            }
            if naux_lr > 0 {
                let mut ol_view = out_l.slice_mut(ndarray::s![..n_ab, ..]);
                ndarray::linalg::general_mat_mul(
                    1.0,
                    &rl_view.view(),
                    &w_lr.view(),
                    0.0,
                    &mut ol_view,
                );
                for m in 0..n_ab {
                    let dst_row = &mut chunk.bl_dst[m * naux_lr..(m + 1) * naux_lr];
                    for q in 0..naux_lr {
                        dst_row[q] = ol_view[[m, q]] as f32;
                    }
                }
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|k| k.get())
            .unwrap_or(1)
            .min(4);
        if chunks.len() >= 8 && n_threads > 1 {
            let queue = std::sync::Mutex::new(chunks);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        let mut scratch = EriDualScratch::new();
                        let mut raw_f = Array2::<f64>::zeros((max_n_ab, naux_raw));
                        let mut raw_l = Array2::<f64>::zeros((max_n_ab, naux_raw));
                        let mut out_f = Array2::<f64>::zeros((max_n_ab, naux_full));
                        let mut out_l = Array2::<f64>::zeros((max_n_ab, naux_lr));
                        loop {
                            let item = queue.lock().unwrap().pop();
                            let Some(chunk) = item else {
                                break;
                            };
                            eval_chunk(
                                chunk,
                                &mut scratch,
                                &mut raw_f,
                                &mut raw_l,
                                &mut out_f,
                                &mut out_l,
                            );
                        }
                    });
                }
            });
        } else {
            let mut scratch = EriDualScratch::new();
            let mut raw_f = Array2::<f64>::zeros((max_n_ab, naux_raw));
            let mut raw_l = Array2::<f64>::zeros((max_n_ab, naux_raw));
            let mut out_f = Array2::<f64>::zeros((max_n_ab, naux_full));
            let mut out_l = Array2::<f64>::zeros((max_n_ab, naux_lr));
            for chunk in chunks {
                eval_chunk(
                    chunk,
                    &mut scratch,
                    &mut raw_f,
                    &mut raw_l,
                    &mut out_f,
                    &mut out_l,
                );
            }
        }

        Ok(Self {
            n,
            naux_full,
            naux_lr,
            sig_pairs,
            pair_to_sig,
            b_full,
            b_lr,
        })
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.b_full.is_empty()
    }

    fn accumulate_ri_j(&self, p: &Array2<f64>, fock: &mut Array2<f64>) {
        let n_sig = self.sig_pairs.len();
        let naux = self.naux_full;
        if n_sig == 0 || naux == 0 {
            return;
        }
        let mut v_aux = vec![0.0_f64; naux];
        for (s, pair) in self.sig_pairs.iter().enumerate() {
            let mu = pair.mu as usize;
            let nu = pair.nu as usize;
            let p_s = p[[mu, nu]] * f64::from(pair.sym);
            if p_s == 0.0 {
                continue;
            }
            let b_row = &self.b_full[s * naux..(s + 1) * naux];
            for a in 0..naux {
                v_aux[a] += f64::from(b_row[a]) * p_s;
            }
        }
        for (s, pair) in self.sig_pairs.iter().enumerate() {
            let mu = pair.mu as usize;
            let nu = pair.nu as usize;
            let b_row = &self.b_full[s * naux..(s + 1) * naux];
            let mut val = 0.0_f64;
            for a in 0..naux {
                val += f64::from(b_row[a]) * v_aux[a];
            }
            fock[[mu, nu]] += val;
            if mu != nu {
                fock[[nu, mu]] += val;
            }
        }
    }

    fn accumulate_ri_k(
        &self,
        b_mat: &[f32],
        naux: usize,
        c_occ: &nalgebra::DMatrix<f64>,
        scale: f64,
        fock: &mut Array2<f64>,
    ) {
        let n = self.n;
        let nocc = c_occ.ncols();
        let n_sig = self.sig_pairs.len();
        if n == 0 || nocc == 0 || naux == 0 || n_sig == 0 || scale == 0.0 {
            return;
        }
        // The packed route wins in the measured dense, many-occupied regime.
        // Retain the sparse loop when packing would multiply too many zeros.
        if nocc >= 64 && 4 * n_sig >= n * n {
            ri_exchange::accumulate_ri_k_packed(
                n, &self.sig_pairs, b_mat, naux, c_occ, scale, fock,
            );
            return;
        }
        let mut c_row = vec![0.0_f64; n * nocc];
        let c_slice = c_occ.as_slice();
        for i in 0..nocc {
            for mu in 0..n {
                c_row[mu * nocc + i] = c_slice[i * n + mu];
            }
        }
        const AUX_TILE: usize = 64;
        let max_cols = nocc * AUX_TILE.min(naux);
        let mut x_tile = vec![0.0_f64; n * max_cols];
        let mut k_tile = Array2::<f64>::zeros((n, n));
        let mut b_f64 = [0.0_f64; AUX_TILE];

        for a0 in (0..naux).step_by(AUX_TILE) {
            let alen = (a0 + AUX_TILE).min(naux) - a0;
            let ncols = nocc * alen;
            let x_slice = &mut x_tile[..n * ncols];
            x_slice.fill(0.0);
            for (s, pair) in self.sig_pairs.iter().enumerate() {
                let mu = pair.mu as usize;
                let nu = pair.nu as usize;
                let b_row = &b_mat[s * naux + a0..s * naux + a0 + alen];
                for q in 0..alen {
                    b_f64[q] = f64::from(b_row[q]);
                }
                let b_slice = &b_f64[..alen];
                let c_nu = &c_row[nu * nocc..(nu + 1) * nocc];
                let x_mu = &mut x_slice[mu * ncols..(mu + 1) * ncols];
                for i in 0..nocc {
                    let ci = c_nu[i];
                    if ci != 0.0 {
                        let dst = &mut x_mu[i * alen..(i + 1) * alen];
                        for q in 0..alen {
                            dst[q] += ci * b_slice[q];
                        }
                    }
                }
                if mu != nu {
                    let c_mu = &c_row[mu * nocc..(mu + 1) * nocc];
                    let x_nu = &mut x_slice[nu * ncols..(nu + 1) * ncols];
                    for i in 0..nocc {
                        let ci = c_mu[i];
                        if ci != 0.0 {
                            let dst = &mut x_nu[i * alen..(i + 1) * alen];
                            for q in 0..alen {
                                dst[q] += ci * b_slice[q];
                            }
                        }
                    }
                }
            }
            let x_view =
                ndarray::ArrayView2::from_shape((n, ncols), x_slice).expect("valid x_tile shape");
            let beta = if a0 == 0 { 0.0_f64 } else { 1.0_f64 };
            ndarray::linalg::general_mat_mul(1.0_f64, &x_view, &x_view.t(), beta, &mut k_tile);
        }

        for mu in 0..n {
            for nu in 0..=mu {
                let val = scale * k_tile[[mu, nu]];
                fock[[mu, nu]] += val;
                if mu != nu {
                    fock[[nu, mu]] += val;
                }
            }
        }
    }

    fn accumulate_ri_k_tangent(
        &self,
        b_mat: &[f32],
        naux: usize,
        c_occ: &nalgebra::DMatrix<f64>,
        dot_c: &nalgebra::DMatrix<f64>,
        scale: f64,
        fock: &mut Array2<f64>,
    ) {
        let n = self.n;
        let nocc = c_occ.ncols();
        let n_sig = self.sig_pairs.len();
        if n == 0 || nocc == 0 || dot_c.ncols() != nocc || naux == 0 || n_sig == 0 || scale == 0.0 {
            return;
        }
        let mut c_row = vec![0.0_f64; n * nocc];
        let mut dc_row = vec![0.0_f64; n * nocc];
        let c_slice = c_occ.as_slice();
        let dc_slice = dot_c.as_slice();
        for i in 0..nocc {
            for mu in 0..n {
                c_row[mu * nocc + i] = c_slice[i * n + mu];
                dc_row[mu * nocc + i] = dc_slice[i * n + mu];
            }
        }
        const AUX_TILE: usize = 64;
        let max_cols = nocc * AUX_TILE.min(naux);
        let mut x_tile = vec![0.0_f64; n * max_cols];
        let mut dx_tile = vec![0.0_f64; n * max_cols];
        let mut k_tile = Array2::<f64>::zeros((n, n));
        let mut b_f64 = [0.0_f64; AUX_TILE];

        for a0 in (0..naux).step_by(AUX_TILE) {
            let alen = (a0 + AUX_TILE).min(naux) - a0;
            let ncols = nocc * alen;
            let x_slice = &mut x_tile[..n * ncols];
            let dx_slice = &mut dx_tile[..n * ncols];
            x_slice.fill(0.0);
            dx_slice.fill(0.0);
            for (s, pair) in self.sig_pairs.iter().enumerate() {
                let mu = pair.mu as usize;
                let nu = pair.nu as usize;
                let b_row = &b_mat[s * naux + a0..s * naux + a0 + alen];
                for q in 0..alen {
                    b_f64[q] = f64::from(b_row[q]);
                }
                let b_slice = &b_f64[..alen];
                {
                    let c_nu = &c_row[nu * nocc..(nu + 1) * nocc];
                    let dc_nu = &dc_row[nu * nocc..(nu + 1) * nocc];
                    let x_mu = &mut x_slice[mu * ncols..(mu + 1) * ncols];
                    let dx_mu = &mut dx_slice[mu * ncols..(mu + 1) * ncols];
                    for i in 0..nocc {
                        let ci = c_nu[i];
                        let dci = dc_nu[i];
                        let dst = &mut x_mu[i * alen..(i + 1) * alen];
                        let ddst = &mut dx_mu[i * alen..(i + 1) * alen];
                        for q in 0..alen {
                            let bq = b_slice[q];
                            dst[q] += ci * bq;
                            ddst[q] += dci * bq;
                        }
                    }
                }
                if mu != nu {
                    let c_mu = &c_row[mu * nocc..(mu + 1) * nocc];
                    let dc_mu = &dc_row[mu * nocc..(mu + 1) * nocc];
                    let x_nu = &mut x_slice[nu * ncols..(nu + 1) * ncols];
                    let dx_nu = &mut dx_slice[nu * ncols..(nu + 1) * ncols];
                    for i in 0..nocc {
                        let ci = c_mu[i];
                        let dci = dc_mu[i];
                        let dst = &mut x_nu[i * alen..(i + 1) * alen];
                        let ddst = &mut dx_nu[i * alen..(i + 1) * alen];
                        for q in 0..alen {
                            let bq = b_slice[q];
                            dst[q] += ci * bq;
                            ddst[q] += dci * bq;
                        }
                    }
                }
            }
            let x_view =
                ndarray::ArrayView2::from_shape((n, ncols), x_slice).expect("valid x_tile shape");
            let dx_view =
                ndarray::ArrayView2::from_shape((n, ncols), dx_slice).expect("valid dx_tile shape");
            let beta = if a0 == 0 { 0.0_f64 } else { 1.0_f64 };
            ndarray::linalg::general_mat_mul(1.0_f64, &x_view, &dx_view.t(), beta, &mut k_tile);
        }

        for mu in 0..n {
            for nu in 0..=mu {
                let val = scale * (k_tile[[mu, nu]] + k_tile[[nu, mu]]);
                fock[[mu, nu]] += val;
                if mu != nu {
                    fock[[nu, mu]] += val;
                }
            }
        }
    }

    /// Evaluate the closed-shell tangent 2e Fock matrix $\dot{F}_{1e2e} = J(\dot{P}) - \frac{1}{2} K(\dot{P})$
    /// directly from $(C_{\text{occ}}, \dot{C}_{\text{occ}})$ and $\dot{P} = 2(C_{\text{occ}} \dot{C}_{\text{occ}}^T + \dot{C}_{\text{occ}} C_{\text{occ}}^T)$
    /// without any $O(N_{\text{AO}}^3)$ dense eigendecomposition.
    pub(crate) fn fock_1e2e_tangent_from_occ(
        &self,
        c_occ: &nalgebra::DMatrix<f64>,
        dot_c: &nalgebra::DMatrix<f64>,
        dot_p: &Array2<f64>,
    ) -> Array2<f64> {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let mut fock = Array2::<f64>::zeros((self.n, self.n));
        self.accumulate_ri_j(dot_p, &mut fock);
        self.accumulate_ri_k_tangent(&self.b_full, self.naux_full, c_occ, dot_c, -c_sr, &mut fock);
        self.accumulate_ri_k_tangent(&self.b_lr, self.naux_lr, c_occ, dot_c, -c_lr_diff, &mut fock);
        fock
    }

    /// Evaluate the spin-polarized tangent 2e Fock matrices $[\dot{F}_\alpha, \dot{F}_\beta]$
    /// directly from $(C_{\text{occ},\sigma}, \dot{C}_{\text{occ},\sigma})$ and $\dot{P}_\sigma = C_{\text{occ},\sigma}\dot{C}_{\text{occ},\sigma}^T + \dot{C}_{\text{occ},\sigma} C_{\text{occ},\sigma}^T$.
    pub(crate) fn fock_1e2e_polarized_tangent_from_occ(
        &self,
        c_occ: &[nalgebra::DMatrix<f64>; 2],
        dot_c: &[nalgebra::DMatrix<f64>; 2],
        dot_p: &[Array2<f64>; 2],
    ) -> [Array2<f64>; 2] {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let p_tot = &dot_p[0] + &dot_p[1];
        let mut f_j = Array2::<f64>::zeros((self.n, self.n));
        self.accumulate_ri_j(&p_tot, &mut f_j);
        let mut f_a = f_j.clone();
        let mut f_b = f_j;
        self.accumulate_ri_k_tangent(&self.b_full, self.naux_full, &c_occ[0], &dot_c[0], -c_sr, &mut f_a);
        self.accumulate_ri_k_tangent(&self.b_lr, self.naux_lr, &c_occ[0], &dot_c[0], -c_lr_diff, &mut f_a);
        self.accumulate_ri_k_tangent(&self.b_full, self.naux_full, &c_occ[1], &dot_c[1], -c_sr, &mut f_b);
        self.accumulate_ri_k_tangent(&self.b_lr, self.naux_lr, &c_occ[1], &dot_c[1], -c_lr_diff, &mut f_b);
        [f_a, f_b]
    }

    /// Evaluate the closed-shell 2e Fock matrix from a pre-factored signed density
    /// $\frac{1}{2} P = C_{\text{pos}} C_{\text{pos}}^T - C_{\text{neg}} C_{\text{neg}}^T$ without eigendecomposition.
    pub(crate) fn fock_1e2e_from_signed_factors(
        &self,
        p: &Array2<f64>,
        c_pos: &nalgebra::DMatrix<f64>,
        c_neg: &nalgebra::DMatrix<f64>,
    ) -> Array2<f64> {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let mut fock = Array2::<f64>::zeros((self.n, self.n));
        self.accumulate_ri_j(p, &mut fock);
        if c_pos.ncols() > 0 {
            self.accumulate_ri_k(&self.b_full, self.naux_full, c_pos, -c_sr, &mut fock);
            self.accumulate_ri_k(&self.b_lr, self.naux_lr, c_pos, -c_lr_diff, &mut fock);
        }
        if c_neg.ncols() > 0 {
            self.accumulate_ri_k(&self.b_full, self.naux_full, c_neg, c_sr, &mut fock);
            self.accumulate_ri_k(&self.b_lr, self.naux_lr, c_neg, c_lr_diff, &mut fock);
        }
        fock
    }

    /// Evaluate the spin-polarized 2e Fock matrices from pre-factored signed spin densities
    /// $P_\sigma = C_{\text{pos},\sigma} C_{\text{pos},\sigma}^T - C_{\text{neg},\sigma} C_{\text{neg},\sigma}^T$ without eigendecomposition.
    pub(crate) fn fock_1e2e_polarized_from_signed_factors(
        &self,
        p: &[Array2<f64>; 2],
        c_pos: &[nalgebra::DMatrix<f64>; 2],
        c_neg: &[nalgebra::DMatrix<f64>; 2],
    ) -> [Array2<f64>; 2] {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let p_tot = &p[0] + &p[1];
        let mut f_j = Array2::<f64>::zeros((self.n, self.n));
        self.accumulate_ri_j(&p_tot, &mut f_j);
        let mut out = [f_j.clone(), f_j];
        for spin in 0..2 {
            if c_pos[spin].ncols() > 0 {
                self.accumulate_ri_k(&self.b_full, self.naux_full, &c_pos[spin], -c_sr, &mut out[spin]);
                self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_pos[spin], -c_lr_diff, &mut out[spin]);
            }
            if c_neg[spin].ncols() > 0 {
                self.accumulate_ri_k(&self.b_full, self.naux_full, &c_neg[spin], c_sr, &mut out[spin]);
                self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_neg[spin], c_lr_diff, &mut out[spin]);
            }
        }
        out
    }

    /// Full-exchange Fock matrices for the frozen pair-completion reference.
    /// Uses one common Coulomb RI representation: F_s = h + J[P_a+P_b] - K[P_s].
    pub(crate) fn full_exchange_fock_from_spin_occ(
        &self,
        hcore: &Array2<f64>,
        occupied: &[nalgebra::DMatrix<f64>; 2],
    ) -> [Array2<f64>; 2] {
        let total = &occupied[0] * occupied[0].transpose()
            + &occupied[1] * occupied[1].transpose();
        let density = Array2::from_shape_fn((self.n, self.n), |(i, j)| total[(i, j)]);
        let mut common = hcore.clone();
        self.accumulate_ri_j(&density, &mut common);
        let mut alpha = common.clone();
        let mut beta = common;
        self.accumulate_ri_k(&self.b_full, self.naux_full, &occupied[0], -1.0, &mut alpha);
        self.accumulate_ri_k(&self.b_full, self.naux_full, &occupied[1], -1.0, &mut beta);
        [alpha, beta]
    }

    /// Evaluate the closed-shell 1e + 2e Fock matrix $F_{1e2e} = H_{\text{core}} + J - \frac{1}{2} K$
    /// directly from occupied MOs $C_{\text{occ}}$ and density matrix $P = 2 C_{\text{occ}} C_{\text{occ}}^T$.
    pub(crate) fn fock_1e2e_from_occ(
        &self,
        hcore: &Array2<f64>,
        c_occ: &nalgebra::DMatrix<f64>,
        p: &Array2<f64>,
    ) -> Array2<f64> {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let mut fock = hcore.clone();
        self.accumulate_ri_j(p, &mut fock);
        self.accumulate_ri_k(&self.b_full, self.naux_full, c_occ, -c_sr, &mut fock);
        self.accumulate_ri_k(&self.b_lr, self.naux_lr, c_occ, -c_lr_diff, &mut fock);
        fock
    }

    /// Evaluate the closed-shell 1e + 2e Fock matrix from a symmetric density matrix $P$.
    pub(crate) fn fock_1e2e_from_density(
        &self,
        hcore: &Array2<f64>,
        p: &Array2<f64>,
    ) -> Array2<f64> {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let mut fock = hcore.clone();
        self.accumulate_ri_j(p, &mut fock);
        let n = self.n;
        let mut half_p = nalgebra::DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.25 * (p[[i, j]] + p[[j, i]]);
                half_p[(i, j)] = v;
                half_p[(j, i)] = v;
            }
        }
        let eig = nalgebra::SymmetricEigen::new(half_p);
        let pos: Vec<(usize, f64)> = eig
            .eigenvalues
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, ev)| ev > 1e-12)
            .collect();
        if !pos.is_empty() {
            let mut c_pos = nalgebra::DMatrix::<f64>::zeros(n, pos.len());
            for (col, &(k, ev)) in pos.iter().enumerate() {
                let s = ev.sqrt();
                for row in 0..n {
                    c_pos[(row, col)] = eig.eigenvectors[(row, k)] * s;
                }
            }
            self.accumulate_ri_k(&self.b_full, self.naux_full, &c_pos, -c_sr, &mut fock);
            self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_pos, -c_lr_diff, &mut fock);
        }
        let neg: Vec<(usize, f64)> = eig
            .eigenvalues
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, ev)| ev < -1e-12)
            .collect();
        if !neg.is_empty() {
            let mut c_neg = nalgebra::DMatrix::<f64>::zeros(n, neg.len());
            for (col, &(k, ev)) in neg.iter().enumerate() {
                let s = (-ev).sqrt();
                for row in 0..n {
                    c_neg[(row, col)] = eig.eigenvectors[(row, k)] * s;
                }
            }
            self.accumulate_ri_k(&self.b_full, self.naux_full, &c_neg, c_sr, &mut fock);
            self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_neg, c_lr_diff, &mut fock);
        }
        fock
    }

    /// Evaluate the spin-polarized 1e + 2e Fock matrices $[F_\alpha, F_\beta]$ from occupied MOs
    /// $[C_{\text{occ},\alpha}, C_{\text{occ},\beta}]$ and spin densities $[P_\alpha, P_\beta]$.
    pub(crate) fn fock_1e2e_polarized_from_occ(
        &self,
        hcore: &Array2<f64>,
        c_occ: &[nalgebra::DMatrix<f64>; 2],
        p: &[Array2<f64>; 2],
    ) -> [Array2<f64>; 2] {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let p_tot = &p[0] + &p[1];
        let mut f_j = hcore.clone();
        self.accumulate_ri_j(&p_tot, &mut f_j);
        let mut f_a = f_j.clone();
        let mut f_b = f_j;
        self.accumulate_ri_k(&self.b_full, self.naux_full, &c_occ[0], -c_sr, &mut f_a);
        self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_occ[0], -c_lr_diff, &mut f_a);
        self.accumulate_ri_k(&self.b_full, self.naux_full, &c_occ[1], -c_sr, &mut f_b);
        self.accumulate_ri_k(&self.b_lr, self.naux_lr, &c_occ[1], -c_lr_diff, &mut f_b);
        [f_a, f_b]
    }

    /// Evaluate the spin-polarized 1e + 2e Fock matrices $[F_\alpha, F_\beta]$ from spin densities.
    pub(crate) fn fock_1e2e_polarized_from_density(
        &self,
        hcore: &Array2<f64>,
        p: &[Array2<f64>; 2],
    ) -> [Array2<f64>; 2] {
        use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
        let c_sr = WB97M_V_HF_SHORT_RANGE;
        let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
        let p_tot = &p[0] + &p[1];
        let mut f_j = hcore.clone();
        self.accumulate_ri_j(&p_tot, &mut f_j);
        let mut out = [f_j.clone(), f_j];
        let n = self.n;
        for spin in 0..2 {
            let mut p_mat = nalgebra::DMatrix::<f64>::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let v = 0.5 * (p[spin][[i, j]] + p[spin][[j, i]]);
                    p_mat[(i, j)] = v;
                    p_mat[(j, i)] = v;
                }
            }
            let eig = nalgebra::SymmetricEigen::new(p_mat);
            let pos: Vec<(usize, f64)> = eig
                .eigenvalues
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, ev)| ev > 1e-12)
                .collect();
            if !pos.is_empty() {
                let mut c_pos = nalgebra::DMatrix::<f64>::zeros(n, pos.len());
                for (col, &(k, ev)) in pos.iter().enumerate() {
                    let s = ev.sqrt();
                    for row in 0..n {
                        c_pos[(row, col)] = eig.eigenvectors[(row, k)] * s;
                    }
                }
                self.accumulate_ri_k(
                    &self.b_full,
                    self.naux_full,
                    &c_pos,
                    -c_sr,
                    &mut out[spin],
                );
                self.accumulate_ri_k(
                    &self.b_lr,
                    self.naux_lr,
                    &c_pos,
                    -c_lr_diff,
                    &mut out[spin],
                );
            }
            let neg: Vec<(usize, f64)> = eig
                .eigenvalues
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, ev)| ev < -1e-12)
                .collect();
            if !neg.is_empty() {
                let mut c_neg = nalgebra::DMatrix::<f64>::zeros(n, neg.len());
                for (col, &(k, ev)) in neg.iter().enumerate() {
                    let s = (-ev).sqrt();
                    for row in 0..n {
                        c_neg[(row, col)] = eig.eigenvectors[(row, k)] * s;
                    }
                }
                self.accumulate_ri_k(&self.b_full, self.naux_full, &c_neg, c_sr, &mut out[spin]);
                self.accumulate_ri_k(
                    &self.b_lr,
                    self.naux_lr,
                    &c_neg,
                    c_lr_diff,
                    &mut out[spin],
                );
            }
        }
        out
    }

    /// Transform only occupied--virtual RI factors, with row i*nvir+a.
    /// This avoids OO/VV factors and the four-index virtual tensor for MP2.
    pub(crate) fn project_occupied_virtual_pairs(
        &self,
        occupied: &DMatrix<f64>,
        virtuals: &DMatrix<f64>,
    ) -> Result<Array2<f64>> {
        if occupied.nrows() != self.n || virtuals.nrows() != self.n {
            return Err(invalid("occupied/virtual RI coefficient dimensions"));
        }
        let no = occupied.ncols();
        let nv = virtuals.ncols();
        let nov = no * nv;
        let na = self.naux_full;
        let mut output = Array2::zeros((nov, na));
        if nov == 0 || na == 0 || self.sig_pairs.is_empty() {
            return Ok(output);
        }
        const TILE: usize = 256;
        let capacity = TILE.min(self.sig_pairs.len());
        let mut coefficients = vec![0.0; capacity * nov];
        let mut factors = vec![0.0; capacity * na];
        for first in (0..self.sig_pairs.len()).step_by(TILE) {
            let count = (self.sig_pairs.len() - first).min(TILE);
            for (local, pair) in self.sig_pairs[first..first + count].iter().enumerate() {
                let mu = pair.mu as usize;
                let nu = pair.nu as usize;
                let row = &mut coefficients[local * nov..(local + 1) * nov];
                for (i, block) in row.chunks_exact_mut(nv).enumerate() {
                    let left = occupied[(mu, i)];
                    let right = occupied[(nu, i)];
                    if mu == nu {
                        for (a, value) in block.iter_mut().enumerate() {
                            *value = left * virtuals[(mu, a)];
                        }
                    } else {
                        for (a, value) in block.iter_mut().enumerate() {
                            *value = left * virtuals[(nu, a)] + right * virtuals[(mu, a)];
                        }
                    }
                }
                let source = &self.b_full[(first + local) * na..(first + local + 1) * na];
                for (target, value) in factors[local * na..(local + 1) * na].iter_mut().zip(source) {
                    *target = f64::from(*value);
                }
            }
            let c = ndarray::ArrayView2::from_shape((count, nov), &coefficients[..count * nov]).unwrap();
            let b = ndarray::ArrayView2::from_shape((count, na), &factors[..count * na]).unwrap();
            let beta = if first == 0 { 0.0 } else { 1.0 };
            ndarray::linalg::general_mat_mul(1.0, &c.t(), &b, beta, &mut output);
        }
        Ok(output)
    }

    /// Project the RI factor `b_full` directly into active-space MO pairs `L_{pq, Q}` (`p >= q`)
    /// for active orbitals `c_act` of shape `(n, m)` (`mp = m * (m + 1) / 2`).
    pub(crate) fn project_active_mo_pairs(&self, c_act: &Array2<f64>) -> Array2<f64> {
        let n = self.n;
        let m = c_act.ncols();
        let mp = m * (m + 1) / 2;
        let n_sig = self.sig_pairs.len();
        let naux = self.naux_full;
        if n == 0 || m == 0 || n_sig == 0 || naux == 0 {
            return Array2::zeros((mp, naux));
        }
        const SIG_TILE: usize = 256;
        let tile_cap = SIG_TILE.min(n_sig);
        let mut pair_tile = vec![0.0_f64; tile_cap * mp];
        let mut b_tile = vec![0.0_f64; tile_cap * naux];
        let mut l_mat = Array2::<f64>::zeros((mp, naux));

        for s0 in (0..n_sig).step_by(SIG_TILE) {
            let slen = (s0 + SIG_TILE).min(n_sig) - s0;
            for (t, pair) in self.sig_pairs[s0..s0 + slen].iter().enumerate() {
                let mu = pair.mu as usize;
                let nu = pair.nu as usize;
                let row = &mut pair_tile[t * mp..(t + 1) * mp];
                if mu == nu {
                    let mut pq = 0usize;
                    for p in 0..m {
                        let c_mp = c_act[[mu, p]];
                        for q in 0..=p {
                            row[pq] = c_mp * c_act[[mu, q]];
                            pq += 1;
                        }
                    }
                } else {
                    let mut pq = 0usize;
                    for p in 0..m {
                        let c_mup = c_act[[mu, p]];
                        let c_nup = c_act[[nu, p]];
                        for q in 0..=p {
                            row[pq] = c_mup * c_act[[nu, q]] + c_nup * c_act[[mu, q]];
                            pq += 1;
                        }
                    }
                }
                let src_b = &self.b_full[(s0 + t) * naux..(s0 + t + 1) * naux];
                let dst_b = &mut b_tile[t * naux..(t + 1) * naux];
                for a in 0..naux {
                    dst_b[a] = f64::from(src_b[a]);
                }
            }
            let pair_view =
                ndarray::ArrayView2::from_shape((slen, mp), &pair_tile[..slen * mp]).unwrap();
            let b_view =
                ndarray::ArrayView2::from_shape((slen, naux), &b_tile[..slen * naux]).unwrap();
            let beta = if s0 == 0 { 0.0_f64 } else { 1.0_f64 };
            ndarray::linalg::general_mat_mul(1.0_f64, &pair_view.t(), &b_view, beta, &mut l_mat);
        }
        l_mat
    }

    /// Pull back an adjoint `l_bar` of shape `(mp, naux_full)` through `project_active_mo_pairs`
    /// to obtain `c_act_bar` of shape `(n, m)`.
    pub(crate) fn pullback_active_mo_pairs(
        &self,
        c_act: &Array2<f64>,
        l_bar: &Array2<f64>,
    ) -> Array2<f64> {
        let n = self.n;
        let m = c_act.ncols();
        let mp = m * (m + 1) / 2;
        let n_sig = self.sig_pairs.len();
        let naux = self.naux_full;
        let mut c_bar = Array2::<f64>::zeros((n, m));
        if n == 0 || m == 0 || n_sig == 0 || naux == 0 {
            return c_bar;
        }
        const SIG_TILE: usize = 256;
        let tile_cap = SIG_TILE.min(n_sig);
        let mut pair_bar_tile = vec![0.0_f64; tile_cap * mp];
        let mut b_tile = vec![0.0_f64; tile_cap * naux];

        for s0 in (0..n_sig).step_by(SIG_TILE) {
            let slen = (s0 + SIG_TILE).min(n_sig) - s0;
            for t in 0..slen {
                let src_b = &self.b_full[(s0 + t) * naux..(s0 + t + 1) * naux];
                let dst_b = &mut b_tile[t * naux..(t + 1) * naux];
                for a in 0..naux {
                    dst_b[a] = f64::from(src_b[a]);
                }
            }
            let b_view =
                ndarray::ArrayView2::from_shape((slen, naux), &b_tile[..slen * naux]).unwrap();
            let mut pb_view =
                ndarray::ArrayViewMut2::from_shape((slen, mp), &mut pair_bar_tile[..slen * mp])
                    .unwrap();
            ndarray::linalg::general_mat_mul(1.0_f64, &b_view, &l_bar.t(), 0.0_f64, &mut pb_view);
            for (t, pair) in self.sig_pairs[s0..s0 + slen].iter().enumerate() {
                let mu = pair.mu as usize;
                let nu = pair.nu as usize;
                let row = &pair_bar_tile[t * mp..(t + 1) * mp];
                if mu == nu {
                    let mut pq = 0usize;
                    for p in 0..m {
                        let c_mp = c_act[[mu, p]];
                        for q in 0..=p {
                            let v = row[pq];
                            c_bar[[mu, p]] += v * c_act[[mu, q]];
                            c_bar[[mu, q]] += v * c_mp;
                            pq += 1;
                        }
                    }
                } else {
                    let mut pq = 0usize;
                    for p in 0..m {
                        let c_mup = c_act[[mu, p]];
                        let c_nup = c_act[[nu, p]];
                        for q in 0..=p {
                            let v = row[pq];
                            let c_muq = c_act[[mu, q]];
                            let c_nuq = c_act[[nu, q]];
                            c_bar[[mu, p]] += v * c_nuq;
                            c_bar[[nu, q]] += v * c_mup;
                            c_bar[[nu, p]] += v * c_muq;
                            c_bar[[mu, q]] += v * c_nup;
                            pq += 1;
                        }
                    }
                }
            }
        }
        c_bar
    }

    /// Transform full-range ERIs into the active MO pair basis `(mp, mp)` via RI factor projection
    /// $L = C_{\text{pair}}^T B^{\text{full}}$, $\text{ERI}_{\text{MO}} = L L^T$, without allocating
    /// any `(npairs, mp)` AO-MO half-transformed buffer.
    pub(crate) fn transform_mo_eri_pairs(&self, c_act: &Array2<f64>) -> Array2<f64> {
        let m = c_act.ncols();
        let mp = m * (m + 1) / 2;
        if mp == 0 {
            return Array2::zeros((0, 0));
        }
        let l_mat = self.project_active_mo_pairs(c_act);
        let mut mo_eri = Array2::<f64>::zeros((mp, mp));
        ndarray::linalg::general_mat_mul(1.0_f64, &l_mat, &l_mat.t(), 0.0_f64, &mut mo_eri);
        mo_eri
    }

    /// Transform full-range ERIs into `[eri_aaaa, eri_aabb, eri_bbbb]` for unrestricted active
    /// spaces `[c_act_a, c_act_b]` via RI factor projection.
    pub(crate) fn transform_mo_eri_spin_pairs(
        &self,
        c_act: [&Array2<f64>; 2],
    ) -> [Array2<f64>; 3] {
        let l_a = self.project_active_mo_pairs(c_act[0]);
        let l_b = self.project_active_mo_pairs(c_act[1]);
        let mpa = l_a.nrows();
        let mpb = l_b.nrows();
        let mut aaaa = Array2::<f64>::zeros((mpa, mpa));
        let mut aabb = Array2::<f64>::zeros((mpa, mpb));
        let mut bbbb = Array2::<f64>::zeros((mpb, mpb));
        if mpa > 0 && self.naux_full > 0 {
            ndarray::linalg::general_mat_mul(1.0_f64, &l_a, &l_a.t(), 0.0_f64, &mut aaaa);
        }
        if mpa > 0 && mpb > 0 && self.naux_full > 0 {
            ndarray::linalg::general_mat_mul(1.0_f64, &l_a, &l_b.t(), 0.0_f64, &mut aabb);
        }
        if mpb > 0 && self.naux_full > 0 {
            ndarray::linalg::general_mat_mul(1.0_f64, &l_b, &l_b.t(), 0.0_f64, &mut bbbb);
        }
        [aaaa, aabb, bbbb]
    }
}

/// Contract the explicit nuclear gradient of the range-separated 2e ERI increment
/// $E_{2e}(P_{\text{full}}) - E_{2e}(P_{\text{ref}})$ at fixed densities into `(natoms, 3)`.
#[cfg(test)]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn contract_eri_nuclear_gradient_increment(
    raw_structure: &mctc::Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    omega: f64,
    p_tot_full: &Array2<f64>,
    p_s_full: Option<&Array2<f64>>,
    p_tot_ref: &Array2<f64>,
    p_s_ref: Option<&Array2<f64>>,
    progress: Option<&super::WgxtbProgressCallback>,
) -> Array2<f64> {
    use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
    let c_sr = WB97M_V_HF_SHORT_RANGE;
    let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
    let natoms = raw_structure.natoms;
    let n = p_tot_full.nrows();
    if natoms <= 1 || n == 0 || shells.is_empty() {
        return Array2::zeros((natoms, 3));
    }
    let structure = if !matches!(raw_structure.periodic, dftd4::PeriodicBoundary::None) {
        raw_structure
            .central_cell_canonicalized()
            .unwrap_or_else(|_| raw_structure.clone())
    } else {
        raw_structure.clone()
    };
    let heavy_atoms = eri_heavy_atoms(&structure);
    let shell_heavy: Vec<bool> = shells.iter()
        .map(|sh| heavy_atoms[ao2atom[sh.ao_offset]]).collect();
    let eri_shells: Vec<ShellSpec> = shells.iter().zip(&shell_heavy)
        .map(|(sh, &heavy)| condense_eri_shell(sh, heavy)).collect();
    let nsh = eri_shells.len();
    let sh_atom: Vec<usize> = eri_shells
        .iter()
        .map(|sh| ao2atom[sh.ao_offset])
        .collect();

    let npairs = n * (n + 1) / 2;
    let mut pt_f = vec![0.0_f64; npairs];
    let mut pt_r = vec![0.0_f64; npairs];
    let mut ps_f = vec![0.0_f64; npairs];
    let mut ps_r = vec![0.0_f64; npairs];
    for k in 0..n {
        let base = k * (k + 1) / 2;
        for l in 0..k {
            pt_f[base + l] = 2.0 * p_tot_full[[k, l]];
            pt_r[base + l] = 2.0 * p_tot_ref[[k, l]];
            if let (Some(psf), Some(psr)) = (p_s_full, p_s_ref) {
                ps_f[base + l] = 2.0 * psf[[k, l]];
                ps_r[base + l] = 2.0 * psr[[k, l]];
            }
        }
        pt_f[base + k] = p_tot_full[[k, k]];
        pt_r[base + k] = p_tot_ref[[k, k]];
        if let (Some(psf), Some(psr)) = (p_s_full, p_s_ref) {
            ps_f[base + k] = psf[[k, k]];
            ps_r[base + k] = psr[[k, k]];
        }
    }
    let has_spin = p_s_full.is_some() && p_s_ref.is_some();
    let c_coul = |p: usize, q: usize| -> f64 {
        let wf = pt_f[p] * pt_f[q] - pt_r[p] * pt_r[q];
        if p == q { 0.5 * wf } else { wf }
    };
    let c_exch = |p: usize, q: usize| -> f64 {
        let mut wf = pt_f[p] * pt_f[q] - pt_r[p] * pt_r[q];
        if has_spin {
            wf += ps_f[p] * ps_f[q] - ps_r[p] * ps_r[q];
        }
        if p == q { 0.5 * wf } else { wf }
    };

    let lat_inv = if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
        structure
            .lattice
            .as_ref()
            .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
    } else {
        None
    };
    let min_image_vec = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        if let Some((lat, inv)) = &lat_inv {
            let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
            let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
            let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
            let rx = fx - fx.round();
            let ry = fy - fy.round();
            let rz = fz - fz.round();
            let mut best_r2 = (dx * dx + dy * dy + dz * dz) * (1.0 - 1e-3);
            let mut best = [dx, dy, dz];
            for ix in -1..=1 {
                for iy in -1..=1 {
                    for iz in -1..=1 {
                        let ux = rx + f64::from(ix);
                        let uy = ry + f64::from(iy);
                        let uz = rz + f64::from(iz);
                        let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                        let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                        let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                        let r2 = cx * cx + cy * cy + cz * cz;
                        if r2 < best_r2 {
                            best_r2 = r2 * (1.0 - 1e-12);
                            best = [cx, cy, cz];
                        }
                    }
                }
            }
            best
        } else {
            [dx, dy, dz]
        }
    };

    let h = 1e-5_f64;
    let inv_2h = 0.5 / h;

    let mut base_pairs = Vec::with_capacity(nsh * (nsh + 1) / 2);
    let mut base_ab = Vec::with_capacity(nsh * (nsh + 1) / 2);
    let mut pair_atoms = Vec::with_capacity(nsh * (nsh + 1) / 2);
    let mut pair_heavy = Vec::with_capacity(nsh * (nsh + 1) / 2);
    for ish in 0..nsh {
        for jsh in 0..=ish {
            let ab_opt = if lat_inv.is_some() {
                Some(min_image_vec(eri_shells[ish].center, eri_shells[jsh].center))
            } else {
                None
            };
            let heavy = shell_heavy[ish] || shell_heavy[jsh];
            base_pairs.push(build_shell_pair(
                &eri_shells[ish],
                &eri_shells[jsh],
                ish == jsh,
                ab_opt,
                eri_primitive_cutoff(heavy),
            ));
            pair_heavy.push(heavy);
            base_ab.push(ab_opt);
            pair_atoms.push((ish, jsh, sh_atom[ish], sh_atom[jsh]));
        }
    }

    let shift_pair = |ij: usize, atom_d: usize, dir: usize, delta: f64| -> ShellPairData {
        let (ish, jsh, ai, aj) = pair_atoms[ij];
        if ai == atom_d && aj == atom_d {
            let mut sp = base_pairs[ij].clone();
            for prim in &mut sp.primitives {
                prim.center[dir] += delta;
            }
            if let Some(ref mut oc) = sp.one_center {
                oc.center[dir] += delta;
            }
            return sp;
        }
        let mut shi = eri_shells[ish].clone();
        let mut shj = eri_shells[jsh].clone();
        if ai == atom_d {
            shi.center[dir] += delta;
        }
        if aj == atom_d {
            shj.center[dir] += delta;
        }
        let ab_opt = base_ab[ij].map(|mut ab| {
            if ai == atom_d {
                ab[dir] += delta;
            }
            if aj == atom_d {
                ab[dir] -= delta;
            }
            ab
        });
        build_shell_pair(&shi, &shj, ish == jsh, ab_opt, eri_primitive_cutoff(pair_heavy[ij]))
    };

    let num_sp = base_pairs.len();
    let mut sp_ai_p: Vec<[ShellPairData; 3]> = Vec::with_capacity(num_sp);
    let mut sp_ai_m: Vec<[ShellPairData; 3]> = Vec::with_capacity(num_sp);
    let mut sp_aj_p: Vec<Option<[ShellPairData; 3]>> = Vec::with_capacity(num_sp);
    let mut sp_aj_m: Vec<Option<[ShellPairData; 3]>> = Vec::with_capacity(num_sp);
    for ij in 0..num_sp {
        let (_, _, ai, aj) = pair_atoms[ij];
        sp_ai_p.push(std::array::from_fn(|dir| shift_pair(ij, ai, dir, h)));
        sp_ai_m.push(std::array::from_fn(|dir| shift_pair(ij, ai, dir, -h)));
        if aj != ai {
            sp_aj_p.push(Some(std::array::from_fn(|dir| shift_pair(ij, aj, dir, h))));
            sp_aj_m.push(Some(std::array::from_fn(|dir| shift_pair(ij, aj, dir, -h))));
        } else {
            sp_aj_p.push(None);
            sp_aj_m.push(None);
        }
    }
    let get_pair_p = |ij: usize, atom_d: usize, dir: usize| -> &ShellPairData {
        let (_, _, ai, aj) = pair_atoms[ij];
        if atom_d == ai {
            &sp_ai_p[ij][dir]
        } else if atom_d == aj {
            &sp_aj_p[ij].as_ref().unwrap()[dir]
        } else {
            &base_pairs[ij]
        }
    };
    let get_pair_m = |ij: usize, atom_d: usize, dir: usize| -> &ShellPairData {
        let (_, _, ai, aj) = pair_atoms[ij];
        if atom_d == ai {
            &sp_ai_m[ij][dir]
        } else if atom_d == aj {
            &sp_aj_m[ij].as_ref().unwrap()[dir]
        } else {
            &base_pairs[ij]
        }
    };

    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let mut scratch = EriDualScratch::new();
    let mut bf_p = vec![0.0_f64; 10000];
    let mut bl_p = vec![0.0_f64; 10000];
    let mut bf_m = vec![0.0_f64; 10000];
    let mut bl_m = vec![0.0_f64; 10000];

    let report = |completed| {
        if let Some(progress) = progress {
            progress.emit(super::WgxtbProgress {
                stage: "nuclear-eri", iteration: completed, total: num_sp,
                energy_hartree: None, gradient_norm: None,
            });
        }
    };
    let report_stride = num_sp.div_ceil(100).max(1);
    for ij in 0..num_sp {
        if ij % report_stride == 0 { report(ij); }
        if base_pairs[ij].primitives.is_empty() {
            continue;
        }
        let max_ij = base_pairs[ij].primitives[0].bound;
        let (_, _, ai, aj) = pair_atoms[ij];
        for kl in 0..=ij {
            let schwarz_cutoff = eri_schwarz_cutoff(pair_heavy[ij] || pair_heavy[kl]);
            if base_pairs[kl].primitives.is_empty()
                || max_ij * base_pairs[kl].primitives[0].bound < schwarz_cutoff
            {
                continue;
            }
            let (_, _, ak, al) = pair_atoms[kl];
            if ai == aj && aj == ak && ak == al {
                continue;
            }
            let mut uniq = [ai, 0, 0, 0];
            let mut n_uniq = 1usize;
            for &at in &[aj, ak, al] {
                if !uniq[..n_uniq].contains(&at) {
                    uniq[n_uniq] = at;
                    n_uniq += 1;
                }
            }
            let swap_hi_lo = match (
                base_pairs[ij].one_center.is_some(),
                base_pairs[kl].one_center.is_some(),
            ) {
                (true, false) => true,
                (false, true) => false,
                _ => base_pairs[ij].l_sum < base_pairs[kl].l_sum,
            };
            let same_pair = ij == kl;

            for dir in 0..3 {
                let mut sum_dir = 0.0_f64;
                for &atom_d in &uniq[..n_uniq - 1] {
                    let pij_p = get_pair_p(ij, atom_d, dir);
                    let pkl_p = if same_pair {
                        pij_p
                    } else {
                        get_pair_p(kl, atom_d, dir)
                    };
                    let pij_m = get_pair_m(ij, atom_d, dir);
                    let pkl_m = if same_pair {
                        pij_m
                    } else {
                        get_pair_m(kl, atom_d, dir)
                    };
                    let (p_hi_p, p_lo_p) = if swap_hi_lo {
                        (pkl_p, pij_p)
                    } else {
                        (pij_p, pkl_p)
                    };
                    let (p_hi_m, p_lo_m) = if swap_hi_lo {
                        (pkl_m, pij_m)
                    } else {
                        (pij_m, pkl_m)
                    };
                    let n_ab = p_hi_p.ao_pairs.len();
                    let n_cd = p_lo_p.ao_pairs.len();
                    let len = n_ab * n_cd;
                    eval_quartet_eri_dual(
                        p_hi_p,
                        p_lo_p,
                        omega,
                        &mut scratch,
                        &mut bf_p[..len],
                        &mut bl_p[..len],
                    );
                    eval_quartet_eri_dual(
                        p_hi_m,
                        p_lo_m,
                        omega,
                        &mut scratch,
                        &mut bf_m[..len],
                        &mut bl_m[..len],
                    );
                    let mut d_e2e = 0.0_f64;
                    for (m, &(x_raw, y_raw)) in p_hi_p.ao_pairs.iter().enumerate() {
                        let p_xy = ao_pair_idx(x_raw, y_raw);
                        let k_limit = if same_pair { m + 1 } else { n_cd };
                        for (k_idx, &(z_raw, w_raw)) in
                            p_lo_p.ao_pairs[..k_limit].iter().enumerate()
                        {
                            let p_zw = ao_pair_idx(z_raw, w_raw);
                            let idx = m * n_cd + k_idx;
                            let dvf = (bf_p[idx] - bf_m[idx]) * inv_2h;
                            let dvl = (bl_p[idx] - bl_m[idx]) * inv_2h;
                            if dvf == 0.0 && dvl == 0.0 {
                                continue;
                            }
                            let dvx = -0.25 * (c_sr * dvf + c_lr_diff * dvl);
                            let (x, y, p1, z, w, p2) = if p_xy >= p_zw {
                                let (x, y) = if x_raw >= y_raw {
                                    (x_raw, y_raw)
                                } else {
                                    (y_raw, x_raw)
                                };
                                let (z, w) = if z_raw >= w_raw {
                                    (z_raw, w_raw)
                                } else {
                                    (w_raw, z_raw)
                                };
                                (x, y, p_xy, z, w, p_zw)
                            } else {
                                let (x, y) = if z_raw >= w_raw {
                                    (z_raw, w_raw)
                                } else {
                                    (w_raw, z_raw)
                                };
                                let (z, w) = if x_raw >= y_raw {
                                    (x_raw, y_raw)
                                } else {
                                    (y_raw, x_raw)
                                };
                                (x, y, p_zw, z, w, p_xy)
                            };
                            d_e2e += c_coul(p1, p2) * dvf;
                            let p_xz = ao_pair_idx(x, z);
                            let p_yw = ao_pair_idx(y, w);
                            let mult_a = if x == z || y == w { 2.0 } else { 1.0 };
                            d_e2e += mult_a * c_exch(p_xz, p_yw) * dvx;
                            if x != y && z != w {
                                let p_xw = ao_pair_idx(x, w);
                                let p_yz = ao_pair_idx(y, z);
                                let mult_b = if x == w || y == z { 2.0 } else { 1.0 };
                                d_e2e += mult_b * c_exch(p_xw, p_yz) * dvx;
                            }
                        }
                    }
                    grad[[atom_d, dir]] += d_e2e;
                    sum_dir += d_e2e;
                }
                grad[[uniq[n_uniq - 1], dir]] -= sum_dir;
            }
        }
    }
    report(num_sp);
    grad
}

pub(crate) fn canonicalize_periodic_with_margin(raw: &dftd4::Structure) -> Result<dftd4::Structure> {
    if matches!(raw.periodic, dftd4::PeriodicBoundary::None) {
        return Ok(raw.clone());
    }
    let Some(lat) = raw.lattice.as_ref() else {
        return Ok(raw.clone());
    };
    let Some(inv) = lat.vectors.try_inverse() else {
        return Ok(raw.central_cell_canonicalized()?);
    };
    let mut out = raw.clone();
    for pos in &mut out.positions {
        let f = inv * pos.coords;
        let wrap = |u: f64| -> f64 {
            const MARGIN: f64 = 1e-2;
            let k = (u + MARGIN).floor();
            if k == 0.0 {
                u
            } else {
                u - k
            }
        };
        let fw = nalgebra::Vector3::new(wrap(f.x), wrap(f.y), wrap(f.z));
        if fw != f {
            let c = lat.vectors * fw;
            *pos = nalgebra::Point3::new(c.x, c.y, c.z);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod value_tests {
    use super::*;

    #[test]
    fn values_match_gradient_grid() {
        let shells = (0..=3).map(|l| ShellSpec {
            center: [0.1, -0.2, 0.3], l, ao_offset: l,
            components: vec![[l, 0, 0]], exponents: vec![0.5, 1.2],
            coefficients: vec![0.7, -0.1],
        }).collect::<Vec<_>>();
        let points = [[0.0, 0.0, 0.0], [0.5, -0.4, 0.9], [30.0; 3]];
        let basis = AoGridEvaluation {
            ngrids: 0, nao: 4, shells: std::sync::Arc::new(shells),
            coords: std::sync::Arc::new(Vec::new()),
        };
        let values = basis.evaluate_values(&points).unwrap();
        let mut fields = vec![0.0; 4 * 4 * points.len()];
        evaluate_grid_chunk(&basis.shells, 4, &points, &mut fields);
        for ((point, ao), &value) in values.indexed_iter() {
            assert_eq!(value, fields[16 * point + ao]);
        }
        assert!(basis.evaluate_values(&[[f64::NAN, 0.0, 0.0]]).is_err());
        assert_eq!(basis.evaluate_values(&[]).unwrap().dim(), (0, 4));
    }
}

#[cfg(all(test, feature = "diagnostic-tests"))]
mod fragment_tests {
    use super::*;
    use crate::xtb::Gxtb;
    use crate::xtb::wgxtb::wb97mv_xc::WB97M_V_OMEGA;
    use mctc::{Structure, io::Element};
    use nalgebra::Point3;
    
    #[test]
    #[ignore = "opt-in mixed-fragment parent ERI and derivative invariance"]
    fn wgxtb_heavy_spectator_parent_invariance() {
        // An ERI contains only its four AO functions and the Coulomb kernel:
        // Reine, Helgaker and Lindh, WIREs Comput. Mol. Sci. 2, 290-303 (2012),
        // Eq. (24), DOI 10.1002/wcms.78 (rendered author manuscript p. 294).
        // A distant Zn spectator must therefore leave every H2-only ERI unchanged.
        let build = |spectator: bool| {
            let mut elements = vec![Element::H, Element::H];
            let mut positions = vec![Point3::origin(), Point3::new(1.4, 0.0, 0.0)];
            if spectator {
                elements.push(Element::Zinc);
                positions.push(Point3::new(80.0, 0.0, 0.0));
            }
            let structure = Structure::new(elements, positions).unwrap();
            assert_eq!(covalent_fragments(&structure).1, if spectator { 2 } else { 1 });
            let native = Gxtb::default().prepare(structure).unwrap();
            let basis = EnlargedGaussianBasis::from_native(&native, &[1.0], 86, Some(WB97M_V_OMEGA))
                .unwrap();
            (native, basis)
        };
        let (light_native, light) = build(false);
        let (mixed_native, mixed) = build(true);
        let n = light.overlap.nrows();
        let m = mixed.overlap.nrows();
        let map: Vec<usize> = mixed.ao2atom.iter().enumerate()
            .filter_map(|(i, &atom)| (atom < 2).then_some(i)).collect();
        assert_eq!(map.len(), n);
        let pair = |i: usize, j: usize| {
            let (a, b) = if i >= j { (i, j) } else { (j, i) };
            a * (a + 1) / 2 + b
        };
        let quartet = |i: usize, j: usize, k: usize, l: usize| pair(pair(i, j), pair(k, l));
        let light_fock = light.eri_lr.as_ref().unwrap();
        let mixed_fock = mixed.eri_lr.as_ref().unwrap();
        let mut max_coulomb = 0.0_f64;
        let mut max_fock_kernel = 0.0_f64;
        let mut max_overlap = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_overlap = max_overlap.max((light.overlap[[i, j]] - mixed.overlap[[map[i], map[j]]]).abs());
                for k in 0..n {
                    for l in 0..n {
                        let a = quartet(i, j, k, l);
                        let b = quartet(map[i], map[j], map[k], map[l]);
                        max_coulomb = max_coulomb.max((light.eri[a] - mixed.eri[b]).abs());
                        max_fock_kernel = max_fock_kernel.max((light_fock[a] - mixed_fock[b]).abs());
                    }
                }
            }
        }
        // A normalized two-electron closed-shell density with nonzero off-diagonal
        // elements exercises both Coulomb and exchange contractions.
        let c: Vec<f64> = (0..n).map(|i| 1.0 / (i + 1) as f64).collect();
        let norm = (0..n).map(|i| (0..n).map(|j| c[i] * light.overlap[[i, j]] * c[j])
            .sum::<f64>()).sum::<f64>();
        let density = Array2::from_shape_fn((n, n), |(i, j)| 2.0 * c[i] * c[j] / norm);
        let mut mixed_density = Array2::zeros((m, m));
        for i in 0..n {
            for j in 0..n {
                mixed_density[[map[i], map[j]]] = density[[i, j]];
            }
        }
        let grad_light = contract_eri_nuclear_gradient_increment(
            light_native.structure(), &light.shells, &light.ao2atom, WB97M_V_OMEGA,
            &density, None, &Array2::zeros((n, n)), None, None,
        );
        let grad_mixed = contract_eri_nuclear_gradient_increment(
            mixed_native.structure(), &mixed.shells, &mixed.ao2atom, WB97M_V_OMEGA,
            &mixed_density, None, &Array2::zeros((m, m)), None, None,
        );
        let mut max_gradient = 0.0_f64;
        for atom in 0..2 {
            for dir in 0..3 {
                max_gradient = max_gradient.max((grad_light[[atom, dir]] - grad_mixed[[atom, dir]]).abs());
            }
        }
        // Hold contractions and exponents fixed, as in the derivative contract.
        // Re-preparing g-xTB at displaced geometries changes those basis parameters.
        let e2 = |shift: f64, density: &Array2<f64>| {
            let shells: Vec<ShellSpec> = light.shells.iter().map(|sh| {
                let mut moved = condense_eri_shell(sh, false);
                if light.ao2atom[sh.ao_offset] == 0 {
                    moved.center[0] += shift;
                }
                moved
            }).collect();
            let mut pairs = Vec::new();
            for i in 0..shells.len() {
                for j in 0..=i {
                    pairs.push(build_shell_pair(&shells[i], &shells[j], i == j, None, 2e-7));
                }
            }
            let pair_heavy = vec![false; pairs.len()];
            let (eri, fock_kernel) = assemble_eri_pairs_dual(n, &pairs, WB97M_V_OMEGA, &pair_heavy, true);
            let mut energy = (0.0, 0.0);
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            let weight = density[[i, j]] * density[[k, l]];
                            energy.0 += weight * 0.5 * eri[quartet(i, j, k, l)];
                            // Assembly has already added J and permuted exchange.
                            // E_2 = (1/2) sum_ijkl P_ij P_kl G_(ij)(kl).
                            energy.1 += weight * 0.5
                                * (fock_kernel[quartet(i, j, k, l)] - eri[quartet(i, j, k, l)]);
                        }
                    }
                }
            }
            energy
        };
        let fd = |step: f64, density: &Array2<f64>| {
            let plus = e2(step, density);
            let minus = e2(-step, density);
            ((plus.0 - minus.0) / (2.0 * step), (plus.1 - minus.1) / (2.0 * step))
        };
        let fd_all = fd(1e-4, &density);
        let fd_small = fd(1e-5, &density);
        let finite_difference = fd_all.0 + fd_all.1;
        let derivative_error = (grad_light[[0, 0]] - finite_difference).abs();
        let first_s: Vec<usize> = (0..2).map(|atom| light.shells.iter()
            .find(|sh| sh.l == 0 && light.ao2atom[sh.ao_offset] == atom).unwrap().ao_offset).collect();
        let density_s = Array2::from_shape_fn((n, n), |(i, j)|
            if first_s.contains(&i) && first_s.contains(&j) { 1.0 } else { 0.0 });
        let grad_s = contract_eri_nuclear_gradient_increment(
            light_native.structure(), &light.shells, &light.ao2atom, WB97M_V_OMEGA,
            &density_s, None, &Array2::zeros((n, n)), None, None,
        );
        let fd_s = fd(1e-5, &density_s);
        println!("WGXTB_FROZEN_ERI all_j={:.14e} all_k={:.14e} small_j={:.14e} small_k={:.14e} s_j={:.14e} s_k={:.14e} s_grad={:.14e}",
            fd_all.0, fd_all.1, fd_small.0, fd_small.1, fd_s.0, fd_s.1, grad_s[[0, 0]]);
        println!("WGXTB_HEAVY_SPECTATOR light_ao={n} mixed_ao={m} overlap_max={max_overlap:.14e} coulomb_max={max_coulomb:.14e} fock_kernel_max={max_fock_kernel:.14e} gradient_max={max_gradient:.14e} light_gradient={:.14e} finite_difference={finite_difference:.14e} derivative_error={derivative_error:.14e}",
            grad_light[[0, 0]]);
        assert!(grad_light[[0, 0]].abs() > 1e-4, "non-vacuous two-center derivative");
        assert!(mixed.eri.iter().all(|x| x.is_finite()));
        assert!(max_overlap < 2e-12, "the original AO basis must match before testing its ERIs");
        assert!(derivative_error < 2e-7, "ERI scalar and derivative disagree: {derivative_error:e}");
        assert!((grad_light[[0, 0]] - fd_small.0 - fd_small.1).abs() < 2e-7);
        assert!((grad_s[[0, 0]] - fd_s.0 - fd_s.1).abs() < 2e-7);
        assert!(max_coulomb < 2e-12 && max_fock_kernel < 2e-12,
            "heavy spectator changed light-fragment ERIs: J {max_coulomb:e}, G {max_fock_kernel:e}");
        assert!(max_gradient < 2e-10, "heavy spectator changed light-fragment ERI derivative: {max_gradient:e}");
        assert!(grad_mixed.row(2).iter().all(|x| x.abs() < 2e-12));
    }
    
}
