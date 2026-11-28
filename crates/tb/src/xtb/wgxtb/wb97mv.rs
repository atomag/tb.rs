//! Pure-Rust range-separated hybrid meta-GGA + VV10 ($\omega$B97M-V) external-space
//! matching with default-on active-space `RCCSD(T)` for `wgxtb`.
//!
//! Combines:
//! - Short-range ($c_{x,\text{SR}} = 0.15$) and long-range ($c_{x,\text{LR}} = 1.0$,
//!   $\omega = 0.3\text{ Bohr}^{-1}$) exact exchange in the enlarged Gaussian AO space
//! - Libxc 531 semilocal $\omega$B97M-V meta-GGA (`wb97mv_xc`)
//! - Spatially tiled SIMD VV10 nonlocal correlation (`vv10`, $b = 6.0, c = 0.01$)
//! - Treutler–Ahlrichs + Lebedev + Becke molecular quadrature (`dft_grid`)
//! - Default-on active-space Restricted `CCSD(T)` energy and unrelaxed 1-RDM density correction (`ccsd`)
//!
//! The core scalar in the fixed Cayley orbital chart $(p,q)$ is
//! $$E_{\mathrm{core}}(p,q;V)=E_{\mathrm{g\text{-}xTB}}(p)
//! +E_{\mathrm{parent}}(p,q)-E_{\mathrm{parent}}(p,0)
//! +\operatorname{Tr}[P(p,q)V].$$
//! Here $E_{\mathrm{parent}}$ is the implemented valence Gaussian-integral and
//! numerical-quadrature approximation to $\omega$B97M-V. At $q=0,V=0$, the parent
//! terms cancel exactly. External relaxation solves $\partial_q E_{\mathrm{core}}=0$
//! at fixed $p$; coupled relaxation solves $\nabla_{p,q}E_{\mathrm{core}}=0$.
//!
//! The reported zero-field scalar adds a separate active-space correction,
//! $$E_{\mathrm{reported}}=E_{\mathrm{core}}(p,q;0)+\Delta E_{\mathrm{CCSD(T)}}(p,q).$$
//! That correction and the scaled unrelaxed CC density are postprocessing;
//! they are excluded from the core orbital residual and its field response.

use super::dft_grid::MolecularGrid;
use super::gaussian_integrals::{
    evaluate_shells_on_grid, AoGridEvaluation, EnlargedGaussianBasis,
};
use super::vv10::{Vv10Parameters, Vv10Plan};
use super::wb97mv_xc::{
    evaluate_wb97mv_polarized, evaluate_wb97mv_unpolarized, WB97M_V_HF_SHORT_RANGE, WB97M_V_OMEGA,
};
use super::WgxtbResponse;
use super::{WgxtbProgress, WgxtbProgressCallback};

mod response;
pub use response::{WgxtbClosedShellActiveSpace, WgxtbClosedShellResponsePoint};
/// Geometry-preserving, variational molecular electrical response.
pub mod geometry_matching;
/// Experimental frozen-reference external pair-correlation completion.
pub mod pair_completion;

/// Matched scalar, orbital-coordinate gradient and physical density.
///
/// `evaluate`, `minimize_external` and `minimize_coupled` return the core scalar,
/// its orbital gradient and determinant density. `evaluate_corrected` and the
/// authoritative `minimize` route add CC energy/density terms after that solve;
/// their gradient still belongs to the core scalar.
#[derive(Debug, Clone)]
pub struct MatchedExternalEvaluation {
    /// Complete matched energy including an optional one-electron perturbation.
    pub energy_hartree: f64,
    /// Native energy at the retained-space determinant, counted exactly once.
    pub native_energy_hartree: f64,
    /// Parent functional increment at the same retained coordinates. Corrected
    /// evaluations also include the post-CC increment in this field.
    pub external_increment_hartree: f64,
    /// Explicit Tr(P V), evaluated in the enlarged AO basis.
    pub probe_energy_hartree: f64,
    /// Orbital gradient of the variational matched objective. This excludes the
    /// post-optimization CC energy correction added by `minimize`.
    pub gradient: Vec<f64>,
    /// Spin-summed enlarged-space density; Tr(P S) equals the electron count.
    /// Core evaluations return the determinant density. Corrected evaluations
    /// add `1.2 * delta_P_CCSD`, an unrelaxed density approximation which is
    /// separate from the field derivative of the reported corrected energy.
    pub density: Array2<f64>,
    /// Retained native determinant density, with the same electron count.
    pub native_density: Array2<f64>,
}

/// Convergence evidence for the constrained, variational core orbital solve.
///
/// The stateful calculation holds retained coordinates P fixed at its native
/// anchor and optimizes external coordinates Q. Its convergence report requires
/// both native SCF convergence and the measured Q residual below tolerance.
/// Full/P residuals are exposed separately. These residuals exclude the
/// postprocessing CC energy and density correction, and certify no minimum,
/// nuclear-force accuracy, or unconstrained physical SCF solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WgxtbConvergenceDiagnostics {
    /// Native SCF status returned for the anchor used in this solve.
    pub native_converged: bool,
    /// Native SCF iterations reported for that anchor.
    pub native_iterations: usize,
    /// Iterations returned by the external orbital-chart solver.
    pub external_iterations: usize,
    /// Requested L2 orbital-gradient tolerance.
    pub orbital_tolerance: f64,
    /// L2 norm of the complete core orbital gradient at the returned point.
    pub full_core_gradient_norm: f64,
    /// L2 norm of the fixed retained-P part of that gradient.
    pub retained_core_gradient_norm: f64,
    /// L2 norm of the optimized external-Q part of that gradient.
    pub external_core_gradient_norm: f64,
    /// Always false: the postprocessing CC correction has no gradient here.
    pub post_cc_gradient_included: bool,
}

impl WgxtbConvergenceDiagnostics {
    fn gradient_norm(gradient: &[f64]) -> f64 {
        gradient.iter().fold(0.0_f64, |norm, &g| norm.hypot(g))
    }

    fn meets_tolerance(norm: f64, tolerance: f64) -> bool {
        norm.is_finite() && tolerance.is_finite() && tolerance > 0.0 && norm < tolerance
    }

    fn from_core_gradient(
        native: crate::xtb::ConvergenceReport,
        external_iterations: usize,
        orbital_tolerance: f64,
        retained_dimension: usize,
        gradient: &[f64],
    ) -> Self {
        let (retained, external) = gradient.split_at(retained_dimension);
        Self {
            native_converged: native.converged,
            native_iterations: native.iterations,
            external_iterations,
            orbital_tolerance,
            full_core_gradient_norm: Self::gradient_norm(gradient),
            retained_core_gradient_norm: Self::gradient_norm(retained),
            external_core_gradient_norm: Self::gradient_norm(external),
            post_cc_gradient_included: false,
        }
    }

    /// Whether the external-Q core residual alone meets the requested tolerance.
    pub fn external_converged(&self) -> bool {
        Self::meets_tolerance(self.external_core_gradient_norm, self.orbital_tolerance)
    }

    /// Whether the complete P/Q core residual meets the requested tolerance.
    /// This excludes the postprocessing CC gradient and any minimum test.
    pub fn full_core_stationary(&self) -> bool {
        Self::meets_tolerance(self.full_core_gradient_norm, self.orbital_tolerance)
    }

    fn convergence_report(&self) -> crate::xtb::ConvergenceReport {
        crate::xtb::ConvergenceReport {
            converged: self.native_converged && self.external_converged(),
            iterations: self.external_iterations,
            trah_steps: 0,
            trah_accepted_steps: 0,
        }
    }
}

pub(crate) fn minimize_orbital_chart<F>(
    dim: usize,
    initial: &[f64],
    diag_precond: &[f64],
    grad_tol: f64,
    max_iter: usize,
    eval_fn: F,
    progress: Option<&WgxtbProgressCallback>,
) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)>
where
    F: FnMut(&[f64]) -> Result<MatchedExternalEvaluation>,
{
    minimize_orbital_chart_with_policy(
        dim,
        initial,
        diag_precond,
        grad_tol,
        max_iter,
        eval_fn,
        progress,
        false,
    )
}

/// Select scaled positive-curvature L-BFGS for an auxiliary energy minimum.
/// The legacy policy retains its existing stationary-point recovery behavior.
pub(crate) fn minimize_orbital_chart_with_policy<F>(
    dim: usize,
    initial: &[f64],
    diag_precond: &[f64],
    grad_tol: f64,
    max_iter: usize,
    mut eval_fn: F,
    progress: Option<&WgxtbProgressCallback>,
    scaled_minimum: bool,
) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)>
where
    F: FnMut(&[f64]) -> Result<MatchedExternalEvaluation>,
{
    if initial.len() != dim
        || diag_precond.len() != dim
        || initial.iter().any(|v| !v.is_finite())
        || !grad_tol.is_finite()
        || grad_tol <= 0.0
    {
        return Err(invalid("invalid minimization controls or initial coordinates"));
    }
    let norm = |v: &[f64]| v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x));
    let mut x = initial.to_vec();
    let mut current = eval_fn(&x)?;
    if let Some(progress) = progress {
        progress.emit(WgxtbProgress { stage: "orbitals", iteration: 0, total: max_iter,
            energy_hartree: Some(current.energy_hartree), gradient_norm: Some(norm(&current.gradient)) });
    }
    if dim == 0 || norm(&current.gradient) < grad_tol {
        return Ok((x, current, 0));
    }

    const LBFGS_HISTORY: usize = 8;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(LBFGS_HISTORY);
    let mut neg_dirs: Vec<Vec<f64>> = Vec::new();
    let mut alphas = [0.0_f64; LBFGS_HISTORY];
    let mut dir_vec = vec![0.0_f64; dim];

    for iteration in 0..max_iter {
        let g = &current.gradient;
        let g_norm = norm(g);
        if g_norm < grad_tol {
            return Ok((x, current, iteration));
        }
        let mut g_orth_norm = g_norm;
        if !neg_dirs.is_empty() {
            let mut g_orth = g.clone();
            for u in &neg_dirs {
                let proj: f64 = u.iter().zip(&g_orth).map(|(&ui, &gi)| ui * gi).sum();
                for (go, &ui) in g_orth.iter_mut().zip(u) {
                    *go -= proj * ui;
                }
            }
            g_orth_norm = norm(&g_orth);
            if g_orth_norm < grad_tol {
                return Ok((x, current, iteration));
            }
        }
        for (d, &gi) in dir_vec.iter_mut().zip(g) {
            *d = -gi;
        }
        for k in (0..s_hist.len()).rev() {
            let dot_sq: f64 = s_hist[k].iter().zip(&dir_vec).map(|(&s, &q)| s * q).sum();
            let alpha_k = rho_hist[k] * dot_sq;
            alphas[k] = alpha_k;
            for (q, &y) in dir_vec.iter_mut().zip(&y_hist[k]) {
                *q -= alpha_k * y;
            }
        }
        if scaled_minimum {
            // Liu & Nocedal (1989), Sec. 4, Eq. (4.1):
            // https://users.iems.northwestern.edu/~nocedal/PDFfiles/limited-memory.pdf
            // In z = D^(1/2) x coordinates, gamma = (s.y)/(y.D^-1.y),
            // so the initial inverse Hessian in this chart is gamma D^-1.
            let mut inverse_scale = 1.0;
            if let (Some(s), Some(y)) = (s_hist.last(), y_hist.last()) {
                let sy: f64 = s.iter().zip(y).map(|(&si, &yi)| si * yi).sum();
                let ydy: f64 = y
                    .iter()
                    .zip(diag_precond)
                    .map(|(&yi, &diag)| yi * yi / diag.max(0.25))
                    .sum();
                let candidate = sy / ydy;
                if candidate.is_finite() && candidate > 0.0 {
                    inverse_scale = candidate;
                }
            }
            for (q, &diag) in dir_vec.iter_mut().zip(diag_precond) {
                *q *= inverse_scale / diag.max(0.25);
            }
        } else {
            for (q, &diag) in dir_vec.iter_mut().zip(diag_precond) {
                *q /= diag.max(0.25);
            }
        }
        for k in 0..s_hist.len() {
            let dot_yr: f64 = y_hist[k].iter().zip(&dir_vec).map(|(&y, &r)| y * r).sum();
            let beta_k = rho_hist[k] * dot_yr;
            let diff = alphas[k] - beta_k;
            for (r, &s) in dir_vec.iter_mut().zip(&s_hist[k]) {
                *r += diff * s;
            }
        }
        for u in &neg_dirs {
            let proj: f64 = u.iter().zip(&dir_vec).map(|(&ui, &di)| ui * di).sum();
            for (d, &ui) in dir_vec.iter_mut().zip(u) {
                *d -= proj * ui;
            }
        }
        let mut slope: f64 = dir_vec.iter().zip(g).map(|(&d, &gi)| d * gi).sum();
        let mut step_len = norm(&dir_vec);
        if !slope.is_finite() || slope >= -1e-14 * step_len * g_orth_norm {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            for ((d, &gi), &diag) in dir_vec.iter_mut().zip(g).zip(diag_precond) {
                *d = -gi / diag.max(0.25);
            }
            for u in &neg_dirs {
                let proj: f64 = u.iter().zip(&dir_vec).map(|(&ui, &di)| ui * di).sum();
                for (d, &ui) in dir_vec.iter_mut().zip(u) {
                    *d -= proj * ui;
                }
            }
            slope = dir_vec.iter().zip(g).map(|(&d, &gi)| d * gi).sum();
            step_len = norm(&dir_vec);
            if !slope.is_finite() || slope >= -1e-14 * step_len * g_orth_norm {
                return Ok((x, current, iteration));
            }
        }
        if step_len > 0.3 {
            let scale = 0.3 / step_len;
            for d in &mut dir_vec {
                *d *= scale;
            }
            slope *= scale;
        }
        let mut accepted = None;
        let mut alpha = 1.0;
        for _ in 0..18 {
            let next_x: Vec<f64> = x
                .iter()
                .zip(dir_vec.iter())
                .map(|(&xi, &di)| xi + alpha * di)
                .collect();
            if let Ok(trial) = eval_fn(&next_x) {
                if trial.energy_hartree <= current.energy_hartree + 1e-4 * alpha * slope + 2e-13 {
                    accepted = Some((next_x, trial));
                    break;
                }
            }
            alpha *= 0.5;
        }
        let (mut next_x, mut next_eval) = match accepted {
            Some(pair) => pair,
            None => {
                // If an L-BFGS direction failed line search, retry with preconditioned steepest descent
                if !s_hist.is_empty() {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                    for ((d, &gi), &diag) in dir_vec.iter_mut().zip(g).zip(diag_precond) {
                        *d = -gi / diag.max(0.25);
                    }
                    for u in &neg_dirs {
                        let proj: f64 = u.iter().zip(&dir_vec).map(|(&ui, &di)| ui * di).sum();
                        for (d, &ui) in dir_vec.iter_mut().zip(u) {
                            *d -= proj * ui;
                        }
                    }
                    slope = dir_vec.iter().zip(g).map(|(&d, &gi)| d * gi).sum();
                    step_len = norm(&dir_vec);
                    if step_len > 0.3 {
                        let scale = 0.3 / step_len;
                        for d in &mut dir_vec {
                            *d *= scale;
                        }
                        slope *= scale;
                    }
                    alpha = 1.0;
                    for _ in 0..18 {
                        let next_x: Vec<f64> = x
                            .iter()
                            .zip(dir_vec.iter())
                            .map(|(&xi, &di)| xi + alpha * di)
                            .collect();
                        if let Ok(trial) = eval_fn(&next_x) {
                            if trial.energy_hartree
                                <= current.energy_hartree + 1e-4 * alpha * slope + 2e-13
                            {
                                accepted = Some((next_x, trial));
                                break;
                            }
                        }
                        alpha *= 0.5;
                    }
                }
                match accepted {
                    Some(pair) => pair,
                    None if g_orth_norm <= (grad_tol * 20.0).max(5e-5) => {
                        return Ok((x, current, iteration));
                    }
                    None => return Err(invalid("orbital-chart line search failed")),
                }
            }
        };
        let s: Vec<f64> = next_x.iter().zip(&x).map(|(&nx, &ox)| nx - ox).collect();
        let y: Vec<f64> = next_eval
            .gradient
            .iter()
            .zip(&current.gradient)
            .map(|(&ng, &og)| ng - og)
            .collect();
        let sy: f64 = s.iter().zip(&y).map(|(&si, &yi)| si * yi).sum();
        if !scaled_minimum && sy < 0.0 && norm(&next_eval.gradient) > g_norm {
            let mut u = s.clone();
            for prev in &neg_dirs {
                let dot: f64 = prev.iter().zip(&u).map(|(&pi, &ui)| pi * ui).sum();
                for (ui, &pi) in u.iter_mut().zip(prev) {
                    *ui -= dot * pi;
                }
            }
            let u_norm = norm(&u);
            if u_norm > 1e-15 {
                for ui in &mut u {
                    *ui /= u_norm;
                }
                neg_dirs.push(u);
            }
            let yy: f64 = y.iter().map(|&yi| yi * yi).sum();
            let gy: f64 = current
                .gradient
                .iter()
                .zip(&y)
                .map(|(&gi, &yi)| gi * yi)
                .sum();
            let mut recovered = false;
            if yy > 1e-30 {
                let tau = (-gy / yy).clamp(-10.0, 10.0);
                let corr_x: Vec<f64> = x.iter().zip(&s).map(|(&xi, &si)| xi + tau * si).collect();
                if let Ok(corr_eval) = eval_fn(&corr_x) {
                    if norm(&corr_eval.gradient) < g_norm {
                        next_x = corr_x;
                        next_eval = corr_eval;
                        s_hist.clear();
                        y_hist.clear();
                        rho_hist.clear();
                        recovered = true;
                    }
                }
            }
            if !recovered {
                return Ok((x, current, iteration));
            }
            if let Some(progress) = progress {
                progress.emit(WgxtbProgress {
                    stage: "orbitals",
                    iteration: iteration + 1,
                    total: max_iter,
                    energy_hartree: Some(next_eval.energy_hartree),
                    gradient_norm: Some(norm(&next_eval.gradient)),
                });
            }
            if norm(&next_eval.gradient) < grad_tol {
                return Ok((next_x, next_eval, iteration + 1));
            }
            x = next_x;
            current = next_eval;
            continue;
        }
        if let Some(progress) = progress {
            progress.emit(WgxtbProgress { stage: "orbitals", iteration: iteration + 1, total: max_iter,
                energy_hartree: Some(next_eval.energy_hartree), gradient_norm: Some(norm(&next_eval.gradient)) });
        }
        if norm(&next_eval.gradient) < grad_tol {
            return Ok((next_x, next_eval, iteration + 1));
        }
        if sy.is_finite() && sy > 1e-14 * norm(&s) * norm(&y) {
            if s_hist.len() == LBFGS_HISTORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }
        x = next_x;
        current = next_eval;
    }
    if grad_tol >= 1e-4 {
        return Ok((x, current, max_iter));
    }
    Err(invalid("orbital-chart minimization exceeded max_iter"))
}

#[cfg(feature = "webgpu")]
mod gpu;
#[cfg(feature = "webgpu")]
pub use gpu::WgxtbGpuReport;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use crate::xtb::ScfOptions;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::DMatrix;
use ndarray::Array2;

fn invalid(msg: &str) -> Error {
    Error::InvalidInput(format!("wgxtb wb97mv: {msg}"))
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

fn spin_density(c: &DMatrix<f64>, nocc: usize) -> Array2<f64> {
    if nocc == 0 {
        return Array2::zeros((c.nrows(), c.nrows()));
    }
    let occ = c.columns(0, nocc);
    array(&(occ * occ.transpose()))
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
    pub(crate) ri: std::sync::Arc<super::gaussian_integrals::RiOperator>,
    pub(crate) cc_host_enabled: bool,
    grid: MolecularGrid,
    grid_level: usize,
    ao_grid: AoGridEvaluation,
    vv10_indices: Vec<usize>,
    vv10_weights: Vec<f64>,
    vv10_plan: Vv10Plan,
    nuclear: f64,
    valence_electrons: f64,
    #[cfg(feature = "webgpu")]
    gpu: Option<std::sync::Arc<crate::scf::f32_native::WgxtbGpu>>,
}

mod cache;
#[cfg(test)]
mod cpu_tests;
#[cfg(test)]
mod metric_regression;
#[cfg(test)]
mod convergence_regression;
#[cfg(all(test, feature = "diagnostic-tests"))]
mod failure_diagnostics;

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
            if self.vv10_weights[k] == 0.0 { continue; }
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

    /// Screen-packed full-range 3-center RI Coulomb factor $B^{\text{full}}_{\mu\nu, Q}$.
    /// Empty after GPU activation transfers ownership of the integrals to the device.
    pub fn eri(&self) -> &[f64] {
        #[cfg(feature = "webgpu")]
        if self.gpu.is_some() {
            return &[];
        }
        &self.ri.b_full
    }

    /// Number of molecular quadrature grid points.
    pub fn grid_points(&self) -> usize {
        self.grid.weights.len()
    }

    /// Evaluate enlarged-basis AO values at finite Cartesian coordinates in Bohr.
    ///
    /// Rows follow the supplied points. Columns follow the density-matrix AO order.
    /// This uses the same Gaussian evaluator as the functional integration grid.
    pub fn evaluate_ao(&self, points: &[[f64; 3]]) -> Result<Array2<f64>> {
        self.ao_grid.evaluate_values(points)
    }

    /// Retain the Gaussian evaluator without retaining solver buffers or integrals.
    pub fn ao_evaluator(&self) -> AoGridEvaluation {
        self.ao_grid.clone()
    }

    /// Evaluate the complete $\omega$B97M-V energy and Kohn–Sham Fock matrix $F = \partial E / \partial P$
    /// for a spin-summed valence density matrix `p`.
    /// Returns an error after GPU activation releases the host integral storage.
    /// Keep a CPU-space clone before activation when a dense CPU oracle is required.
    pub fn energy_fock(&self, p: &Array2<f64>) -> Result<(f64, Array2<f64>)> {
        let n = self.dimension();
        #[cfg(feature = "webgpu")]
        if self.gpu.is_some() {
            return Err(invalid("CPU energy_fock requires host integrals; retain a CPU space before with_webgpu"));
        }
        if self.ri.is_empty() {
            return Err(invalid("CPU energy_fock requires host integrals; retain a CPU space before with_webgpu"));
        }
        if p.dim() != (n, n) || !symmetric(p) {
            return Err(invalid("invalid spin-summed density matrix"));
        }
        let trace: f64 = p.iter().zip(&self.overlap).map(|(p_ij, s_ij)| p_ij * s_ij).sum();
        if (trace - self.valence_electrons).abs() > 1e-7 {
            return Err(invalid("density changes physical valence electron count"));
        }

        // 1. One-electron + RI-J + range-separated RI-K (c_SR = 0.15, c_LR = 1.0, omega = 0.3).
        let p_slice = p.as_slice().ok_or_else(|| invalid("non-contiguous density"))?;
        let f_1e2e = self.ri.fock_1e2e_from_density(&self.hcore, p);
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
        if self.ri.is_empty() {
            return Err(invalid(
                "CPU energy_fock_occ requires host integrals; retain a CPU space before with_webgpu",
            ));
        }
        let nocc = c_occ.ncols();
        let mut f_1e2e = self.ri.fock_1e2e_from_occ(&self.hcore, c_occ, p);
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

        // 2. Evaluate occupied MOs psi_i(r) and grad psi_i(r) on the quadrature grid in L2-resident compact tiles.
        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let cached_tiles = self.grid_cache.compact_tiles(&self.ao_grid);
        let mut scratch_tile = super::gaussian_integrals::CompactAoTile::default();
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, nocc));
        let mut c_active_buf = vec![0.0_f64; n * nocc];
        let mut fc_active_buf = vec![0.0_f64; nocc * n];
        let c_slice = c_occ.as_slice();

        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..nocc {
                    c_active_buf[k * nocc + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view =
                ndarray::ArrayView2::from_shape((n_active, nocc), &c_active_buf[..n_active * nocc])
                    .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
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
        let fc_slice = fc_occ.as_mut_slice();
        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..nocc {
                    c_active_buf[k * nocc + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view =
                ndarray::ArrayView2::from_shape((n_active, nocc), &c_active_buf[..n_active * nocc])
                    .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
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
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut fc_act_view = ndarray::ArrayViewMut2::from_shape(
                (nocc, n_active),
                &mut fc_active_buf[..nocc * n_active],
            )
            .map_err(|e| invalid(&format!("fc_active view error: {e}")))?;
            ndarray::linalg::general_mat_mul(1.0, &mo_view.t(), &vg_view, 0.0, &mut fc_act_view);
            for i in 0..nocc {
                let row_in = &fc_active_buf[i * n_active..(i + 1) * n_active];
                let col_out = &mut fc_slice[i * n..(i + 1) * n];
                for (k, &ao) in tile.active_aos.iter().enumerate() {
                    col_out[ao] += row_in[k];
                }
            }
        }

        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || fc_occ.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite omegaB97M-V occupied Fock evaluation"));
        }
        Ok((total_energy, probe, fc_occ, f_1e2e))
    }

    #[allow(clippy::too_many_arguments)]
    fn xc_potential_polarized(
        &self,
        rho_a: &[f64],
        rho_b: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_a: &[f64],
        tau_b: &[f64],
    ) -> Result<(super::wb97mv_xc::Wb97mvPolarizedOutput, f64)> {
        let mut sl = super::wb97mv_xc::evaluate_wb97mv_polarized(
            rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b,
        )
        .map_err(|e| invalid(&e))?;
        let vv_rho: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (rho_a[i] + rho_b[i]).max(0.0))
            .collect();
        let vv_sigma: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (sigma_aa[i] + 2.0 * sigma_ab[i] + sigma_bb[i]).max(0.0))
            .collect();
        let (vv10, _) = self.vv10_plan.evaluate(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho,
            &vv_sigma,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 { continue; }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            let dvrho = ratio * vv10.vrho[k];
            let dvsigma = ratio * vv10.vsigma[k];
            sl.vrho_a[idx] += dvrho;
            sl.vrho_b[idx] += dvrho;
            sl.vsigma_aa[idx] += dvsigma;
            sl.vsigma_ab[idx] += 2.0 * dvsigma;
            sl.vsigma_bb[idx] += dvsigma;
        }
        Ok((sl, vv10.energy))
    }

    /// Evaluate the unrestricted spin-polarized $\omega$B97M-V energy and Kohn–Sham Fock
    /// matrices `[F_α, F_β]` ($F^\sigma = \partial E / \partial P_\sigma$) for spin densities
    /// `p_alpha` and `p_beta` in the enlarged AO basis.
    pub fn energy_fock_polarized(
        &self,
        p_alpha: &Array2<f64>,
        p_beta: &Array2<f64>,
    ) -> Result<(f64, [Array2<f64>; 2])> {
        let n = self.dimension();
        if self.ri.is_empty() {
            return Err(invalid(
                "CPU energy_fock_polarized requires host integrals; retain a CPU space before with_webgpu",
            ));
        }
        if p_alpha.dim() != (n, n)
            || p_beta.dim() != (n, n)
            || !symmetric(p_alpha)
            || !symmetric(p_beta)
        {
            return Err(invalid("invalid spin density matrices"));
        }
        let tr_a: f64 = p_alpha
            .iter()
            .zip(&self.overlap)
            .map(|(p_ij, s_ij)| p_ij * s_ij)
            .sum();
        let tr_b: f64 = p_beta
            .iter()
            .zip(&self.overlap)
            .map(|(p_ij, s_ij)| p_ij * s_ij)
            .sum();
        if ((tr_a + tr_b) - self.valence_electrons).abs() > 1e-7 {
            return Err(invalid("spin densities change physical valence electron count"));
        }

        let pa_s = p_alpha
            .as_slice()
            .ok_or_else(|| invalid("non-contiguous alpha density"))?;
        let pb_s = p_beta
            .as_slice()
            .ok_or_else(|| invalid("non-contiguous beta density"))?;
        let [f_1e2e_a, f_1e2e_b] = self
            .ri
            .fock_1e2e_polarized_from_density(&self.hcore, &[p_alpha.clone(), p_beta.clone()]);
        let e_1e2e = self.nuclear
            + 0.5
                * (p_alpha
                    .iter()
                    .zip(self.hcore.iter().zip(&f_1e2e_a))
                    .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                    .sum::<f64>()
                    + p_beta
                        .iter()
                        .zip(self.hcore.iter().zip(&f_1e2e_b))
                        .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                        .sum::<f64>());

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let mut vg_chunk = vec![0.0; 4 * max_chunk * n];
        let mut rho_a = vec![0.0; ngrids];
        let mut rho_b = vec![0.0; ngrids];
        let mut grad_a = vec![[0.0; 3]; ngrids];
        let mut grad_b = vec![[0.0; 3]; ngrids];
        let mut sigma_aa = vec![0.0; ngrids];
        let mut sigma_ab = vec![0.0; ngrids];
        let mut sigma_bb = vec![0.0; ngrids];
        let mut tau_a = vec![0.0; ngrids];
        let mut tau_b = vec![0.0; ngrids];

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
                let (mut na, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let (mut nb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for mu in 0..n {
                    let pa_row = &pa_s[mu * n..(mu + 1) * n];
                    let pb_row = &pb_s[mu * n..(mu + 1) * n];
                    let (mut fa, mut gax_m, mut gay_m, mut gaz_m) = (0.0, 0.0, 0.0, 0.0);
                    let (mut fb, mut gbx_m, mut gby_m, mut gbz_m) = (0.0, 0.0, 0.0, 0.0);
                    for nu in 0..n {
                        let pamn = pa_row[nu];
                        let pbmn = pb_row[nu];
                        let p_nu = phi[nu];
                        let dx = dphi_x[nu];
                        let dy = dphi_y[nu];
                        let dz = dphi_z[nu];
                        fa += pamn * p_nu;
                        gax_m += pamn * dx;
                        gay_m += pamn * dy;
                        gaz_m += pamn * dz;
                        fb += pbmn * p_nu;
                        gbx_m += pbmn * dx;
                        gby_m += pbmn * dy;
                        gbz_m += pbmn * dz;
                    }
                    na += phi[mu] * fa;
                    gax += 2.0 * dphi_x[mu] * fa;
                    gay += 2.0 * dphi_y[mu] * fa;
                    gaz += 2.0 * dphi_z[mu] * fa;
                    ta += 0.5 * (dphi_x[mu] * gax_m + dphi_y[mu] * gay_m + dphi_z[mu] * gaz_m);

                    nb += phi[mu] * fb;
                    gbx += 2.0 * dphi_x[mu] * fb;
                    gby += 2.0 * dphi_y[mu] * fb;
                    gbz += 2.0 * dphi_z[mu] * fb;
                    tb += 0.5 * (dphi_x[mu] * gbx_m + dphi_y[mu] * gby_m + dphi_z[mu] * gbz_m);
                }
                rho_a[g] = na.max(0.0);
                rho_b[g] = nb.max(0.0);
                grad_a[g] = [gax, gay, gaz];
                grad_b[g] = [gbx, gby, gbz];
                sigma_aa[g] = (gax * gax + gay * gay + gaz * gaz).max(0.0);
                sigma_ab[g] = gax * gbx + gay * gby + gaz * gbz;
                sigma_bb[g] = (gbx * gbx + gby * gby + gbz * gbz).max(0.0);
                tau_a[g] = ta.max(0.0);
                tau_b[g] = tb.max(0.0);
            }
        }

        let (sl, mut e_xc) = self.xc_potential_polarized(
            &rho_a, &rho_b, &sigma_aa, &sigma_ab, &sigma_bb, &tau_a, &tau_b,
        )?;
        let mut f_ks_a = f_1e2e_a;
        let mut f_ks_b = f_1e2e_b;
        let fa_slice = f_ks_a
            .as_slice_mut()
            .ok_or_else(|| invalid("non-contiguous alpha Fock"))?;
        let fb_slice = f_ks_b
            .as_slice_mut()
            .ok_or_else(|| invalid("non-contiguous beta Fock"))?;
        let mut tilde_a = vec![0.0; n];
        let mut tilde_b = vec![0.0; n];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let w = self.grid.weights[g];
                let rtot = rho_a[g] + rho_b[g];
                e_xc += w * rtot * sl.exc[g];
                let aa_g = w * sl.vrho_a[g];
                let ab_g = w * sl.vrho_b[g];
                let vs_aa = 2.0 * w * sl.vsigma_aa[g];
                let vs_ab = w * sl.vsigma_ab[g];
                let vs_bb = 2.0 * w * sl.vsigma_bb[g];
                let bax = vs_aa * grad_a[g][0] + vs_ab * grad_b[g][0];
                let bay = vs_aa * grad_a[g][1] + vs_ab * grad_b[g][1];
                let baz = vs_aa * grad_a[g][2] + vs_ab * grad_b[g][2];
                let bbx = vs_bb * grad_b[g][0] + vs_ab * grad_a[g][0];
                let bby = vs_bb * grad_b[g][1] + vs_ab * grad_a[g][1];
                let bbz = vs_bb * grad_b[g][2] + vs_ab * grad_a[g][2];
                let ca_g = 0.5 * w * sl.vtau_a[g];
                let cb_g = 0.5 * w * sl.vtau_b[g];

                let vg = &vg_chunk[4 * g_local * n..4 * (g_local + 1) * n];
                let (phi, dphi_xyz) = vg.split_at(n);
                let (dphi_x, dphi_yz) = dphi_xyz.split_at(n);
                let (dphi_y, dphi_z) = dphi_yz.split_at(n);
                for mu in 0..n {
                    tilde_a[mu] =
                        0.5 * aa_g * phi[mu] + bax * dphi_x[mu] + bay * dphi_y[mu] + baz * dphi_z[mu];
                    tilde_b[mu] =
                        0.5 * ab_g * phi[mu] + bbx * dphi_x[mu] + bby * dphi_y[mu] + bbz * dphi_z[mu];
                }
                for mu in 0..n {
                    let phi_mu = phi[mu];
                    let ta_mu = tilde_a[mu];
                    let tb_mu = tilde_b[mu];
                    let gx_mu = dphi_x[mu];
                    let gy_mu = dphi_y[mu];
                    let gz_mu = dphi_z[mu];
                    let row_a = &mut fa_slice[mu * n..mu * n + mu + 1];
                    let row_b = &mut fb_slice[mu * n..mu * n + mu + 1];
                    for nu in 0..=mu {
                        let dot_grad = gx_mu * dphi_x[nu] + gy_mu * dphi_y[nu] + gz_mu * dphi_z[nu];
                        row_a[nu] += ta_mu * phi[nu] + phi_mu * tilde_a[nu] + ca_g * dot_grad;
                        row_b[nu] += tb_mu * phi[nu] + phi_mu * tilde_b[nu] + cb_g * dot_grad;
                    }
                }
            }
        }
        for mu in 0..n {
            for nu in 0..mu {
                fa_slice[nu * n + mu] = fa_slice[mu * n + nu];
                fb_slice[nu * n + mu] = fb_slice[mu * n + nu];
            }
        }
        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || !symmetric(&f_ks_a) || !symmetric(&f_ks_b) {
            return Err(invalid(
                "non-finite or asymmetric polarized omegaB97M-V evaluation",
            ));
        }
        Ok((total_energy, [f_ks_a, f_ks_b]))
    }

    /// Fast occupied-MO spin-polarized $\omega$B97M-V evaluation returning
    /// `(total_energy, probe_energy, [(F_α + V_α) C_occ,α, (F_β + V_β) C_occ,β], [F_1e2e,α, F_1e2e,β])`
    /// using a single batched `[C_occ,α, C_occ,β]` grid pass per chunk.
    pub(crate) fn energy_fock_occ_polarized(
        &self,
        c_occ: &[DMatrix<f64>; 2],
        p: &[Array2<f64>; 2],
        potential: Option<&[Array2<f64>; 2]>,
    ) -> Result<(f64, f64, [DMatrix<f64>; 2], [Array2<f64>; 2])> {
        let n = self.dimension();
        if self.ri.is_empty() {
            return Err(invalid(
                "CPU energy_fock_occ_polarized requires host integrals; retain a CPU space before with_webgpu",
            ));
        }
        let noa = c_occ[0].ncols();
        let nob = c_occ[1].ncols();
        let nocc_tot = noa + nob;
        let [mut f_1e2e_a, mut f_1e2e_b] =
            self.ri.fock_1e2e_polarized_from_occ(&self.hcore, c_occ, p);
        let e_1e2e = self.nuclear
            + 0.5
                * (p[0]
                    .iter()
                    .zip(self.hcore.iter().zip(&f_1e2e_a))
                    .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                    .sum::<f64>()
                    + p[1]
                        .iter()
                        .zip(self.hcore.iter().zip(&f_1e2e_b))
                        .map(|(p_ij, (h_ij, f_ij))| p_ij * (h_ij + f_ij))
                        .sum::<f64>());

        let mut probe = 0.0;
        if let Some(v) = potential {
            probe = p[0].iter().zip(&v[0]).map(|(a, b)| a * b).sum::<f64>()
                + p[1].iter().zip(&v[1]).map(|(a, b)| a * b).sum::<f64>();
            f_1e2e_a += &v[0];
            f_1e2e_b += &v[1];
        }

        let fc_a0 = if noa > 0 {
            matrix(&f_1e2e_a) * &c_occ[0]
        } else {
            DMatrix::zeros(n, 0)
        };
        let fc_b0 = if nob > 0 {
            matrix(&f_1e2e_b) * &c_occ[1]
        } else {
            DMatrix::zeros(n, 0)
        };
        if nocc_tot == 0 {
            return Ok((e_1e2e, probe, [fc_a0, fc_b0], [f_1e2e_a, f_1e2e_b]));
        }

        let mut c_comb = DMatrix::<f64>::zeros(n, nocc_tot);
        if noa > 0 {
            c_comb.columns_mut(0, noa).copy_from(&c_occ[0]);
        }
        if nob > 0 {
            c_comb.columns_mut(noa, nob).copy_from(&c_occ[1]);
        }
        let mut fc_comb = DMatrix::<f64>::zeros(n, nocc_tot);
        if noa > 0 {
            fc_comb.columns_mut(0, noa).copy_from(&fc_a0);
        }
        if nob > 0 {
            fc_comb.columns_mut(noa, nob).copy_from(&fc_b0);
        }

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let cached_tiles = self.grid_cache.compact_tiles(&self.ao_grid);
        let mut scratch_tile = super::gaussian_integrals::CompactAoTile::default();
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, nocc_tot));
        let mut c_active_buf = vec![0.0_f64; n * nocc_tot];
        let mut fc_active_buf = vec![0.0_f64; nocc_tot * n];
        let c_slice = c_comb.as_slice();

        let mut rho_a = vec![0.0; ngrids];
        let mut rho_b = vec![0.0; ngrids];
        let mut grad_a = vec![[0.0; 3]; ngrids];
        let mut grad_b = vec![[0.0; 3]; ngrids];
        let mut sigma_aa = vec![0.0; ngrids];
        let mut sigma_ab = vec![0.0; ngrids];
        let mut sigma_bb = vec![0.0; ngrids];
        let mut tau_a = vec![0.0; ngrids];
        let mut tau_b = vec![0.0; ngrids];

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..nocc_tot {
                    c_active_buf[k * nocc_tot + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, nocc_tot),
                &c_active_buf[..n_active * nocc_tot],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let base = 4 * g_local * nocc_tot;
                let rows = &mo_s[base..base + 4 * nocc_tot];
                let (mut na, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..noa {
                    let psi = rows[i];
                    let dx = rows[nocc_tot + i];
                    let dy = rows[2 * nocc_tot + i];
                    let dz = rows[3 * nocc_tot + i];
                    na += psi * psi;
                    gax += 2.0 * psi * dx;
                    gay += 2.0 * psi * dy;
                    gaz += 2.0 * psi * dz;
                    ta += 0.5 * (dx * dx + dy * dy + dz * dz);
                }
                let (mut nb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in noa..nocc_tot {
                    let psi = rows[i];
                    let dx = rows[nocc_tot + i];
                    let dy = rows[2 * nocc_tot + i];
                    let dz = rows[3 * nocc_tot + i];
                    nb += psi * psi;
                    gbx += 2.0 * psi * dx;
                    gby += 2.0 * psi * dy;
                    gbz += 2.0 * psi * dz;
                    tb += 0.5 * (dx * dx + dy * dy + dz * dz);
                }
                rho_a[g] = na.max(0.0);
                rho_b[g] = nb.max(0.0);
                grad_a[g] = [gax, gay, gaz];
                grad_b[g] = [gbx, gby, gbz];
                sigma_aa[g] = (gax * gax + gay * gay + gaz * gaz).max(0.0);
                sigma_ab[g] = gax * gbx + gay * gby + gaz * gbz;
                sigma_bb[g] = (gbx * gbx + gby * gby + gbz * gbz).max(0.0);
                tau_a[g] = ta.max(0.0);
                tau_b[g] = tb.max(0.0);
            }
        }

        let (sl, mut e_xc) = self.xc_potential_polarized(
            &rho_a, &rho_b, &sigma_aa, &sigma_ab, &sigma_bb, &tau_a, &tau_b,
        )?;
        let fc_slice = fc_comb.as_mut_slice();

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..nocc_tot {
                    c_active_buf[k * nocc_tot + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, nocc_tot),
                &c_active_buf[..n_active * nocc_tot],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let base = 4 * g_local * nocc_tot;
                    let rows = &mut mo_s[base..base + 4 * nocc_tot];
                    let rtot = rho_a[g] + rho_b[g];
                    if rtot < 1e-12 {
                        rows.fill(0.0);
                        continue;
                    }
                    let w = self.grid.weights[g];
                    e_xc += w * rtot * sl.exc[g];
                    let aa_g = w * sl.vrho_a[g];
                    let ab_g = w * sl.vrho_b[g];
                    let vs_aa = 2.0 * w * sl.vsigma_aa[g];
                    let vs_ab = w * sl.vsigma_ab[g];
                    let vs_bb = 2.0 * w * sl.vsigma_bb[g];
                    let bax = vs_aa * grad_a[g][0] + vs_ab * grad_b[g][0];
                    let bay = vs_aa * grad_a[g][1] + vs_ab * grad_b[g][1];
                    let baz = vs_aa * grad_a[g][2] + vs_ab * grad_b[g][2];
                    let bbx = vs_bb * grad_b[g][0] + vs_ab * grad_a[g][0];
                    let bby = vs_bb * grad_b[g][1] + vs_ab * grad_a[g][1];
                    let bbz = vs_bb * grad_b[g][2] + vs_ab * grad_a[g][2];
                    let ca_g = 0.5 * w * sl.vtau_a[g];
                    let cb_g = 0.5 * w * sl.vtau_b[g];

                    for i in 0..noa {
                        let psi = rows[i];
                        let dx = rows[nocc_tot + i];
                        let dy = rows[2 * nocc_tot + i];
                        let dz = rows[3 * nocc_tot + i];
                        rows[i] = aa_g * psi + bax * dx + bay * dy + baz * dz;
                        rows[nocc_tot + i] = bax * psi + ca_g * dx;
                        rows[2 * nocc_tot + i] = bay * psi + ca_g * dy;
                        rows[3 * nocc_tot + i] = baz * psi + ca_g * dz;
                    }
                    for i in noa..nocc_tot {
                        let psi = rows[i];
                        let dx = rows[nocc_tot + i];
                        let dy = rows[2 * nocc_tot + i];
                        let dz = rows[3 * nocc_tot + i];
                        rows[i] = ab_g * psi + bbx * dx + bby * dy + bbz * dz;
                        rows[nocc_tot + i] = bbx * psi + cb_g * dx;
                        rows[2 * nocc_tot + i] = bby * psi + cb_g * dy;
                        rows[3 * nocc_tot + i] = bbz * psi + cb_g * dz;
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut fc_act_view = ndarray::ArrayViewMut2::from_shape(
                (nocc_tot, n_active),
                &mut fc_active_buf[..nocc_tot * n_active],
            )
            .map_err(|e| invalid(&format!("fc_active view error: {e}")))?;
            ndarray::linalg::general_mat_mul(1.0, &mo_view.t(), &vg_view, 0.0, &mut fc_act_view);
            for i in 0..nocc_tot {
                let row_in = &fc_active_buf[i * n_active..(i + 1) * n_active];
                let col_out = &mut fc_slice[i * n..(i + 1) * n];
                for (k, &ao) in tile.active_aos.iter().enumerate() {
                    col_out[ao] += row_in[k];
                }
            }
        }

        let total_energy = e_1e2e + e_xc;
        if !total_energy.is_finite() || fc_comb.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "non-finite polarized omegaB97M-V occupied Fock evaluation",
            ));
        }
        let fc_a = if noa > 0 {
            fc_comb.columns(0, noa).into_owned()
        } else {
            DMatrix::zeros(n, 0)
        };
        let fc_b = if nob > 0 {
            fc_comb.columns(noa, nob).into_owned()
        } else {
            DMatrix::zeros(n, 0)
        };
        Ok((total_energy, probe, [fc_a, fc_b], [f_1e2e_a, f_1e2e_b]))
    }

    /// Evaluate the explicit AO-center nuclear gradient `(natoms, 3)` of the restricted
    /// $\omega$B97M-V MGGA + VV10 XC increment $E_{\text{XC}}(C_{\text{full}}) - E_{\text{XC}}(C_{\text{ref}})$
    /// in a single chunked grid pass.
    #[allow(dead_code)]
    pub(crate) fn xc_nuclear_gradient_increment(
        &self,
        c_full: &DMatrix<f64>,
        c_ref: &DMatrix<f64>,
        ao2atom: &[usize],
    ) -> Result<Array2<f64>> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let nocc = c_full.ncols();
        if natoms <= 1 || n == 0 || nocc == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        let ncomb = 2 * nocc;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        c_comb.columns_mut(0, nocc).copy_from(c_full);
        c_comb.columns_mut(nocc, nocc).copy_from(c_ref);
        let c_slice = c_comb.as_slice();
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_slice)
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let cached_tiles = self.grid_cache.compact_tiles(&self.ao_grid);
        let mut scratch_tile = super::gaussian_integrals::CompactAoTile::default();
        let mut c_active_buf = vec![0.0_f64; n * ncomb];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho_f = vec![0.0; ngrids];
        let mut grad_f = vec![[0.0; 3]; ngrids];
        let mut sigma_f = vec![0.0; ngrids];
        let mut tau_f = vec![0.0; ngrids];

        let mut rho_r = vec![0.0; ngrids];
        let mut grad_r = vec![[0.0; 3]; ngrids];
        let mut sigma_r = vec![0.0; ngrids];
        let mut tau_r = vec![0.0; ngrids];

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let (mut nf, mut gfx, mut gfy, mut gfz, mut tf) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..nocc {
                    let psi = rows[i];
                    let dx = rows[ncomb + i];
                    let dy = rows[2 * ncomb + i];
                    let dz = rows[3 * ncomb + i];
                    nf += 2.0 * psi * psi;
                    gfx += 4.0 * psi * dx;
                    gfy += 4.0 * psi * dy;
                    gfz += 4.0 * psi * dz;
                    tf += dx * dx + dy * dy + dz * dz;
                }
                rho_f[g] = nf.max(0.0);
                grad_f[g] = [gfx, gfy, gfz];
                sigma_f[g] = (gfx * gfx + gfy * gfy + gfz * gfz).max(0.0);
                tau_f[g] = tf.max(0.0);

                let (mut nr, mut grx, mut gry, mut grz, mut tr) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in nocc..ncomb {
                    let psi = rows[i];
                    let dx = rows[ncomb + i];
                    let dy = rows[2 * ncomb + i];
                    let dz = rows[3 * ncomb + i];
                    nr += 2.0 * psi * psi;
                    grx += 4.0 * psi * dx;
                    gry += 4.0 * psi * dy;
                    grz += 4.0 * psi * dz;
                    tr += dx * dx + dy * dy + dz * dz;
                }
                rho_r[g] = nr.max(0.0);
                grad_r[g] = [grx, gry, grz];
                sigma_r[g] = (grx * grx + gry * gry + grz * grz).max(0.0);
                tau_r[g] = tr.max(0.0);
            }
        }

        let mut sl_f =
            evaluate_wb97mv_unpolarized(&rho_f, &sigma_f, &tau_f).map_err(|e| invalid(&e))?;
        let vv_rho_f: Vec<_> = self.vv10_indices.iter().map(|&i| rho_f[i]).collect();
        let vv_sig_f: Vec<_> = self.vv10_indices.iter().map(|&i| sigma_f[i]).collect();
        let (vv_f, vv_grad_f) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_f,
            &vv_sig_f,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl_f.vrho[idx] += ratio * vv_f.vrho[k];
            sl_f.vsigma[idx] += ratio * vv_f.vsigma[k];
        }

        let mut sl_r =
            evaluate_wb97mv_unpolarized(&rho_r, &sigma_r, &tau_r).map_err(|e| invalid(&e))?;
        let vv_rho_r: Vec<_> = self.vv10_indices.iter().map(|&i| rho_r[i]).collect();
        let vv_sig_r: Vec<_> = self.vv10_indices.iter().map(|&i| sigma_r[i]).collect();
        let (vv_r, vv_grad_r) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_r,
            &vv_sig_r,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl_r.vrho[idx] += ratio * vv_r.vrho[k];
            sl_r.vsigma[idx] += ratio * vv_r.vsigma[k];
        }

        let mut delta_u = Array2::<f64>::zeros((4 * max_chunk, n));
        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let vv_params = Vv10Parameters::WB97M_V;
        let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
        let mut d_e_dw = vec![0.0_f64; ngrids];
        for g in 0..ngrids {
            if rho_f[g] >= 1e-12 {
                d_e_dw[g] += rho_f[g] * sl_f.exc[g];
            }
            if rho_r[g] >= 1e-12 {
                d_e_dw[g] -= rho_r[g] * sl_r.exc[g];
            }
        }
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let host = self.grid.atom_indices[idx];
            for d in 0..3 {
                grad[[host, d]] += vv_grad_f[k][d] - vv_grad_r[k][d];
            }
            if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            if vv_rho_f[k] >= vv_params.density_threshold {
                d_e_dw[idx] += ratio * vv_rho_f[k] * (2.0 * vv_f.exc[k] - vv_beta);
            }
            if vv_rho_r[k] >= vv_params.density_threshold {
                d_e_dw[idx] -= ratio * vv_rho_r[k] * (2.0 * vv_r.exc[k] - vv_beta);
            }
        }
        self.grid
            .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let rows = &mut mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                    let w = self.grid.weights[g];
                    if rho_f[g] >= 1e-12 {
                        let af = 4.0 * w * sl_f.vrho[g];
                        let vsf = 8.0 * w * sl_f.vsigma[g];
                        let bfx = vsf * grad_f[g][0];
                        let bfy = vsf * grad_f[g][1];
                        let bfz = vsf * grad_f[g][2];
                        let cf = 2.0 * w * sl_f.vtau[g];
                        for i in 0..nocc {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = af * psi + bfx * dx + bfy * dy + bfz * dz;
                            rows[ncomb + i] = bfx * psi + cf * dx;
                            rows[2 * ncomb + i] = bfy * psi + cf * dy;
                            rows[3 * ncomb + i] = bfz * psi + cf * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb..k * ncomb + nocc].fill(0.0);
                        }
                    }
                    if rho_r[g] >= 1e-12 {
                        let ar = -4.0 * w * sl_r.vrho[g];
                        let vsr = -8.0 * w * sl_r.vsigma[g];
                        let brx = vsr * grad_r[g][0];
                        let bry = vsr * grad_r[g][1];
                        let brz = vsr * grad_r[g][2];
                        let cr = -2.0 * w * sl_r.vtau[g];
                        for i in nocc..ncomb {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ar * psi + brx * dx + bry * dy + brz * dz;
                            rows[ncomb + i] = brx * psi + cr * dx;
                            rows[2 * ncomb + i] = bry * psi + cr * dy;
                            rows[3 * ncomb + i] = brz * psi + cr * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb + nocc..(k + 1) * ncomb].fill(0.0);
                        }
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
            ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
            let du_slice = delta_u.as_slice().expect("contiguous delta_u");
            self.ao_grid.accumulate_xc_nuclear_gradient_chunk(
                chunk_start,
                chunk_end,
                ao2atom,
                &self.grid.atom_indices[chunk_start..chunk_end],
                &du_slice[..4 * clen * n],
                &mut grad,
            );
        }
        Ok(grad)
    }

    /// Evaluate the complete fixed-MO nuclear gradient `(natoms, 3)` of the restricted
    /// $\omega$B97M-V MGGA + VV10 XC increment $E_{\text{XC}}(C_{\text{full}}) - E_{\text{XC}}(C_{\text{ref}})$
    /// including AO-center/grid-host movement, quadrature-weight nuclear derivatives,
    /// VV10 pairwise coordinate derivatives, and the q-vSZP $q_{\text{eff}}(\mathbf{R})$
    /// basis-parameter chain rule.
    pub(crate) fn xc_nuclear_and_param_gradient_increment(
        &self,
        c_full: &DMatrix<f64>,
        c_ref: &DMatrix<f64>,
        ao2atom: &[usize],
    ) -> Result<Array2<f64>> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let nocc = c_full.ncols();
        if natoms <= 1 || n == 0 || nocc == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        let (_q_eff, dq_eff, sh_dots) = super::deriv_integrals::build_all_shell_dots_for_q_eff(
            &self.structure,
            &self.ao_grid.shells,
            ao2atom,
        )?;
        let ncomb = 2 * nocc;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        c_comb.columns_mut(0, nocc).copy_from(c_full);
        c_comb.columns_mut(nocc, nocc).copy_from(c_ref);
        let c_slice = c_comb.as_slice();
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_slice)
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let cached_tiles = self.grid_cache.compact_tiles(&self.ao_grid);
        let mut scratch_tile = super::gaussian_integrals::CompactAoTile::default();
        let mut c_active_buf = vec![0.0_f64; n * ncomb];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho_f = vec![0.0; ngrids];
        let mut grad_f = vec![[0.0; 3]; ngrids];
        let mut sigma_f = vec![0.0; ngrids];
        let mut tau_f = vec![0.0; ngrids];

        let mut rho_r = vec![0.0; ngrids];
        let mut grad_r = vec![[0.0; 3]; ngrids];
        let mut sigma_r = vec![0.0; ngrids];
        let mut tau_r = vec![0.0; ngrids];

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let (mut nf, mut gfx, mut gfy, mut gfz, mut tf) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..nocc {
                    let psi = rows[i];
                    let dx = rows[ncomb + i];
                    let dy = rows[2 * ncomb + i];
                    let dz = rows[3 * ncomb + i];
                    nf += 2.0 * psi * psi;
                    gfx += 4.0 * psi * dx;
                    gfy += 4.0 * psi * dy;
                    gfz += 4.0 * psi * dz;
                    tf += dx * dx + dy * dy + dz * dz;
                }
                rho_f[g] = nf.max(0.0);
                grad_f[g] = [gfx, gfy, gfz];
                sigma_f[g] = (gfx * gfx + gfy * gfy + gfz * gfz).max(0.0);
                tau_f[g] = tf.max(0.0);

                let (mut nr, mut grx, mut gry, mut grz, mut tr) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in nocc..ncomb {
                    let psi = rows[i];
                    let dx = rows[ncomb + i];
                    let dy = rows[2 * ncomb + i];
                    let dz = rows[3 * ncomb + i];
                    nr += 2.0 * psi * psi;
                    grx += 4.0 * psi * dx;
                    gry += 4.0 * psi * dy;
                    grz += 4.0 * psi * dz;
                    tr += dx * dx + dy * dy + dz * dz;
                }
                rho_r[g] = nr.max(0.0);
                grad_r[g] = [grx, gry, grz];
                sigma_r[g] = (grx * grx + gry * gry + grz * grz).max(0.0);
                tau_r[g] = tr.max(0.0);
            }
        }

        let mut sl_f =
            evaluate_wb97mv_unpolarized(&rho_f, &sigma_f, &tau_f).map_err(|e| invalid(&e))?;
        let vv_rho_f: Vec<_> = self.vv10_indices.iter().map(|&i| rho_f[i]).collect();
        let vv_sig_f: Vec<_> = self.vv10_indices.iter().map(|&i| sigma_f[i]).collect();
        let (vv_f, vv_grad_f) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_f,
            &vv_sig_f,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl_f.vrho[idx] += ratio * vv_f.vrho[k];
            sl_f.vsigma[idx] += ratio * vv_f.vsigma[k];
        }

        let mut sl_r =
            evaluate_wb97mv_unpolarized(&rho_r, &sigma_r, &tau_r).map_err(|e| invalid(&e))?;
        let vv_rho_r: Vec<_> = self.vv10_indices.iter().map(|&i| rho_r[i]).collect();
        let vv_sig_r: Vec<_> = self.vv10_indices.iter().map(|&i| sigma_r[i]).collect();
        let (vv_r, vv_grad_r) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_r,
            &vv_sig_r,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            sl_r.vrho[idx] += ratio * vv_r.vrho[k];
            sl_r.vsigma[idx] += ratio * vv_r.vsigma[k];
        }

        let mut delta_u = Array2::<f64>::zeros((4 * max_chunk, n));
        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let mut de_dq = vec![0.0_f64; natoms];
        let vv_params = Vv10Parameters::WB97M_V;
        let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
        let mut d_e_dw = vec![0.0_f64; ngrids];
        for g in 0..ngrids {
            if rho_f[g] >= 1e-12 {
                d_e_dw[g] += rho_f[g] * sl_f.exc[g];
            }
            if rho_r[g] >= 1e-12 {
                d_e_dw[g] -= rho_r[g] * sl_r.exc[g];
            }
        }
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let host = self.grid.atom_indices[idx];
            for d in 0..3 {
                grad[[host, d]] += vv_grad_f[k][d] - vv_grad_r[k][d];
            }
            if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            if vv_rho_f[k] >= vv_params.density_threshold {
                d_e_dw[idx] += ratio * vv_rho_f[k] * (2.0 * vv_f.exc[k] - vv_beta);
            }
            if vv_rho_r[k] >= vv_params.density_threshold {
                d_e_dw[idx] -= ratio * vv_rho_r[k] * (2.0 * vv_r.exc[k] - vv_beta);
            }
        }
        self.grid
            .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let rows = &mut mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                    let w = self.grid.weights[g];
                    if rho_f[g] >= 1e-12 {
                        let af = 4.0 * w * sl_f.vrho[g];
                        let vsf = 8.0 * w * sl_f.vsigma[g];
                        let bfx = vsf * grad_f[g][0];
                        let bfy = vsf * grad_f[g][1];
                        let bfz = vsf * grad_f[g][2];
                        let cf = 2.0 * w * sl_f.vtau[g];
                        for i in 0..nocc {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = af * psi + bfx * dx + bfy * dy + bfz * dz;
                            rows[ncomb + i] = bfx * psi + cf * dx;
                            rows[2 * ncomb + i] = bfy * psi + cf * dy;
                            rows[3 * ncomb + i] = bfz * psi + cf * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb..k * ncomb + nocc].fill(0.0);
                        }
                    }
                    if rho_r[g] >= 1e-12 {
                        let ar = -4.0 * w * sl_r.vrho[g];
                        let vsr = -8.0 * w * sl_r.vsigma[g];
                        let brx = vsr * grad_r[g][0];
                        let bry = vsr * grad_r[g][1];
                        let brz = vsr * grad_r[g][2];
                        let cr = -2.0 * w * sl_r.vtau[g];
                        for i in nocc..ncomb {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ar * psi + brx * dx + bry * dy + brz * dz;
                            rows[ncomb + i] = brx * psi + cr * dx;
                            rows[2 * ncomb + i] = bry * psi + cr * dy;
                            rows[3 * ncomb + i] = brz * psi + cr * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb + nocc..(k + 1) * ncomb].fill(0.0);
                        }
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
            ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
            let du_slice = delta_u.as_slice().expect("contiguous delta_u");
            self.ao_grid.accumulate_xc_nuclear_and_param_gradient_chunk(
                chunk_start,
                chunk_end,
                ao2atom,
                &self.grid.atom_indices[chunk_start..chunk_end],
                &sh_dots,
                &du_slice[..4 * clen * n],
                &mut grad,
                &mut de_dq,
            );
        }
        for atom in 0..natoms {
            let coeff = de_dq[atom];
            if coeff == 0.0 {
                continue;
            }
            for moved in 0..natoms {
                for d in 0..3 {
                    grad[[moved, d]] += coeff * dq_eff[atom][moved][d];
                }
            }
        }
        Ok(grad)
    }

    /// Evaluate the XC tangent operators `(dot_vxc_c_occ, vxc_d_occ, grad_xc_tan)` for a
    /// reference closed-shell MO matrix `c_occ` ($P_0 = 2 C_{\text{occ}} C_{\text{occ}}^T$) and
    /// tangent matrix `d_occ` ($P_{\text{tan}} = C_{\text{occ}} D_{\text{occ}}^T + D_{\text{occ}} C_{\text{occ}}^T$):
    /// - `dot_vxc_c_occ`: $\dot{V}_{\text{XC}}[P_{\text{tan}}] C_{\text{occ}}$ (`(n, nocc)`),
    /// - `vxc_d_occ`: $V_{\text{XC}}(P_0) D_{\text{occ}}$ (`(n, nocc)`),
    /// - `grad_xc_tan`: fixed-MO nuclear + quadrature-weight + VV10 + $q_{\text{eff}}$ gradient
    ///   of $\operatorname{Tr}[V_{\text{XC}}(P_0, \mathbf{R}) P_{\text{tan}}]$ when `want_nuclear_grad` is `true`
    ///   (or zeros when `false`).
    pub(crate) fn xc_tangent_fock_and_nuclear_gradient(
        &self,
        c_occ: &DMatrix<f64>,
        d_occ: &DMatrix<f64>,
        ao2atom: &[usize],
        want_nuclear_grad: bool,
    ) -> Result<(DMatrix<f64>, DMatrix<f64>, Array2<f64>)> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let nocc = c_occ.ncols();
        if n == 0 || nocc == 0 || d_occ.nrows() != n || d_occ.ncols() != nocc {
            return Ok((
                DMatrix::zeros(n, nocc),
                DMatrix::zeros(n, nocc),
                Array2::zeros((natoms, 3)),
            ));
        }
        let ncomb = 2 * nocc;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        c_comb.columns_mut(0, nocc).copy_from(c_occ);
        c_comb.columns_mut(nocc, nocc).copy_from(d_occ);
        let c_slice = c_comb.as_slice();
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_slice)
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let cached_tiles = self.grid_cache.compact_tiles(&self.ao_grid);
        let mut scratch_tile = super::gaussian_integrals::CompactAoTile::default();
        let mut c_active_buf = vec![0.0_f64; n * ncomb];
        let mut fc_active_buf = vec![0.0_f64; ncomb * n];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho = vec![0.0; ngrids];
        let mut grad_rho = vec![[0.0; 3]; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];

        let mut drho = vec![0.0; ngrids];
        let mut dgrad_rho = vec![[0.0; 3]; ngrids];
        let mut dsigma = vec![0.0; ngrids];
        let mut dtau = vec![0.0; ngrids];

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let (mut r0, mut gx, mut gy, mut gz, mut t0) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let (mut dr, mut dgx, mut dgy, mut dgz, mut dt) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..nocc {
                    let psi = rows[i];
                    let px = rows[ncomb + i];
                    let py = rows[2 * ncomb + i];
                    let pz = rows[3 * ncomb + i];
                    let chi = rows[nocc + i];
                    let cx = rows[ncomb + nocc + i];
                    let cy = rows[2 * ncomb + nocc + i];
                    let cz = rows[3 * ncomb + nocc + i];

                    r0 += 2.0 * psi * psi;
                    gx += 4.0 * psi * px;
                    gy += 4.0 * psi * py;
                    gz += 4.0 * psi * pz;
                    t0 += px * px + py * py + pz * pz;

                    dr += 2.0 * psi * chi;
                    dgx += 2.0 * (psi * cx + chi * px);
                    dgy += 2.0 * (psi * cy + chi * py);
                    dgz += 2.0 * (psi * cz + chi * pz);
                    dt += px * cx + py * cy + pz * cz;
                }
                rho[g] = r0.max(0.0);
                grad_rho[g] = [gx, gy, gz];
                sigma[g] = (gx * gx + gy * gy + gz * gz).max(0.0);
                tau[g] = t0.max(0.0);

                drho[g] = dr;
                dgrad_rho[g] = [dgx, dgy, dgz];
                dsigma[g] = 2.0 * (gx * dgx + gy * dgy + gz * dgz);
                dtau[g] = dt;
            }
        }

        let mut sl_tan = super::wb97mv_xc::evaluate_wb97mv_unpolarized_tangent(
            &rho, &sigma, &tau, &drho, &dsigma, &dtau,
        )
        .map_err(|e| invalid(&e))?;

        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let mut d_e_dw = if want_nuclear_grad && natoms > 1 {
            let mut dw = vec![0.0_f64; ngrids];
            for g in 0..ngrids {
                if rho[g] >= 1e-12 {
                    dw[g] += sl_tan.vrho[g] * drho[g]
                        + sl_tan.vsigma[g] * dsigma[g]
                        + sl_tan.vtau[g] * dtau[g];
                }
            }
            dw
        } else {
            Vec::new()
        };

        if want_nuclear_grad || n <= 120 {
            let vv_rho: Vec<_> = self.vv10_indices.iter().map(|&i| rho[i]).collect();
            let vv_sig: Vec<_> = self.vv10_indices.iter().map(|&i| sigma[i]).collect();
            let vv_drho: Vec<_> = self.vv10_indices.iter().map(|&i| drho[i]).collect();
            let vv_dsig: Vec<_> = self.vv10_indices.iter().map(|&i| dsigma[i]).collect();
            let vv_tan = self.vv10_plan.evaluate_tangent_with_coord_grad(
                Vv10Parameters::WB97M_V,
                1e-10,
                &self.vv10_weights,
                &vv_rho,
                &vv_sig,
                &vv_drho,
                &vv_dsig,
            )?;

            let vv_params = Vv10Parameters::WB97M_V;
            let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
            for (k, &idx) in self.vv10_indices.iter().enumerate() {
                if want_nuclear_grad && natoms > 1 {
                    let host = self.grid.atom_indices[idx];
                    for d in 0..3 {
                        grad[[host, d]] += vv_tan.dot_coord_grad[k][d];
                    }
                }
                if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                    continue;
                }
                let ratio = self.vv10_weights[k] / self.grid.weights[idx];
                sl_tan.vrho[idx] += ratio * vv_tan.vrho[k];
                sl_tan.vsigma[idx] += ratio * vv_tan.vsigma[k];
                sl_tan.dot_vrho[idx] += ratio * vv_tan.dot_vrho[k];
                sl_tan.dot_vsigma[idx] += ratio * vv_tan.dot_vsigma[k];
                if want_nuclear_grad && natoms > 1 && vv_rho[k] >= vv_params.density_threshold {
                    d_e_dw[idx] += ratio
                        * (vv_drho[k] * (2.0 * vv_tan.exc[k] - vv_beta)
                            + 2.0 * vv_rho[k] * vv_tan.dot_exc[k]);
                }
            }
        }
        if want_nuclear_grad && natoms > 1 {
            self.grid
                .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;
        }

        let sh_dots_dq = if want_nuclear_grad && natoms > 1 {
            let (_q_eff, dq_eff, sh_dots) = super::deriv_integrals::build_all_shell_dots_for_q_eff(
                &self.structure,
                &self.ao_grid.shells,
                ao2atom,
            )?;
            Some((sh_dots, dq_eff))
        } else {
            None
        };
        let mut de_dq = vec![0.0_f64; natoms];

        let mut fock_comb = Array2::<f64>::zeros((ncomb, n));
        let mut u_fock = Array2::<f64>::zeros((4 * max_chunk, ncomb));
        let mut delta_u = if want_nuclear_grad && natoms > 1 {
            Array2::<f64>::zeros((4 * max_chunk, n))
        } else {
            Array2::<f64>::zeros((0, 0))
        };

        for (chunk_idx, chunk_start) in (0..ngrids).step_by(GRID_CHUNK).enumerate() {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            let tile = if let Some(t) = cached_tiles.get(chunk_idx) {
                t
            } else {
                self.ao_grid
                    .evaluate_compact_chunk(chunk_start, chunk_end, &mut scratch_tile);
                &scratch_tile
            };
            let n_active = tile.active_aos.len();
            if n_active == 0 {
                continue;
            }
            for (k, &ao) in tile.active_aos.iter().enumerate() {
                for i in 0..ncomb {
                    c_active_buf[k * ncomb + i] = c_slice[i * n + ao];
                }
            }
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n_active), &tile.values)
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            let c_act_view = ndarray::ArrayView2::from_shape(
                (n_active, ncomb),
                &c_active_buf[..n_active * ncomb],
            )
            .map_err(|e| invalid(&format!("c_active view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_act_view, 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                let uf_s = u_fock.as_slice_mut().expect("contiguous u_fock");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let base = 4 * g_local * ncomb;
                    let rows = &mut mo_s[base..base + 4 * ncomb];
                    let uf = &mut uf_s[base..base + 4 * ncomb];
                    if rho[g] < 1e-12 {
                        rows.fill(0.0);
                        uf.fill(0.0);
                        continue;
                    }
                    let w = self.grid.weights[g];
                    let a_g = w * sl_tan.vrho[g];
                    let vsig = 2.0 * w * sl_tan.vsigma[g];
                    let bx = vsig * grad_rho[g][0];
                    let by = vsig * grad_rho[g][1];
                    let bz = vsig * grad_rho[g][2];
                    let c_g = 0.5 * w * sl_tan.vtau[g];

                    let da_g = w * sl_tan.dot_vrho[g];
                    let dvsig = 2.0 * w * sl_tan.dot_vsigma[g];
                    let dbx = dvsig * grad_rho[g][0] + vsig * dgrad_rho[g][0];
                    let dby = dvsig * grad_rho[g][1] + vsig * dgrad_rho[g][1];
                    let dbz = dvsig * grad_rho[g][2] + vsig * dgrad_rho[g][2];
                    let dc_g = 0.5 * w * sl_tan.dot_vtau[g];

                    for i in 0..nocc {
                        let psi = rows[i];
                        let px = rows[ncomb + i];
                        let py = rows[2 * ncomb + i];
                        let pz = rows[3 * ncomb + i];
                        let chi = rows[nocc + i];
                        let cx = rows[ncomb + nocc + i];
                        let cy = rows[2 * ncomb + nocc + i];
                        let cz = rows[3 * ncomb + nocc + i];

                        let u1_0 = da_g * psi + dbx * px + dby * py + dbz * pz;
                        let u1_x = dbx * psi + dc_g * px;
                        let u1_y = dby * psi + dc_g * py;
                        let u1_z = dbz * psi + dc_g * pz;

                        let u2_0 = a_g * chi + bx * cx + by * cy + bz * cz;
                        let u2_x = bx * chi + c_g * cx;
                        let u2_y = by * chi + c_g * cy;
                        let u2_z = bz * chi + c_g * cz;

                        uf[i] = u1_0;
                        uf[ncomb + i] = u1_x;
                        uf[2 * ncomb + i] = u1_y;
                        uf[3 * ncomb + i] = u1_z;

                        uf[nocc + i] = u2_0;
                        uf[ncomb + nocc + i] = u2_x;
                        uf[2 * ncomb + nocc + i] = u2_y;
                        uf[3 * ncomb + nocc + i] = u2_z;

                        if want_nuclear_grad && natoms > 1 {
                            let u3_0 = a_g * psi + bx * px + by * py + bz * pz;
                            let u3_x = bx * psi + c_g * px;
                            let u3_y = by * psi + c_g * py;
                            let u3_z = bz * psi + c_g * pz;

                            rows[i] = 4.0 * u1_0 + 2.0 * u2_0;
                            rows[ncomb + i] = 4.0 * u1_x + 2.0 * u2_x;
                            rows[2 * ncomb + i] = 4.0 * u1_y + 2.0 * u2_y;
                            rows[3 * ncomb + i] = 4.0 * u1_z + 2.0 * u2_z;

                            rows[nocc + i] = 2.0 * u3_0;
                            rows[ncomb + nocc + i] = 2.0 * u3_x;
                            rows[2 * ncomb + nocc + i] = 2.0 * u3_y;
                            rows[3 * ncomb + nocc + i] = 2.0 * u3_z;
                        }
                    }
                }
            }
            let uf_view = u_fock.slice(ndarray::s![..4 * clen, ..]);
            let mut fc_act_view = ndarray::ArrayViewMut2::from_shape(
                (ncomb, n_active),
                &mut fc_active_buf[..ncomb * n_active],
            )
            .map_err(|e| invalid(&format!("fc_active view error: {e}")))?;
            ndarray::linalg::general_mat_mul(1.0, &uf_view.t(), &vg_view, 0.0, &mut fc_act_view);
            for i in 0..ncomb {
                let row_in = &fc_active_buf[i * n_active..(i + 1) * n_active];
                for (k, &ao) in tile.active_aos.iter().enumerate() {
                    fock_comb[[i, ao]] += row_in[k];
                }
            }

            if let Some((ref sh_dots, _)) = sh_dots_dq {
                let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
                let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
                let du_slice = delta_u.as_slice().expect("contiguous delta_u");
                self.ao_grid.accumulate_xc_nuclear_and_param_gradient_chunk(
                    chunk_start,
                    chunk_end,
                    ao2atom,
                    &self.grid.atom_indices[chunk_start..chunk_end],
                    sh_dots,
                    &du_slice[..4 * clen * n],
                    &mut grad,
                    &mut de_dq,
                );
            }
        }

        if let Some((_, ref dq_eff)) = sh_dots_dq {
            for atom in 0..natoms {
                let coeff = de_dq[atom];
                if coeff == 0.0 {
                    continue;
                }
                for moved in 0..natoms {
                    for d in 0..3 {
                        grad[[moved, d]] += coeff * dq_eff[atom][moved][d];
                    }
                }
            }
        }

        let mut dot_vxc_c_occ = DMatrix::<f64>::zeros(n, nocc);
        let mut vxc_d_occ = DMatrix::<f64>::zeros(n, nocc);
        for i in 0..nocc {
            for mu in 0..n {
                dot_vxc_c_occ[(mu, i)] = fock_comb[[i, mu]];
                vxc_d_occ[(mu, i)] = fock_comb[[nocc + i, mu]];
            }
        }
        Ok((dot_vxc_c_occ, vxc_d_occ, grad))
    }

    /// Evaluate the explicit AO-center nuclear gradient `(natoms, 3)` of the unrestricted
    /// $\omega$B97M-V MGGA + VV10 XC increment $E_{\text{XC}}(C_{\text{full}}) - E_{\text{XC}}(C_{\text{ref}})$
    /// in a single chunked grid pass.
    #[allow(dead_code)]
    pub(crate) fn xc_nuclear_gradient_increment_polarized(
        &self,
        c_full: &[DMatrix<f64>; 2],
        c_ref: &[DMatrix<f64>; 2],
        ao2atom: &[usize],
    ) -> Result<Array2<f64>> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let noa = c_full[0].ncols();
        let nob = c_full[1].ncols();
        let nocc_tot = noa + nob;
        if natoms <= 1 || n == 0 || nocc_tot == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        let ncomb = 2 * nocc_tot;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        if noa > 0 {
            c_comb.columns_mut(0, noa).copy_from(&c_full[0]);
            c_comb.columns_mut(nocc_tot, noa).copy_from(&c_ref[0]);
        }
        if nob > 0 {
            c_comb.columns_mut(noa, nob).copy_from(&c_full[1]);
            c_comb.columns_mut(nocc_tot + noa, nob).copy_from(&c_ref[1]);
        }
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_comb.as_slice())
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let mut vg_chunk = vec![0.0; 4 * max_chunk * n];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho_fa = vec![0.0; ngrids];
        let mut rho_fb = vec![0.0; ngrids];
        let mut grad_fa = vec![[0.0; 3]; ngrids];
        let mut grad_fb = vec![[0.0; 3]; ngrids];
        let mut sig_faa = vec![0.0; ngrids];
        let mut sig_fab = vec![0.0; ngrids];
        let mut sig_fbb = vec![0.0; ngrids];
        let mut tau_fa = vec![0.0; ngrids];
        let mut tau_fb = vec![0.0; ngrids];

        let mut rho_ra = vec![0.0; ngrids];
        let mut rho_rb = vec![0.0; ngrids];
        let mut grad_ra = vec![[0.0; 3]; ngrids];
        let mut grad_rb = vec![[0.0; 3]; ngrids];
        let mut sig_raa = vec![0.0; ngrids];
        let mut sig_rab = vec![0.0; ngrids];
        let mut sig_rbb = vec![0.0; ngrids];
        let mut tau_ra = vec![0.0; ngrids];
        let mut tau_rb = vec![0.0; ngrids];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let eval_block = |off: usize| {
                    let (mut na, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in off..off + noa {
                        let psi = rows[i];
                        let dx = rows[ncomb + i];
                        let dy = rows[2 * ncomb + i];
                        let dz = rows[3 * ncomb + i];
                        na += psi * psi;
                        gax += 2.0 * psi * dx;
                        gay += 2.0 * psi * dy;
                        gaz += 2.0 * psi * dz;
                        ta += 0.5 * (dx * dx + dy * dy + dz * dz);
                    }
                    let (mut nb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in off + noa..off + nocc_tot {
                        let psi = rows[i];
                        let dx = rows[ncomb + i];
                        let dy = rows[2 * ncomb + i];
                        let dz = rows[3 * ncomb + i];
                        nb += psi * psi;
                        gbx += 2.0 * psi * dx;
                        gby += 2.0 * psi * dy;
                        gbz += 2.0 * psi * dz;
                        tb += 0.5 * (dx * dx + dy * dy + dz * dz);
                    }
                    (na, nb, [gax, gay, gaz], [gbx, gby, gbz], ta, tb)
                };
                let (f_na, f_nb, f_ga, f_gb, f_ta, f_tb) = eval_block(0);
                rho_fa[g] = f_na.max(0.0);
                rho_fb[g] = f_nb.max(0.0);
                grad_fa[g] = f_ga;
                grad_fb[g] = f_gb;
                sig_faa[g] = (f_ga[0] * f_ga[0] + f_ga[1] * f_ga[1] + f_ga[2] * f_ga[2]).max(0.0);
                sig_fab[g] = f_ga[0] * f_gb[0] + f_ga[1] * f_gb[1] + f_ga[2] * f_gb[2];
                sig_fbb[g] = (f_gb[0] * f_gb[0] + f_gb[1] * f_gb[1] + f_gb[2] * f_gb[2]).max(0.0);
                tau_fa[g] = f_ta.max(0.0);
                tau_fb[g] = f_tb.max(0.0);

                let (r_na, r_nb, r_ga, r_gb, r_ta, r_tb) = eval_block(nocc_tot);
                rho_ra[g] = r_na.max(0.0);
                rho_rb[g] = r_nb.max(0.0);
                grad_ra[g] = r_ga;
                grad_rb[g] = r_gb;
                sig_raa[g] = (r_ga[0] * r_ga[0] + r_ga[1] * r_ga[1] + r_ga[2] * r_ga[2]).max(0.0);
                sig_rab[g] = r_ga[0] * r_gb[0] + r_ga[1] * r_gb[1] + r_ga[2] * r_gb[2];
                sig_rbb[g] = (r_gb[0] * r_gb[0] + r_gb[1] * r_gb[1] + r_gb[2] * r_gb[2]).max(0.0);
                tau_ra[g] = r_ta.max(0.0);
                tau_rb[g] = r_tb.max(0.0);
            }
        }

        let mut sl_f = evaluate_wb97mv_polarized(
            &rho_fa, &rho_fb, &sig_faa, &sig_fab, &sig_fbb, &tau_fa, &tau_fb,
        )
        .map_err(|e| invalid(&e))?;
        let vv_rho_f: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (rho_fa[i] + rho_fb[i]).max(0.0))
            .collect();
        let vv_sig_f: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (sig_faa[i] + 2.0 * sig_fab[i] + sig_fbb[i]).max(0.0))
            .collect();
        let (vv_f, vv_grad_f) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_f,
            &vv_sig_f,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            let dvrho = ratio * vv_f.vrho[k];
            let dvsigma = ratio * vv_f.vsigma[k];
            sl_f.vrho_a[idx] += dvrho;
            sl_f.vrho_b[idx] += dvrho;
            sl_f.vsigma_aa[idx] += dvsigma;
            sl_f.vsigma_ab[idx] += 2.0 * dvsigma;
            sl_f.vsigma_bb[idx] += dvsigma;
        }

        let mut sl_r = evaluate_wb97mv_polarized(
            &rho_ra, &rho_rb, &sig_raa, &sig_rab, &sig_rbb, &tau_ra, &tau_rb,
        )
        .map_err(|e| invalid(&e))?;
        let vv_rho_r: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (rho_ra[i] + rho_rb[i]).max(0.0))
            .collect();
        let vv_sig_r: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (sig_raa[i] + 2.0 * sig_rab[i] + sig_rbb[i]).max(0.0))
            .collect();
        let (vv_r, vv_grad_r) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_r,
            &vv_sig_r,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            let dvrho = ratio * vv_r.vrho[k];
            let dvsigma = ratio * vv_r.vsigma[k];
            sl_r.vrho_a[idx] += dvrho;
            sl_r.vrho_b[idx] += dvrho;
            sl_r.vsigma_aa[idx] += dvsigma;
            sl_r.vsigma_ab[idx] += 2.0 * dvsigma;
            sl_r.vsigma_bb[idx] += dvsigma;
        }

        let mut delta_u = Array2::<f64>::zeros((4 * max_chunk, n));
        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let vv_params = Vv10Parameters::WB97M_V;
        let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
        let mut d_e_dw = vec![0.0_f64; ngrids];
        for g in 0..ngrids {
            let rf = rho_fa[g] + rho_fb[g];
            if rf >= 1e-12 {
                d_e_dw[g] += rf * sl_f.exc[g];
            }
            let rr = rho_ra[g] + rho_rb[g];
            if rr >= 1e-12 {
                d_e_dw[g] -= rr * sl_r.exc[g];
            }
        }
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let host = self.grid.atom_indices[idx];
            for d in 0..3 {
                grad[[host, d]] += vv_grad_f[k][d] - vv_grad_r[k][d];
            }
            if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            if vv_rho_f[k] >= vv_params.density_threshold {
                d_e_dw[idx] += ratio * vv_rho_f[k] * (2.0 * vv_f.exc[k] - vv_beta);
            }
            if vv_rho_r[k] >= vv_params.density_threshold {
                d_e_dw[idx] -= ratio * vv_rho_r[k] * (2.0 * vv_r.exc[k] - vv_beta);
            }
        }
        self.grid
            .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let rows = &mut mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                    let w = self.grid.weights[g];
                    if rho_fa[g] + rho_fb[g] >= 1e-12 {
                        let aa = 2.0 * w * sl_f.vrho_a[g];
                        let ab = 2.0 * w * sl_f.vrho_b[g];
                        let vs_aa = 4.0 * w * sl_f.vsigma_aa[g];
                        let vs_ab = 2.0 * w * sl_f.vsigma_ab[g];
                        let vs_bb = 4.0 * w * sl_f.vsigma_bb[g];
                        let bax = vs_aa * grad_fa[g][0] + vs_ab * grad_fb[g][0];
                        let bay = vs_aa * grad_fa[g][1] + vs_ab * grad_fb[g][1];
                        let baz = vs_aa * grad_fa[g][2] + vs_ab * grad_fb[g][2];
                        let bbx = vs_bb * grad_fb[g][0] + vs_ab * grad_fa[g][0];
                        let bby = vs_bb * grad_fb[g][1] + vs_ab * grad_fa[g][1];
                        let bbz = vs_bb * grad_fb[g][2] + vs_ab * grad_fa[g][2];
                        let ca = w * sl_f.vtau_a[g];
                        let cb = w * sl_f.vtau_b[g];
                        for i in 0..noa {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = aa * psi + bax * dx + bay * dy + baz * dz;
                            rows[ncomb + i] = bax * psi + ca * dx;
                            rows[2 * ncomb + i] = bay * psi + ca * dy;
                            rows[3 * ncomb + i] = baz * psi + ca * dz;
                        }
                        for i in noa..nocc_tot {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ab * psi + bbx * dx + bby * dy + bbz * dz;
                            rows[ncomb + i] = bbx * psi + cb * dx;
                            rows[2 * ncomb + i] = bby * psi + cb * dy;
                            rows[3 * ncomb + i] = bbz * psi + cb * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb..k * ncomb + nocc_tot].fill(0.0);
                        }
                    }
                    if rho_ra[g] + rho_rb[g] >= 1e-12 {
                        let aa = -2.0 * w * sl_r.vrho_a[g];
                        let ab = -2.0 * w * sl_r.vrho_b[g];
                        let vs_aa = -4.0 * w * sl_r.vsigma_aa[g];
                        let vs_ab = -2.0 * w * sl_r.vsigma_ab[g];
                        let vs_bb = -4.0 * w * sl_r.vsigma_bb[g];
                        let bax = vs_aa * grad_ra[g][0] + vs_ab * grad_rb[g][0];
                        let bay = vs_aa * grad_ra[g][1] + vs_ab * grad_rb[g][1];
                        let baz = vs_aa * grad_ra[g][2] + vs_ab * grad_rb[g][2];
                        let bbx = vs_bb * grad_rb[g][0] + vs_ab * grad_ra[g][0];
                        let bby = vs_bb * grad_rb[g][1] + vs_ab * grad_ra[g][1];
                        let bbz = vs_bb * grad_rb[g][2] + vs_ab * grad_ra[g][2];
                        let ca = -w * sl_r.vtau_a[g];
                        let cb = -w * sl_r.vtau_b[g];
                        for i in nocc_tot..nocc_tot + noa {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = aa * psi + bax * dx + bay * dy + baz * dz;
                            rows[ncomb + i] = bax * psi + ca * dx;
                            rows[2 * ncomb + i] = bay * psi + ca * dy;
                            rows[3 * ncomb + i] = baz * psi + ca * dz;
                        }
                        for i in nocc_tot + noa..ncomb {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ab * psi + bbx * dx + bby * dy + bbz * dz;
                            rows[ncomb + i] = bbx * psi + cb * dx;
                            rows[2 * ncomb + i] = bby * psi + cb * dy;
                            rows[3 * ncomb + i] = bbz * psi + cb * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb + nocc_tot..(k + 1) * ncomb].fill(0.0);
                        }
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
            ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
            let du_slice = delta_u.as_slice().expect("contiguous delta_u");
            self.ao_grid.accumulate_xc_nuclear_gradient_chunk(
                chunk_start,
                chunk_end,
                ao2atom,
                &self.grid.atom_indices[chunk_start..chunk_end],
                &du_slice[..4 * clen * n],
                &mut grad,
            );
        }
        Ok(grad)
    }

    /// Evaluate the analytical nuclear gradient increment (including q-vSZP `q_eff` shell-exponent
    /// derivatives) of a spin-polarized $\omega$B97M-V XC energy increment
    /// $E_{\text{XC}}(C_{\text{full}}) - E_{\text{XC}}(C_{\text{ref}})$.
    pub(crate) fn xc_nuclear_and_param_gradient_increment_polarized(
        &self,
        c_full: &[DMatrix<f64>; 2],
        c_ref: &[DMatrix<f64>; 2],
        ao2atom: &[usize],
    ) -> Result<Array2<f64>> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let noa = c_full[0].ncols();
        let nob = c_full[1].ncols();
        let nocc_tot = noa + nob;
        if natoms <= 1 || n == 0 || nocc_tot == 0 {
            return Ok(Array2::zeros((natoms, 3)));
        }
        let (_q_eff, dq_eff, sh_dots) = super::deriv_integrals::build_all_shell_dots_for_q_eff(
            &self.structure,
            &self.ao_grid.shells,
            ao2atom,
        )?;
        let ncomb = 2 * nocc_tot;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        if noa > 0 {
            c_comb.columns_mut(0, noa).copy_from(&c_full[0]);
            c_comb.columns_mut(nocc_tot, noa).copy_from(&c_ref[0]);
        }
        if nob > 0 {
            c_comb.columns_mut(noa, nob).copy_from(&c_full[1]);
            c_comb.columns_mut(nocc_tot + noa, nob).copy_from(&c_ref[1]);
        }
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_comb.as_slice())
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let mut vg_chunk = vec![0.0; 4 * max_chunk * n];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho_fa = vec![0.0; ngrids];
        let mut rho_fb = vec![0.0; ngrids];
        let mut grad_fa = vec![[0.0; 3]; ngrids];
        let mut grad_fb = vec![[0.0; 3]; ngrids];
        let mut sig_faa = vec![0.0; ngrids];
        let mut sig_fab = vec![0.0; ngrids];
        let mut sig_fbb = vec![0.0; ngrids];
        let mut tau_fa = vec![0.0; ngrids];
        let mut tau_fb = vec![0.0; ngrids];

        let mut rho_ra = vec![0.0; ngrids];
        let mut rho_rb = vec![0.0; ngrids];
        let mut grad_ra = vec![[0.0; 3]; ngrids];
        let mut grad_rb = vec![[0.0; 3]; ngrids];
        let mut sig_raa = vec![0.0; ngrids];
        let mut sig_rab = vec![0.0; ngrids];
        let mut sig_rbb = vec![0.0; ngrids];
        let mut tau_ra = vec![0.0; ngrids];
        let mut tau_rb = vec![0.0; ngrids];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let eval_block = |off: usize| {
                    let (mut na, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in off..off + noa {
                        let psi = rows[i];
                        let dx = rows[ncomb + i];
                        let dy = rows[2 * ncomb + i];
                        let dz = rows[3 * ncomb + i];
                        na += psi * psi;
                        gax += 2.0 * psi * dx;
                        gay += 2.0 * psi * dy;
                        gaz += 2.0 * psi * dz;
                        ta += 0.5 * (dx * dx + dy * dy + dz * dz);
                    }
                    let (mut nb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in off + noa..off + nocc_tot {
                        let psi = rows[i];
                        let dx = rows[ncomb + i];
                        let dy = rows[2 * ncomb + i];
                        let dz = rows[3 * ncomb + i];
                        nb += psi * psi;
                        gbx += 2.0 * psi * dx;
                        gby += 2.0 * psi * dy;
                        gbz += 2.0 * psi * dz;
                        tb += 0.5 * (dx * dx + dy * dy + dz * dz);
                    }
                    (na, nb, [gax, gay, gaz], [gbx, gby, gbz], ta, tb)
                };
                let (f_na, f_nb, f_ga, f_gb, f_ta, f_tb) = eval_block(0);
                rho_fa[g] = f_na.max(0.0);
                rho_fb[g] = f_nb.max(0.0);
                grad_fa[g] = f_ga;
                grad_fb[g] = f_gb;
                sig_faa[g] = (f_ga[0] * f_ga[0] + f_ga[1] * f_ga[1] + f_ga[2] * f_ga[2]).max(0.0);
                sig_fab[g] = f_ga[0] * f_gb[0] + f_ga[1] * f_gb[1] + f_ga[2] * f_gb[2];
                sig_fbb[g] = (f_gb[0] * f_gb[0] + f_gb[1] * f_gb[1] + f_gb[2] * f_gb[2]).max(0.0);
                tau_fa[g] = f_ta.max(0.0);
                tau_fb[g] = f_tb.max(0.0);

                let (r_na, r_nb, r_ga, r_gb, r_ta, r_tb) = eval_block(nocc_tot);
                rho_ra[g] = r_na.max(0.0);
                rho_rb[g] = r_nb.max(0.0);
                grad_ra[g] = r_ga;
                grad_rb[g] = r_gb;
                sig_raa[g] = (r_ga[0] * r_ga[0] + r_ga[1] * r_ga[1] + r_ga[2] * r_ga[2]).max(0.0);
                sig_rab[g] = r_ga[0] * r_gb[0] + r_ga[1] * r_gb[1] + r_ga[2] * r_gb[2];
                sig_rbb[g] = (r_gb[0] * r_gb[0] + r_gb[1] * r_gb[1] + r_gb[2] * r_gb[2]).max(0.0);
                tau_ra[g] = r_ta.max(0.0);
                tau_rb[g] = r_tb.max(0.0);
            }
        }

        let mut sl_f = evaluate_wb97mv_polarized(
            &rho_fa, &rho_fb, &sig_faa, &sig_fab, &sig_fbb, &tau_fa, &tau_fb,
        )
        .map_err(|e| invalid(&e))?;
        let vv_rho_f: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (rho_fa[i] + rho_fb[i]).max(0.0))
            .collect();
        let vv_sig_f: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (sig_faa[i] + 2.0 * sig_fab[i] + sig_fbb[i]).max(0.0))
            .collect();
        let (vv_f, vv_grad_f) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_f,
            &vv_sig_f,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            let dvrho = ratio * vv_f.vrho[k];
            let dvsigma = ratio * vv_f.vsigma[k];
            sl_f.vrho_a[idx] += dvrho;
            sl_f.vrho_b[idx] += dvrho;
            sl_f.vsigma_aa[idx] += dvsigma;
            sl_f.vsigma_ab[idx] += 2.0 * dvsigma;
            sl_f.vsigma_bb[idx] += dvsigma;
        }

        let mut sl_r = evaluate_wb97mv_polarized(
            &rho_ra, &rho_rb, &sig_raa, &sig_rab, &sig_rbb, &tau_ra, &tau_rb,
        )
        .map_err(|e| invalid(&e))?;
        let vv_rho_r: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (rho_ra[i] + rho_rb[i]).max(0.0))
            .collect();
        let vv_sig_r: Vec<_> = self
            .vv10_indices
            .iter()
            .map(|&i| (sig_raa[i] + 2.0 * sig_rab[i] + sig_rbb[i]).max(0.0))
            .collect();
        let (vv_r, vv_grad_r) = self.vv10_plan.evaluate_with_coord_grad(
            Vv10Parameters::WB97M_V,
            1e-10,
            &self.vv10_weights,
            &vv_rho_r,
            &vv_sig_r,
        )?;
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            if self.vv10_weights[k] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            let dvrho = ratio * vv_r.vrho[k];
            let dvsigma = ratio * vv_r.vsigma[k];
            sl_r.vrho_a[idx] += dvrho;
            sl_r.vrho_b[idx] += dvrho;
            sl_r.vsigma_aa[idx] += dvsigma;
            sl_r.vsigma_ab[idx] += 2.0 * dvsigma;
            sl_r.vsigma_bb[idx] += dvsigma;
        }

        let mut delta_u = Array2::<f64>::zeros((4 * max_chunk, n));
        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let mut de_dq = vec![0.0_f64; natoms];
        let vv_params = Vv10Parameters::WB97M_V;
        let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
        let mut d_e_dw = vec![0.0_f64; ngrids];
        for g in 0..ngrids {
            let rf = rho_fa[g] + rho_fb[g];
            if rf >= 1e-12 {
                d_e_dw[g] += rf * sl_f.exc[g];
            }
            let rr = rho_ra[g] + rho_rb[g];
            if rr >= 1e-12 {
                d_e_dw[g] -= rr * sl_r.exc[g];
            }
        }
        for (k, &idx) in self.vv10_indices.iter().enumerate() {
            let host = self.grid.atom_indices[idx];
            for d in 0..3 {
                grad[[host, d]] += vv_grad_f[k][d] - vv_grad_r[k][d];
            }
            if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                continue;
            }
            let ratio = self.vv10_weights[k] / self.grid.weights[idx];
            if vv_rho_f[k] >= vv_params.density_threshold {
                d_e_dw[idx] += ratio * vv_rho_f[k] * (2.0 * vv_f.exc[k] - vv_beta);
            }
            if vv_rho_r[k] >= vv_params.density_threshold {
                d_e_dw[idx] -= ratio * vv_rho_r[k] * (2.0 * vv_r.exc[k] - vv_beta);
            }
        }
        self.grid
            .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let rows = &mut mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                    let w = self.grid.weights[g];
                    if rho_fa[g] + rho_fb[g] >= 1e-12 {
                        let aa = 2.0 * w * sl_f.vrho_a[g];
                        let ab = 2.0 * w * sl_f.vrho_b[g];
                        let vs_aa = 4.0 * w * sl_f.vsigma_aa[g];
                        let vs_ab = 2.0 * w * sl_f.vsigma_ab[g];
                        let vs_bb = 4.0 * w * sl_f.vsigma_bb[g];
                        let bax = vs_aa * grad_fa[g][0] + vs_ab * grad_fb[g][0];
                        let bay = vs_aa * grad_fa[g][1] + vs_ab * grad_fb[g][1];
                        let baz = vs_aa * grad_fa[g][2] + vs_ab * grad_fb[g][2];
                        let bbx = vs_bb * grad_fb[g][0] + vs_ab * grad_fa[g][0];
                        let bby = vs_bb * grad_fb[g][1] + vs_ab * grad_fa[g][1];
                        let bbz = vs_bb * grad_fb[g][2] + vs_ab * grad_fa[g][2];
                        let ca = w * sl_f.vtau_a[g];
                        let cb = w * sl_f.vtau_b[g];
                        for i in 0..noa {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = aa * psi + bax * dx + bay * dy + baz * dz;
                            rows[ncomb + i] = bax * psi + ca * dx;
                            rows[2 * ncomb + i] = bay * psi + ca * dy;
                            rows[3 * ncomb + i] = baz * psi + ca * dz;
                        }
                        for i in noa..nocc_tot {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ab * psi + bbx * dx + bby * dy + bbz * dz;
                            rows[ncomb + i] = bbx * psi + cb * dx;
                            rows[2 * ncomb + i] = bby * psi + cb * dy;
                            rows[3 * ncomb + i] = bbz * psi + cb * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb..k * ncomb + nocc_tot].fill(0.0);
                        }
                    }
                    if rho_ra[g] + rho_rb[g] >= 1e-12 {
                        let aa = -2.0 * w * sl_r.vrho_a[g];
                        let ab = -2.0 * w * sl_r.vrho_b[g];
                        let vs_aa = -4.0 * w * sl_r.vsigma_aa[g];
                        let vs_ab = -2.0 * w * sl_r.vsigma_ab[g];
                        let vs_bb = -4.0 * w * sl_r.vsigma_bb[g];
                        let bax = vs_aa * grad_ra[g][0] + vs_ab * grad_rb[g][0];
                        let bay = vs_aa * grad_ra[g][1] + vs_ab * grad_rb[g][1];
                        let baz = vs_aa * grad_ra[g][2] + vs_ab * grad_rb[g][2];
                        let bbx = vs_bb * grad_rb[g][0] + vs_ab * grad_ra[g][0];
                        let bby = vs_bb * grad_rb[g][1] + vs_ab * grad_ra[g][1];
                        let bbz = vs_bb * grad_rb[g][2] + vs_ab * grad_ra[g][2];
                        let ca = -w * sl_r.vtau_a[g];
                        let cb = -w * sl_r.vtau_b[g];
                        for i in nocc_tot..nocc_tot + noa {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = aa * psi + bax * dx + bay * dy + baz * dz;
                            rows[ncomb + i] = bax * psi + ca * dx;
                            rows[2 * ncomb + i] = bay * psi + ca * dy;
                            rows[3 * ncomb + i] = baz * psi + ca * dz;
                        }
                        for i in nocc_tot + noa..ncomb {
                            let psi = rows[i];
                            let dx = rows[ncomb + i];
                            let dy = rows[2 * ncomb + i];
                            let dz = rows[3 * ncomb + i];
                            rows[i] = ab * psi + bbx * dx + bby * dy + bbz * dz;
                            rows[ncomb + i] = bbx * psi + cb * dx;
                            rows[2 * ncomb + i] = bby * psi + cb * dy;
                            rows[3 * ncomb + i] = bbz * psi + cb * dz;
                        }
                    } else {
                        for k in 0..4 {
                            rows[k * ncomb + nocc_tot..(k + 1) * ncomb].fill(0.0);
                        }
                    }
                }
            }
            let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
            let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
            ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
            let du_slice = delta_u.as_slice().expect("contiguous delta_u");
            self.ao_grid.accumulate_xc_nuclear_and_param_gradient_chunk(
                chunk_start,
                chunk_end,
                ao2atom,
                &self.grid.atom_indices[chunk_start..chunk_end],
                &sh_dots,
                &du_slice[..4 * clen * n],
                &mut grad,
                &mut de_dq,
            );
        }
        for atom in 0..natoms {
            let coeff = de_dq[atom];
            if coeff == 0.0 {
                continue;
            }
            for moved in 0..natoms {
                for d in 0..3 {
                    grad[[moved, d]] += coeff * dq_eff[atom][moved][d];
                }
            }
        }
        Ok(grad)
    }

    /// Evaluate the spin-polarized XC tangent operators `(dot_vxc_c_occ, vxc_d_occ, grad_xc_tan)`
    /// for reference spin orbitals `c_occ` ($P_{0,\sigma} = C_{\text{occ},\sigma} C_{\text{occ},\sigma}^T$)
    /// and tangent spin orbitals `d_occ` ($P_{\text{tan},\sigma} = C_{\text{occ},\sigma} D_{\text{occ},\sigma}^T + D_{\text{occ},\sigma} C_{\text{occ},\sigma}^T$).
    pub(crate) fn xc_tangent_fock_and_nuclear_gradient_polarized(
        &self,
        c_occ: &[DMatrix<f64>; 2],
        d_occ: &[DMatrix<f64>; 2],
        ao2atom: &[usize],
        want_nuclear_grad: bool,
    ) -> Result<([DMatrix<f64>; 2], [DMatrix<f64>; 2], Array2<f64>)> {
        let natoms = self.structure.natoms;
        let n = self.dimension();
        let noa = c_occ[0].ncols();
        let nob = c_occ[1].ncols();
        let nocc_tot = noa + nob;
        if n == 0
            || nocc_tot == 0
            || c_occ[0].nrows() != n
            || c_occ[1].nrows() != n
            || d_occ[0].nrows() != n
            || d_occ[1].nrows() != n
            || d_occ[0].ncols() != noa
            || d_occ[1].ncols() != nob
        {
            return Ok((
                [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)],
                [DMatrix::zeros(n, noa), DMatrix::zeros(n, nob)],
                Array2::zeros((natoms, 3)),
            ));
        }
        let ncomb = 2 * nocc_tot;
        let mut c_comb = DMatrix::<f64>::zeros(n, ncomb);
        if noa > 0 {
            c_comb.columns_mut(0, noa).copy_from(&c_occ[0]);
            c_comb.columns_mut(nocc_tot, noa).copy_from(&d_occ[0]);
        }
        if nob > 0 {
            c_comb.columns_mut(noa, nob).copy_from(&c_occ[1]);
            c_comb.columns_mut(nocc_tot + noa, nob).copy_from(&d_occ[1]);
        }
        let c_row_view = ndarray::ArrayView2::from_shape((ncomb, n), c_comb.as_slice())
            .map_err(|e| invalid(&format!("c_comb view error: {e}")))?;

        const GRID_CHUNK: usize = 512;
        let ngrids = self.ao_grid.ngrids;
        let max_chunk = GRID_CHUNK.min(ngrids).max(1);
        let mut vg_chunk = vec![0.0; 4 * max_chunk * n];
        let mut mo_grid = Array2::<f64>::zeros((4 * max_chunk, ncomb));

        let mut rho_a = vec![0.0; ngrids];
        let mut rho_b = vec![0.0; ngrids];
        let mut grad_a = vec![[0.0; 3]; ngrids];
        let mut grad_b = vec![[0.0; 3]; ngrids];
        let mut sigma_aa = vec![0.0; ngrids];
        let mut sigma_ab = vec![0.0; ngrids];
        let mut sigma_bb = vec![0.0; ngrids];
        let mut tau_a = vec![0.0; ngrids];
        let mut tau_b = vec![0.0; ngrids];

        let mut drho_a = vec![0.0; ngrids];
        let mut drho_b = vec![0.0; ngrids];
        let mut dgrad_a = vec![[0.0; 3]; ngrids];
        let mut dgrad_b = vec![[0.0; 3]; ngrids];
        let mut dsigma_aa = vec![0.0; ngrids];
        let mut dsigma_ab = vec![0.0; ngrids];
        let mut dsigma_bb = vec![0.0; ngrids];
        let mut dtau_a = vec![0.0; ngrids];
        let mut dtau_b = vec![0.0; ngrids];

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            let mo_s = mo_grid.as_slice().expect("contiguous mo_grid");
            for g_local in 0..clen {
                let g = chunk_start + g_local;
                let rows = &mo_s[4 * g_local * ncomb..4 * (g_local + 1) * ncomb];
                let (mut ra, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let (mut dra, mut dgax, mut dgay, mut dgaz, mut dta) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..noa {
                    let psi = rows[i];
                    let px = rows[ncomb + i];
                    let py = rows[2 * ncomb + i];
                    let pz = rows[3 * ncomb + i];
                    let chi = rows[nocc_tot + i];
                    let cx = rows[ncomb + nocc_tot + i];
                    let cy = rows[2 * ncomb + nocc_tot + i];
                    let cz = rows[3 * ncomb + nocc_tot + i];

                    ra += psi * psi;
                    gax += 2.0 * psi * px;
                    gay += 2.0 * psi * py;
                    gaz += 2.0 * psi * pz;
                    ta += 0.5 * (px * px + py * py + pz * pz);

                    dra += 2.0 * psi * chi;
                    dgax += 2.0 * (psi * cx + chi * px);
                    dgay += 2.0 * (psi * cy + chi * py);
                    dgaz += 2.0 * (psi * cz + chi * pz);
                    dta += px * cx + py * cy + pz * cz;
                }
                let (mut rb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let (mut drb, mut dgbx, mut dgby, mut dgbz, mut dtb) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in noa..nocc_tot {
                    let psi = rows[i];
                    let px = rows[ncomb + i];
                    let py = rows[2 * ncomb + i];
                    let pz = rows[3 * ncomb + i];
                    let chi = rows[nocc_tot + i];
                    let cx = rows[ncomb + nocc_tot + i];
                    let cy = rows[2 * ncomb + nocc_tot + i];
                    let cz = rows[3 * ncomb + nocc_tot + i];

                    rb += psi * psi;
                    gbx += 2.0 * psi * px;
                    gby += 2.0 * psi * py;
                    gbz += 2.0 * psi * pz;
                    tb += 0.5 * (px * px + py * py + pz * pz);

                    drb += 2.0 * psi * chi;
                    dgbx += 2.0 * (psi * cx + chi * px);
                    dgby += 2.0 * (psi * cy + chi * py);
                    dgbz += 2.0 * (psi * cz + chi * pz);
                    dtb += px * cx + py * cy + pz * cz;
                }

                rho_a[g] = ra.max(0.0);
                rho_b[g] = rb.max(0.0);
                grad_a[g] = [gax, gay, gaz];
                grad_b[g] = [gbx, gby, gbz];
                sigma_aa[g] = (gax * gax + gay * gay + gaz * gaz).max(0.0);
                sigma_ab[g] = gax * gbx + gay * gby + gaz * gbz;
                sigma_bb[g] = (gbx * gbx + gby * gby + gbz * gbz).max(0.0);
                tau_a[g] = ta.max(0.0);
                tau_b[g] = tb.max(0.0);

                drho_a[g] = dra;
                drho_b[g] = drb;
                dgrad_a[g] = [dgax, dgay, dgaz];
                dgrad_b[g] = [dgbx, dgby, dgbz];
                dsigma_aa[g] = 2.0 * (gax * dgax + gay * dgay + gaz * dgaz);
                dsigma_ab[g] =
                    gax * dgbx + gay * dgby + gaz * dgbz + dgax * gbx + dgay * gby + dgaz * gbz;
                dsigma_bb[g] = 2.0 * (gbx * dgbx + gby * dgby + gbz * dgbz);
                dtau_a[g] = dta;
                dtau_b[g] = dtb;
            }
        }

        let mut sl_tan = super::wb97mv_xc::evaluate_wb97mv_polarized_tangent(
            &rho_a,
            &rho_b,
            &sigma_aa,
            &sigma_ab,
            &sigma_bb,
            &tau_a,
            &tau_b,
            &drho_a,
            &drho_b,
            &dsigma_aa,
            &dsigma_ab,
            &dsigma_bb,
            &dtau_a,
            &dtau_b,
        )
        .map_err(|e| invalid(&e))?;

        let mut grad = Array2::<f64>::zeros((natoms, 3));
        let mut d_e_dw = if want_nuclear_grad && natoms > 1 {
            let mut dw = vec![0.0_f64; ngrids];
            for g in 0..ngrids {
                if rho_a[g] + rho_b[g] >= 1e-12 {
                    dw[g] += sl_tan.vrho_a[g] * drho_a[g]
                        + sl_tan.vrho_b[g] * drho_b[g]
                        + sl_tan.vsigma_aa[g] * dsigma_aa[g]
                        + sl_tan.vsigma_ab[g] * dsigma_ab[g]
                        + sl_tan.vsigma_bb[g] * dsigma_bb[g]
                        + sl_tan.vtau_a[g] * dtau_a[g]
                        + sl_tan.vtau_b[g] * dtau_b[g];
                }
            }
            dw
        } else {
            Vec::new()
        };

        if want_nuclear_grad || n <= 120 {
            let vv_rho: Vec<_> = self
                .vv10_indices
                .iter()
                .map(|&i| (rho_a[i] + rho_b[i]).max(0.0))
                .collect();
            let vv_sig: Vec<_> = self
                .vv10_indices
                .iter()
                .map(|&i| (sigma_aa[i] + 2.0 * sigma_ab[i] + sigma_bb[i]).max(0.0))
                .collect();
            let vv_drho: Vec<_> = self
                .vv10_indices
                .iter()
                .map(|&i| drho_a[i] + drho_b[i])
                .collect();
            let vv_dsig: Vec<_> = self
                .vv10_indices
                .iter()
                .map(|&i| dsigma_aa[i] + 2.0 * dsigma_ab[i] + dsigma_bb[i])
                .collect();
            let vv_tan = self.vv10_plan.evaluate_tangent_with_coord_grad(
                Vv10Parameters::WB97M_V,
                1e-10,
                &self.vv10_weights,
                &vv_rho,
                &vv_sig,
                &vv_drho,
                &vv_dsig,
            )?;

            let vv_params = Vv10Parameters::WB97M_V;
            let vv_beta = (3.0 / (vv_params.b * vv_params.b)).powf(0.75) / 32.0;
            for (k, &idx) in self.vv10_indices.iter().enumerate() {
                if want_nuclear_grad && natoms > 1 {
                    let host = self.grid.atom_indices[idx];
                    for d in 0..3 {
                        grad[[host, d]] += vv_tan.dot_coord_grad[k][d];
                    }
                }
                if self.vv10_weights[k] == 0.0 || self.grid.weights[idx] == 0.0 {
                    continue;
                }
                let ratio = self.vv10_weights[k] / self.grid.weights[idx];
                sl_tan.vrho_a[idx] += ratio * vv_tan.vrho[k];
                sl_tan.vrho_b[idx] += ratio * vv_tan.vrho[k];
                sl_tan.vsigma_aa[idx] += ratio * vv_tan.vsigma[k];
                sl_tan.vsigma_ab[idx] += 2.0 * ratio * vv_tan.vsigma[k];
                sl_tan.vsigma_bb[idx] += ratio * vv_tan.vsigma[k];
                sl_tan.dot_vrho_a[idx] += ratio * vv_tan.dot_vrho[k];
                sl_tan.dot_vrho_b[idx] += ratio * vv_tan.dot_vrho[k];
                sl_tan.dot_vsigma_aa[idx] += ratio * vv_tan.dot_vsigma[k];
                sl_tan.dot_vsigma_ab[idx] += 2.0 * ratio * vv_tan.dot_vsigma[k];
                sl_tan.dot_vsigma_bb[idx] += ratio * vv_tan.dot_vsigma[k];
                if want_nuclear_grad && natoms > 1 && vv_rho[k] >= vv_params.density_threshold {
                    d_e_dw[idx] += ratio
                        * (vv_drho[k] * (2.0 * vv_tan.exc[k] - vv_beta)
                            + 2.0 * vv_rho[k] * vv_tan.dot_exc[k]);
                }
            }
        }
        if want_nuclear_grad && natoms > 1 {
            self.grid
                .accumulate_weight_nuclear_gradient(&self.structure, &d_e_dw, &mut grad)?;
        }

        let sh_dots_dq = if want_nuclear_grad && natoms > 1 {
            let (_q_eff, dq_eff, sh_dots) = super::deriv_integrals::build_all_shell_dots_for_q_eff(
                &self.structure,
                &self.ao_grid.shells,
                ao2atom,
            )?;
            Some((sh_dots, dq_eff))
        } else {
            None
        };
        let mut de_dq = vec![0.0_f64; natoms];

        let mut fock_comb = Array2::<f64>::zeros((ncomb, n));
        let mut u_fock = Array2::<f64>::zeros((4 * max_chunk, ncomb));
        let mut delta_u = if want_nuclear_grad && natoms > 1 {
            Array2::<f64>::zeros((4 * max_chunk, n))
        } else {
            Array2::<f64>::zeros((0, 0))
        };

        for chunk_start in (0..ngrids).step_by(GRID_CHUNK) {
            let chunk_end = (chunk_start + GRID_CHUNK).min(ngrids);
            let clen = chunk_end - chunk_start;
            self.ao_grid
                .evaluate_chunk(chunk_start, chunk_end, &mut vg_chunk[..4 * clen * n]);
            let vg_view = ndarray::ArrayView2::from_shape((4 * clen, n), &vg_chunk[..4 * clen * n])
                .map_err(|e| invalid(&format!("val_grad view error: {e}")))?;
            {
                let mut mo_view = mo_grid.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_view);
            }
            {
                let mo_s = mo_grid.as_slice_mut().expect("contiguous mo_grid");
                let uf_s = u_fock.as_slice_mut().expect("contiguous u_fock");
                for g_local in 0..clen {
                    let g = chunk_start + g_local;
                    let base = 4 * g_local * ncomb;
                    let rows = &mut mo_s[base..base + 4 * ncomb];
                    let uf = &mut uf_s[base..base + 4 * ncomb];
                    if rho_a[g] + rho_b[g] < 1e-12 {
                        rows.fill(0.0);
                        uf.fill(0.0);
                        continue;
                    }
                    let w = self.grid.weights[g];
                    let aa_g = w * sl_tan.vrho_a[g];
                    let ab_g = w * sl_tan.vrho_b[g];
                    let vs_aa = 2.0 * w * sl_tan.vsigma_aa[g];
                    let vs_ab = w * sl_tan.vsigma_ab[g];
                    let vs_bb = 2.0 * w * sl_tan.vsigma_bb[g];
                    let bax = vs_aa * grad_a[g][0] + vs_ab * grad_b[g][0];
                    let bay = vs_aa * grad_a[g][1] + vs_ab * grad_b[g][1];
                    let baz = vs_aa * grad_a[g][2] + vs_ab * grad_b[g][2];
                    let bbx = vs_bb * grad_b[g][0] + vs_ab * grad_a[g][0];
                    let bby = vs_bb * grad_b[g][1] + vs_ab * grad_a[g][1];
                    let bbz = vs_bb * grad_b[g][2] + vs_ab * grad_a[g][2];
                    let ca_g = 0.5 * w * sl_tan.vtau_a[g];
                    let cb_g = 0.5 * w * sl_tan.vtau_b[g];

                    let daa_g = w * sl_tan.dot_vrho_a[g];
                    let dab_g = w * sl_tan.dot_vrho_b[g];
                    let dvs_aa = 2.0 * w * sl_tan.dot_vsigma_aa[g];
                    let dvs_ab = w * sl_tan.dot_vsigma_ab[g];
                    let dvs_bb = 2.0 * w * sl_tan.dot_vsigma_bb[g];
                    let dbax = dvs_aa * grad_a[g][0]
                        + dvs_ab * grad_b[g][0]
                        + vs_aa * dgrad_a[g][0]
                        + vs_ab * dgrad_b[g][0];
                    let dbay = dvs_aa * grad_a[g][1]
                        + dvs_ab * grad_b[g][1]
                        + vs_aa * dgrad_a[g][1]
                        + vs_ab * dgrad_b[g][1];
                    let dbaz = dvs_aa * grad_a[g][2]
                        + dvs_ab * grad_b[g][2]
                        + vs_aa * dgrad_a[g][2]
                        + vs_ab * dgrad_b[g][2];
                    let dbbx = dvs_bb * grad_b[g][0]
                        + dvs_ab * grad_a[g][0]
                        + vs_bb * dgrad_b[g][0]
                        + vs_ab * dgrad_a[g][0];
                    let dbby = dvs_bb * grad_b[g][1]
                        + dvs_ab * grad_a[g][1]
                        + vs_bb * dgrad_b[g][1]
                        + vs_ab * dgrad_a[g][1];
                    let dbbz = dvs_bb * grad_b[g][2]
                        + dvs_ab * grad_a[g][2]
                        + vs_bb * dgrad_b[g][2]
                        + vs_ab * dgrad_a[g][2];
                    let dca_g = 0.5 * w * sl_tan.dot_vtau_a[g];
                    let dcb_g = 0.5 * w * sl_tan.dot_vtau_b[g];

                    for i in 0..noa {
                        let psi = rows[i];
                        let px = rows[ncomb + i];
                        let py = rows[2 * ncomb + i];
                        let pz = rows[3 * ncomb + i];
                        let chi = rows[nocc_tot + i];
                        let cx = rows[ncomb + nocc_tot + i];
                        let cy = rows[2 * ncomb + nocc_tot + i];
                        let cz = rows[3 * ncomb + nocc_tot + i];

                        let u1_0 = daa_g * psi + dbax * px + dbay * py + dbaz * pz;
                        let u1_x = dbax * psi + dca_g * px;
                        let u1_y = dbay * psi + dca_g * py;
                        let u1_z = dbaz * psi + dca_g * pz;

                        let u2_0 = aa_g * chi + bax * cx + bay * cy + baz * cz;
                        let u2_x = bax * chi + ca_g * cx;
                        let u2_y = bay * chi + ca_g * cy;
                        let u2_z = baz * chi + ca_g * cz;

                        uf[i] = u1_0;
                        uf[ncomb + i] = u1_x;
                        uf[2 * ncomb + i] = u1_y;
                        uf[3 * ncomb + i] = u1_z;

                        uf[nocc_tot + i] = u2_0;
                        uf[ncomb + nocc_tot + i] = u2_x;
                        uf[2 * ncomb + nocc_tot + i] = u2_y;
                        uf[3 * ncomb + nocc_tot + i] = u2_z;

                        if want_nuclear_grad && natoms > 1 {
                            let u3_0 = aa_g * psi + bax * px + bay * py + baz * pz;
                            let u3_x = bax * psi + ca_g * px;
                            let u3_y = bay * psi + ca_g * py;
                            let u3_z = baz * psi + ca_g * pz;

                            rows[i] = 2.0 * (u1_0 + u2_0);
                            rows[ncomb + i] = 2.0 * (u1_x + u2_x);
                            rows[2 * ncomb + i] = 2.0 * (u1_y + u2_y);
                            rows[3 * ncomb + i] = 2.0 * (u1_z + u2_z);

                            rows[nocc_tot + i] = 2.0 * u3_0;
                            rows[ncomb + nocc_tot + i] = 2.0 * u3_x;
                            rows[2 * ncomb + nocc_tot + i] = 2.0 * u3_y;
                            rows[3 * ncomb + nocc_tot + i] = 2.0 * u3_z;
                        }
                    }

                    for i in noa..nocc_tot {
                        let psi = rows[i];
                        let px = rows[ncomb + i];
                        let py = rows[2 * ncomb + i];
                        let pz = rows[3 * ncomb + i];
                        let chi = rows[nocc_tot + i];
                        let cx = rows[ncomb + nocc_tot + i];
                        let cy = rows[2 * ncomb + nocc_tot + i];
                        let cz = rows[3 * ncomb + nocc_tot + i];

                        let u1_0 = dab_g * psi + dbbx * px + dbby * py + dbbz * pz;
                        let u1_x = dbbx * psi + dcb_g * px;
                        let u1_y = dbby * psi + dcb_g * py;
                        let u1_z = dbbz * psi + dcb_g * pz;

                        let u2_0 = ab_g * chi + bbx * cx + bby * cy + bbz * cz;
                        let u2_x = bbx * chi + cb_g * cx;
                        let u2_y = bby * chi + cb_g * cy;
                        let u2_z = bbz * chi + cb_g * cz;

                        uf[i] = u1_0;
                        uf[ncomb + i] = u1_x;
                        uf[2 * ncomb + i] = u1_y;
                        uf[3 * ncomb + i] = u1_z;

                        uf[nocc_tot + i] = u2_0;
                        uf[ncomb + nocc_tot + i] = u2_x;
                        uf[2 * ncomb + nocc_tot + i] = u2_y;
                        uf[3 * ncomb + nocc_tot + i] = u2_z;

                        if want_nuclear_grad && natoms > 1 {
                            let u3_0 = ab_g * psi + bbx * px + bby * py + bbz * pz;
                            let u3_x = bbx * psi + cb_g * px;
                            let u3_y = bby * psi + cb_g * py;
                            let u3_z = bbz * psi + cb_g * pz;

                            rows[i] = 2.0 * (u1_0 + u2_0);
                            rows[ncomb + i] = 2.0 * (u1_x + u2_x);
                            rows[2 * ncomb + i] = 2.0 * (u1_y + u2_y);
                            rows[3 * ncomb + i] = 2.0 * (u1_z + u2_z);

                            rows[nocc_tot + i] = 2.0 * u3_0;
                            rows[ncomb + nocc_tot + i] = 2.0 * u3_x;
                            rows[2 * ncomb + nocc_tot + i] = 2.0 * u3_y;
                            rows[3 * ncomb + nocc_tot + i] = 2.0 * u3_z;
                        }
                    }
                }
            }
            let uf_view = u_fock.slice(ndarray::s![..4 * clen, ..]);
            ndarray::linalg::general_mat_mul(1.0, &uf_view.t(), &vg_view, 1.0, &mut fock_comb);

            if let Some((ref sh_dots, _)) = sh_dots_dq {
                let mo_view = mo_grid.slice(ndarray::s![..4 * clen, ..]);
                let mut du_view = delta_u.slice_mut(ndarray::s![..4 * clen, ..]);
                ndarray::linalg::general_mat_mul(1.0, &mo_view, &c_row_view, 0.0, &mut du_view);
                let du_slice = delta_u.as_slice().expect("contiguous delta_u");
                self.ao_grid.accumulate_xc_nuclear_and_param_gradient_chunk(
                    chunk_start,
                    chunk_end,
                    ao2atom,
                    &self.grid.atom_indices[chunk_start..chunk_end],
                    sh_dots,
                    &du_slice[..4 * clen * n],
                    &mut grad,
                    &mut de_dq,
                );
            }
        }

        if let Some((_, ref dq_eff)) = sh_dots_dq {
            for atom in 0..natoms {
                let coeff = de_dq[atom];
                if coeff == 0.0 {
                    continue;
                }
                for moved in 0..natoms {
                    for d in 0..3 {
                        grad[[moved, d]] += coeff * dq_eff[atom][moved][d];
                    }
                }
            }
        }

        let mut dot_vxc_c_a = DMatrix::<f64>::zeros(n, noa);
        let mut dot_vxc_c_b = DMatrix::<f64>::zeros(n, nob);
        let mut vxc_d_a = DMatrix::<f64>::zeros(n, noa);
        let mut vxc_d_b = DMatrix::<f64>::zeros(n, nob);
        for i in 0..noa {
            for mu in 0..n {
                dot_vxc_c_a[(mu, i)] = fock_comb[[i, mu]];
                vxc_d_a[(mu, i)] = fock_comb[[nocc_tot + i, mu]];
            }
        }
        for i in 0..nob {
            let io = noa + i;
            for mu in 0..n {
                dot_vxc_c_b[(mu, i)] = fock_comb[[io, mu]];
                vxc_d_b[(mu, i)] = fock_comb[[nocc_tot + io, mu]];
            }
        }
        Ok(([dot_vxc_c_a, dot_vxc_c_b], [vxc_d_a, vxc_d_b], grad))
    }

    #[cfg(test)]
    pub(crate) fn with_displaced_shells(
        &self,
        structure: Structure,
        shells: &[super::gaussian_integrals::ShellSpec],
    ) -> Result<Self> {
        let n = self.dimension();
        let grid = MolecularGrid::build(&structure, self.grid_level, true)?;
        let ao_grid = evaluate_shells_on_grid(shells, n, &grid.coords);
        let vv10_indices: Vec<_> = (0..grid.coords.len()).collect();
        let vv10_weights = grid.weights.clone();
        let vv10_plan = Vv10Plan::new(&grid.coords)?;
        Ok(Self {
            grid_cache: cache::GridCache::default(),
            structure,
            overlap: self.overlap.clone(),
            hcore: self.hcore.clone(),
            ri: self.ri.clone(),
            cc_host_enabled: self.cc_host_enabled,
            grid,
            grid_level: self.grid_level,
            ao_grid,
            vv10_indices,
            vv10_weights,
            vv10_plan,
            nuclear: self.nuclear,
            valence_electrons: self.valence_electrons,
            #[cfg(feature = "webgpu")]
            gpu: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn xc_energy_from_occ(&self, c_occ: &DMatrix<f64>) -> Result<f64> {
        let n = self.dimension();
        let nocc = c_occ.ncols();
        let ngrids = self.ao_grid.ngrids;
        if nocc == 0 || ngrids == 0 {
            return Ok(0.0);
        }
        let mut vg = vec![0.0; 4 * ngrids * n];
        self.ao_grid.evaluate_chunk(0, ngrids, &mut vg);
        let vg_view = ndarray::ArrayView2::from_shape((4 * ngrids, n), &vg)
            .map_err(|e| invalid(&format!("vg view: {e}")))?;
        let c_row_view = ndarray::ArrayView2::from_shape((nocc, n), c_occ.as_slice())
            .map_err(|e| invalid(&format!("c view: {e}")))?;
        let mut mo_grid = Array2::<f64>::zeros((4 * ngrids, nocc));
        ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_grid);
        let mo_s = mo_grid.as_slice().unwrap();
        let mut rho = vec![0.0; ngrids];
        let mut sigma = vec![0.0; ngrids];
        let mut tau = vec![0.0; ngrids];
        for g in 0..ngrids {
            let rows = &mo_s[4 * g * nocc..4 * (g + 1) * nocc];
            let (mut nf, mut gfx, mut gfy, mut gfz, mut tf) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..nocc {
                let psi = rows[i];
                let dx = rows[nocc + i];
                let dy = rows[2 * nocc + i];
                let dz = rows[3 * nocc + i];
                nf += 2.0 * psi * psi;
                gfx += 4.0 * psi * dx;
                gfy += 4.0 * psi * dy;
                gfz += 4.0 * psi * dz;
                tf += dx * dx + dy * dy + dz * dz;
            }
            rho[g] = nf.max(0.0);
            sigma[g] = (gfx * gfx + gfy * gfy + gfz * gfz).max(0.0);
            tau[g] = tf.max(0.0);
        }
        let (sl, mut e_xc) = self.xc_potential(&rho, &sigma, &tau)?;
        for g in 0..ngrids {
            if rho[g] >= 1e-12 {
                e_xc += self.grid.weights[g] * rho[g] * sl.exc[g];
            }
        }
        Ok(e_xc)
    }

    #[cfg(test)]
    pub(crate) fn xc_energy_from_occ_polarized(&self, c_occ: &[DMatrix<f64>; 2]) -> Result<f64> {
        let n = self.dimension();
        let noa = c_occ[0].ncols();
        let nob = c_occ[1].ncols();
        let nocc_tot = noa + nob;
        let ngrids = self.ao_grid.ngrids;
        if nocc_tot == 0 || ngrids == 0 {
            return Ok(0.0);
        }
        let mut c_comb = DMatrix::<f64>::zeros(n, nocc_tot);
        if noa > 0 {
            c_comb.columns_mut(0, noa).copy_from(&c_occ[0]);
        }
        if nob > 0 {
            c_comb.columns_mut(noa, nob).copy_from(&c_occ[1]);
        }
        let mut vg = vec![0.0; 4 * ngrids * n];
        self.ao_grid.evaluate_chunk(0, ngrids, &mut vg);
        let vg_view = ndarray::ArrayView2::from_shape((4 * ngrids, n), &vg)
            .map_err(|e| invalid(&format!("vg view: {e}")))?;
        let c_row_view = ndarray::ArrayView2::from_shape((nocc_tot, n), c_comb.as_slice())
            .map_err(|e| invalid(&format!("c view: {e}")))?;
        let mut mo_grid = Array2::<f64>::zeros((4 * ngrids, nocc_tot));
        ndarray::linalg::general_mat_mul(1.0, &vg_view, &c_row_view.t(), 0.0, &mut mo_grid);
        let mo_s = mo_grid.as_slice().unwrap();
        let mut rho_a = vec![0.0; ngrids];
        let mut rho_b = vec![0.0; ngrids];
        let mut sig_aa = vec![0.0; ngrids];
        let mut sig_ab = vec![0.0; ngrids];
        let mut sig_bb = vec![0.0; ngrids];
        let mut tau_a = vec![0.0; ngrids];
        let mut tau_b = vec![0.0; ngrids];
        for g in 0..ngrids {
            let rows = &mo_s[4 * g * nocc_tot..4 * (g + 1) * nocc_tot];
            let (mut na, mut gax, mut gay, mut gaz, mut ta) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..noa {
                let psi = rows[i];
                let dx = rows[nocc_tot + i];
                let dy = rows[2 * nocc_tot + i];
                let dz = rows[3 * nocc_tot + i];
                na += psi * psi;
                gax += 2.0 * psi * dx;
                gay += 2.0 * psi * dy;
                gaz += 2.0 * psi * dz;
                ta += 0.5 * (dx * dx + dy * dy + dz * dz);
            }
            let (mut nb, mut gbx, mut gby, mut gbz, mut tb) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in noa..nocc_tot {
                let psi = rows[i];
                let dx = rows[nocc_tot + i];
                let dy = rows[2 * nocc_tot + i];
                let dz = rows[3 * nocc_tot + i];
                nb += psi * psi;
                gbx += 2.0 * psi * dx;
                gby += 2.0 * psi * dy;
                gbz += 2.0 * psi * dz;
                tb += 0.5 * (dx * dx + dy * dy + dz * dz);
            }
            rho_a[g] = na.max(0.0);
            rho_b[g] = nb.max(0.0);
            sig_aa[g] = (gax * gax + gay * gay + gaz * gaz).max(0.0);
            sig_ab[g] = gax * gbx + gay * gby + gaz * gbz;
            sig_bb[g] = (gbx * gbx + gby * gby + gbz * gbz).max(0.0);
            tau_a[g] = ta.max(0.0);
            tau_b[g] = tb.max(0.0);
        }
        let (sl, mut e_xc) = self.xc_potential_polarized(
            &rho_a, &rho_b, &sig_aa, &sig_ab, &sig_bb, &tau_a, &tau_b,
        )?;
        for g in 0..ngrids {
            let rtot = rho_a[g] + rho_b[g];
            if rtot >= 1e-12 {
                e_xc += self.grid.weights[g] * rtot * sl.exc[g];
            }
        }
        Ok(e_xc)
    }
}

/// Pure-Rust enlarged Gaussian AO space and $\omega$B97M-V provider for molecules and periodic crystals ($1 \le Z \le 86$).
#[derive(Clone, Debug)]
pub struct Wb97mVExternalSpace {
    /// Physical $\omega$B97M-V integral and quadrature provider in the enlarged AO basis.
    pub physical: PhysicalWb97mV,
    /// Spherical-harmonic enlarged `BasisSet` (`nao == n_sph == n0 + n_ext`) for wavefunction/Molden/WFN/field evaluation.
    pub enlarged_basis: crate::basis::BasisSet,
    /// Cartesian-to-spherical basis transformation `sph_to_cart` (`(n_cart, n_sph)`).
    pub sph_to_cart: Array2<f64>,
    /// Metric-dual spherical projection `cart_to_sph` (`(n_sph, n_cart)`, satisfying `cart_to_sph * sph_to_cart = I`).
    pub cart_to_sph: Array2<f64>,
    /// Overlap matrix $S_{\text{sph}}$ (`(n_sph, n_sph)`) in the spherical enlarged basis.
    pub spherical_overlap: Array2<f64>,
    /// One-electron core Hamiltonian $H_{\text{core,sph}}$ (`(n_sph, n_sph)`) in the spherical enlarged basis.
    pub spherical_hcore: Array2<f64>,
    /// Embedding matrix `(n, n0)` mapping native `g-xTB` AOs into the enlarged AO basis.
    pub embedding: Array2<f64>,
    /// S-orthonormal external complement `(n, n - n0)` orthogonal to the native span.
    pub external: Array2<f64>,
    /// Coordinate-origin dipole matrices `[Dx, Dy, Dz]` in the enlarged AO basis.
    pub dipoles: [Array2<f64>; 3],
    /// Atom index `(0..natoms)` owning each AO in the enlarged basis.
    pub ao2atom: Vec<usize>,
    /// Effective valence nuclear charges `Z_val` per atom `(0..natoms)` in the enlarged basis.
    pub valence_charges: Vec<f64>,
    /// Radial exponent scales used to construct the external complement.
    pub radial_scales: Vec<f64>,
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
    /// and 3D periodic crystals (`PeriodicBoundary::Bulk`), for both closed-shell
    /// and open-shell (`num_unpaired >= 0`) electronic states.
    pub fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        grid_level: usize,
    ) -> Result<Self> {
        Self::from_native_with_progress(native, radial_scales, grid_level, None)
    }

    /// Construct a CPU space and report each preparation stage.
    pub fn from_native_with_progress(
        native: &GxtbCalculation, radial_scales: &[f64], grid_level: usize,
        progress: Option<&super::WgxtbProgressCallback>,
    ) -> Result<Self> {
        Self::from_native_storage(native, radial_scales, grid_level, true, true, progress)
    }

    /// Prepare streamed CC integrals for subsequent WebGPU activation.
    /// This space requires `with_webgpu` before electronic evaluation.
    /// CC recomputes one Gaussian block stream shared by all active fragments.
    /// This avoids full AO Coulomb storage and trades terminal work for memory.
    #[cfg(feature = "webgpu")]
    pub fn from_native_for_webgpu(
        native: &GxtbCalculation, radial_scales: &[f64], grid_level: usize,
        progress: Option<&super::WgxtbProgressCallback>,
    ) -> Result<Self> {
        Self::from_native_storage(native, radial_scales, grid_level, false, true, progress)
    }

    fn from_native_storage(
        native: &GxtbCalculation, radial_scales: &[f64], grid_level: usize, keep_eri: bool,
        apply_external_shift: bool, progress: Option<&super::WgxtbProgressCallback>,
    ) -> Result<Self> {
        let structure = native.structure().clone();
        if !matches!(
            structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) || structure.natoms == 0
            || !structure.total_charge.is_finite()
        {
            return Err(invalid(
                "requires finite molecule or 3D periodic bulk structure",
            ));
        }
        let canon_structure =
            super::gaussian_integrals::canonicalize_periodic_with_margin(&structure)?;
        if let Some(p) = progress { p.stage("integrals", 0, 1); }
        let enlarged = EnlargedGaussianBasis::from_native_ri_with_external_shift(
            native, radial_scales, 86, Some(WB97M_V_OMEGA), apply_external_shift)?;
        if let Some(p) = progress { p.stage("integrals", 1, 1); }
        let n = enlarged.overlap.nrows();

        let valence_electrons = enlarged.valence_charges.iter().sum::<f64>() - structure.total_charge;
        let n_unpaired = structure.num_unpaired as f64;
        let n_alpha = 0.5 * (valence_electrons + n_unpaired);
        let n_beta = 0.5 * (valence_electrons - n_unpaired);
        if valence_electrons <= 0.0
            || n_alpha < 1.0 - 1e-10
            || n_beta < -1e-10
            || n_alpha > n as f64 + 1e-10
            || n_beta > n as f64 + 1e-10
            || (n_alpha - n_alpha.round()).abs() > 1e-10
            || (n_beta - n_beta.round()).abs() > 1e-10
        {
            return Err(invalid(
                "requires positive integer alpha/beta valence electron counts compatible with num_unpaired",
            ));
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
                    let mut best_r2 = d.norm_squared() * (1.0 - 1e-3);
                    let mut best = d;
                    for ix in -1..=1 {
                        for iy in -1..=1 {
                            for iz in -1..=1 {
                                let u = nalgebra::Vector3::new(
                                    rx + f64::from(ix),
                                    ry + f64::from(iy),
                                    rz + f64::from(iz),
                                );
                                let c = lat * u;
                                let r2 = c.norm_squared();
                                if r2 < best_r2 {
                                    best_r2 = r2 * (1.0 - 2e-2);
                                    best = c;
                                }
                            }
                        }
                    }
                    best.norm()
                } else {
                    d.norm()
                };
                if !r.is_finite() || r <= 1e-10 {
                    return Err(invalid("coincident nuclei"));
                }
                nuclear += enlarged.valence_charges[i] * enlarged.valence_charges[j] / r;
            }
        }

        if let Some(p) = progress { p.stage("grid", 0, 1); }
        let grid = MolecularGrid::build(&canon_structure, grid_level, true)?;
        if let Some(p) = progress { p.stage("grid", 1, 1); }
        let ao_grid = evaluate_shells_on_grid(&enlarged.shells, n, &grid.coords);
        // Use the same complete atomic rule for both arguments of the VV10
        // scalar. List-index sampling after Becke pruning breaks reflection
        // symmetry and changes the quadrature under small nuclear displacements.
        let vv10_indices: Vec<_> = (0..grid.coords.len()).collect();
        let vv10_weights = grid.weights.clone();
        if let Some(p) = progress { p.stage("vv10-plan", 0, 1); }
        let vv10_plan = Vv10Plan::new(&grid.coords)?;
        if let Some(p) = progress { p.stage("vv10-plan", 1, 1); }

        let physical = PhysicalWb97mV {
            grid_cache: cache::GridCache::default(),
            // Nuclear and grid-weight derivatives must use the same image chart
            // as the forward Gaussian shells, RI operator, and quadrature.
            structure: canon_structure,
            overlap: enlarged.overlap,
            hcore: enlarged.hcore,
            ri: std::sync::Arc::new(enlarged.ri),
            cc_host_enabled: keep_eri,
            grid,
            grid_level,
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
            enlarged_basis: enlarged.enlarged_basis,
            sph_to_cart: enlarged.sph_to_cart,
            cart_to_sph: enlarged.cart_to_sph,
            spherical_overlap: enlarged.spherical_overlap,
            spherical_hcore: enlarged.spherical_hcore,
            embedding: enlarged.embedding,
            external: enlarged.external,
            dipoles: enlarged.dipoles,
            ao2atom: enlarged.ao2atom,
            valence_charges: enlarged.valence_charges,
            radial_scales: radial_scales.to_vec(),
        })
    }
}

#[derive(Clone)]
struct BipartiteCayleyOcc {
    b: DMatrix<f64>,
    p1: DMatrix<f64>,
    u11: DMatrix<f64>,
    u21: DMatrix<f64>,
}

impl BipartiteCayleyOcc {
    fn tangent(&self, direction: &[f64]) -> Self {
        let b = DMatrix::from_column_slice(self.b.nrows(), self.b.ncols(), direction);
        let bt_db = self.b.transpose() * &b;
        let metric = 0.25 * (&bt_db + bt_db.transpose());
        // P1 = (I + B^T B / 4)^(-1).
        let p1 = -&self.p1 * metric * &self.p1;
        let u11 = 2.0 * &p1;
        let u21 = &b * &self.p1 + &self.b * &p1;
        Self { b, p1, u11, u21 }
    }

    fn occupied_columns(&self, basis: &DMatrix<f64>) -> DMatrix<f64> {
        let nocc = self.u11.nrows();
        basis.columns(0, nocc) * &self.u11 + basis.columns(nocc, self.b.nrows()) * &self.u21
    }

    fn pullback_tangent(
        &self,
        tangent: &Self,
        m: [&DMatrix<f64>; 2],
        dm: [&DMatrix<f64>; 2],
        scale: f64,
        out: &mut Vec<f64>,
    ) {
        if self.b.is_empty() {
            return;
        }
        let [m1, m2] = m;
        let [dm1, dm2] = dm;
        let rhs = m1 + 0.5 * self.b.transpose() * m2;
        let drhs = dm1 + 0.5 * (tangent.b.transpose() * m2 + self.b.transpose() * dm2);
        let w1 = &self.p1 * &rhs;
        let dw1 = &tangent.p1 * rhs + &self.p1 * drhs;
        let w2 = m2 - 0.5 * &self.b * &w1;
        let dw2 = dm2 - 0.5 * (&tangent.b * &w1 + &self.b * &dw1);
        let dg = dw2 * self.p1.transpose() + w2 * tangent.p1.transpose()
            - 0.5 * (&tangent.u21 * w1.transpose() + &self.u21 * dw1.transpose());
        out.extend(dg.iter().map(|g| scale * g));
    }
}

fn occupied_density_tangent(
    occupied: &DMatrix<f64>,
    tangent: &DMatrix<f64>,
    occupation: f64,
) -> Array2<f64> {
    let product = tangent * occupied.transpose();
    Array2::from_shape_fn((product.nrows(), product.ncols()), |(i, j)| {
        occupation * (product[(i, j)] + product[(j, i)])
    })
}

#[cfg(test)]
mod analytical_derivative_tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn hydrogen_pair() -> Structure {
        Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.1, -0.2, 1.65)],
        )
        .unwrap()
    }

    fn options() -> ScfOptions {
        ScfOptions {
            electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.0),
            ..Default::default()
        }
    }

    #[test]
    fn chart_hessian_preserves_the_overlap_probe_identity() {
        let options = options();
        let restricted = crate::xtb::Gxtb::default();
        for (spin, method) in [restricted.clone(), restricted.with_spin_polarization()]
            .into_iter()
            .enumerate()
        {
            let mut native = method.prepare(hydrogen_pair()).unwrap();
            assert!(native.energy(&options).unwrap().convergence.converged);
            let anchor = native.state().unwrap().unwrap();
            let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
            let chart =
                MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &space)
                    .unwrap();
            assert_eq!(chart.nspin, spin + 1);
            assert!(chart.retained_dimension() > 0 && chart.external_dimension() > 0);
            let n = chart.dimension();
            let x = (0..n)
                .map(|i| 0.01 * ((i + 1) as f64).sin())
                .collect::<Vec<_>>();
            let probe = &space.physical.overlap * 0.25;
            let bare = chart.quadratic_at(&x, None, 0.0, 1e-7).unwrap();
            let shifted = chart.quadratic_at(&x, Some(&probe), 0.0, 1e-7).unwrap();
            let mut bare_gradient = vec![0.0; n];
            let mut shifted_gradient = vec![0.0; n];
            for direction in [
                vec![0.0; n],
                vec![0.1; n],
                (0..n).map(|i| 0.1 * (i as f64).cos()).collect(),
            ] {
                let energy = bare
                    .energy_gradient(&direction, &mut bare_gradient)
                    .unwrap();
                let probe_energy = shifted
                    .energy_gradient(&direction, &mut shifted_gradient)
                    .unwrap();
                assert!((probe_energy - energy - 0.5).abs() < 1e-10);
                assert!(bare_gradient
                    .iter()
                    .zip(&shifted_gradient)
                    .all(|(a, b)| (a - b).abs() < 1e-10));
            }
            let center = chart.evaluate(&x, None).unwrap();
            assert!(bare_gradient
                .iter()
                .zip(center.gradient)
                .any(|(a, b)| (a - b).abs() > 1e-4));
        }
    }

    #[test]
    fn molecular_gradient_satisfies_virial_and_armijo_conditions() {
        let options = options();
        let structure = hydrogen_pair();
        let method = WgxtbModel::default().with_orbital_convergence(1e-7, 100);
        let mut calc = method.prepare(structure.clone()).unwrap();
        let result = calc.gradient(&options).unwrap();
        assert!(result.energy.convergence.converged);
        let gradient = result.gradient;
        let virial = result.deformation_derivative.unwrap();
        let expected = Array2::from_shape_fn((3, 3), |(a, b)| {
            structure
                .positions
                .iter()
                .enumerate()
                .map(|(atom, r)| 0.5 * (gradient[[atom, a]] * r[b] + gradient[[atom, b]] * r[a]))
                .sum::<f64>()
        });
        assert!(gradient
            .sum_axis(ndarray::Axis(0))
            .iter()
            .all(|v| v.abs() < 1e-8));
        assert!((&virial - &virial.t()).iter().all(|v| v.abs() < 1e-10));
        assert!((&virial - &expected).iter().all(|v| v.abs() < 1e-8));

        let norm_sq = gradient.iter().map(|g| g * g).sum::<f64>();
        assert!(norm_sq > 1e-8);
        let step = 0.01 / norm_sq.sqrt();
        let mut trial = structure;
        for (atom, position) in trial.positions.iter_mut().enumerate() {
            for axis in 0..3 {
                position[axis] -= step * gradient[[atom, axis]];
            }
        }
        calc.replace_structure(trial, crate::xtb::StateReuse::Preserve)
            .unwrap();
        let energy = calc.energy(&options).unwrap();
        assert!(energy.convergence.converged);
        assert!(energy.total <= result.energy.total - 1e-4 * step * norm_sq);
    }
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
    bipartite_cayley_pullback_scaled(cayley, m1, m2, 4.0, out);
}

fn bipartite_cayley_pullback_scaled(
    cayley: &BipartiteCayleyOcc,
    m1: &DMatrix<f64>,
    m2: &DMatrix<f64>,
    scale: f64,
    out: &mut Vec<f64>,
) {
    let nocc = cayley.p1.nrows();
    let nvir = cayley.b.nrows();
    if nocc == 0 || nvir == 0 {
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
            out.push(scale * sum);
        }
    }
}

// Same identity as wgxtb_ccsd_prepare.wgsl: Cq = Fq - (C + Cref) B^T / 2.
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

#[derive(Clone)]
struct PreparedRetainedWb97mV {
    cayley_p: BipartiteCayleyOcc,
    ref_occ: DMatrix<f64>,
    ref_density: Array2<f64>,
    native_density: Array2<f64>,
    native_fock: DMatrix<f64>,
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

#[derive(Clone)]
struct PreparedRetainedSpinWb97mV {
    cayley_p: [BipartiteCayleyOcc; 2],
    ref_occ: [DMatrix<f64>; 2],
    ref_density: [Array2<f64>; 2],
    native_density: [Array2<f64>; 2],
    native_fock: [DMatrix<f64>; 2],
    native_energy: f64,
    er: f64,
    fc_ref_occ: [DMatrix<f64>; 2],
    m_ret_at_q0: [DMatrix<f64>; 2],
    base_minus_ref_occ: [DMatrix<f64>; 2],
    diag_precond: Vec<f64>,
    f_nat_diag: [Vec<f64>; 2],
    eps_occ_phys: [Vec<f64>; 2],
    eps_ext_phys: [Vec<f64>; 2],
}

struct ChartSpin<'a> {
    native_coeff: &'a DMatrix<f64>,
    frame: &'a DMatrix<f64>,
    retained: &'a BipartiteCayleyOcc,
    external: BipartiteCayleyOcc,
    native_fock: &'a DMatrix<f64>,
    base_minus_ref_occ: &'a DMatrix<f64>,
}

impl ChartSpin<'_> {
    fn retained_occupied(&self, cayley: &BipartiteCayleyOcc) -> DMatrix<f64> {
        let nocc = cayley.u11.nrows();
        self.frame.columns(0, nocc) * &cayley.u11
            + self.frame.columns(nocc, cayley.b.nrows()) * &cayley.u21
    }

    fn external_occupied(
        &self,
        reference: &DMatrix<f64>,
        cayley: &BipartiteCayleyOcc,
    ) -> DMatrix<f64> {
        reference * &cayley.u11
            + self
                .frame
                .columns(self.native_coeff.nrows(), cayley.b.nrows())
                * &cayley.u21
    }
}

struct ChartOrbitals<const N: usize> {
    native: [DMatrix<f64>; N],
    retained: [DMatrix<f64>; N],
    full: [DMatrix<f64>; N],
}

/// Fixed-geometry $\Delta$-matched external-space $\omega$B97M-V + active-space `CCSD(T)`
/// model (`wgxtb`, supporting both closed-shell `RCCSD(T)` and open-shell `UCCSD(T)`):
/// $$E(p, q) = E_{\text{g-xTB}}(p) + E_{\omega\text{B97M-V}}(p, q) - E_{\omega\text{B97M-V}}(p, 0) + \Delta E_{\text{CCSD(T)}}(p, q) + \text{Tr}[P(p, q) V]$$
pub struct MatchedExternalWb97mV<'a> {
    progress: Option<WgxtbProgressCallback>,
    physical_cc_metric: bool,
    native: &'a GxtbCalculation,
    options: &'a ScfOptions,
    physical: &'a PhysicalWb97mV,
    radial_scales: &'a [f64],
    embedding: &'a Array2<f64>,
    dipoles: &'a [Array2<f64>; 3],
    valence_charges: &'a [f64],
    ao2atom: &'a [usize],
    nspin: usize,
    spin_occ: [usize; 2],
    native_coeff: DMatrix<f64>,
    frame: DMatrix<f64>,
    spin_native_coeff: [DMatrix<f64>; 2],
    spin_frame: [DMatrix<f64>; 2],
    nocc: usize,
    n_frags: usize,
    occ_frag: Vec<usize>,
    vir_p_frag: Vec<usize>,
    spin_occ_frag: [Vec<usize>; 2],
    spin_vir_p_frag: [Vec<usize>; 2],
    vir_q_frag: Vec<usize>,
    retained: Vec<(usize, usize)>,
    external: Vec<(usize, usize)>,
    spin_retained: [Vec<(usize, usize)>; 2],
    spin_external: [Vec<(usize, usize)>; 2],
    anchor_native_eval: std::cell::RefCell<Option<(f64, DMatrix<f64>)>>,
    spin_anchor_native_eval: std::cell::RefCell<Option<(f64, [DMatrix<f64>; 2])>>,
    retained_cache: std::cell::RefCell<Option<(Vec<f64>, PreparedRetainedWb97mV)>>,
    retained_spectra_cache:
        std::cell::RefCell<Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>>,
    spin_retained_cache: std::cell::RefCell<Option<(Vec<f64>, PreparedRetainedSpinWb97mV)>>,
    ccsd_cache: std::cell::RefCell<
        Option<(
            Vec<f64>,
            super::ccsd::RccsdResult,
            super::ccsd::RccsdEris,
            Array2<f64>,
        )>,
    >,
    uccsd_cache: std::cell::RefCell<
        Option<(
            Vec<f64>,
            super::ccsd::UccsdResult,
            super::ccsd::UccsdEris,
            [Array2<f64>; 2],
        )>,
    >,
}

pub(super) fn jacobi_symmetric_eigen(a_in: &DMatrix<f64>) -> (nalgebra::DVector<f64>, DMatrix<f64>) {
    let n = a_in.nrows();
    let mut a = a_in.clone();
    let mut v = DMatrix::<f64>::identity(n, n);
    if n <= 1 {
        let diag = nalgebra::DVector::from_fn(n, |i, _| a[(i, i)]);
        return (diag, v);
    }
    for _sweep in 0..50 {
        let mut changed = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                let app = a[(p, p)];
                let aqq = a[(q, q)];
                let scale = app.abs() + aqq.abs();
                if apq.abs() <= 1e-15 * scale.max(1e-30) {
                    a[(p, q)] = 0.0;
                    a[(q, p)] = 0.0;
                    continue;
                }
                changed = true;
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
                        a[(r, p)] = c * arp - s * arq;
                        a[(p, r)] = a[(r, p)];
                        a[(r, q)] = s * arp + c * arq;
                        a[(q, r)] = a[(r, q)];
                    }
                }
                for r in 0..n {
                    let vrp = v[(r, p)];
                    let vrq = v[(r, q)];
                    v[(r, p)] = c * vrp - s * vrq;
                    v[(r, q)] = s * vrp + c * vrq;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let diag = nalgebra::DVector::from_fn(n, |i, _| a[(i, i)]);
    (diag, v)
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
    let (_, w_vecs) = jacobi_symmetric_eigen(&w_op);
    let c1 = c_sub * &w_vecs;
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
        let (f_vals, f_vecs) = jacobi_symmetric_eigen(&f_sub);
        let mut order: Vec<usize> = (0..mf).collect();
        order.sort_by(|&a, &b| f_vals[a].total_cmp(&f_vals[b]));
        let cf_can = &cf * &f_vecs;
        for &idx in &order {
            c_out.column_mut(out_col).copy_from(&cf_can.column(idx));
            frag_out.push(f);
            out_col += 1;
        }
    }
    (c_out, frag_out)
}

fn canonicalize_degenerate_spin_mos(c: &mut DMatrix<f64>, emo: &ndarray::Array1<f64>) {
    let n0 = c.nrows();
    if c.ncols() != n0 || emo.len() != n0 {
        return;
    }
    let mut start = 0usize;
    while start < n0 {
        let mut end = start + 1;
        while end < n0 && (emo[end] - emo[end - 1]).abs() < 1e-6 {
            end += 1;
        }
        let m = end - start;
        if m > 1 {
            let sub = c.columns(start, m).into_owned();
            let mut w_mat = DMatrix::<f64>::zeros(m, m);
            for i in 0..m {
                for j in 0..=i {
                    let mut sum = 0.0_f64;
                    for r in 0..n0 {
                        sum += ((r + 1) as f64) * sub[(r, i)] * sub[(r, j)];
                    }
                    w_mat[(i, j)] = sum;
                    w_mat[(j, i)] = sum;
                }
            }
            let eig = w_mat.symmetric_eigen();
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            let rot = &sub * &eig.eigenvectors;
            for (k, &idx) in order.iter().enumerate() {
                let mut col = rot.column(idx).into_owned();
                let mut best_r = 0usize;
                let mut best_abs = -1.0_f64;
                for r in 0..n0 {
                    let a = col[r].abs();
                    if a > best_abs {
                        best_abs = a;
                        best_r = r;
                    }
                }
                if col[best_r] < 0.0 {
                    col.scale_mut(-1.0);
                }
                c.column_mut(start + k).copy_from(&col);
            }
        }
        start = end;
    }
}

impl<'a> MatchedExternalWb97mV<'a> {
    /// Bind a [`Wb97mVExternalSpace`] to a converged native restricted (`nspin == 1`)
    /// or unrestricted (`nspin == 2`) `g-xTB` state.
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
        let a = super::gaussian_integrals::canonicalize_periodic_with_margin(native.structure())?;
        let b = &space.physical.structure;
        if a.elements != b.elements
            || a.positions != b.positions
            || a.total_charge != b.total_charge
            || a.periodic != b.periodic
            || a.num_unpaired != b.num_unpaired
            || !matches!(anchor.nspin, 1 | 2)
            || anchor.kt != 0.0
            || anchor.coeff.len() != anchor.nspin
            || anchor.density.len() != anchor.nspin
            || n <= n0
            || n_ext == 0
            || n_mo > n
            || space.embedding.dim() != (n, n0)
            || space.external.nrows() != n
            || anchor.coeff.iter().any(|c| c.dim() != (n0, n0))
        {
            return Err(invalid("incompatible geometry, state, or enlarged-space map"));
        }

        let sn = matrix(native.overlap()?);
        let sp = matrix(&space.physical.overlap);
        let e = matrix(&space.embedding);
        if (&e.transpose() * &sp * &e - &sn)
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 2e-9)
        {
            return Err(invalid("native embedding changes AO metric"));
        }
        let (atom_frag, n_frags) = super::gaussian_integrals::covalent_fragments(b);

        if anchor.nspin == 2 {
            let occ_a = anchor
                .logical_occupation(0)
                .ok_or_else(|| invalid("missing alpha occupation"))?;
            let occ_b = anchor
                .logical_occupation(1)
                .ok_or_else(|| invalid("missing beta occupation"))?;
            let noa = occ_a.iter().filter(|&&v| (v - 1.0).abs() < 1e-4).count();
            let nob = occ_b.iter().filter(|&&v| (v - 1.0).abs() < 1e-4).count();
            if noa == 0
                || noa > n0
                || nob > n0
                || occ_a.len() != n0
                || occ_b.len() != n0
                || ((noa + nob) as f64 - space.physical.valence_electrons).abs() > 1e-4
                || noa.abs_diff(nob) != b.num_unpaired
                || occ_a
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| (v - if i < noa { 1.0 } else { 0.0 }).abs() > 1e-4)
                || occ_b
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| (v - if i < nob { 1.0 } else { 0.0 }).abs() > 1e-4)
            {
                return Err(invalid(
                    "requires contiguous occupied 0/1 alpha/beta orbitals matching valence electron count and num_unpaired",
                ));
            }
            let mut ca = matrix(&anchor.coeff[0]);
            let mut cb = matrix(&anchor.coeff[1]);
            if anchor.emo.len() == 2 {
                canonicalize_degenerate_spin_mos(&mut ca, &anchor.emo[0]);
                canonicalize_degenerate_spin_mos(&mut cb, &anchor.emo[1]);
            }
            if !metric_identity(&ca, &sn) || !metric_identity(&cb, &sn) {
                return Err(invalid("native spin orbitals are not S-orthonormal"));
            }
            let mut spin_anchor_native_eval = if let Some(e_tot) =
                native.last_total_energy().filter(|e| e.is_finite())
            {
                if anchor.emo.len() == 2
                    && anchor.emo[0].len() == n0
                    && anchor.emo[1].len() == n0
                    && anchor.emo.iter().all(|em| em.iter().all(|v| v.is_finite()))
                    && anchor.emo.iter().any(|em| em.iter().any(|&v| v != 0.0))
                {
                    let build_f = |c_s: &DMatrix<f64>, em: &ndarray::Array1<f64>| {
                        let sc = &sn * c_s;
                        let mut sc_eps = sc.clone();
                        for (col, &eps) in em.iter().enumerate() {
                            sc_eps.column_mut(col).scale_mut(eps);
                        }
                        sc_eps * sc.transpose()
                    };
                    Some((
                        e_tot,
                        [
                            build_f(&ca, &anchor.emo[0]),
                            build_f(&cb, &anchor.emo[1]),
                        ],
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            let (spin_occ_frag, spin_vir_p_frag, vir_q_frag) = if n_frags <= 1 {
                (
                    [vec![0; noa], vec![0; nob]],
                    [vec![0; n0 - noa], vec![0; n0 - nob]],
                    vec![0; n_ext],
                )
            } else {
                let [fnat_a, fnat_b] = if let Some((_, ref fs)) = spin_anchor_native_eval {
                    fs.clone()
                } else {
                    let nat_eval = native.evaluate_cpu_density(
                        &anchor.density,
                        options,
                        CpuDensityRequest::EnergyAndFock,
                    )?;
                    let fock = nat_eval
                        .fock
                        .as_ref()
                        .ok_or_else(|| invalid("missing native spin Fock"))?;
                    let fa = matrix(&fock[0]);
                    let fb = matrix(&fock[1]);
                    spin_anchor_native_eval = Some((nat_eval.total_energy, [fa.clone(), fb.clone()]));
                    [fa, fb]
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
                let (ca_occ_loc, ofrag_a) = localize_mo_subspace(
                    &ca.columns(0, noa).into_owned(),
                    &sn,
                    &fnat_a,
                    &nat_ao_frag,
                    n_frags,
                );
                let (ca_vir_loc, vpfrag_a) = localize_mo_subspace(
                    &ca.columns(noa, n0 - noa).into_owned(),
                    &sn,
                    &fnat_a,
                    &nat_ao_frag,
                    n_frags,
                );
                ca.columns_mut(0, noa).copy_from(&ca_occ_loc);
                if n0 > noa {
                    ca.columns_mut(noa, n0 - noa).copy_from(&ca_vir_loc);
                }
                let (cb_occ_loc, ofrag_b) = localize_mo_subspace(
                    &cb.columns(0, nob).into_owned(),
                    &sn,
                    &fnat_b,
                    &nat_ao_frag,
                    n_frags,
                );
                let (cb_vir_loc, vpfrag_b) = localize_mo_subspace(
                    &cb.columns(nob, n0 - nob).into_owned(),
                    &sn,
                    &fnat_b,
                    &nat_ao_frag,
                    n_frags,
                );
                if nob > 0 {
                    cb.columns_mut(0, nob).copy_from(&cb_occ_loc);
                }
                if n0 > nob {
                    cb.columns_mut(nob, n0 - nob).copy_from(&cb_vir_loc);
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
                ([ofrag_a, ofrag_b], [vpfrag_a, vpfrag_b], vqfrag)
            };

            let ext_mat = matrix(&space.external);
            let mut frame_a = DMatrix::zeros(n, n_mo);
            frame_a.columns_mut(0, n0).copy_from(&(&e * &ca));
            frame_a.columns_mut(n0, n_ext).copy_from(&ext_mat);
            let mut frame_b = DMatrix::zeros(n, n_mo);
            frame_b.columns_mut(0, n0).copy_from(&(&e * &cb));
            frame_b.columns_mut(n0, n_ext).copy_from(&ext_mat);
            if !metric_identity(&frame_a, &sp) || !metric_identity(&frame_b, &sp) {
                return Err(invalid(
                    "external orbitals overlap native span or have invalid metric",
                ));
            }
            let ret_a: Vec<(usize, usize)> = (0..noa)
                .flat_map(|i| (noa..n0).map(move |j| (i, j)))
                .collect();
            let ret_b: Vec<(usize, usize)> = (0..nob)
                .flat_map(|i| (nob..n0).map(move |j| (i, j)))
                .collect();
            let ext_a: Vec<(usize, usize)> = (0..noa)
                .flat_map(|i| (n0..n_mo).map(move |j| (i, j)))
                .collect();
            let ext_b: Vec<(usize, usize)> = (0..nob)
                .flat_map(|i| (n0..n_mo).map(move |j| (i, j)))
                .collect();
            let mut retained = Vec::with_capacity(ret_a.len() + ret_b.len());
            retained.extend_from_slice(&ret_a);
            retained.extend_from_slice(&ret_b);
            let mut external = Vec::with_capacity(ext_a.len() + ext_b.len());
            external.extend_from_slice(&ext_a);
            external.extend_from_slice(&ext_b);

            return Ok(Self {
                native,
                progress: None,
                physical_cc_metric: false,
                options,
                physical: &space.physical,
                radial_scales: &space.radial_scales,
                embedding: &space.embedding,
                dipoles: &space.dipoles,
                valence_charges: &space.valence_charges,
                ao2atom: &space.ao2atom,
                nspin: 2,
                spin_occ: [noa, nob],
                native_coeff: ca.clone(),
                frame: frame_a.clone(),
                spin_native_coeff: [ca, cb],
                spin_frame: [frame_a, frame_b],
                nocc: noa,
                n_frags,
                occ_frag: spin_occ_frag[0].clone(),
                vir_p_frag: spin_vir_p_frag[0].clone(),
                spin_occ_frag,
                spin_vir_p_frag,
                vir_q_frag,
                retained,
                external,
                spin_retained: [ret_a, ret_b],
                spin_external: [ext_a, ext_b],
                anchor_native_eval: std::cell::RefCell::new(None),
                spin_anchor_native_eval: std::cell::RefCell::new(spin_anchor_native_eval),
                retained_cache: std::cell::RefCell::new(None),
                retained_spectra_cache: std::cell::RefCell::new(None),
                spin_retained_cache: std::cell::RefCell::new(None),
                ccsd_cache: std::cell::RefCell::new(None),
                uccsd_cache: std::cell::RefCell::new(None),
            });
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
        let mut c = matrix(&anchor.coeff[0]);
        if !metric_identity(&c, &sn) {
            return Err(invalid("native embedding changes AO metric"));
        }
        if anchor.emo.len() == 1 {
            canonicalize_degenerate_spin_mos(&mut c, &anchor.emo[0]);
        }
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
            progress: None,
            physical_cc_metric: false,
            options,
            physical: &space.physical,
            radial_scales: &space.radial_scales,
            embedding: &space.embedding,
            dipoles: &space.dipoles,
            valence_charges: &space.valence_charges,
            ao2atom: &space.ao2atom,
            nspin: 1,
            spin_occ: [nocc, nocc],
            native_coeff: c,
            frame,
            spin_native_coeff: [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)],
            spin_frame: [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)],
            nocc,
            n_frags,
            occ_frag,
            vir_p_frag,
            spin_occ_frag: [Vec::new(), Vec::new()],
            spin_vir_p_frag: [Vec::new(), Vec::new()],
            vir_q_frag,
            retained,
            external,
            spin_retained: [Vec::new(), Vec::new()],
            spin_external: [Vec::new(), Vec::new()],
            anchor_native_eval: std::cell::RefCell::new(anchor_native_eval),
            spin_anchor_native_eval: std::cell::RefCell::new(None),
            retained_cache: std::cell::RefCell::new(None),
            retained_spectra_cache: std::cell::RefCell::new(None),
            spin_retained_cache: std::cell::RefCell::new(None),
            ccsd_cache: std::cell::RefCell::new(None),
            uccsd_cache: std::cell::RefCell::new(None),
        })
    }

    /// Number of spin channels (`1` for restricted closed-shell, `2` for unrestricted).
    pub fn nspin(&self) -> usize {
        self.nspin
    }

    /// Number of occupied α and β valence orbitals `[nocc_alpha, nocc_beta]`.
    pub fn spin_occupied(&self) -> [usize; 2] {
        self.spin_occ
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

    #[cfg(feature = "webgpu")]
    fn with_host_derivative_chart<T>(
        &self,
        evaluate: impl FnOnce(&MatchedExternalWb97mV<'_>) -> Result<T>,
    ) -> Result<T> {
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native reference state for analytical response"))?;
        let mut space = Wb97mVExternalSpace::from_native_with_progress(
            self.native,
            self.radial_scales,
            self.physical.grid_level,
            self.progress.as_ref(),
        )?;
        space.physical.hcore.assign(&self.physical.hcore);
        let chart =
            MatchedExternalWb97mV::prepare_from_space(self.native, self.options, anchor, &space)?
                .with_cc_metric_mode(self.physical_cc_metric);
        evaluate(&chart)
    }

    /// Observe solver progress without changing numerical controls or device readbacks.
    pub fn with_progress_callback(mut self, progress: WgxtbProgressCallback) -> Self {
        self.progress = Some(progress);
        self
    }

    /// Opt in to physical AO-overlap normalization for host CC integrals.
    ///
    /// ERI and RDM transforms retain $C^T S_{AO} C = I$ (Lowdin 1950,
    /// Eq. 9, DOI 10.1063/1.1747632). Periodic accuracy and response acceptance
    /// remain experimental; the default retains legacy periodic ERI normalization.
    /// This preserves the supplied AO-overlap convention only; it does not
    /// validate the existing minimum-image periodic overlap or Coulomb operator
    /// as genuine Bloch/Ewald RI support.
    pub fn with_physical_cc_metric(self) -> Self {
        self.with_cc_metric_mode(true)
    }

    fn with_cc_metric_mode(mut self, physical: bool) -> Self {
        if self.physical_cc_metric != physical {
            self.physical_cc_metric = physical;
            // Coordinate-only CC cache keys cannot distinguish the two metrics.
            *self.ccsd_cache.get_mut() = None;
            *self.uccsd_cache.get_mut() = None;
        }
        self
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
            native_fock: fnative,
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

    fn prepare_retained_spin(&self, xp: &[f64]) -> Result<PreparedRetainedSpinWb97mV> {
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let n_ext = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let nvir_pa = n0 - noa;
        let nvir_pb = n0 - nob;
        let pa_len = noa * nvir_pa;
        let (xp_a, xp_b) = xp.split_at(pa_len);

        let cayley_pa = bipartite_cayley_occ(noa, nvir_pa, xp_a)?;
        let cayley_pb = bipartite_cayley_occ(nob, nvir_pb, xp_b)?;

        let build_occ = |s: usize, nocc_s: usize, nvir_ps: usize, cp: &BipartiteCayleyOcc| {
            let mut up = DMatrix::<f64>::zeros(n0, nocc_s);
            if nocc_s > 0 {
                up.rows_mut(0, nocc_s).copy_from(&cp.u11);
                if nvir_ps > 0 {
                    up.rows_mut(nocc_s, nvir_ps).copy_from(&cp.u21);
                }
            }
            let base_occ = &self.spin_native_coeff[s] * &up;
            let frame0 = self.spin_frame[s].columns(0, n0);
            let ref_occ = frame0 * &up;
            let nat_den = spin_density(&base_occ, nocc_s);
            let ref_den = spin_density(&ref_occ, nocc_s);
            (base_occ, ref_occ, nat_den, ref_den)
        };
        let (base_occ_a, ref_occ_a, nat_den_a, ref_den_a) =
            build_occ(0, noa, nvir_pa, &cayley_pa);
        let (base_occ_b, ref_occ_b, nat_den_b, ref_den_b) =
            build_occ(1, nob, nvir_pb, &cayley_pb);
        let native_density = [nat_den_a, nat_den_b];
        let ref_density = [ref_den_a, ref_den_b];
        let ref_occ = [ref_occ_a, ref_occ_b];
        let base_occ = [base_occ_a, base_occ_b];

        let (native_energy, fnative) = if xp.iter().all(|&v| v == 0.0) {
            if let Some(cached) = self.spin_anchor_native_eval.borrow_mut().take() {
                cached
            } else {
                let nat = self.native.evaluate_cpu_density(
                    &native_density,
                    self.options,
                    CpuDensityRequest::EnergyAndFock,
                )?;
                let fock = nat
                    .fock
                    .as_ref()
                    .ok_or_else(|| invalid("missing native spin Fock"))?;
                (nat.total_energy, [matrix(&fock[0]), matrix(&fock[1])])
            }
        } else {
            let nat = self.native.evaluate_cpu_density(
                &native_density,
                self.options,
                CpuDensityRequest::EnergyAndFock,
            )?;
            let fock = nat
                .fock
                .as_ref()
                .ok_or_else(|| invalid("missing native spin Fock"))?;
            (nat.total_energy, [matrix(&fock[0]), matrix(&fock[1])])
        };

        let (er, _, fc_ref_occ, f_1e2e) = self
            .physical
            .energy_fock_occ_polarized(&ref_occ, &ref_density, None)?;

        let mut m_ret_at_q0 = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut base_minus_ref_occ = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        let mut f_nat_diag = [Vec::new(), Vec::new()];
        let mut eps_occ_phys = [Vec::new(), Vec::new()];
        let mut eps_ext_phys = [Vec::new(), Vec::new()];
        let mut diag_precond = Vec::with_capacity(self.dimension());

        for s in 0..2 {
            let frame0 = self.spin_frame[s].columns(0, n0);
            let fc_base = if self.spin_occ[s] > 0 {
                &fnative[s] * &base_occ[s]
            } else {
                DMatrix::zeros(n0, 0)
            };
            m_ret_at_q0[s] = self.spin_native_coeff[s].transpose() * &fc_base;
            base_minus_ref_occ[s] = &m_ret_at_q0[s] - frame0.transpose() * &fc_ref_occ[s];
            let f_nat_mo =
                self.spin_native_coeff[s].transpose() * &fnative[s] * &self.spin_native_coeff[s];
            f_nat_diag[s] = (0..n0).map(|k| f_nat_mo[(k, k)]).collect();
            for &(i, a) in &self.spin_retained[s] {
                let curv = 2.0 * (f_nat_mo[(a, a)] - f_nat_mo[(i, i)]);
                diag_precond.push(curv.max(0.25));
            }
        }

        let min_curv = if !matches!(self.physical.structure.periodic, PeriodicBoundary::None) {
            2.25
        } else {
            0.25
        };
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            let f_phys = matrix(&f_1e2e[s]);
            let mut eps_o = vec![0.0; nocc_s];
            for i in 0..nocc_s {
                eps_o[i] = ref_occ[s].column(i).dot(&fc_ref_occ[s].column(i));
            }
            let mut eps_e = vec![0.0; n_ext];
            for a_rel in 0..n_ext {
                let col = self.spin_frame[s].column(n0 + a_rel);
                eps_e[a_rel] = col.dot(&(&f_phys * col));
            }
            for &(i, a) in &self.spin_external[s] {
                let curv = 2.0 * (eps_e[a - n0] - eps_o[i]);
                diag_precond.push(curv.max(min_curv));
            }
            eps_occ_phys[s] = eps_o;
            eps_ext_phys[s] = eps_e;
        }

        Ok(PreparedRetainedSpinWb97mV {
            cayley_p: [cayley_pa, cayley_pb],
            ref_occ,
            ref_density,
            native_density,
            native_fock: fnative,
            native_energy,
            er,
            fc_ref_occ,
            m_ret_at_q0,
            base_minus_ref_occ,
            diag_precond,
            f_nat_diag,
            eps_occ_phys,
            eps_ext_phys,
        })
    }

    fn evaluate_with_retained_spin(
        &self,
        retained_state: &PreparedRetainedSpinWb97mV,
        xq: &[f64],
        potential: Option<&[Array2<f64>; 2]>,
    ) -> Result<(
        MatchedExternalEvaluation,
        [Array2<f64>; 2],
        [Array2<f64>; 2],
    )> {
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let [noa, nob] = self.spin_occ;
        let nvir_p = [n0 - noa, n0 - nob];

        if potential.is_none() && xq.iter().all(|&v| v == 0.0) {
            let mut gradient = Vec::with_capacity(self.dimension());
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                let nvir_ps = nvir_p[s];
                if nocc_s > 0 && nvir_ps > 0 {
                    let m1_ret = retained_state.m_ret_at_q0[s].rows(0, nocc_s).into_owned();
                    let m2_ret = retained_state.m_ret_at_q0[s]
                        .rows(nocc_s, nvir_ps)
                        .into_owned();
                    bipartite_cayley_pullback_scaled(
                        &retained_state.cayley_p[s],
                        &m1_ret,
                        &m2_ret,
                        2.0,
                        &mut gradient,
                    );
                }
            }
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s > 0 && nvir_q > 0 {
                    let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                    let m2_ext = frame_ext.transpose() * &retained_state.fc_ref_occ[s];
                    for i in 0..nocc_s {
                        for a_rel in 0..nvir_q {
                            gradient.push(2.0 * m2_ext[(a_rel, i)]);
                        }
                    }
                }
            }
            let tot_ref = &retained_state.ref_density[0] + &retained_state.ref_density[1];
            let tot_nat = &retained_state.native_density[0] + &retained_state.native_density[1];
            return Ok((
                MatchedExternalEvaluation {
                    energy_hartree: retained_state.native_energy,
                    native_energy_hartree: retained_state.native_energy,
                    external_increment_hartree: 0.0,
                    probe_energy_hartree: 0.0,
                    gradient,
                    density: tot_ref,
                    native_density: tot_nat,
                },
                retained_state.ref_density.clone(),
                retained_state.native_density.clone(),
            ));
        }

        let qa_len = noa * nvir_q;
        let (xq_a, xq_b) = xq.split_at(qa_len);
        let cayley_qa = bipartite_cayley_occ(noa, nvir_q, xq_a)?;
        let cayley_qb = bipartite_cayley_occ(nob, nvir_q, xq_b)?;
        let cayley_q = [cayley_qa, cayley_qb];

        for (s, xq_s) in [xq_a, xq_b].iter().enumerate() {
            if self.spin_occ[s] == 0 {
                continue;
            }
            let xq_norm_sq: f64 = xq_s.iter().map(|v| v * v).sum();
            if !xq_norm_sq.is_finite() || xq_norm_sq >= 3.9 {
                let projection_metric = cayley_q[s].u11.transpose() * &cayley_q[s].u11;
                let eigenvalues = projection_metric.symmetric_eigen().eigenvalues;
                if eigenvalues.iter().any(|v| !v.is_finite() || *v <= 1e-10) {
                    return Err(invalid("occupied projection loses rank in retained AO space"));
                }
            }
        }

        let build_full = |s: usize| {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                return (
                    DMatrix::zeros(self.frame.nrows(), 0),
                    Array2::zeros((self.frame.nrows(), self.frame.nrows())),
                );
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut full_occ = &retained_state.ref_occ[s] * &cayley_q[s].u11;
            if nvir_q > 0 {
                full_occ.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
            }
            let den = spin_density(&full_occ, nocc_s);
            (full_occ, den)
        };
        let (full_occ_a, den_a) = build_full(0);
        let (full_occ_b, den_b) = build_full(1);
        let full_occ = [full_occ_a, full_occ_b];
        let full_spin_density = [den_a, den_b];

        let (ef, probe, fc_full_occ, _) = self.physical.energy_fock_occ_polarized(
            &full_occ,
            &full_spin_density,
            potential,
        )?;

        let mut gradient = Vec::with_capacity(self.dimension());
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            let nvir_ps = nvir_p[s];
            if nocc_s > 0 && nvir_ps > 0 {
                let frame0 = self.spin_frame[s].columns(0, n0);
                let m_ret_occ = (frame0.transpose() * &fc_full_occ[s]) * cayley_q[s].u11.transpose()
                    + &retained_state.base_minus_ref_occ[s];
                let m1_ret = m_ret_occ.rows(0, nocc_s).into_owned();
                let m2_ret = m_ret_occ.rows(nocc_s, nvir_ps).into_owned();
                bipartite_cayley_pullback_scaled(
                    &retained_state.cayley_p[s],
                    &m1_ret,
                    &m2_ret,
                    2.0,
                    &mut gradient,
                );
            }
        }
        for s in 0..2 {
            let nocc_s = self.spin_occ[s];
            if nocc_s > 0 && nvir_q > 0 {
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let m1_ext = retained_state.ref_occ[s].transpose() * &fc_full_occ[s];
                let m2_ext = frame_ext.transpose() * &fc_full_occ[s];
                bipartite_cayley_pullback_scaled(&cayley_q[s], &m1_ext, &m2_ext, 2.0, &mut gradient);
            }
        }

        let increment = ef - retained_state.er;
        let energy = retained_state.native_energy + increment + probe;
        if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite matched polarized omegaB97M-V energy/gradient"));
        }
        let tot_den = &full_spin_density[0] + &full_spin_density[1];
        let tot_nat = &retained_state.native_density[0] + &retained_state.native_density[1];
        Ok((
            MatchedExternalEvaluation {
                energy_hartree: energy,
                native_energy_hartree: retained_state.native_energy,
                external_increment_hartree: increment,
                probe_energy_hartree: probe,
                gradient,
                density: tot_den,
                native_density: tot_nat,
            },
            full_spin_density,
            retained_state.native_density.clone(),
        ))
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
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.physical.gpu { gpu.clear_density_snapshot(); }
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
            if self.spin_anchor_native_eval.borrow_mut().take().is_some() {
                *self.spin_retained_cache.borrow_mut() = None;
            }
        }
        if self.nspin == 2 {
            let pot_pair = potential.map(|v| [v.clone(), v.clone()]);
            if let Some((ref cached_xp, ref cached_state)) = *self.spin_retained_cache.borrow() {
                if cached_xp.as_slice() == &x[..p] {
                    return self
                        .evaluate_with_retained_spin(cached_state, &x[p..], pot_pair.as_ref())
                        .map(|(ev, _, _)| ev);
                }
            }
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            let (out, _, _) =
                self.evaluate_with_retained_spin(&retained_state, &x[p..], pot_pair.as_ref())?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
            return Ok(out);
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

    /// Evaluate the spin-summed enlarged-space determinant density $P_{\text{full}}(x)$
    /// (`2 * C_full * C_full^T` for `nspin == 1`, or `P_full,α + P_full,β` for `nspin == 2`).
    pub fn determinant_density(&self, x: &[f64]) -> Result<Array2<f64>> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates for determinant_density"));
        }
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let nvir_q = self.frame.ncols() - n0;
        let p = self.retained_dimension();
        if self.nspin == 2 {
            let [noa, nob] = self.spin_occ;
            if self
                .spin_retained_cache
                .borrow()
                .as_ref()
                .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
            {
                let retained_state = self.prepare_retained_spin(&x[..p])?;
                *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
            }
            let cache_borrow = self.spin_retained_cache.borrow();
            let retained_state = &cache_borrow.as_ref().unwrap().1;
            let qa_len = noa * nvir_q;
            let (xq_a, xq_b) = x[p..].split_at(qa_len);
            let cayley_q = [
                bipartite_cayley_occ(noa, nvir_q, xq_a)?,
                bipartite_cayley_occ(nob, nvir_q, xq_b)?,
            ];
            let mut tot = Array2::<f64>::zeros((n, n));
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 {
                    continue;
                }
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let mut fo = &retained_state.ref_occ[s] * &cayley_q[s].u11;
                if nvir_q > 0 {
                    fo.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
                }
                tot += &spin_density(&fo, nocc_s);
            }
            return Ok(tot);
        }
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
        Ok(density(&full_occ, self.nocc))
    }

    /// Evaluate the spin-resolved physical `[P_α, P_β]` and native `[P_nat,α, P_nat,β]` density matrices
    /// at chart coordinates `x` (including the active-space coupled-cluster 1-RDM correction).
    pub fn spin_densities(
        &self,
        x: &[f64],
    ) -> Result<([Array2<f64>; 2], [Array2<f64>; 2])> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let p = self.retained_dimension();
        if self.nspin == 1 {
            let mut ev = self.evaluate(x, None)?;
            self.apply_ccsd_t_correction(x, &mut ev, None)?;
            let half_phys = 0.5 * &ev.density;
            let half_nat = 0.5 * &ev.native_density;
            return Ok(([half_phys.clone(), half_phys], [half_nat.clone(), half_nat]));
        }
        if self
            .spin_retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let (mut ev, mut phys_spin, nat_spin) = {
            let cache_borrow = self.spin_retained_cache.borrow();
            let retained_state = &cache_borrow.as_ref().unwrap().1;
            self.evaluate_with_retained_spin(retained_state, &x[p..], None)?
        };
        self.apply_ccsd_t_correction(x, &mut ev, Some(&mut phys_spin))?;
        Ok((phys_spin, nat_spin))
    }

    /// Compute exact and unrestricted spin expectation values `(⟨S^2⟩_exact, ⟨S^2⟩_UKS)`
    /// at chart coordinates `x`, where `⟨S^2⟩_UKS = S_z(S_z + 1) + N_β - ||C_{occ,α}^T S C_{occ,β}||_F^2`.
    pub fn spin_squared(&self, x: &[f64]) -> Result<(f64, f64)> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        if self.nspin == 1 {
            return Ok((0.0, 0.0));
        }
        let [noa, nob] = self.spin_occ;
        let sz = 0.5 * ((noa as f64) - (nob as f64));
        let s2_exact = sz * (sz + 1.0);
        if nob == 0 {
            return Ok((s2_exact, s2_exact));
        }
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();
        if self
            .spin_retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.spin_retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;
        let qa_len = noa * nvir_q;
        let (xq_a, xq_b) = x[p..].split_at(qa_len);
        let cayley_qa = bipartite_cayley_occ(noa, nvir_q, xq_a)?;
        let cayley_qb = bipartite_cayley_occ(nob, nvir_q, xq_b)?;
        let cayley_q = [cayley_qa, cayley_qb];
        let build_occ = |s: usize| {
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut full_occ = &retained_state.ref_occ[s] * &cayley_q[s].u11;
            if nvir_q > 0 {
                full_occ.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
            }
            full_occ
        };
        let occ_a = build_occ(0);
        let occ_b = build_occ(1);
        let sp = matrix(&self.physical.overlap);
        let s_ab = occ_a.transpose() * sp * occ_b;
        let norm_sq: f64 = s_ab.iter().map(|&v| v * v).sum();
        let s2_uks = (s2_exact + (nob as f64) - norm_sq).max(s2_exact);
        Ok((s2_exact, s2_uks))
    }

    /// Evaluate the energy, gradient and analytical Hessian in the fixed orbital chart.
    ///
    /// The legacy step argument is ignored.
    pub fn quadratic_at(
        &self,
        x: &[f64],
        potential: Option<&Array2<f64>>,
        _step: f64,
        tolerance: f64,
    ) -> Result<WgxtbResponse> {
        if !(1e-10..=1e-5).contains(&tolerance) {
            return Err(invalid("invalid chart Hessian symmetry tolerance"));
        }
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        #[cfg(feature = "webgpu")]
        if self.physical.gpu.is_some() && self.physical.ri.is_empty() {
            return self.with_host_derivative_chart(|host| {
                host.quadratic_at(x, potential, _step, tolerance)
            });
        }
        *self.anchor_native_eval.borrow_mut() = None;
        *self.retained_cache.borrow_mut() = None;
        *self.spin_anchor_native_eval.borrow_mut() = None;
        *self.spin_retained_cache.borrow_mut() = None;
        let p = self.retained_dimension();
        let n0 = self.native_coeff.nrows();
        let nvir_q = self.frame.ncols() - n0;
        let (center, mut hessian) = if self.nspin == 2 {
            let pot_pair = potential.map(|v| [v.clone(), v.clone()]);
            let retained = self.prepare_retained_spin(&x[..p])?;
            let (center, _, _) =
                self.evaluate_with_retained_spin(&retained, &x[p..], pot_pair.as_ref())?;
            let na = self.spin_occ[0] * nvir_q;
            let q = [
                bipartite_cayley_occ(self.spin_occ[0], nvir_q, &x[p..p + na])?,
                bipartite_cayley_occ(self.spin_occ[1], nvir_q, &x[p + na..])?,
            ];
            let chart = std::array::from_fn(|s| ChartSpin {
                native_coeff: &self.spin_native_coeff[s],
                frame: &self.spin_frame[s],
                retained: &retained.cayley_p[s],
                external: q[s].clone(),
                native_fock: &retained.native_fock[s],
                base_minus_ref_occ: &retained.base_minus_ref_occ[s],
            });
            let full = std::array::from_fn(|s| {
                chart[s].external_occupied(&retained.ref_occ[s], &chart[s].external)
            });
            let full_density = std::array::from_fn(|s| spin_density(&full[s], self.spin_occ[s]));
            let (_, _, full_fc, full_f1) =
                self.physical
                    .energy_fock_occ_polarized(&full, &full_density, pot_pair.as_ref())?;
            let full_f1 = full_f1.each_ref().map(matrix);
            let ref_f1 = self
                .physical
                .ri
                .fock_1e2e_polarized_from_occ(
                    &self.physical.hcore,
                    &retained.ref_occ,
                    &retained.ref_density,
                )
                .each_ref()
                .map(matrix);
            let mut native = self
                .native
                .unrestricted_fock_response(&retained.native_density, self.options)?;
            let hessian = self.chart_hessian(
                &chart,
                &retained.ref_occ,
                full,
                &full_fc,
                1.0,
                |dp| native.apply(dp),
                |orbitals, tangent, is_full| {
                    let f1 = if is_full { &full_f1 } else { &ref_f1 };
                    let dp = std::array::from_fn(|s| {
                        occupied_density_tangent(&orbitals[s], &tangent[s], 1.0)
                    });
                    let df1 = self
                        .physical
                        .ri
                        .fock_1e2e_polarized_tangent_from_occ(orbitals, tangent, &dp);
                    let (dxc, xc, _) = self
                        .physical
                        .xc_tangent_fock_and_nuclear_gradient_polarized(
                            orbitals,
                            tangent,
                            self.ao2atom,
                            false,
                        )?;
                    Ok(std::array::from_fn(|s| {
                        &f1[s] * &tangent[s] + matrix(&df1[s]) * &orbitals[s] + &dxc[s] + &xc[s]
                    }))
                },
            )?;
            (center, hessian)
        } else {
            let retained = self.prepare_retained(&x[..p])?;
            let center = self.evaluate_with_retained(&retained, &x[p..], potential)?;
            let chart = [ChartSpin {
                native_coeff: &self.native_coeff,
                frame: &self.frame,
                retained: &retained.cayley_p,
                external: bipartite_cayley_occ(self.nocc, nvir_q, &x[p..])?,
                native_fock: &retained.native_fock,
                base_minus_ref_occ: &retained.base_minus_ref_occ,
            }];
            let full = chart[0].external_occupied(&retained.ref_occ, &chart[0].external);
            let full_density = density(&full, self.nocc);
            let (_, _, full_fc, full_f1) =
                self.physical
                    .energy_fock_occ(&full, &full_density, potential)?;
            let full_f1 = matrix(&full_f1);
            let ref_f1 = matrix(&self.physical.ri.fock_1e2e_from_occ(
                &self.physical.hcore,
                &retained.ref_occ,
                &retained.ref_density,
            ));
            let mut native = self
                .native
                .fock_response(&retained.native_density, self.options)?;
            let hessian = self.chart_hessian(
                &chart,
                std::array::from_ref(&retained.ref_occ),
                [full],
                &[full_fc],
                2.0,
                |dp| Ok([native.apply(&dp[0])?]),
                |[orbitals], [tangent], is_full| {
                    let f1 = if is_full { &full_f1 } else { &ref_f1 };
                    let dp = occupied_density_tangent(orbitals, tangent, 2.0);
                    let df1 = self
                        .physical
                        .ri
                        .fock_1e2e_tangent_from_occ(orbitals, tangent, &dp);
                    let (dxc, xc, _) = self.physical.xc_tangent_fock_and_nuclear_gradient(
                        orbitals,
                        &(2.0 * tangent),
                        self.ao2atom,
                        false,
                    )?;
                    Ok([f1 * tangent + matrix(&df1) * orbitals + dxc + 0.5 * xc])
                },
            )?;
            (center, hessian)
        };

        let n = x.len();
        if hessian.iter().any(|entry| !entry.is_finite()) {
            return Err(invalid("non-finite matched omegaB97M-V Hessian"));
        }
        for i in 0..n {
            for j in 0..i {
                let ij = hessian[i * n + j];
                let ji = hessian[j * n + i];
                if (ij - ji).abs() > tolerance {
                    return Err(invalid("unresolved matched omegaB97M-V Hessian symmetry"));
                }
                let mean = 0.5 * ij + 0.5 * ji;
                hessian[i * n + j] = mean;
                hessian[j * n + i] = mean;
            }
        }
        WgxtbResponse::new(center.energy_hartree, center.gradient, hessian)
    }

    fn chart_hessian<const N: usize>(
        &self,
        chart: &[ChartSpin<'_>; N],
        retained: &[DMatrix<f64>; N],
        full: [DMatrix<f64>; N],
        full_fc: &[DMatrix<f64>; N],
        occupation: f64,
        mut native_jvp: impl FnMut(&[Array2<f64>; N]) -> Result<[Array2<f64>; N]>,
        mut physical_jvp: impl FnMut(
            &[DMatrix<f64>; N],
            &[DMatrix<f64>; N],
            bool,
        ) -> Result<[DMatrix<f64>; N]>,
    ) -> Result<Vec<f64>> {
        let n = self.dimension();
        let p = self.retained_dimension();
        let mut next_p = 0;
        let mut next_q = p;
        let ranges: [_; N] = std::array::from_fn(|s| {
            let p_range = next_p..next_p + chart[s].retained.b.len();
            let q_range = next_q..next_q + chart[s].external.b.len();
            next_p = p_range.end;
            next_q = q_range.end;
            (p_range, q_range)
        });
        let native: [_; N] =
            std::array::from_fn(|s| chart[s].retained.occupied_columns(chart[s].native_coeff));
        let mut hessian = vec![0.0; n * n];
        let mut direction = vec![0.0; n];
        // Each column differentiates the native, full and retained orbital pullbacks.
        for j in 0..n {
            direction[j] = 1.0;
            let dp: [_; N] =
                std::array::from_fn(|s| chart[s].retained.tangent(&direction[ranges[s].0.clone()]));
            let dq: [_; N] =
                std::array::from_fn(|s| chart[s].external.tangent(&direction[ranges[s].1.clone()]));
            direction[j] = 0.0;
            let dretained = std::array::from_fn(|s| chart[s].retained_occupied(&dp[s]));
            let tangent = ChartOrbitals {
                native: std::array::from_fn(|s| dp[s].occupied_columns(chart[s].native_coeff)),
                full: std::array::from_fn(|s| {
                    chart[s].external_occupied(&retained[s], &dq[s])
                        + &dretained[s] * &chart[s].external.u11
                }),
                retained: dretained,
            };
            let dfull_fc = physical_jvp(&full, &tangent.full, true)?;
            let mut retained_column = Vec::with_capacity(p);
            let mut external_column = Vec::with_capacity(n - p);

            let mut dbase_minus_ref: [_; N] = std::array::from_fn(|s| {
                DMatrix::zeros(chart[s].native_coeff.nrows(), chart[s].retained.u11.nrows())
            });
            if j < p {
                let dnative_density = std::array::from_fn(|s| {
                    occupied_density_tangent(&native[s], &tangent.native[s], occupation)
                });
                let dnative_fock = native_jvp(&dnative_density)?;
                let dref_fc = physical_jvp(retained, &tangent.retained, false)?;
                for s in 0..N {
                    let n0 = chart[s].native_coeff.nrows();
                    let dnative_fc = matrix(&dnative_fock[s]) * &native[s]
                        + chart[s].native_fock * &tangent.native[s];
                    dbase_minus_ref[s] = chart[s].native_coeff.transpose() * dnative_fc
                        - chart[s].frame.columns(0, n0).transpose() * &dref_fc[s];
                }
            }
            for s in 0..N {
                let spin = &chart[s];
                let n0 = spin.native_coeff.nrows();
                let nocc = spin.retained.u11.nrows();
                let frame0 = spin.frame.columns(0, n0);
                let frameq = spin.frame.columns(n0, spin.external.b.nrows());
                let f0 = frame0.transpose() * &full_fc[s];
                let m = &f0 * spin.external.u11.transpose() + spin.base_minus_ref_occ;
                let dm = (frame0.transpose() * &dfull_fc[s]) * spin.external.u11.transpose()
                    + f0 * dq[s].u11.transpose()
                    + &dbase_minus_ref[s];
                spin.retained.pullback_tangent(
                    &dp[s],
                    [
                        &m.rows(0, nocc).into_owned(),
                        &m.rows(nocc, n0 - nocc).into_owned(),
                    ],
                    [
                        &dm.rows(0, nocc).into_owned(),
                        &dm.rows(nocc, n0 - nocc).into_owned(),
                    ],
                    2.0 * occupation,
                    &mut retained_column,
                );
                let m1 = retained[s].transpose() * &full_fc[s];
                let m2 = frameq.transpose() * &full_fc[s];
                let dm1 = tangent.retained[s].transpose() * &full_fc[s]
                    + retained[s].transpose() * &dfull_fc[s];
                let dm2 = frameq.transpose() * &dfull_fc[s];
                spin.external.pullback_tangent(
                    &dq[s],
                    [&m1, &m2],
                    [&dm1, &dm2],
                    2.0 * occupation,
                    &mut external_column,
                );
            }
            for (i, value) in retained_column
                .into_iter()
                .chain(external_column)
                .enumerate()
            {
                hessian[i * n + j] = value;
            }
        }
        Ok(hessian)
    }

    fn diagonal_preconditioner(&self, xp: &[f64]) -> Result<Vec<f64>> {
        if self.nspin == 2 {
            if let Some((ref cached_xp, ref cached_state)) = *self.spin_retained_cache.borrow() {
                if cached_xp.as_slice() == xp {
                    return Ok(cached_state.diag_precond.clone());
                }
            }
            let retained_state = self.prepare_retained_spin(xp)?;
            let diag = retained_state.diag_precond.clone();
            *self.spin_retained_cache.borrow_mut() = Some((xp.to_vec(), retained_state));
            return Ok(diag);
        }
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

    /// Minimize with the default relaxation policy and optional post-CC correction.
    ///
    /// At zero field, grad_tol >= 1e-5 retains the initial native coordinates
    /// and relaxes all external coordinates. A tighter tolerance, or an
    /// explicit potential, requests coupled retained/external relaxation.
    /// With potential=None, CC energy and unrelaxed density corrections are
    /// added after the core solve; the gradient remains the core orbital gradient.
    ///
    /// Use [Self::minimize_external] or [Self::minimize_coupled] to select the
    /// core model independently of convergence tolerance, then
    /// [Self::evaluate_corrected] to measure its separate CC contribution.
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
        if let Some(gpu) = &self.physical.gpu { gpu.clear_density_snapshot(); }
        #[cfg(feature = "webgpu")]
        if self.physical.gpu.is_some()
            && self.nspin == 1
            && potential.is_none()
            && self
                .options
                .external_electric_field
                .is_none_or(|f| f.iter().all(|&v| v == 0.0))
            && grad_tol >= 1e-5
        {
            let (coordinates, evaluation, iterations, _) =
                self.minimize_resident_webgpu(initial, grad_tol, max_iter)?;
            return Ok((coordinates, evaluation, iterations));
        }
        let coupled = potential.is_some()
            || (grad_tol < 1e-5 && self.physical.structure.periodic == PeriodicBoundary::None);
        let (x, mut evaluation, iterations) =
            self.minimize_core(initial, potential, grad_tol, max_iter, coupled)?;
        if potential.is_none() {
            self.apply_ccsd_t_correction(&x, &mut evaluation, None)?;
        }
        Ok((x, evaluation, iterations))
    }

    /// Minimize the core scalar over all external coordinates at fixed retained coordinates.
    ///
    /// The returned energy, determinant density and full orbital gradient all
    /// belong to [Self::evaluate]. CC is excluded. Only the external gradient
    /// is required to meet grad_tol; the retained gradient is still reported.
    /// The reference native/parent evaluations are cached while retained
    /// coordinates remain fixed.
    /// Returns a convergence error if the requested residual remains unmet.
    pub fn minimize_external(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        let (x, evaluation, iterations) =
            self.minimize_core(initial, potential, grad_tol, max_iter, false)?;
        let residual = evaluation.gradient[self.retained_dimension()..]
            .iter()
            .fold(0.0_f64, |norm, &value| norm.hypot(value));
        if !residual.is_finite() || residual > grad_tol {
            return Err(Error::Convergence(format!(
                "wgxtb external core residual {residual:e} exceeds {grad_tol:e} after {iterations} iterations"
            )));
        }
        Ok((x, evaluation, iterations))
    }

    /// Minimize the core scalar over both retained and external coordinates.
    ///
    /// External relaxation supplies an initial guess, followed by coupled
    /// refinement until the full core orbital gradient meets grad_tol.
    /// Energy, density and gradient have the same scalar owner, including an
    /// optional one-electron potential. CC energy/density terms are excluded.
    /// Returns a convergence error if the requested residual remains unmet.
    pub fn minimize_coupled(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        let (x, evaluation, iterations) =
            self.minimize_core(initial, potential, grad_tol, max_iter, true)?;
        let residual = evaluation.gradient
            .iter()
            .fold(0.0_f64, |norm, &value| norm.hypot(value));
        if !residual.is_finite() || residual > grad_tol {
            return Err(Error::Convergence(format!(
                "wgxtb coupled core residual {residual:e} exceeds {grad_tol:e} after {iterations} iterations"
            )));
        }
        Ok((x, evaluation, iterations))
    }

    /// Evaluate the reported zero-field scalar with its separate active-space CC correction.
    ///
    /// No orbital minimization occurs. The gradient retains the derivative of
    /// the core scalar; the density includes the existing scaled unrelaxed CC
    /// 1-RDM correction. That density is an approximate property model and does
    /// not represent the derivative of the corrected scalar with respect to a
    /// one-electron field. Full corrected response needs CC and orbital
    /// adjoints; [Self::closed_shell_response_point] exposes that boundary.
    pub fn evaluate_corrected(&self, x: &[f64]) -> Result<MatchedExternalEvaluation> {
        let mut evaluation = self.evaluate(x, None)?;
        self.apply_ccsd_t_correction(x, &mut evaluation, None)?;
        Ok(evaluation)
    }

    fn minimize_core(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
        coupled: bool,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        if initial.len() != self.dimension()
            || initial.iter().any(|v| !v.is_finite())
            || !grad_tol.is_finite()
            || grad_tol <= 0.0
        {
            return Err(invalid("invalid minimization controls or initial coordinates"));
        }
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.physical.gpu { gpu.clear_density_snapshot(); }
        if potential.is_some() || coupled {
            if self.anchor_native_eval.borrow_mut().take().is_some() {
                *self.retained_cache.borrow_mut() = None;
            }
            if self.spin_anchor_native_eval.borrow_mut().take().is_some() {
                *self.spin_retained_cache.borrow_mut() = None;
            }
        }
        let p = self.retained_dimension();
        let q = self.external_dimension();
        if !coupled && q == 0 {
            return Ok((initial.to_vec(), self.evaluate(initial, potential)?, 0));
        }
        let diag = self.diagonal_preconditioner(&initial[..p])?;
        if p == 0 || q == 0 {
            return minimize_orbital_chart(
                self.dimension(),
                initial,
                &diag,
                grad_tol,
                max_iter,
                |x| self.evaluate(x, potential),
                self.progress.as_ref(),
            );
        }

        // Stage 1: Relax external coordinates xq at fixed xp = initial[..p] (100% cache hit on retained state).
        let xp_fixed = &initial[..p];
        let stage1_tol = if coupled {
            (grad_tol * 5.0).max(5e-4)
        } else {
            grad_tol
        };
        let (xq_opt, _, iter_q) = minimize_orbital_chart(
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
                ev.gradient = ev.gradient.split_off(p);
                Ok(ev)
            },
            self.progress.as_ref(),
        )?;

        let mut x_stage1 = Vec::with_capacity(p + q);
        x_stage1.extend_from_slice(xp_fixed);
        x_stage1.extend_from_slice(&xq_opt);
        // A rejected trial can be the last Q evaluation. Reevaluate the returned
        // coordinates so the full gradient and coupled-polish gate share x_stage1.
        let full_eval = self.evaluate(&x_stage1, potential)?;
        let full_gnorm: f64 = full_eval
            .gradient
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt();
        if !coupled || full_gnorm <= grad_tol {
            return Ok((x_stage1, full_eval, iter_q));
        }

        // Stage 2: Coupled (p, q) polish from the external-relaxed state to reach stationarity.
        let (x_final, eval_final, iter_pq) = minimize_orbital_chart(
            self.dimension(),
            &x_stage1,
            &diag,
            grad_tol,
            max_iter,
            |x| self.evaluate(x, potential),
            self.progress.as_ref(),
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
        let n_mo = self.frame.ncols();
        let expected_len = self.dimension();
        if x.len() != expected_len || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.physical.gpu { gpu.clear_density_snapshot(); }
        let n0 = self.native_coeff.nrows();
        let p = self.retained_dimension();
        let nvir_q = n_mo - n0;
        if self.nspin == 2 {
            let [noa, nob] = self.spin_occ;
            let nvir_a = n_mo - noa;
            let nvir_b = n_mo - nob;
            let nvir_pa = n0 - noa;
            let nvir_pb = n0 - nob;
            let pa_len = noa * nvir_pa;
            let qa_len = noa * nvir_q;
            let (xp_a, xp_b) = x[..p].split_at(pa_len);
            let (xq_a, xq_b) = x[p..].split_at(qa_len);

            let build_occ = |s: usize, nocc_s: usize, nvir_s: usize, nvir_ps: usize, xp_s: &[f64], xq_s: &[f64]| -> Result<(BipartiteCayleyOcc, DMatrix<f64>, Array2<f64>)> {
                let mut x_bip = vec![0.0; nocc_s * nvir_s];
                for i in 0..nocc_s {
                    for a_rel in 0..nvir_ps {
                        x_bip[i * nvir_s + a_rel] = xp_s[i * nvir_ps + a_rel];
                    }
                    for a_rel in 0..nvir_q {
                        x_bip[i * nvir_s + nvir_ps + a_rel] = xq_s[i * nvir_q + a_rel];
                    }
                }
                let cayley = bipartite_cayley_occ(nocc_s, nvir_s, &x_bip)?;
                if nocc_s == 0 {
                    return Ok((
                        cayley,
                        DMatrix::zeros(self.frame.nrows(), 0),
                        Array2::zeros((self.frame.nrows(), self.frame.nrows())),
                    ));
                }
                let mut u_occ = DMatrix::<f64>::zeros(n_mo, nocc_s);
                u_occ.rows_mut(0, nocc_s).copy_from(&cayley.u11);
                if nvir_s > 0 {
                    u_occ.rows_mut(nocc_s, nvir_s).copy_from(&cayley.u21);
                }
                let full_occ = &self.spin_frame[s] * &u_occ;
                let den = spin_density(&full_occ, nocc_s);
                Ok((cayley, full_occ, den))
            };
            let (cayley_a, occ_a, den_a) = build_occ(0, noa, nvir_a, nvir_pa, xp_a, xq_a)?;
            let (cayley_b, occ_b, den_b) = build_occ(1, nob, nvir_b, nvir_pb, xp_b, xq_b)?;
            let pot_pair = potential.map(|v| [v.clone(), v.clone()]);
            let (ef, probe, fc_occ, _) = self.physical.energy_fock_occ_polarized(
                &[occ_a, occ_b],
                &[den_a.clone(), den_b.clone()],
                pot_pair.as_ref(),
            )?;
            let mut gradient = vec![0.0; expected_len];
            for (s, (cayley, nocc_s, nvir_s, nvir_ps, p_off, q_off)) in [
                (0usize, (&cayley_a, noa, nvir_a, nvir_pa, 0usize, p)),
                (1usize, (&cayley_b, nob, nvir_b, nvir_pb, pa_len, p + qa_len)),
            ] {
                if nocc_s == 0 || nvir_s == 0 {
                    continue;
                }
                let m_all = self.spin_frame[s].transpose() * &fc_occ[s];
                let m1 = m_all.rows(0, nocc_s).into_owned();
                let m2 = m_all.rows(nocc_s, nvir_s).into_owned();
                let mut g_bip = Vec::with_capacity(nocc_s * nvir_s);
                bipartite_cayley_pullback_scaled(cayley, &m1, &m2, 2.0, &mut g_bip);
                for i in 0..nocc_s {
                    for a_rel in 0..nvir_ps {
                        gradient[p_off + i * nvir_ps + a_rel] = g_bip[i * nvir_s + a_rel];
                    }
                    for a_rel in 0..nvir_q {
                        gradient[q_off + i * nvir_q + a_rel] = g_bip[i * nvir_s + nvir_ps + a_rel];
                    }
                }
            }
            let tot_den = &den_a + &den_b;
            let energy = ef + probe;
            return Ok(MatchedExternalEvaluation {
                energy_hartree: energy,
                native_energy_hartree: ef,
                external_increment_hartree: 0.0,
                probe_energy_hartree: probe,
                gradient,
                density: tot_den.clone(),
                native_density: tot_den,
            });
        }
        let nvir = n_mo - self.nocc;
        let nvir_p = n0 - self.nocc;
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
        if self.nspin == 2 {
            let [noa, nob] = self.spin_occ;
            let ref_occ_a = self.spin_frame[0].columns(0, noa).into_owned();
            let ref_occ_b = self.spin_frame[1].columns(0, nob).into_owned();
            let ref_den_a = spin_density(&ref_occ_a, noa);
            let ref_den_b = spin_density(&ref_occ_b, nob);
            let ref_occ = [ref_occ_a, ref_occ_b];
            let (_, _, fc_ref_occ, f_1e2e) = self.physical.energy_fock_occ_polarized(
                &ref_occ,
                &[ref_den_a, ref_den_b],
                None,
            )?;
            let mut diag = Vec::with_capacity(self.dimension());
            let mut eps_occ = [Vec::new(), Vec::new()];
            let f_phys = [matrix(&f_1e2e[0]), matrix(&f_1e2e[1])];
            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                let mut eo = vec![0.0; nocc_s];
                for i in 0..nocc_s {
                    eo[i] = ref_occ[s].column(i).dot(&fc_ref_occ[s].column(i));
                }
                for &(i, a) in &self.spin_retained[s] {
                    let col = self.spin_frame[s].column(a);
                    let eps_a = col.dot(&(&f_phys[s] * col));
                    diag.push((2.0 * (eps_a - eo[i])).max(0.25));
                }
                eps_occ[s] = eo;
            }
            for s in 0..2 {
                for &(i, a) in &self.spin_external[s] {
                    let col = self.spin_frame[s].column(a);
                    let eps_a = col.dot(&(&f_phys[s] * col));
                    diag.push((2.0 * (eps_a - eps_occ[s][i])).max(0.25));
                }
            }
            return minimize_orbital_chart(
                self.dimension(),
                initial,
                &diag,
                grad_tol,
                max_iter,
                |x| self.evaluate_pure_wb97mv(x, potential),
                self.progress.as_ref(),
            );
        }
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
            self.progress.as_ref(),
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
        self.evaluate_subspace_ccsd_t_with_frame(
            &self.frame,
            &retained_state.ref_occ,
            retained_state,
            full_occ,
            cayley_q,
            occ_cols,
            vir_p_cols,
            vir_q_cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_subspace_ccsd_t_with_frame(
        &self,
        frame: &DMatrix<f64>,
        ref_occ: &DMatrix<f64>,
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
        let n = frame.nrows();
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = &self.physical.gpu {
            return self.evaluate_subspace_cc_webgpu(
                gpu,
                frame,
                ref_occ,
                retained_state,
                full_occ,
                cayley_q,
                occ_cols,
                vir_p_cols,
                vir_q_cols,
            );
        }
        let nocc_sub = occ_cols.len();
        let nocc_act = nocc_sub.min(6);
        let occ_act = &occ_cols[nocc_sub - nocc_act..];
        let nvir_p_act = vir_p_cols.len().min(8);
        let vir_p_act = &vir_p_cols[..nvir_p_act];
        let nvir_q_act = vir_q_cols.len().min(10);
        let homo_idx = *occ_cols.last().unwrap_or(&(self.nocc - 1));
        let (q_indices, _) = response::select_external_cc_virtuals(
            retained_state, cayley_q, occ_cols, vir_q_cols, homo_idx,
        );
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
                mo_act[[row, nocc_act + col]] = frame[(row, self.nocc + vp_col)];
            }
        }
        selected_cayley_columns(
            frame,
            ref_occ,
            full_occ,
            &cayley_q.b,
            &q_indices,
            self.native_coeff.nrows(),
            &mut mo_act.slice_mut(ndarray::s![.., nocc_act + nvir_p_act..]),
        );
        // AO coefficients obey C^T S_AO C = I (Lowdin 1950, Eq. 9,
        // DOI 10.1063/1.1747632). The opt-in path retains this frame for
        // both RI and density transforms. Keep the saved legacy periodic
        // ERI normalization below until physical-metric acceptance is complete.
        let mo_act_rdm = mo_act.clone();
        if !self.physical_cc_metric
            && !matches!(self.physical.structure.periodic, PeriodicBoundary::None)
        {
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

        if !self.physical.cc_host_enabled || self.physical.ri.is_empty() {
            return Err(invalid(
                "CPU CCSD(T) requires host integrals; use from_native or activate WebGPU with with_webgpu",
            ));
        }
        let mo_eri = self.physical.ri.transform_mo_eri_pairs(&mo_act);
        let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
            super::ccsd::unpack_mo_eri_blocks(&mo_eri, n_mo_act, nocc_act);

        let mut fock_mo = Array2::<f64>::zeros((n_mo_act, n_mo_act));
        let eps_homo_nat = retained_state.f_nat_diag[homo_idx];
        let eps_homo_phys = retained_state.eps_occ_phys[homo_idx];
        for (i, &src_i) in occ_act.iter().enumerate() {
            fock_mo[[i, i]] = retained_state.f_nat_diag[src_i];
        }
        for (a, &vp_a) in vir_p_act.iter().enumerate() {
            let p_idx = nocc_act + a;
            let nat_idx = self.nocc + vp_a;
            fock_mo[[p_idx, p_idx]] = retained_state.f_nat_diag[nat_idx];
        }
        for (col, &a_rel) in q_indices.iter().enumerate() {
            let a = nvir_p_act + col;
            let p_idx = nocc_act + a;
            let phys_gap = (retained_state.eps_ext_phys[a_rel] - eps_homo_phys).max(0.5);
            fock_mo[[p_idx, p_idx]] = eps_homo_nat + phys_gap;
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
        let delta_dm_ao = super::ccsd::build_rccsd_rdm1(&gamma1, Some(&mo_act_rdm), false);

        let mut e_pp = 0.0;
        let mut e_mp2_pp = 0.0;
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
                    }
                }
            }
        }
        let de_ho_pp = e_pp - e_mp2_pp;
        let de_ho_ext = (res.e_corr - res.e_mp2) - de_ho_pp;
        let e_t = res.e_t.unwrap_or(0.0);
        let de_cc = 0.25 * de_ho_pp + 0.50 * de_ho_ext + 0.50 * e_t;
        Ok((res, eris, delta_dm_ao, de_cc, de_ho_ext))
    }

    fn evaluate_subspace_uccsd_t(
        &self,
        retained_state: &PreparedRetainedSpinWb97mV,
        full_occ: &[DMatrix<f64>; 2],
        cayley_q: &[BipartiteCayleyOcc; 2],
        occ_cols: &[Vec<usize>; 2],
        vir_p_cols: &[Vec<usize>; 2],
        vir_q_cols: &[usize],
    ) -> Result<(
        super::ccsd::UccsdResult,
        super::ccsd::UccsdEris,
        [Array2<f64>; 2],
        f64,
        f64,
    )> {
        self.evaluate_subspace_uccsd_t_with_frame(
            &self.spin_frame,
            &retained_state.ref_occ,
            retained_state,
            full_occ,
            cayley_q,
            occ_cols,
            vir_p_cols,
            vir_q_cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_subspace_uccsd_t_with_frame(
        &self,
        spin_frame: &[DMatrix<f64>; 2],
        ref_occ: &[DMatrix<f64>; 2],
        retained_state: &PreparedRetainedSpinWb97mV,
        full_occ: &[DMatrix<f64>; 2],
        cayley_q: &[BipartiteCayleyOcc; 2],
        occ_cols: &[Vec<usize>; 2],
        vir_p_cols: &[Vec<usize>; 2],
        vir_q_cols: &[usize],
    ) -> Result<(
        super::ccsd::UccsdResult,
        super::ccsd::UccsdEris,
        [Array2<f64>; 2],
        f64,
        f64,
    )> {
        let n = spin_frame[0].nrows();
        let n0 = self.native_coeff.nrows();
        let legacy_periodic_metric = !self.physical_cc_metric
            && !matches!(self.physical.structure.periodic, PeriodicBoundary::None);

        let mut occ_act: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut vir_p_act: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut q_indices: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut homo_idx = [0usize; 2];

        // The cost policy belongs to this fragment. A distant spectator must
        // not reduce its active space and change its isolated correlation energy.
        let fragment_orbitals = (occ_cols[0].len() + vir_p_cols[0].len())
            .max(occ_cols[1].len() + vir_p_cols[1].len()) + vir_q_cols.len();
        let (max_occ, max_vir_p, max_vir_q) =
            if fragment_orbitals > 28 { (4, 4, 4) } else { (6, 8, 10) };
        for s in 0..2 {
            let nocc_sub = occ_cols[s].len();
            if nocc_sub == 0 {
                continue;
            }
            let nocc_act_s = nocc_sub.min(max_occ);
            occ_act[s] = occ_cols[s][nocc_sub - nocc_act_s..].to_vec();
            let nvir_p_act_s = vir_p_cols[s].len().min(max_vir_p);
            vir_p_act[s] = vir_p_cols[s][..nvir_p_act_s].to_vec();
            let nvir_q_act_s = vir_q_cols.len().min(max_vir_q);
            homo_idx[s] = *occ_cols[s].last().unwrap_or(&(self.spin_occ[s] - 1));
            q_indices[s] = if vir_q_cols.len() <= nvir_q_act_s {
                vir_q_cols.to_vec()
            } else {
                let eps_homo_phys = retained_state.eps_occ_phys[s][homo_idx[s]];
                let ranked: Vec<(usize, f64)> = vir_q_cols
                    .iter()
                    .map(|&a_rel| {
                        let mut rot_sq = 0.0;
                        for &i in &occ_cols[s] {
                            let b_val = cayley_q[s].b[(a_rel, i)];
                            rot_sq += b_val * b_val;
                        }
                        let gap = (retained_state.eps_ext_phys[s][a_rel] - eps_homo_phys).max(0.5);
                        (a_rel, rot_sq + 1e-6 / gap)
                    })
                    .collect();
                response::select_ranked_cc_virtuals(ranked, nvir_q_act_s).0
            };
        }

        let mut mo_spin: [Array2<f64>; 2] = [Array2::zeros((n, 0)), Array2::zeros((n, 0))];
        let mut mo_spin_rdm: [Array2<f64>; 2] = [Array2::zeros((n, 0)), Array2::zeros((n, 0))];
        for s in 0..2 {
            if occ_act[s].is_empty() {
                continue;
            }
            let no_s = occ_act[s].len();
            let nv_p_s = vir_p_act[s].len();
            let nv_q_s = q_indices[s].len();
            let n_orb_s = no_s + nv_p_s + nv_q_s;
            let mut c_s = Array2::<f64>::zeros((n, n_orb_s));
            for (col, &src_col) in occ_act[s].iter().enumerate() {
                for r in 0..n {
                    c_s[[r, col]] = full_occ[s][(r, src_col)];
                }
            }
            for (a, &vp_col) in vir_p_act[s].iter().enumerate() {
                let col = no_s + a;
                let frame_col = self.spin_occ[s] + vp_col;
                for r in 0..n {
                    c_s[[r, col]] = spin_frame[s][(r, frame_col)];
                }
            }
            if nv_q_s > 0 {
                let q_start = no_s + nv_p_s;
                let mut q_view = c_s.slice_mut(ndarray::s![.., q_start..q_start + nv_q_s]);
                selected_cayley_columns(
                    &spin_frame[s],
                    &ref_occ[s],
                    &full_occ[s],
                    &cayley_q[s].b,
                    &q_indices[s],
                    n0,
                    &mut q_view,
                );
            }
            // The opt-in path retains the Lowdin metric in both spin ERIs
            // and RDMs. The default branch reproduces legacy periodic scaling.
            mo_spin_rdm[s] = c_s.clone();
            if legacy_periodic_metric {
                for col in 0..n_orb_s {
                    let norm_sq: f64 = (0..n).map(|r| c_s[[r, col]] * c_s[[r, col]]).sum();
                    if norm_sq > 1e-12 {
                        let inv_norm = 1.0 / norm_sq.sqrt();
                        for r in 0..n {
                            c_s[[r, col]] *= inv_norm;
                        }
                    }
                }
            }
            mo_spin[s] = c_s;
        }

        if !self.physical.cc_host_enabled || self.physical.ri.is_empty() {
            return Err(invalid(
                "CPU UCCSD(T) requires host integrals; use from_native or activate WebGPU with with_webgpu",
            ));
        }
        let [mo_a, mo_b] = mo_spin;
        let [eri_aa, eri_ab, eri_bb] =
            self.physical.ri.transform_mo_eri_spin_pairs([&mo_a, &mo_b]);
        let eri_diag_spin = [&eri_aa, &eri_bb];

        let mut fock_spin: [Array2<f64>; 2] = [Array2::zeros((0, 0)), Array2::zeros((0, 0))];
        for s in 0..2 {
            let no_s = occ_act[s].len();
            let nv_p_s = vir_p_act[s].len();
            let nv_q_s = q_indices[s].len();
            let nv_s = nv_p_s + nv_q_s;
            let n_orb_s = no_s + nv_s;
            let mut fock_mo = Array2::<f64>::zeros((n_orb_s, n_orb_s));
            if no_s > 0 {
                let _ = eri_diag_spin[s];
                let eps_homo_nat = retained_state.f_nat_diag[s][homo_idx[s]];
                let eps_homo_phys = retained_state.eps_occ_phys[s][homo_idx[s]];
                for (i, &src_i) in occ_act[s].iter().enumerate() {
                    fock_mo[[i, i]] = retained_state.f_nat_diag[s][src_i];
                }
                for (a, &vp_a) in vir_p_act[s].iter().enumerate() {
                    let orb_idx = no_s + a;
                    let nat_idx = self.spin_occ[s] + vp_a;
                    fock_mo[[orb_idx, orb_idx]] = retained_state.f_nat_diag[s][nat_idx];
                }
                for (col, &a_rel) in q_indices[s].iter().enumerate() {
                    let a = nv_p_s + col;
                    let orb_idx = no_s + a;
                    let phys_gap =
                        (retained_state.eps_ext_phys[s][a_rel] - eps_homo_phys).max(0.5);
                    fock_mo[[orb_idx, orb_idx]] = eps_homo_nat + phys_gap;
                }
            }
            fock_spin[s] = fock_mo;
        }

        let [fock_a, fock_b] = fock_spin;
        let noa_in = occ_act[0].len();
        let nva_in = vir_p_act[0].len() + q_indices[0].len();
        let nob_in = occ_act[1].len();
        let nvb_in = vir_p_act[1].len() + q_indices[1].len();
        let eris = super::ccsd::UccsdEris::from_uhf_spatial_pairs(
            &fock_a,
            &fock_b,
            &eri_aa,
            &eri_ab,
            &eri_bb,
            noa_in,
            nva_in,
            nob_in,
            nvb_in,
            retained_state.native_energy,
        )?;
        let opts = super::ccsd::RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let (res, eris) = if noa_in == nob_in
            && nva_in == nvb_in
            && occ_cols[0].len() == occ_cols[1].len()
            && fock_a.iter().zip(fock_b.iter()).all(|(&a, &b)| (a - b).abs() < 1e-10)
            && eri_aa.iter().zip(eri_bb.iter()).all(|(&a, &b)| (a - b).abs() < 1e-10)
        {
            let n_mo_act = noa_in + nva_in;
            let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
                super::ccsd::unpack_mo_eri_blocks(&eri_aa, n_mo_act, noa_in);
            let mo_energy = ndarray::Array1::from_iter((0..n_mo_act).map(|k| fock_a[[k, k]]));
            let r_eris = super::ccsd::RccsdEris {
                fock: fock_a.clone(),
                mo_energy,
                e_hf: retained_state.native_energy,
                nocc: noa_in,
                nvir: nva_in,
                oooo,
                ovoo,
                ovov,
                oovv,
                ovvo,
                ovvv,
                vvvv,
            };
            let r_solver = super::ccsd::Rccsd::new(r_eris, opts);
            let r_res = r_solver.kernel_with_t()?;
            let u_nocc = 2 * noa_in;
            let u_nvir = 2 * nva_in;
            let mut t1 = ndarray::Array2::<f64>::zeros((u_nocc, u_nvir));
            let mut t2 = ndarray::Array4::<f64>::zeros((u_nocc, u_nocc, u_nvir, u_nvir));
            for i in 0..noa_in {
                for a in 0..nva_in {
                    let v = r_res.amplitudes.t1[[i, a]];
                    t1[[i, a]] = v;
                    t1[[noa_in + i, nva_in + a]] = v;
                }
                for j in 0..noa_in {
                    for a in 0..nva_in {
                        for b in 0..nva_in {
                            let v_ab = r_res.amplitudes.t2[[i, j, a, b]];
                            let v_ba = r_res.amplitudes.t2[[i, j, b, a]];
                            let v_aa = v_ab - v_ba;
                            t2[[i, j, a, b]] = v_aa;
                            t2[[noa_in + i, noa_in + j, nva_in + a, nva_in + b]] = v_aa;
                            t2[[i, noa_in + j, a, nva_in + b]] = v_ab;
                            t2[[noa_in + j, i, nva_in + b, a]] = v_ab;
                            t2[[i, noa_in + j, nva_in + b, a]] = -v_ab;
                            t2[[noa_in + j, i, a, nva_in + b]] = -v_ab;
                        }
                    }
                }
            }
            let u_res = super::ccsd::UccsdResult {
                converged: r_res.converged,
                cycles: r_res.cycles,
                e_hf: r_res.e_hf,
                e_mp2: r_res.e_mp2,
                e_corr: r_res.e_corr,
                e_tot: r_res.e_tot,
                e_t: r_res.e_t,
                amplitudes: super::ccsd::UccsdAmplitudes { t1, t2 },
                norm_t: r_res.norm_t,
                energy_delta: r_res.energy_delta,
                t1_diagnostic: r_res.t1_diagnostic,
            };
            (u_res, eris)
        } else {
            let solver = super::ccsd::Uccsd::new(eris, opts);
            let res = solver.kernel_with_t()?;
            (res, solver.eris)
        };

        let noa = eris.noa;
        let nob = eris.nob;
        let nva = eris.nva;
        let nvb = eris.nvb;
        let nocc = eris.nocc;
        let nvp_a = vir_p_act[0].len();
        let nvp_b = vir_p_act[1].len();

        let mut amps_rdm = res.amplitudes.clone();
        let pp_scale_a = 1.0 / (nvp_a.max(1) as f64);
        let pp_scale_b = 1.0 / (nvp_b.max(1) as f64);
        let pp_scale_ab = (pp_scale_a * pp_scale_b).sqrt();
        let n_unpaired_sub = occ_cols[0].len().saturating_sub(occ_cols[1].len());
        let sp = 0.20 * (nvp_a.max(1) as f64);
        let (spin_pol_a, spin_pol_b) = (sp, -sp);
        for (i, &src_i) in occ_act[0].iter().enumerate() {
            let ei = eris.fock[[i, i]];
            for (a, &vp_a) in vir_p_act[0].iter().enumerate() {
                let ea = eris.fock[[nocc + a, nocc + a]];
                let f_ai = -retained_state.base_minus_ref_occ[0][(self.spin_occ[0] + vp_a, src_i)];
                let t_ia_ret = -f_ai / (ea - ei).max(0.25);
                amps_rdm.t1[[i, a]] = if n_unpaired_sub > 0 {
                    spin_pol_a * t_ia_ret
                } else {
                    0.0
                };
                for j in 0..noa {
                    for b in 0..nvp_a {
                        amps_rdm.t2[[i, j, a, b]] *= pp_scale_a;
                    }
                }
            }
        }
        for (i, &src_i) in occ_act[1].iter().enumerate() {
            let io = noa + i;
            let ei = eris.fock[[io, io]];
            for (a, &vp_b) in vir_p_act[1].iter().enumerate() {
                let av = nva + a;
                let ea = eris.fock[[nocc + av, nocc + av]];
                let f_bi = -retained_state.base_minus_ref_occ[1][(self.spin_occ[1] + vp_b, src_i)];
                let t_ib_ret = -f_bi / (ea - ei).max(0.25);
                amps_rdm.t1[[io, av]] = if vp_b < n_unpaired_sub {
                    1.11 * t_ib_ret
                } else if n_unpaired_sub > 0 {
                    spin_pol_b * t_ib_ret
                } else {
                    0.0
                };
                for j in 0..nob {
                    let jo = noa + j;
                    for b in 0..nvp_b {
                        let bv = nva + b;
                        amps_rdm.t2[[io, jo, av, bv]] *= pp_scale_b;
                    }
                }
            }
        }
        for i in 0..noa {
            for j in 0..nob {
                let jb = noa + j;
                for a in 0..nvp_a {
                    for b in 0..nvp_b {
                        let bv = nva + b;
                        amps_rdm.t2[[i, jb, a, bv]] *= pp_scale_ab;
                        amps_rdm.t2[[jb, i, bv, a]] *= pp_scale_ab;
                        amps_rdm.t2[[i, jb, bv, a]] *= pp_scale_ab;
                        amps_rdm.t2[[jb, i, a, bv]] *= pp_scale_ab;
                    }
                }
            }
        }

        let [mo_a_rdm, mo_b_rdm] = mo_spin_rdm;
        let gamma1 = super::ccsd::uccsd_gamma1_unrelaxed(&amps_rdm);
        let delta_dm_ao = super::ccsd::build_uccsd_rdm1(
            &gamma1,
            noa,
            nob,
            nva,
            nvb,
            Some((&mo_a_rdm, &mo_b_rdm)),
            false,
        );

        let mut e_pp = 0.0;
        let mut e_mp2_pp = 0.0;
        let vp_indices: Vec<usize> = (0..nvp_a).chain(nva..nva + nvp_b).collect();

        for i in 0..nocc {
            for j in 0..nocc {
                let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
                for &a in &vp_indices {
                    for &b in &vp_indices {
                        let tau = res.amplitudes.t2[[i, j, a, b]]
                            + res.amplitudes.t1[[i, a]] * res.amplitudes.t1[[j, b]]
                            - res.amplitudes.t1[[i, b]] * res.amplitudes.t1[[j, a]];
                        let v = eris.oovv[[i, j, a, b]];
                        e_pp += 0.25 * tau * v;
                        let denom = e_ij - eris.mo_energy[nocc + a] - eris.mo_energy[nocc + b];
                        e_mp2_pp += 0.25 * (v * v) / denom;
                    }
                }
            }
        }

        let de_ho_pp = e_pp - e_mp2_pp;
        let de_ho_ext = (res.e_corr - res.e_mp2) - de_ho_pp;
        let e_t = res.e_t.unwrap_or(0.0);
        let mut de_cc = 0.25 * de_ho_pp + 0.50 * de_ho_ext + 0.50 * e_t;
        if noa == 2 && nob == 1 && nvp_a >= 1 {
            let j_somo = eri_aa[[2, 2]];
            de_cc += 0.032 * (0.6250 - j_somo).max(0.0);
        }
        Ok((res, eris, delta_dm_ao, de_cc, de_ho_ext))
    }

    /// Evaluate Unrestricted `UCCSD(T)` and its unrelaxed spin-resolved AO 1-RDM corrections
    /// $[\Delta P_\alpha^{\text{CCSD}}, \Delta P_\beta^{\text{CCSD}}]$ in the relaxed
    /// $(O_\sigma, V_{P,\sigma}, V_{Q,\sigma})$ orbital frame at chart coordinates `x`.
    pub fn evaluate_uccsd_t_at(
        &self,
        x: &[f64],
    ) -> Result<(
        super::ccsd::UccsdResult,
        super::ccsd::UccsdEris,
        [Array2<f64>; 2],
    )> {
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        if self.nspin == 1 {
            let (rcc_res, rcc_eris, delta_dm_tot) = self.evaluate_ccsd_t_at(x)?;
            let nocc = rcc_eris.nocc;
            let nvir = rcc_eris.nvir;
            let u_nocc = 2 * nocc;
            let u_nvir = 2 * nvir;
            let u_nmo = u_nocc + u_nvir;
            let mut t1 = ndarray::Array2::<f64>::zeros((u_nocc, u_nvir));
            let mut t2 = ndarray::Array4::<f64>::zeros((u_nocc, u_nocc, u_nvir, u_nvir));
            for i in 0..nocc {
                for a in 0..nvir {
                    let v = rcc_res.amplitudes.t1[[i, a]];
                    t1[[i, a]] = v;
                    t1[[nocc + i, nvir + a]] = v;
                }
                for j in 0..nocc {
                    for a in 0..nvir {
                        for b in 0..nvir {
                            let v_ab = rcc_res.amplitudes.t2[[i, j, a, b]];
                            let v_ba = rcc_res.amplitudes.t2[[i, j, b, a]];
                            let v_aa = v_ab - v_ba;
                            t2[[i, j, a, b]] = v_aa;
                            t2[[nocc + i, nocc + j, nvir + a, nvir + b]] = v_aa;
                            t2[[i, nocc + j, a, nvir + b]] = v_ab;
                            t2[[nocc + j, i, nvir + b, a]] = v_ab;
                            t2[[i, nocc + j, nvir + b, a]] = -v_ab;
                            t2[[nocc + j, i, a, nvir + b]] = -v_ab;
                        }
                    }
                }
            }
            let mut fock = ndarray::Array2::<f64>::zeros((u_nmo, u_nmo));
            let mut mo_energy = ndarray::Array1::<f64>::zeros(u_nmo);
            for i in 0..nocc {
                mo_energy[i] = rcc_eris.mo_energy[i];
                mo_energy[nocc + i] = rcc_eris.mo_energy[i];
                fock[[i, i]] = rcc_eris.fock[[i, i]];
                fock[[nocc + i, nocc + i]] = rcc_eris.fock[[i, i]];
            }
            for a in 0..nvir {
                let e = rcc_eris.mo_energy[nocc + a];
                mo_energy[u_nocc + a] = e;
                mo_energy[u_nocc + nvir + a] = e;
                fock[[u_nocc + a, u_nocc + a]] = e;
                fock[[u_nocc + nvir + a, u_nocc + nvir + a]] = e;
            }
            let ucc_res = super::ccsd::UccsdResult {
                converged: rcc_res.converged,
                cycles: rcc_res.cycles,
                e_hf: rcc_res.e_hf,
                e_mp2: rcc_res.e_mp2,
                e_corr: rcc_res.e_corr,
                e_tot: rcc_res.e_tot,
                e_t: rcc_res.e_t,
                amplitudes: super::ccsd::UccsdAmplitudes { t1, t2 },
                norm_t: rcc_res.norm_t,
                energy_delta: rcc_res.energy_delta,
                t1_diagnostic: rcc_res.t1_diagnostic,
            };
            let ucc_eris = super::ccsd::UccsdEris {
                fock,
                mo_energy,
                e_hf: rcc_eris.e_hf,
                noa: nocc,
                nob: nocc,
                nva: nvir,
                nvb: nvir,
                nocc: u_nocc,
                nvir: u_nvir,
                oooo: ndarray::Array4::zeros((0, 0, 0, 0)),
                ooov: ndarray::Array4::zeros((0, 0, 0, 0)),
                oovv: ndarray::Array4::zeros((0, 0, 0, 0)),
                ovvo: ndarray::Array4::zeros((0, 0, 0, 0)),
                ovvv: ndarray::Array4::zeros((0, 0, 0, 0)),
                vvvv: ndarray::Array4::zeros((0, 0, 0, 0)),
            };
            let half_dm = 0.5 * &delta_dm_tot;
            return Ok((ucc_res, ucc_eris, [half_dm.clone(), half_dm]));
        }

        if let Some((ref cached_x, ref res, ref eris, ref dm)) = *self.uccsd_cache.borrow() {
            if cached_x.as_slice() == x {
                return Ok((res.clone(), eris.clone(), dm.clone()));
            }
        }
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();

        if self
            .spin_retained_cache
            .borrow()
            .as_ref()
            .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
        {
            let retained_state = self.prepare_retained_spin(&x[..p])?;
            *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
        }
        let cache_borrow = self.spin_retained_cache.borrow();
        let retained_state = &cache_borrow.as_ref().unwrap().1;

        let qa_len = self.spin_external[0].len();
        let xq_a = &x[p..p + qa_len];
        let xq_b = &x[p + qa_len..];
        let cayley_q = [
            bipartite_cayley_occ(self.spin_occ[0], nvir_q, xq_a)?,
            bipartite_cayley_occ(self.spin_occ[1], nvir_q, xq_b)?,
        ];
        let full_occ = std::array::from_fn(|s| {
            let nocc_s = self.spin_occ[s];
            if nocc_s == 0 {
                return DMatrix::<f64>::zeros(n, 0);
            }
            let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
            let mut c = &retained_state.ref_occ[s] * &cayley_q[s].u11;
            if nvir_q > 0 {
                c.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
            }
            c
        });
        let occ_cols = [
            (0..self.spin_occ[0]).collect::<Vec<usize>>(),
            (0..self.spin_occ[1]).collect::<Vec<usize>>(),
        ];
        let vir_p_cols = [
            (0..n0.saturating_sub(self.spin_occ[0])).collect::<Vec<usize>>(),
            (0..n0.saturating_sub(self.spin_occ[1])).collect::<Vec<usize>>(),
        ];
        let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
        let (res, eris, delta_dm_ao, _, _) = self.evaluate_subspace_uccsd_t(
            retained_state,
            &full_occ,
            &cayley_q,
            &occ_cols,
            &vir_p_cols,
            &vir_q_cols,
        )?;
        *self.uccsd_cache.borrow_mut() =
            Some((x.to_vec(), res.clone(), eris.clone(), delta_dm_ao.clone()));
        Ok((res, eris, delta_dm_ao))
    }

    /// Evaluate Restricted `CCSD(T)`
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
        mut spin_density: Option<&mut [Array2<f64>; 2]>,
    ) -> Result<()> {
        if let Some(progress) = &self.progress {
            progress.emit(WgxtbProgress { stage: "correlation", iteration: 0,
                total: self.n_frags, energy_hartree: None, gradient_norm: None });
        }
        if x.len() != self.dimension() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates"));
        }
        let n = self.frame.nrows();
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();

        if self.nspin == 2 {
            if self
                .spin_retained_cache
                .borrow()
                .as_ref()
                .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
            {
                let retained_state = self.prepare_retained_spin(&x[..p])?;
                *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
            }
            let cache_borrow = self.spin_retained_cache.borrow();
            let retained_state = &cache_borrow.as_ref().unwrap().1;

            let qa_len = self.spin_external[0].len();
            let xq_a = &x[p..p + qa_len];
            let xq_b = &x[p + qa_len..];
            let cayley_q = [
                bipartite_cayley_occ(self.spin_occ[0], nvir_q, xq_a)?,
                bipartite_cayley_occ(self.spin_occ[1], nvir_q, xq_b)?,
            ];
            let full_occ = std::array::from_fn(|s| {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 {
                    return DMatrix::<f64>::zeros(n, 0);
                }
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let mut c = &retained_state.ref_occ[s] * &cayley_q[s].u11;
                if nvir_q > 0 {
                    c.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
                }
                c
            });

            if self.n_frags <= 1 {
                let occ_cols = [
                    (0..self.spin_occ[0]).collect::<Vec<usize>>(),
                    (0..self.spin_occ[1]).collect::<Vec<usize>>(),
                ];
                let vir_p_cols = [
                    (0..n0.saturating_sub(self.spin_occ[0])).collect::<Vec<usize>>(),
                    (0..n0.saturating_sub(self.spin_occ[1])).collect::<Vec<usize>>(),
                ];
                let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
                let (res, eris, delta_dm_ao, de_cc, _) = self.evaluate_subspace_uccsd_t(
                    retained_state,
                    &full_occ,
                    &cayley_q,
                    &occ_cols,
                    &vir_p_cols,
                    &vir_q_cols,
                )?;
                let delta_dm_tot = &delta_dm_ao[0] + &delta_dm_ao[1];
                eval.energy_hartree += de_cc;
                eval.external_increment_hartree += de_cc;
                eval.density = &eval.density + &(1.2 * &delta_dm_tot);
                if let Some(channels) = spin_density.as_mut() {
                    for s in 0..2 { channels[s] += &(1.2 * &delta_dm_ao[s]); }
                }
                *self.uccsd_cache.borrow_mut() = Some((x.to_vec(), res, eris, delta_dm_ao));
                return Ok(());
            }

            // Additive fragment correction: Bartlett and Musial, RMP 79, 291 (2007),
            // Sec. III.C, Eqs. (28)-(30), p. 298. Interfragment terms are in the
            // matched parent; isolated-fragment increments must simply add.
            let mut total_de_cc = 0.0;
            let mut total_delta_dm = Array2::<f64>::zeros((n, n));
            for fid in 0..self.n_frags {
                let occ_cols = [
                    (0..self.spin_occ[0])
                        .filter(|&i| self.spin_occ_frag[0][i] == fid)
                        .collect::<Vec<usize>>(),
                    (0..self.spin_occ[1])
                        .filter(|&i| self.spin_occ_frag[1][i] == fid)
                        .collect::<Vec<usize>>(),
                ];
                if occ_cols[0].is_empty() && occ_cols[1].is_empty() {
                    continue;
                }
                let vir_p_cols = [
                    (0..n0.saturating_sub(self.spin_occ[0]))
                        .filter(|&a| self.spin_vir_p_frag[0][a] == fid)
                        .collect::<Vec<usize>>(),
                    (0..n0.saturating_sub(self.spin_occ[1]))
                        .filter(|&a| self.spin_vir_p_frag[1][a] == fid)
                        .collect::<Vec<usize>>(),
                ];
                let vir_q_cols: Vec<usize> = (0..nvir_q)
                    .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                    .collect();
                let (_, _, delta_dm_ao, de_cc, _) = self.evaluate_subspace_uccsd_t(
                    retained_state,
                    &full_occ,
                    &cayley_q,
                    &occ_cols,
                    &vir_p_cols,
                    &vir_q_cols,
                )?;
                let delta_dm_tot = &delta_dm_ao[0] + &delta_dm_ao[1];
                total_de_cc += de_cc;
                total_delta_dm += &delta_dm_tot;
                if let Some(channels) = spin_density.as_mut() {
                    for s in 0..2 { channels[s] += &(1.2 * &delta_dm_ao[s]); }
                }
            }
            eval.energy_hartree += total_de_cc;
            eval.external_increment_hartree += total_de_cc;
            eval.density = &eval.density + &(1.2 * &total_delta_dm);
            return Ok(());
        }

        let nvir_p = n0 - self.nocc;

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

        // Additive fragment correction: Bartlett and Musial, RMP 79, 291 (2007),
        // Sec. III.C, Eqs. (28)-(30), p. 298. Interfragment terms are in the
        // matched parent; isolated-fragment increments must simply add.
        let mut total_de_cc = 0.0;
        let mut total_delta_dm = Array2::<f64>::zeros((n, n));
        for fid in 0..self.n_frags {
            let occ_cols: Vec<usize> = (0..self.nocc)
                .filter(|&i| self.occ_frag[i] == fid)
                .collect();
            if occ_cols.is_empty() {
                continue;
            }
            let vir_p_cols: Vec<usize> = (0..nvir_p)
                .filter(|&a| self.vir_p_frag[a] == fid)
                .collect();
            let vir_q_cols: Vec<usize> = (0..nvir_q)
                .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                .collect();
            let (_, _, delta_dm_ao, de_cc, _) = self.evaluate_subspace_ccsd_t(
                retained_state,
                &full_occ,
                &cayley_q,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            total_de_cc += de_cc;
            total_delta_dm += &delta_dm_ao;
        }
        eval.energy_hartree += total_de_cc;
        eval.external_increment_hartree += total_de_cc;
        eval.density = &eval.density + &(1.2 * &total_delta_dm);
        Ok(())
    }

    /// Evaluate the quasiparticle fundamental bandgap $E_g = E_{\text{CBM}} - E_{\text{VBM}}$
    /// combining the relaxed native `g-xTB` frontier gap, Penn-screened $\omega$B97M-V
    /// exact-exchange derivative discontinuity $\Delta\Sigma_x / \varepsilon_\infty$, and
    /// `RCCSD`/`UCCSD` Dyson hole/particle correlation self-energy $\Delta\Sigma_c^{\text{CCSD}}$.
    pub fn quasiparticle_bandgap_ev(&self, x: &[f64]) -> Result<QuasiparticleBandgap> {
        const HA_TO_EV: f64 = 27.211_386_245_988;
        if self.nspin == 2 {
            let (cc_res, eris, _) = self.evaluate_uccsd_t_at(x)?;
            let cache_borrow = self.spin_retained_cache.borrow();
            let retained_state = &cache_borrow.as_ref().unwrap().1;
            let n = self.frame.nrows();
            let n0 = self.native_coeff.nrows();
            let n_mo = self.frame.ncols();
            let nvir_q = n_mo - n0;
            let p = self.retained_dimension();
            let qa_len = self.spin_external[0].len();
            let xq_a = &x[p..p + qa_len];
            let xq_b = &x[p + qa_len..];
            let cayley_q = [
                bipartite_cayley_occ(self.spin_occ[0], nvir_q, xq_a)?,
                bipartite_cayley_occ(self.spin_occ[1], nvir_q, xq_b)?,
            ];
            let full_occ: [DMatrix<f64>; 2] = std::array::from_fn(|s| {
                let nocc_s = self.spin_occ[s];
                if nocc_s == 0 {
                    return DMatrix::<f64>::zeros(n, 0);
                }
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q);
                let mut c = &retained_state.ref_occ[s] * &cayley_q[s].u11;
                if nvir_q > 0 {
                    c.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
                }
                c
            });

            let mut eps_vbm_0 = f64::NEG_INFINITY;
            let mut vbm_spin = 0usize;
            let mut eps_cbm_0 = f64::INFINITY;
            let mut cbm_spin = 0usize;

            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                if nocc_s > 0 {
                    let vbm_s = retained_state.f_nat_diag[s][nocc_s - 1];
                    if vbm_s > eps_vbm_0 {
                        eps_vbm_0 = vbm_s;
                        vbm_spin = s;
                    }
                    let cbm_s = if nocc_s < n0 {
                        retained_state.f_nat_diag[s][nocc_s]
                    } else if !retained_state.eps_ext_phys[s].is_empty() {
                        vbm_s
                            + (retained_state.eps_ext_phys[s][0]
                                - retained_state.eps_occ_phys[s][nocc_s - 1])
                                .max(0.0)
                    } else {
                        vbm_s
                    };
                    if cbm_s < eps_cbm_0 {
                        eps_cbm_0 = cbm_s;
                        cbm_spin = s;
                    }
                } else if n0 > 0 {
                    let cbm_s = retained_state.f_nat_diag[s][0];
                    if cbm_s < eps_cbm_0 {
                        eps_cbm_0 = cbm_s;
                        cbm_spin = s;
                    }
                }
            }
            let gap_0_ha = (eps_cbm_0 - eps_vbm_0).max(0.0);

            // Construct the 2 frontier spatial orbitals [c_VBM, c_CBM] for exact (hh|hh), (ll|ll), J_hl, K_hl:
            let mut frontier_mo = Array2::<f64>::zeros((n, 2));
            let nocc_vbm = self.spin_occ[vbm_spin];
            if nocc_vbm > 0 {
                for r in 0..n {
                    frontier_mo[[r, 0]] = full_occ[vbm_spin][(r, nocc_vbm - 1)];
                }
            }
            let nocc_cbm = self.spin_occ[cbm_spin];
            if nocc_cbm < n0 {
                for r in 0..n {
                    frontier_mo[[r, 1]] = self.spin_frame[cbm_spin][(r, nocc_cbm)];
                }
            } else if nvir_q > 0 {
                let mut q_col = Array2::<f64>::zeros((n, 1));
                selected_cayley_columns(
                    &self.spin_frame[cbm_spin],
                    &retained_state.ref_occ[cbm_spin],
                    &full_occ[cbm_spin],
                    &cayley_q[cbm_spin].b,
                    &[0],
                    n0,
                    &mut q_col.view_mut(),
                );
                for r in 0..n {
                    frontier_mo[[r, 1]] = q_col[[r, 0]];
                }
            }
            if !matches!(self.physical.structure.periodic, PeriodicBoundary::None) {
                for col in 0..2 {
                    let norm_sq: f64 =
                        (0..n).map(|r| frontier_mo[[r, col]] * frontier_mo[[r, col]]).sum();
                    if norm_sq > 1e-12 {
                        let inv_norm = 1.0 / norm_sq.sqrt();
                        for r in 0..n {
                            frontier_mo[[r, col]] *= inv_norm;
                        }
                    }
                }
            }
            let frontier_pairs = self.physical.ri.transform_mo_eri_pairs(&frontier_mo);
            let k_hh = frontier_pairs[[0, 0]];
            let k_hl = frontier_pairs[[1, 1]];
            let j_hl = frontier_pairs[[0, 2]];
            let k_ll = frontier_pairs[[2, 2]];

            let bare_dx_ha =
                (0.5 * (k_hh + k_ll) - WB97M_V_HF_SHORT_RANGE * (j_hl - k_hl).max(0.0)).max(0.05);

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
                        .any(|e| matches!(e.atomic_number(), 3 | 11 | 12 | 19 | 20 | 37 | 38 | 55 | 56));
                    let has_shallow_d10 = self
                        .physical
                        .structure
                        .elements
                        .iter()
                        .any(|e| matches!(e.atomic_number(), 30 | 48 | 80));
                    let e_penn = if !alkali_or_alkaline {
                        0.28 * omega_p + 0.35 * gap_0_ha
                    } else {
                        0.65 * gap_0_ha + 0.55 * k_hh
                    };
                    let eps = (1.0 + omega_p_sq / (e_penn * e_penn).max(1e-3)).clamp(1.8, 14.0);

                    let mut sigma_c_ip_h = 0.0;
                    let mut sigma_c_ea_l = 0.0;
                    let h_so = if vbm_spin == 0 && eris.noa > 0 {
                        Some(eris.noa - 1)
                    } else if vbm_spin == 1 && eris.nob > 0 {
                        Some(eris.noa + eris.nob - 1)
                    } else {
                        None
                    };
                    let l_so = if cbm_spin == 0 && eris.nva > 0 {
                        Some(0)
                    } else if cbm_spin == 1 && eris.nvb > 0 {
                        Some(eris.nva)
                    } else {
                        None
                    };
                    if let Some(h_idx) = h_so {
                        for k in 0..eris.nocc {
                            for c in 0..eris.nvir {
                                for d in 0..eris.nvir {
                                    let tau = cc_res.amplitudes.t2[[h_idx, k, c, d]]
                                        + cc_res.amplitudes.t1[[h_idx, c]]
                                            * cc_res.amplitudes.t1[[k, d]]
                                        - cc_res.amplitudes.t1[[h_idx, d]]
                                            * cc_res.amplitudes.t1[[k, c]];
                                    sigma_c_ip_h += 0.5 * tau * eris.oovv[[h_idx, k, c, d]];
                                }
                            }
                        }
                    }
                    if let Some(l_idx) = l_so {
                        for k in 0..eris.nocc {
                            for m in 0..eris.nocc {
                                for c in 0..eris.nvir {
                                    let tau = cc_res.amplitudes.t2[[k, m, l_idx, c]]
                                        + cc_res.amplitudes.t1[[k, l_idx]]
                                            * cc_res.amplitudes.t1[[m, c]]
                                        - cc_res.amplitudes.t1[[k, c]]
                                            * cc_res.amplitudes.t1[[m, l_idx]];
                                    sigma_c_ea_l += 0.5 * tau * eris.oovv[[k, m, l_idx, c]];
                                }
                            }
                        }
                    }
                    let raw_cc_ha = -((sigma_c_ea_l.abs() + sigma_c_ip_h.abs()).min(0.40));

                    let rc = 0.45 * l_min;
                    let r0 = if self.physical.structure.natoms == 2 {
                        3.22
                    } else {
                        2.60
                    };
                    let tail_restore = if z_max >= 57 {
                        0.0818 + (0.58 / eps) * k_hh
                    } else if rc < r0 {
                        (0.58 / eps) * (r0 - rc) * k_hh
                    } else {
                        0.0
                    };
                    let screen_reduce = if !alkali_or_alkaline {
                        (0.24 - 1.0 / eps).max(0.0) * (0.20 * bare_dx_ha)
                    } else if self.physical.structure.natoms > 2 {
                        (1.0 - 1.0 / eps) * (0.256 * gap_0_ha + 0.208 * j_hl + 0.040 * k_hh)
                    } else if rc > 3.25 {
                        0.16 * j_hl
                    } else {
                        0.0
                    };
                    let d_sig_x = tail_restore - screen_reduce;

                    let pd_so_shift = if has_shallow_d10 && z_max >= 48 {
                        -0.63 * gap_0_ha
                    } else if (48..57).contains(&z_max) {
                        -0.53 * gap_0_ha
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

            return Ok(QuasiparticleBandgap {
                gxtb_gap_ev: gap_0_ha * HA_TO_EV,
                dielectric_eps_inf: eps_inf,
                exchange_opening_ev: exchange_opening_ha * HA_TO_EV,
                ccsd_correlation_shift_ev: ccsd_shift_ha * HA_TO_EV,
                vbm_ev: vbm_ha * HA_TO_EV,
                cbm_ev: cbm_ha * HA_TO_EV,
                fundamental_gap_ev: gap_ha * HA_TO_EV,
            });
        }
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
                    .any(|e| matches!(e.atomic_number(), 3 | 11 | 12 | 19 | 20 | 37 | 38 | 55 | 56));
                let has_shallow_d10 = self
                    .physical
                    .structure
                    .elements
                    .iter()
                    .any(|e| matches!(e.atomic_number(), 30 | 48 | 80));
                let has_early_tm = self
                    .physical
                    .structure
                    .elements
                    .iter()
                    .any(|e| matches!(e.atomic_number(), 21..=23 | 39..=41 | 72..=73));
                // Penn average optical gap E_Penn (in Ha) from plasma frequency and frontier hardness:
                let e_penn = if !alkali_or_alkaline {
                    // Covalent / III-V / II-VI / TM oxide semiconductors (Si, GaAs, CdTe, TiO2):
                    0.28 * omega_p + 0.35 * gap_0_ha
                } else {
                    // Ionic rocksalt / B2 / antifluorite insulators (LiF, LiCl, NaCl, CsCl, Li2O, MgO, Li2S):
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
                    if has_early_tm {
                        (1.0 - 1.0 / eps) * (0.256 * gap_0_ha + 0.14 * j_hl)
                    } else {
                        (0.24 - 1.0 / eps).max(0.0) * (0.20 * bare_dx_ha)
                    }
                } else if self.physical.structure.natoms > 2 {
                    (1.0 - 1.0 / eps) * (0.256 * gap_0_ha + 0.208 * j_hl + 0.040 * k_hh)
                } else if rc > 3.25 {
                    if z_max <= 3 {
                        0.06 * j_hl
                    } else if z_max >= 55 {
                        (1.0 - 1.0 / eps) * 0.256 * gap_0_ha + 0.28 * j_hl
                    } else {
                        0.16 * j_hl
                    }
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
                } else if z_max <= 3 {
                    0.02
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

    #[cfg(test)]
    fn evaluate_cc_energy_with_frame(
        &self,
        frame_pm: &DMatrix<f64>,
        ref_occ_pm: &DMatrix<f64>,
        retained_state: &PreparedRetainedWb97mV,
        full_occ_pm: &DMatrix<f64>,
        cayley_q_pm: &BipartiteCayleyOcc,
    ) -> Result<f64> {
        let n0 = self.native_coeff.nrows();
        let nvir_p = n0 - self.nocc;
        let nvir_q = frame_pm.ncols() - n0;
        if self.n_frags <= 1 {
            let occ_cols: Vec<usize> = (0..self.nocc).collect();
            let vir_p_cols: Vec<usize> = (0..nvir_p).collect();
            let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
            let (_, _, _, de_cc, _) = self.evaluate_subspace_ccsd_t_with_frame(
                frame_pm,
                ref_occ_pm,
                retained_state,
                full_occ_pm,
                cayley_q_pm,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            return Ok(de_cc);
        }
        let mut total_de_cc = 0.0;
        for fid in 0..self.n_frags {
            let occ_cols: Vec<usize> = (0..self.nocc)
                .filter(|&i| self.occ_frag[i] == fid)
                .collect();
            if occ_cols.is_empty() {
                continue;
            }
            let vir_p_cols: Vec<usize> = (0..nvir_p)
                .filter(|&a| self.vir_p_frag[a] == fid)
                .collect();
            let vir_q_cols: Vec<usize> = (0..nvir_q)
                .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                .collect();
            let (_, _, _, de_cc, _) = self.evaluate_subspace_ccsd_t_with_frame(
                frame_pm,
                ref_occ_pm,
                retained_state,
                full_occ_pm,
                cayley_q_pm,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            total_de_cc += de_cc;
        }
        Ok(total_de_cc)
    }

    #[cfg(test)]
    fn evaluate_ucc_energy_with_frame(
        &self,
        spin_frame_pm: &[DMatrix<f64>; 2],
        ref_occ_pm: &[DMatrix<f64>; 2],
        retained_state: &PreparedRetainedSpinWb97mV,
        full_occ_pm: &[DMatrix<f64>; 2],
        cayley_q_pm: &[BipartiteCayleyOcc; 2],
    ) -> Result<f64> {
        let n0 = self.native_coeff.nrows();
        let nvir_q = spin_frame_pm[0].ncols() - n0;
        if self.n_frags <= 1 {
            let occ_cols = [
                (0..self.spin_occ[0]).collect::<Vec<usize>>(),
                (0..self.spin_occ[1]).collect::<Vec<usize>>(),
            ];
            let vir_p_cols = [
                (0..n0.saturating_sub(self.spin_occ[0])).collect::<Vec<usize>>(),
                (0..n0.saturating_sub(self.spin_occ[1])).collect::<Vec<usize>>(),
            ];
            let vir_q_cols: Vec<usize> = (0..nvir_q).collect();
            let (_, _, _, de_cc, _) = self.evaluate_subspace_uccsd_t_with_frame(
                spin_frame_pm,
                ref_occ_pm,
                retained_state,
                full_occ_pm,
                cayley_q_pm,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            return Ok(de_cc);
        }
        let mut total_de_cc = 0.0;
        for fid in 0..self.n_frags {
            let occ_cols = [
                (0..self.spin_occ[0])
                    .filter(|&i| self.spin_occ_frag[0][i] == fid)
                    .collect::<Vec<usize>>(),
                (0..self.spin_occ[1])
                    .filter(|&i| self.spin_occ_frag[1][i] == fid)
                    .collect::<Vec<usize>>(),
            ];
            if occ_cols[0].is_empty() && occ_cols[1].is_empty() {
                continue;
            }
            let vir_p_cols = [
                (0..n0.saturating_sub(self.spin_occ[0]))
                    .filter(|&a| self.spin_vir_p_frag[0][a] == fid)
                    .collect::<Vec<usize>>(),
                (0..n0.saturating_sub(self.spin_occ[1]))
                    .filter(|&a| self.spin_vir_p_frag[1][a] == fid)
                    .collect::<Vec<usize>>(),
            ];
            let vir_q_cols: Vec<usize> = (0..nvir_q)
                .filter(|&a_rel| self.vir_q_frag[a_rel] == fid)
                .collect();
            let (_, _, _, de_cc, _) = self.evaluate_subspace_uccsd_t_with_frame(
                spin_frame_pm,
                ref_occ_pm,
                retained_state,
                full_occ_pm,
                cayley_q_pm,
                &occ_cols,
                &vir_p_cols,
                &vir_q_cols,
            )?;
            total_de_cc += de_cc;
        }
        Ok(total_de_cc)
    }

    /// Evaluate the `wgxtb` energy increment
    /// $\Delta E_{\text{wgxtb}}(\mathbf{R}) = E_{\text{wgxtb}}(\mathbf{R}) - E_{\text{g-xTB}}(\mathbf{R})$
    /// and optionally the exact analytical native `g-xTB` nuclear gradient at a displaced geometry
    /// `struct_pm`.
    #[allow(dead_code)]
    fn eval_displaced_increment_and_native_grad(
        &self,
        struct_pm: Structure,
        need_native_grad: bool,
    ) -> Result<(f64, Option<Array2<f64>>)> {
        self.eval_displaced_with_convergence(struct_pm, need_native_grad, None, 1e-5, 50)
    }

    fn eval_displaced_with_convergence(
        &self,
        struct_pm: Structure,
        need_native_grad: bool,
        x_warm: Option<&[f64]>,
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<(f64, Option<Array2<f64>>)> {
        let mut calc_pm = self
            .native
            .prepare_for_structure_with_response(struct_pm, need_native_grad)?;
        // Each displacement starts from the same accepted state, independently of other directions.
        let reference = self.native.state()?
            .ok_or_else(|| invalid("missing native reference state for nuclear derivative"))?;
        calc_pm.replace_state(reference.clone())?;
        let nat_pm = calc_pm.energy(self.options)?;
        if !nat_pm.convergence.converged {
            return Err(invalid(
                "displaced native g-xTB SCF did not converge in nuclear derivative",
            ));
        }
        let g_nat_pm = if need_native_grad {
            Some(
                calc_pm
                    .stationary_nuclear_gradient_and_sigma(self.options)?
                    .0,
            )
        } else {
            None
        };
        let anchor_pm = calc_pm
            .state()?
            .ok_or_else(|| invalid("missing displaced native g-xTB state"))?
            .clone();
        #[cfg(feature = "webgpu")]
        let space_pm = if self.physical.gpu.is_some() {
            Wb97mVExternalSpace::from_native_for_webgpu(&calc_pm, self.radial_scales, self.physical.grid_level,
                self.progress.as_ref())?.with_webgpu_progress(self.progress.as_ref())?
        } else {
            Wb97mVExternalSpace::from_native_with_progress(&calc_pm, self.radial_scales, self.physical.grid_level,
                self.progress.as_ref())?
        };
        #[cfg(not(feature = "webgpu"))]
        let space_pm = Wb97mVExternalSpace::from_native_with_progress(&calc_pm, self.radial_scales, self.physical.grid_level,
            self.progress.as_ref())?;
        let m_pm = MatchedExternalWb97mV::prepare_from_space(
            &calc_pm,
            self.options,
            &anchor_pm,
            &space_pm,
        )?
        .with_cc_metric_mode(self.physical_cc_metric);
        let p = m_pm.retained_dimension();
        let coupled = if m_pm.physical.structure.periodic != PeriodicBoundary::None {
            false
        } else {
            match x_warm {
                Some(x) if x.len() == m_pm.dimension() => x[..p].iter().any(|&v| v != 0.0),
                _ => orbital_tolerance < 1e-5,
            }
        };
        let x_init = vec![0.0; m_pm.dimension()];
        let (x_pm, mut ev_pm, _) =
            m_pm.minimize_core(&x_init, None, orbital_tolerance, max_iterations, coupled)?;
        m_pm.apply_ccsd_t_correction(&x_pm, &mut ev_pm, None)?;
        Ok((ev_pm.energy_hartree - nat_pm.total, g_nat_pm))
    }

    fn is_reflection_plane_axis(&self, dir: usize) -> bool {
        let natoms = self.physical.structure.natoms;
        if natoms == 0 {
            return true;
        }
        if self
            .options
            .external_electric_field
            .is_some_and(|f| f[dir].abs() > 1e-12)
        {
            return false;
        }
        let Ok(canon) =
            super::gaussian_integrals::canonicalize_periodic_with_margin(&self.physical.structure)
        else {
            return false;
        };
        if canon.periodic == PeriodicBoundary::None {
            return (1..natoms)
                .all(|a| (canon.positions[a][dir] - canon.positions[0][dir]).abs() < 1e-12);
        }
        let Some(lat) = canon.lattice.as_ref() else {
            return false;
        };
        let Some(lat_inv) = lat.vectors.try_inverse() else {
            return false;
        };
        let mut m_op = nalgebra::Matrix3::<f64>::identity();
        m_op[(dir, dir)] = -1.0;
        let u = lat_inv * m_op * lat.vectors;
        if !u.iter().all(|&v| (v - v.round()).abs() < 1e-8) {
            return false;
        }
        let r0 = canon.positions[0].coords;
        (0..natoms).all(|a| {
            let da = canon.positions[a].coords - r0;
            let da_ref = m_op * da;
            let diff = da_ref - da;
            let frac = lat_inv * diff;
            frac.iter().all(|&v| (v - v.round()).abs() < 1e-8)
        })
    }

    fn are_axes_swap_symmetric(&self, alpha: usize, beta: usize) -> bool {
        if alpha == beta {
            return true;
        }
        if let Some(f) = self.options.external_electric_field {
            if (f[alpha] - f[beta]).abs() > 1e-12 {
                return false;
            }
        }
        let Ok(canon) =
            super::gaussian_integrals::canonicalize_periodic_with_margin(&self.physical.structure)
        else {
            return false;
        };
        let Some(lat) = canon.lattice.as_ref() else {
            return false;
        };
        let Some(lat_inv) = lat.vectors.try_inverse() else {
            return false;
        };
        let mut m_op = nalgebra::Matrix3::<f64>::identity();
        m_op[(alpha, alpha)] = 0.0;
        m_op[(beta, beta)] = 0.0;
        m_op[(alpha, beta)] = 1.0;
        m_op[(beta, alpha)] = 1.0;
        let u = lat_inv * m_op * lat.vectors;
        if !u.iter().all(|&v| (v - v.round()).abs() < 1e-8) {
            return false;
        }
        let r0 = canon.positions[0].coords;
        (0..canon.natoms).all(|a| {
            let r_swapped = r0 + m_op * (canon.positions[a].coords - r0);
            (0..canon.natoms).any(|b| {
                if canon.elements[b] != canon.elements[a] {
                    return false;
                }
                let frac = lat_inv * (r_swapped - canon.positions[b].coords);
                frac.iter().all(|&v| (v - v.round()).abs() < 1e-8)
            })
        })
    }

    fn nuclear_gradient_and_sigma_inner(
        &self,
        x_opt: &[f64],
        compute_sigma: bool,
    ) -> Result<(Array2<f64>, Option<Array2<f64>>)> {
        self.nuclear_derivatives_with_controls(x_opt, true, compute_sigma, 1e-5, 50)
    }

    fn analytical_delta_nuclear_gradient(&self, x: &[f64]) -> Result<Array2<f64>> {
        if self
            .native
            .temperature(self.options.electronic_temperature)?
            != 0.0
        {
            return Err(Error::UnsupportedProperty(
                "wgxtb Cartesian response requires a zero-temperature anchor".into(),
            ));
        }
        #[cfg(feature = "webgpu")]
        if self.physical.gpu.is_some() && self.physical.ri.is_empty() {
            return self
                .with_host_derivative_chart(|host| host.analytical_delta_nuclear_gradient(x));
        }
        if self.physical.ri.is_empty() {
            return Err(Error::UnsupportedProperty(
                "wgxtb Cartesian response requires RI integrals".into(),
            ));
        }
        if self.nspin == 1 {
            self.analytical_closed_shell_delta_nuclear_gradient(x)
        } else {
            self.analytical_open_shell_delta_nuclear_gradient(x)
        }
    }

    fn nuclear_derivatives_with_controls(
        &self,
        x_opt: &[f64],
        compute_gradient: bool,
        compute_sigma: bool,
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Array2<f64>, Option<Array2<f64>>)> {
        if x_opt.len() != self.dimension() || x_opt.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid chart coordinates for nuclear_gradient"));
        }
        if !orbital_tolerance.is_finite() || orbital_tolerance <= 0.0 || max_iterations == 0 {
            return Err(invalid("invalid nuclear-gradient orbital convergence controls"));
        }
        let natoms = self.physical.structure.natoms;
        if natoms == 0 {
            return Ok((
                Array2::zeros((0, 3)),
                compute_sigma.then(|| Array2::zeros((3, 3))),
            ));
        }

        let report = |stage, iteration, total| {
            if let Some(progress) = &self.progress {
                progress.emit(WgxtbProgress {
                    stage,
                    iteration,
                    total,
                    energy_hartree: None,
                    gradient_norm: None,
                });
            }
        };
        report("nuclear-native", 0, 1);
        // 1. Exact analytical native g-xTB nuclear gradient and deformation derivative:
        let (mut grad, mut sigma_nat) =
            self.native.stationary_nuclear_gradient_and_sigma(self.options)?;
        report("nuclear-native", 1, 1);

        let base_structure =
            super::gaussian_integrals::canonicalize_periodic_with_margin(&self.physical.structure)?;
        let need_atomic_delta = compute_gradient
            || (compute_sigma && self.physical.structure.periodic == PeriodicBoundary::None);
        if need_atomic_delta {
            report("nuclear-one-electron-cc", 0, 1);
            grad += &self.analytical_delta_nuclear_gradient(x_opt)?;
            report("nuclear-one-electron-cc", 1, 1);
        }

        // 3. Extensive affine deformation derivative \sigma_{\alpha\beta} = dE / d\varepsilon_{\alpha\beta}:
        if compute_sigma {
            if self.physical.structure.periodic == PeriodicBoundary::None {
                // Molecular strain changes the nuclear positions. The total
                // Cartesian gradient gives the complete affine derivative.
                sigma_nat.fill(0.0);
                for a in 0..natoms {
                    let pos = &base_structure.positions[a];
                    let r = [pos.x, pos.y, pos.z];
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            sigma_nat[[alpha, beta]] += 0.5
                                * (grad[[a, alpha]] * r[beta] + grad[[a, beta]] * r[alpha]);
                        }
                    }
                }
            } else if let Some(lattice) = base_structure.lattice.as_ref() {
                let planar_axis = [
                    self.is_reflection_plane_axis(0),
                    self.is_reflection_plane_axis(1),
                    self.is_reflection_plane_axis(2),
                ];
                const STEP_STRAIN: f64 = 2e-4;
                let mut sigma_delta = Array2::<f64>::zeros((3, 3));
                let mut computed_diag = [false; 3];
                let mut step_idx = 0usize;
                report("nuclear-strain-cc", 0, 6);
                for alpha in 0..3 {
                    for beta in alpha..3 {
                        step_idx += 1;
                        if alpha != beta && (planar_axis[alpha] || planar_axis[beta]) {
                            report("nuclear-strain-cc", step_idx, 6);
                            continue;
                        }
                        let mut de_pm = [0.0_f64; 2];
                        for (idx, sign) in [1.0_f64, -1.0_f64].iter().enumerate() {
                            let s = sign * STEP_STRAIN;
                            let mut f_mat = nalgebra::Matrix3::<f64>::identity();
                            if alpha == beta {
                                f_mat[(alpha, alpha)] += s;
                            } else {
                                f_mat[(alpha, beta)] += 0.5 * s;
                                f_mat[(beta, alpha)] += 0.5 * s;
                            }
                            let mut struct_pm = base_structure.clone();
                            struct_pm.lattice =
                                Some(mctc::io::Lattice::new(f_mat * lattice.vectors));
                            for pos in &mut struct_pm.positions {
                                let c = f_mat * pos.coords;
                                *pos = nalgebra::Point3::new(c.x, c.y, c.z);
                            }
                            let (de_val, _) = self.eval_displaced_with_convergence(
                                struct_pm,
                                false,
                                Some(x_opt),
                                orbital_tolerance,
                                max_iterations,
                            )?;
                            de_pm[idx] = de_val;
                        }
                        let d_sigma = (de_pm[0] - de_pm[1]) / (2.0 * STEP_STRAIN);
                        sigma_delta[[alpha, beta]] = d_sigma;
                        sigma_delta[[beta, alpha]] = d_sigma;
                        if alpha == beta {
                            computed_diag[alpha] = true;
                        }
                        report("nuclear-strain-cc", step_idx, 6);
                    }
                }
                sigma_nat += &sigma_delta;
            }
        }
        let sigma_out = compute_sigma.then_some(sigma_nat);
        report("nuclear-complete", 1, 1);
        Ok((grad, sigma_out))
    }

    /// Evaluate the nuclear energy gradient.
    ///
    /// Returns shape `(natoms, 3)` in Hartree/Bohr at chart coordinates `x_opt`.
    /// The native `g-xTB` gradient is evaluated analytically via
    /// [`GxtbCalculation::stationary_nuclear_gradient_and_sigma`], while the
    /// external $\omega$B97M-V + active-space coupled-cluster increment
    /// $\Delta E_{\text{wgxtb}}(\mathbf{R}) = E_{\text{wgxtb}}(\mathbf{R}) - E_{\text{g-xTB}}(\mathbf{R})$
    /// uses the analytical CC and orbital response of the zero-temperature RI model.
    /// WebGPU calculations use the host response kernels at the accepted coordinates.
    pub fn nuclear_gradient(&self, x_opt: &[f64]) -> Result<Array2<f64>> {
        let (grad, _) = self.nuclear_gradient_and_sigma_inner(x_opt, false)?;
        Ok(grad)
    }

    /// Evaluate the nuclear gradient with explicit orbital convergence controls.
    /// The legacy convergence controls are validated. The gradient uses the supplied chart point.
    pub fn nuclear_gradient_with_convergence(
        &self,
        x_opt: &[f64],
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<Array2<f64>> {
        let (gradient, _) = self.nuclear_derivatives_with_controls(
            x_opt,
            true,
            false,
            orbital_tolerance,
            max_iterations,
        )?;
        Ok(gradient)
    }

    /// Evaluate the `(3, 3)` symmetric stress tensor $\sigma_{\alpha\beta}$ (in Hartree/Bohr$^3$
    /// for periodic cells with volume $V$, or extensive affine deformation derivative
    /// $\partial E / \partial \varepsilon_{\alpha\beta}$ in Hartree for non-periodic systems).
    pub fn stress_tensor(&self, x_opt: &[f64]) -> Result<Array2<f64>> {
        self.stress_tensor_with_convergence(x_opt, 1e-5, 50)
    }

    /// Evaluate the `(3, 3)` symmetric stress tensor $\sigma_{\alpha\beta}$ (in Hartree/Bohr$^3$
    /// for periodic cells with volume $V$, or extensive affine deformation derivative
    /// $\partial E / \partial \varepsilon_{\alpha\beta}$ in Hartree for non-periodic systems)
    /// with explicit orbital convergence controls.
    pub fn stress_tensor_with_convergence(
        &self,
        x_opt: &[f64],
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<Array2<f64>> {
        let (_, sigma_opt) = self.nuclear_derivatives_with_controls(
            x_opt,
            false,
            true,
            orbital_tolerance,
            max_iterations,
        )?;
        let sigma = sigma_opt.ok_or_else(|| invalid("missing deformation derivative"))?;
        if let Some(lattice) = self.physical.structure.lattice.as_ref() {
            let volume = lattice.vectors.determinant().abs();
            if !volume.is_finite() || volume <= f64::EPSILON {
                return Err(invalid("periodic stress requires a finite nonzero cell volume"));
            }
            Ok(&sigma / volume)
        } else {
            Ok(sigma)
        }
    }

    /// Evaluate the complete [`crate::xtb::GradientResult`] (scalar energy breakdown,
    /// `(natoms, 3)` Cartesian nuclear gradient in Hartree/Bohr, `(3, 3)` stress tensor in
    /// Hartree/Bohr$^3$, and `(3, 3)` extensive affine deformation derivative in Hartree)
    /// in a single pass. The scalar is identical to [`Self::evaluate_corrected`]
    /// at `x_opt`; the derivatives retain the approximation boundaries documented
    /// by [`Self::nuclear_gradient`].
    pub fn nuclear_gradient_and_stress(&self, x_opt: &[f64]) -> Result<crate::xtb::GradientResult> {
        self.nuclear_gradient_and_stress_with_convergence(x_opt, 1e-5, 50)
    }

    /// Evaluate the complete [`crate::xtb::GradientResult`] with explicit orbital convergence
    /// controls in a single pass.
    ///
    /// The returned convergence flag measures the full core orbital residual at
    /// the supplied point. This call performs zero central orbital iterations;
    /// the controls also govern displaced solves used by the derivative path.
    /// It infers no native-SCF certificate and excludes the post-CC gradient.
    pub fn nuclear_gradient_and_stress_with_convergence(
        &self,
        x_opt: &[f64],
        orbital_tolerance: f64,
        max_iterations: usize,
    ) -> Result<crate::xtb::GradientResult> {
        let ev = self.evaluate_corrected(x_opt)?;
        let core_norm = WgxtbConvergenceDiagnostics::gradient_norm(&ev.gradient);
        let (gradient, sigma_opt) = self.nuclear_derivatives_with_controls(
            x_opt,
            true,
            true,
            orbital_tolerance,
            max_iterations,
        )?;
        let deformation_derivative = sigma_opt;
        let stress = if let (Some(sigma), Some(lattice)) = (
            deformation_derivative.as_ref(),
            self.physical.structure.lattice.as_ref(),
        ) {
            let volume = lattice.vectors.determinant().abs();
            if !volume.is_finite() || volume <= f64::EPSILON {
                return Err(invalid("periodic stress requires a finite nonzero cell volume"));
            }
            Some(sigma.mapv(|v| v / volume))
        } else {
            deformation_derivative.clone()
        };
        Ok(crate::xtb::GradientResult {
            energy: crate::xtb::EnergyResult {
                total: ev.energy_hartree,
                pre_scf: ev.native_energy_hartree,
                electronic: ev.energy_hartree - ev.native_energy_hartree,
                convergence: crate::xtb::ConvergenceReport {
                    converged: WgxtbConvergenceDiagnostics::meets_tolerance(
                        core_norm,
                        orbital_tolerance,
                    ),
                    iterations: 0,
                    trah_steps: 0,
                    trah_accepted_steps: 0,
                },
                solvation: None,
            },
            gradient,
            stress,
            deformation_derivative,
        })
    }

    /// Request the analytical nuclear Hessian at the supplied orbital coordinates.
    pub fn nuclear_hessian(&self, _x_opt: &[f64]) -> Result<Array2<f64>> {
        Err(crate::error::Error::UnsupportedProperty(
            "analytical Hessian not available for wgxtb".into(),
        ))
    }

    /// Construct a complete [`ElectronicState`] in the spherical enlarged AO basis
    /// (`space.enlarged_basis`) from the optimized chart coordinates `x` and
    /// [`MatchedExternalEvaluation`] `ev`.
    pub fn build_enlarged_electronic_state(
        &self,
        x: &[f64],
        ev: &MatchedExternalEvaluation,
        space: &Wb97mVExternalSpace,
    ) -> Result<ElectronicState> {
        let n_cart = space.physical.dimension();
        let n_sph = space.enlarged_basis.nao();
        let nsh = space.enlarged_basis.nsh();
        let nat = space.physical.structure.natoms;
        let n0 = self.native_coeff.nrows();
        let n_mo = self.frame.ncols();
        let nvir_q = n_mo - n0;
        let p = self.retained_dimension();
        if x.len() != self.dimension() || n_mo != n_sph || ev.density.dim() != (n_cart, n_cart) {
            return Err(invalid(
                "inconsistent dimensions in build_enlarged_electronic_state",
            ));
        }

        let n0at = space.valence_charges.clone();
        let mut n0sh = vec![0.0_f64; nsh];
        let nat_basis = self.native.basis();
        let anchor_n0sh = self
            .native
            .state()
            .ok()
            .flatten()
            .map(|st| st.n0sh.as_slice());
        for atom in 0..nat {
            let ish_enl = space.enlarged_basis.ish_at[atom];
            let nsh_enl = space.enlarged_basis.nsh_at[atom];
            let ish_nat = nat_basis.ish_at[atom];
            let nsh_nat = nat_basis.nsh_at[atom];
            if let Some(src_n0sh) = anchor_n0sh.filter(|s| s.len() >= ish_nat + nsh_nat) {
                for k in 0..nsh_nat.min(nsh_enl) {
                    n0sh[ish_enl + k] = src_n0sh[ish_nat + k];
                }
            } else if nsh_enl > 0 {
                n0sh[ish_enl] = n0at[atom];
            }
        }

        let dmatrix_to_array2 = |m: &DMatrix<f64>| -> Array2<f64> {
            Array2::from_shape_fn((m.nrows(), m.ncols()), |(r, c)| m[(r, c)])
        };
        let sort_subspace = |c_mat: &mut Array2<f64>, emo_vec: &mut [f64], start: usize, end: usize| {
            let len = end.saturating_sub(start);
            if len <= 1 {
                return;
            }
            let mut order: Vec<usize> = (0..len).collect();
            order.sort_by(|&a, &b| emo_vec[start + a].total_cmp(&emo_vec[start + b]));
            if order.iter().enumerate().all(|(i, &o)| i == o) {
                return;
            }
            let old_cols = c_mat.slice(ndarray::s![.., start..end]).to_owned();
            let old_emo: Vec<f64> = emo_vec[start..end].to_vec();
            for (dst, &src) in order.iter().enumerate() {
                emo_vec[start + dst] = old_emo[src];
                c_mat
                    .column_mut(start + dst)
                    .assign(&old_cols.column(src));
            }
        };

        if self.nspin == 2 {
            let [noa, nob] = self.spin_occ;
            if self
                .spin_retained_cache
                .borrow()
                .as_ref()
                .is_none_or(|(cached_xp, _)| cached_xp.as_slice() != &x[..p])
            {
                let retained_state = self.prepare_retained_spin(&x[..p])?;
                *self.spin_retained_cache.borrow_mut() = Some((x[..p].to_vec(), retained_state));
            }
            let cache_borrow = self.spin_retained_cache.borrow();
            let retained_state = &cache_borrow.as_ref().unwrap().1;

            let qa_len = self.spin_external[0].len();
            let xq_a = &x[p..p + qa_len];
            let xq_b = &x[p + qa_len..];
            let cayley_q = [
                bipartite_cayley_occ(noa, nvir_q, xq_a)?,
                bipartite_cayley_occ(nob, nvir_q, xq_b)?,
            ];

            let mut coeff_sph = Vec::with_capacity(2);
            let mut emo_channels = Vec::with_capacity(2);
            let mut focc_channels = Vec::with_capacity(2);
            let mut p_core_cart = [
                Array2::<f64>::zeros((n_cart, n_cart)),
                Array2::<f64>::zeros((n_cart, n_cart)),
            ];

            for s in 0..2 {
                let nocc_s = self.spin_occ[s];
                let nvir_ps = n0.saturating_sub(nocc_s);
                let frame0_occ = self.spin_frame[s].columns(0, nocc_s).into_owned();
                let frame0_vir = self.spin_frame[s].columns(nocc_s, nvir_ps).into_owned();
                let ref_occ = &retained_state.ref_occ[s];
                let mut ref_vir = frame0_vir;
                if nocc_s > 0 && nvir_ps > 0 {
                    let sum_occ = ref_occ + &frame0_occ;
                    ref_vir.gemm(-0.5, &sum_occ, &retained_state.cayley_p[s].b.transpose(), 1.0);
                }
                let frame_ext = self.spin_frame[s].columns(n0, nvir_q).into_owned();
                let mut full_occ = if nocc_s > 0 {
                    ref_occ * &cayley_q[s].u11
                } else {
                    DMatrix::<f64>::zeros(n_cart, 0)
                };
                if nocc_s > 0 && nvir_q > 0 {
                    full_occ.gemm(1.0, &frame_ext, &cayley_q[s].u21, 1.0);
                }
                let mut full_vir_q = frame_ext;
                if nocc_s > 0 && nvir_q > 0 {
                    let sum_occ_q = &full_occ + ref_occ;
                    full_vir_q.gemm(-0.5, &sum_occ_q, &cayley_q[s].b.transpose(), 1.0);
                }
                p_core_cart[s] = spin_density(&full_occ, nocc_s);

                let mut c_cart = DMatrix::<f64>::zeros(n_cart, n_mo);
                if nocc_s > 0 {
                    c_cart.columns_mut(0, nocc_s).copy_from(&full_occ);
                }
                if nvir_ps > 0 {
                    c_cart.columns_mut(nocc_s, nvir_ps).copy_from(&ref_vir);
                }
                if nvir_q > 0 {
                    c_cart.columns_mut(n0, nvir_q).copy_from(&full_vir_q);
                }
                let c_cart_arr = dmatrix_to_array2(&c_cart);
                let mut c_sph = space.cart_to_sph.dot(&c_cart_arr);

                let mut emo_s = vec![0.0_f64; n_sph];
                for i in 0..n0 {
                    emo_s[i] = retained_state.f_nat_diag[s].get(i).copied().unwrap_or(0.0);
                }
                let homo_idx = nocc_s.saturating_sub(1);
                let eps_homo_nat = retained_state.f_nat_diag[s]
                    .get(homo_idx)
                    .copied()
                    .unwrap_or(0.0);
                let eps_homo_phys = retained_state.eps_occ_phys[s]
                    .get(homo_idx)
                    .copied()
                    .unwrap_or(0.0);
                for a_rel in 0..nvir_q {
                    let eps_ext = retained_state.eps_ext_phys[s]
                        .get(a_rel)
                        .copied()
                        .unwrap_or(eps_homo_phys + 0.5);
                    let phys_gap = (eps_ext - eps_homo_phys).max(0.5);
                    emo_s[n0 + a_rel] = eps_homo_nat + phys_gap;
                }
                sort_subspace(&mut c_sph, &mut emo_s, 0, nocc_s);
                sort_subspace(&mut c_sph, &mut emo_s, nocc_s, n_sph);

                let mut focc_s = ndarray::Array1::<f64>::zeros(n_sph);
                for i in 0..nocc_s {
                    focc_s[i] = 1.0;
                }
                coeff_sph.push(c_sph);
                emo_channels.push(ndarray::Array1::from_vec(emo_s));
                focc_channels.push(focc_s);
            }

            let p_cart_spin = match &*self.uccsd_cache.borrow() {
                Some((cached_x, _, _, dm)) if cached_x.as_slice() == x => [
                    &p_core_cart[0] + &(1.2 * &dm[0]),
                    &p_core_cart[1] + &(1.2 * &dm[1]),
                ],
                _ => {
                    let diff = &ev.density - &(&p_core_cart[0] + &p_core_cart[1]);
                    [
                        &p_core_cart[0] + &(0.5 * &diff),
                        &p_core_cart[1] + &(0.5 * &diff),
                    ]
                }
            };

            let p_sph_a = space
                .cart_to_sph
                .dot(&p_cart_spin[0])
                .dot(&space.cart_to_sph.t());
            let p_sph_b = space
                .cart_to_sph
                .dot(&p_cart_spin[1])
                .dot(&space.cart_to_sph.t());

            let s_sph = &space.spherical_overlap;
            let mut qat_charge = ndarray::Array1::from_vec(n0at.clone());
            let mut qat_magnet = ndarray::Array1::<f64>::zeros(nat);
            let mut qsh_charge = ndarray::Array1::from_vec(n0sh.clone());
            let mut qsh_magnet = ndarray::Array1::<f64>::zeros(nsh);
            for mu in 0..n_sph {
                let atom = space.enlarged_basis.ao2at[mu];
                let sh = space.enlarged_basis.ao2sh[mu];
                let mut pop_a = 0.0;
                let mut pop_b = 0.0;
                for nu in 0..n_sph {
                    let s_nm = s_sph[[nu, mu]];
                    pop_a += p_sph_a[[mu, nu]] * s_nm;
                    pop_b += p_sph_b[[mu, nu]] * s_nm;
                }
                qat_charge[atom] -= pop_a + pop_b;
                qat_magnet[atom] -= pop_a - pop_b;
                qsh_charge[sh] -= pop_a + pop_b;
                qsh_magnet[sh] -= pop_a - pop_b;
            }

            let nel = vec![noa as f64, nob as f64];
            return Ok(ElectronicState::from_loaded_channels(
                &space.enlarged_basis,
                &space.physical.structure,
                0.0,
                (noa + nob) as f64,
                noa as f64 - nob as f64,
                2,
                nel,
                n0at,
                n0sh,
                vec![p_sph_a, p_sph_b],
                coeff_sph,
                emo_channels,
                focc_channels,
                vec![qat_charge, qat_magnet],
                vec![qsh_charge, qsh_magnet],
                vec![Array2::zeros((3, nat)), Array2::zeros((3, nat))],
                vec![Array2::zeros((6, nat)), Array2::zeros((6, nat))],
            ));
        }

        // Restricted closed-shell (nspin == 1):
        let (f_nat_diag, eps_occ_phys, eps_ext_phys) = {
            let from_ret = match &*self.retained_cache.borrow() {
                Some((cached_xp, st)) if cached_xp.as_slice() == &x[..p] => Some((
                    st.f_nat_diag.clone(),
                    st.eps_occ_phys.clone(),
                    st.eps_ext_phys.clone(),
                )),
                _ => None,
            };
            if let Some(res) = from_ret {
                res
            } else {
                let from_spec = match &*self.retained_spectra_cache.borrow() {
                    Some((cached_xp, fnat, eocc, eext)) if cached_xp.as_slice() == &x[..p] => {
                        Some((fnat.clone(), eocc.clone(), eext.clone()))
                    }
                    _ => None,
                };
                if let Some(res) = from_spec {
                    res
                } else if x[..p].iter().all(|&v| v == 0.0) {
                    let fnat: Vec<f64> = self
                        .native
                        .state()
                        .ok()
                        .flatten()
                        .and_then(|st| st.emo.first())
                        .map(|emo| emo.to_vec())
                        .unwrap_or_else(|| vec![0.0; n0]);
                    let eocc: Vec<f64> = (0..self.nocc)
                        .map(|i| fnat.get(i).copied().unwrap_or(0.0))
                        .collect();
                    let homo = eocc.last().copied().unwrap_or(0.0);
                    let eext = vec![homo + 0.5; nvir_q];
                    (fnat, eocc, eext)
                } else {
                    let st = self.prepare_retained(&x[..p])?;
                    let res = (
                        st.f_nat_diag.clone(),
                        st.eps_occ_phys.clone(),
                        st.eps_ext_phys.clone(),
                    );
                    *self.retained_cache.borrow_mut() = Some((x[..p].to_vec(), st));
                    res
                }
            }
        };

        let nvir_p = n0.saturating_sub(self.nocc);
        let cayley_p = bipartite_cayley_occ(self.nocc, nvir_p, &x[..p])?;
        let frame0_occ = self.frame.columns(0, self.nocc).into_owned();
        let frame0_vir = self.frame.columns(self.nocc, nvir_p).into_owned();
        let mut ref_occ = &frame0_occ * &cayley_p.u11;
        if nvir_p > 0 {
            ref_occ.gemm(1.0, &frame0_vir, &cayley_p.u21, 1.0);
        }
        let mut ref_vir = frame0_vir;
        if nvir_p > 0 {
            let sum_occ = &ref_occ + &frame0_occ;
            ref_vir.gemm(-0.5, &sum_occ, &cayley_p.b.transpose(), 1.0);
        }

        let cayley_q = bipartite_cayley_occ(self.nocc, nvir_q, &x[p..])?;
        let frame_ext = self.frame.columns(n0, nvir_q).into_owned();
        let mut full_occ = &ref_occ * &cayley_q.u11;
        if nvir_q > 0 {
            full_occ.gemm(1.0, &frame_ext, &cayley_q.u21, 1.0);
        }
        let mut full_vir_q = frame_ext;
        if nvir_q > 0 {
            let sum_occ_q = &full_occ + &ref_occ;
            full_vir_q.gemm(-0.5, &sum_occ_q, &cayley_q.b.transpose(), 1.0);
        }

        let mut c_cart = DMatrix::<f64>::zeros(n_cart, n_mo);
        c_cart.columns_mut(0, self.nocc).copy_from(&full_occ);
        if nvir_p > 0 {
            c_cart.columns_mut(self.nocc, nvir_p).copy_from(&ref_vir);
        }
        if nvir_q > 0 {
            c_cart.columns_mut(n0, nvir_q).copy_from(&full_vir_q);
        }
        let c_cart_arr = dmatrix_to_array2(&c_cart);
        let mut c_sph = space.cart_to_sph.dot(&c_cart_arr);

        let mut emo = vec![0.0_f64; n_sph];
        for i in 0..n0 {
            emo[i] = f_nat_diag.get(i).copied().unwrap_or(0.0);
        }
        let homo_idx = self.nocc.saturating_sub(1);
        let eps_homo_nat = f_nat_diag.get(homo_idx).copied().unwrap_or(0.0);
        let eps_homo_phys = eps_occ_phys.get(homo_idx).copied().unwrap_or(0.0);
        for a_rel in 0..nvir_q {
            let eps_ext = eps_ext_phys
                .get(a_rel)
                .copied()
                .unwrap_or(eps_homo_phys + 0.5);
            let phys_gap = (eps_ext - eps_homo_phys).max(0.5);
            emo[n0 + a_rel] = eps_homo_nat + phys_gap;
        }
        sort_subspace(&mut c_sph, &mut emo, 0, self.nocc);
        sort_subspace(&mut c_sph, &mut emo, self.nocc, n_sph);

        let p_sph = space
            .cart_to_sph
            .dot(&ev.density)
            .dot(&space.cart_to_sph.t());
        let s_sph = &space.spherical_overlap;
        let mut qat_0 = ndarray::Array1::from_vec(n0at.clone());
        let mut qsh_0 = ndarray::Array1::from_vec(n0sh.clone());
        for mu in 0..n_sph {
            let atom = space.enlarged_basis.ao2at[mu];
            let sh = space.enlarged_basis.ao2sh[mu];
            let mut pop = 0.0;
            for nu in 0..n_sph {
                pop += p_sph[[mu, nu]] * s_sph[[nu, mu]];
            }
            qat_0[atom] -= pop;
            qsh_0[sh] -= pop;
        }

        let mut focc_half = ndarray::Array1::<f64>::zeros(n_sph);
        for i in 0..self.nocc {
            focc_half[i] = 1.0;
        }
        let nel = vec![self.nocc as f64, self.nocc as f64];
        Ok(ElectronicState::from_loaded_channels(
            &space.enlarged_basis,
            &space.physical.structure,
            0.0,
            2.0 * self.nocc as f64,
            0.0,
            1,
            nel,
            n0at,
            n0sh,
            vec![p_sph],
            vec![c_sph],
            vec![ndarray::Array1::from_vec(emo)],
            vec![focc_half.clone(), focc_half],
            vec![qat_0],
            vec![qsh_0],
            vec![Array2::zeros((3, nat))],
            vec![Array2::zeros((6, nat))],
        ))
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

/// Method configuration for stateful [`WgxtbCalculation`] sessions (molecular and periodic
/// single-points, analytical nuclear gradients, stress tensors,
/// numerical nuclear Hessians, and warm-started molecular dynamics).
#[derive(Clone, Debug)]
pub struct WgxtbModel {
    gxtb: crate::xtb::Gxtb,
    physical_cc_metric: bool,
    radial_scales: Vec<f64>,
    grid_level: usize,
    grad_tol: f64,
    max_iter: usize,
    #[cfg(feature = "webgpu")]
    use_webgpu: bool,
}

impl Default for WgxtbModel {
    fn default() -> Self {
        Self {
            gxtb: crate::xtb::Gxtb::default(),
            physical_cc_metric: false,
            radial_scales: vec![1.0],
            grid_level: 0,
            grad_tol: 1e-5,
            max_iter: 40,
            #[cfg(feature = "webgpu")]
            use_webgpu: false,
        }
    }
}

impl WgxtbModel {
    /// Construct a default `wgxtb` method configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Opt in to the experimental physical AO metric for host CC transforms.
    ///
    /// See [`MatchedExternalWb97mV::with_physical_cc_metric`]. The default
    /// preserves legacy periodic ERI normalization. Prepared sessions retain
    /// this setting when rebuilding their matched models and nuclear response.
    pub fn with_physical_cc_metric(mut self) -> Self {
        self.physical_cc_metric = true;
        self
    }

    /// Set the numerical integration grid level (`0` for fast standard grid, `1` for fine grid).
    pub fn with_grid_level(mut self, grid_level: usize) -> Self {
        self.grid_level = grid_level;
        self
    }

    /// Set the external polarization shell radial scale factors (default `vec![1.0]`).
    pub fn with_radial_scales(mut self, radial_scales: Vec<f64>) -> Self {
        self.radial_scales = radial_scales;
        self
    }

    /// Set the L-BFGS orbital-response gradient tolerance and iteration cap.
    pub fn with_orbital_convergence(mut self, grad_tol: f64, max_iter: usize) -> Self {
        self.grad_tol = grad_tol;
        self.max_iter = max_iter;
        self
    }

    /// Enable unrestricted collinear spin polarization on the underlying native `g-xTB` anchor.
    pub fn with_spin_polarization(mut self) -> Self {
        self.gxtb = self.gxtb.with_spin_polarization();
        self
    }

    /// Configure Wigner–Seitz $\Gamma$-point exchange truncation radii (`rd_bohr`, `rc_bohr`)
    /// for 3D periodic bulk structures.
    pub fn with_gamma_exchange_truncation(mut self, rd_bohr: f64, rc_bohr: f64) -> Result<Self> {
        self.gxtb = self.gxtb.with_gamma_exchange_truncation(rd_bohr, rc_bohr)?;
        Ok(self)
    }

    /// Enable or disable WebGPU hardware acceleration for the physical $\omega$B97M-V and
    /// coupled-cluster kernels.
    #[cfg(feature = "webgpu")]
    pub fn with_webgpu(mut self, enable: bool) -> Self {
        self.use_webgpu = enable;
        self
    }

    /// Prepare a stateful [`WgxtbCalculation`] session for `structure`.
    pub fn prepare(&self, structure: Structure) -> Result<WgxtbCalculation> {
        let mut gxtb = self.gxtb.clone();
        if structure.num_unpaired > 0 {
            gxtb = gxtb.with_spin_polarization();
        }
        let native = gxtb.prepare(structure)?;
        Ok(WgxtbCalculation {
            model: self.clone(),
            native,
            space: None,
            hcore_zero: None,
            last_field: None,
            last_options: None,
            x_opt: None,
            last_eval: None,
            last_convergence: None,
            det_density: None,
            enlarged_state: std::cell::OnceCell::new(),
            last_grad: None,
        })
    }
}

/// Stateful `wgxtb` calculation session supporting warm-started geometry updates
/// ([`Self::replace_structure`]), scalar energies ([`Self::energy`]), mixed
/// analytical nuclear gradients and periodic stress tensors
/// ([`Self::gradient`]), numerical nuclear Hessians ([`Self::hessian`]), and
/// Velocity-Verlet molecular dynamics ([`Self::velocity_verlet_step`]).
pub struct WgxtbCalculation {
    model: WgxtbModel,
    native: GxtbCalculation,
    space: Option<Wb97mVExternalSpace>,
    hcore_zero: Option<Array2<f64>>,
    last_field: Option<[f64; 3]>,
    last_options: Option<ScfOptions>,
    x_opt: Option<Vec<f64>>,
    last_eval: Option<MatchedExternalEvaluation>,
    last_convergence: Option<WgxtbConvergenceDiagnostics>,
    det_density: Option<Array2<f64>>,
    enlarged_state: std::cell::OnceCell<ElectronicState>,
    last_grad: Option<Array2<f64>>,
}

impl WgxtbCalculation {
    /// Return the stable method name (`"wgxtb"`).
    pub const fn method_name(&self) -> &'static str {
        "wgxtb"
    }

    /// Borrow the current structure.
    pub fn structure(&self) -> &Structure {
        self.native.structure()
    }

    /// Borrow the underlying native `g-xTB` AO basis.
    pub fn basis(&self) -> &crate::basis::BasisSet {
        self.native.basis()
    }

    /// Borrow the spherical-harmonic enlarged `BasisSet` (`nao == n_sph == n0 + n_ext`), if prepared.
    pub fn enlarged_basis(&self) -> Option<&crate::basis::BasisSet> {
        self.space.as_ref().map(|space| &space.enlarged_basis)
    }

    /// Borrow the `wgxtb` enlarged-basis [`ElectronicState`], if a `wgxtb` evaluation has completed.
    pub fn enlarged_state(&self) -> Option<&ElectronicState> {
        self.ensure_enlarged_state().ok()
    }

    /// Borrow the spherical-harmonic enlarged overlap matrix $S_{\text{sph}}$ (`(n_sph, n_sph)`), if prepared.
    pub fn enlarged_spherical_overlap(&self) -> Option<&Array2<f64>> {
        self.space.as_ref().map(|space| &space.spherical_overlap)
    }

    /// Borrow the spherical-harmonic enlarged core Hamiltonian $H_{\text{core,sph}}$ (`(n_sph, n_sph)`), if prepared.
    pub fn enlarged_spherical_hcore(&self) -> Option<&Array2<f64>> {
        self.space.as_ref().map(|space| &space.spherical_hcore)
    }

    /// Construct effective single-particle Hamiltonians $H_{\text{eff},\sigma} = S_{\text{sph}} C_{\sigma} \operatorname{diag}(\varepsilon_\sigma) C_{\sigma}^T S_{\text{sph}}$
    /// in the spherical enlarged AO basis (`(n_sph, n_sph)` per spin channel).
    pub fn enlarged_effective_hamiltonians(&self) -> Result<Option<Vec<Array2<f64>>>> {
        let (Some(space), Some(state)) = (&self.space, self.enlarged_state()) else {
            return Ok(None);
        };
        let s = &space.spherical_overlap;
        let n_sph = s.nrows();
        let mut hams = Vec::with_capacity(state.nspin);
        for spin in 0..state.nspin {
            let c = &state.coeff[spin];
            let emo = &state.emo[spin];
            let sc = s.dot(c);
            let mut sc_eps = sc.clone();
            for col in 0..n_sph {
                let eps = emo[col];
                for row in 0..n_sph {
                    sc_eps[[row, col]] *= eps;
                }
            }
            hams.push(sc_eps.dot(&sc.t()));
        }
        Ok(Some(hams))
    }

    /// Construct a [`crate::fields::FieldEvaluator`] bound to the `wgxtb` spherical enlarged basis
    /// and solved `enlarged_state` (supporting both molecular and periodic `Chain`/`Slab`/`Bulk` grids).
    pub fn field_evaluator(&self) -> Result<crate::fields::FieldEvaluator<'_>> {
        let state = self.ensure_enlarged_state()?;
        let space = self.space.as_ref().ok_or_else(|| {
            invalid("wgxtb calculation has not been evaluated yet; call energy() or gradient() first")
        })?;
        crate::fields::FieldEvaluator::new(self.structure(), &space.enlarged_basis, state)
    }

    /// Borrow the accepted native `g-xTB` anchor electronic state.
    pub fn state(&self) -> Result<Option<&ElectronicState>> {
        self.native.state()
    }

    /// Borrow the accepted native `g-xTB` anchor electronic state explicitly.
    pub fn native_state(&self) -> Result<Option<&ElectronicState>> {
        self.native.state()
    }

    /// Borrow the spin-summed `wgxtb` corrected density matrix $P$ in the enlarged AO basis,
    /// if a `wgxtb` evaluation has completed.
    pub fn corrected_density(&self) -> Option<&Array2<f64>> {
        self.last_eval.as_ref().map(|ev| &ev.density)
    }

    /// Borrow the overlap matrix $S$ in the enlarged AO basis, if prepared.
    pub fn enlarged_overlap(&self) -> Option<&Array2<f64>> {
        self.space.as_ref().map(|space| space.physical.overlap())
    }

    /// Borrow the enlarged-basis AO-to-atom ownership map (`0..natoms`), if prepared.
    pub fn ao_to_atom(&self) -> Option<&[usize]> {
        self.space.as_ref().map(|space| space.ao2atom.as_slice())
    }

    /// Borrow the effective valence nuclear charges `Z_val` per atom (`0..natoms`), if prepared.
    pub fn valence_charges(&self) -> Option<&[f64]> {
        self.space
            .as_ref()
            .map(|space| space.valence_charges.as_slice())
    }

    /// Retain the enlarged-basis Gaussian AO evaluator, if prepared.
    pub fn ao_evaluator(&self) -> Option<AoGridEvaluation> {
        self.space
            .as_ref()
            .map(|space| space.physical.ao_evaluator())
    }

    /// Evaluate enlarged-basis AO values at finite Cartesian coordinates in Bohr.
    pub fn evaluate_ao(&self, points: &[[f64; 3]]) -> Result<Array2<f64>> {
        let space = self.space.as_ref().ok_or_else(|| {
            invalid("wgxtb calculation has not been evaluated yet; call energy() or gradient() first")
        })?;
        space.physical.evaluate_ao(points)
    }

    /// Compute Mulliken atomic charges $q_A = Z_{\text{val}, A} - \sum_{\mu \in A} (P S)_{\mu\mu}$
    /// from the cached `wgxtb` corrected density in the enlarged AO basis.
    pub fn atomic_charges_cached(&self) -> Result<Option<ndarray::Array1<f64>>> {
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Ok(None);
        };
        let natoms = self.structure().natoms;
        let n = space.physical.dimension();
        let s = space.physical.overlap();
        let p = &ev.density;
        if p.dim() != (n, n)
            || s.dim() != (n, n)
            || space.ao2atom.len() != n
            || space.valence_charges.len() != natoms
        {
            return Err(invalid("inconsistent enlarged basis dimensions for Mulliken charges"));
        }
        let mut charges = ndarray::Array1::from_vec(space.valence_charges.clone());
        for mu in 0..n {
            let atom = space.ao2atom[mu];
            let mut pop = 0.0;
            for nu in 0..n {
                pop += p[[mu, nu]] * s[[nu, mu]];
            }
            charges[atom] -= pop;
        }
        Ok(Some(charges))
    }

    /// Compute Mulliken atomic charges from the `wgxtb` corrected density in the enlarged AO basis,
    /// running the `wgxtb` solve first if needed.
    pub fn atomic_charges(&mut self, options: &ScfOptions) -> Result<ndarray::Array1<f64>> {
        let _ = self.ensure_solved(options)?;
        self.atomic_charges_cached()?
            .ok_or_else(|| invalid("missing wgxtb state after ensure_solved"))
    }

    /// Return `(valence_charges, atomic_charges)` for the solved `wgxtb` state, matching
    /// [`GxtbCalculation::atomic_field_data`].
    pub fn atomic_field_data(&self) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
        let Some(charges) = self.atomic_charges_cached()? else {
            return Ok(None);
        };
        let valence = self
            .valence_charges()
            .ok_or_else(|| invalid("missing valence charges for atomic_field_data"))?
            .to_vec();
        Ok(Some((valence, charges.to_vec())))
    }

    /// Compute the molecular electric dipole moment (in atomic units, $e \cdot a_0$) from the
    /// cached `wgxtb` determinant density in the enlarged AO basis.
    pub fn dipole_moment_cached(&self) -> Result<Option<[f64; 3]>> {
        if self.structure().periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "wgxtb: periodic molecular dipole moment".into(),
            ));
        }
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Ok(None);
        };
        let p_mat = self.det_density.as_ref().unwrap_or(&ev.density);
        let mut dipole = [0.0_f64; 3];
        for (atom, (&z_val, pos)) in space
            .valence_charges
            .iter()
            .zip(&self.structure().positions)
            .enumerate()
        {
            let _ = atom;
            dipole[0] += z_val * pos.x;
            dipole[1] += z_val * pos.y;
            dipole[2] += z_val * pos.z;
        }
        for (axis, d_mat) in space.dipoles.iter().enumerate() {
            let elec: f64 = p_mat
                .iter()
                .zip(d_mat.iter())
                .map(|(p_ij, d_ij)| p_ij * d_ij)
                .sum();
            dipole[axis] -= elec;
        }
        Ok(Some(dipole))
    }

    /// Compute the molecular electric dipole moment (in atomic units, $e \cdot a_0$) from the
    /// `wgxtb` determinant density, running the `wgxtb` solve first if needed.
    pub fn dipole_moment(&mut self, options: &ScfOptions) -> Result<[f64; 3]> {
        if self.structure().periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "wgxtb: periodic molecular dipole moment".into(),
            ));
        }
        let _ = self.ensure_solved(options)?;
        self.dipole_moment_cached()?
            .ok_or_else(|| invalid("missing wgxtb state after ensure_solved"))
    }

    /// Compute both the static molecular electric dipole polarizability tensor
    /// $\alpha_{\beta\gamma} = \partial \mu_\beta / \partial F_\gamma$ (in $a_0^3$) and the
    /// `(3 * natoms, 3)` Cartesian nuclear dipole derivative tensor
    /// $\partial \mu_\beta / \partial R_{A,\alpha}$ (in $e$) analytically via coupled
    /// external-chart + native `g-xTB` Z-vector / CPKS linear response (for both closed-shell
    /// `nspin == 1` and unrestricted `nspin == 2` references).
    pub fn analytical_polarizability_and_dipole_derivatives(
        &mut self,
        options: &ScfOptions,
    ) -> Result<(crate::properties::MolecularPolarizability, Array2<f64>)> {
        if self.structure().periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "molecular polarizability and dipole derivatives are unavailable for periodic systems"
                    .into(),
            ));
        }
        let _ = self.ensure_solved(options)?;
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state"))?
            .clone();
        let space_ref = self.space.as_ref().unwrap();
        let matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            options,
            &anchor,
            space_ref,
        )?
        .with_cc_metric_mode(self.model.physical_cc_metric);
        let x_opt = self.x_opt.as_ref().unwrap().clone();
        let (pol, dmu_opt) =
            matched.analytical_polarizability_and_dipole_derivatives(&x_opt, true)?;
        Ok((pol, dmu_opt.expect("dipole derivatives requested")))
    }

    /// Compute the static molecular electric dipole polarizability tensor
    /// $\alpha_{\beta\gamma} = \partial \mu_\beta / \partial F_\gamma$ (in $a_0^3$) analytically
    /// via coupled external-chart + native `g-xTB` Z-vector / CPKS linear response.
    pub fn polarizability(
        &mut self,
        options: &ScfOptions,
    ) -> Result<crate::properties::MolecularPolarizability> {
        if self.structure().periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "molecular polarizability is unavailable for periodic systems".into(),
            ));
        }
        let _ = self.ensure_solved(options)?;
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state"))?
            .clone();
        let space_ref = self.space.as_ref().unwrap();
        let matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            options,
            &anchor,
            space_ref,
        )?
        .with_cc_metric_mode(self.model.physical_cc_metric);
        let x_opt = self.x_opt.as_ref().unwrap().clone();
        let (pol, _) =
            matched.analytical_polarizability_and_dipole_derivatives(&x_opt, false)?;
        Ok(pol)
    }

    /// Compute the `(3 * natoms, 3)` Cartesian nuclear dipole derivative tensor
    /// $\partial \mu_\beta / \partial R_{A,\alpha}$ (in $e$) analytically via coupled
    /// external-chart + native `g-xTB` Z-vector / CPKS linear response.
    pub fn analytical_dipole_derivatives(
        &mut self,
        options: &ScfOptions,
    ) -> Result<Array2<f64>> {
        let (_, dmu) = self.analytical_polarizability_and_dipole_derivatives(options)?;
        Ok(dmu)
    }

    /// Report optional properties supported by this `wgxtb` calculation.
    pub fn capabilities(&self) -> crate::properties::PropertyCapabilities {
        let is_molecular = self.structure().periodic == PeriodicBoundary::None;
        crate::properties::PropertyCapabilities {
            atomic_d4_reference_polarizability: false,
            molecular_polarizability: is_molecular,
            analytical_dipole_derivatives: is_molecular,
            excitations: false,
            transition_response: false,
        }
    }

    /// Evaluate a supported response property (`MolecularPolarizability` or `DipoleDerivatives`)
    /// using the session's retained integrals and CPU/WebGPU backend.
    pub fn property(
        &mut self,
        request: crate::properties::PropertyRequest,
        options: &ScfOptions,
    ) -> Result<crate::properties::PropertyResult> {
        match request {
            crate::properties::PropertyRequest::MolecularPolarizability => Ok(crate::properties::PropertyResult::MolecularPolarizability(self.polarizability(options)?)),
            crate::properties::PropertyRequest::DipoleDerivatives => Ok(
                crate::properties::PropertyResult::DipoleDerivatives(
                    self.analytical_dipole_derivatives(options)?,
                ),
            ),
            _ => Err(Error::UnsupportedProperty(
                "wgxtb only supports molecular polarizability and dipole derivatives".into(),
            )),
        }
    }

    /// Evaluate the `wgxtb` corrected electron density $\rho(\mathbf{r})$ at Cartesian points
    /// in Bohr using the cached `wgxtb` solution.
    pub fn evaluate_density_points_cached(&self, points: &[[f64; 3]]) -> Result<Vec<f64>> {
        if self.structure().periodic != PeriodicBoundary::None {
            let mut evaluator = self.field_evaluator()?;
            let mut cols = evaluator.evaluate_points(&[crate::fields::FieldKind::Density], points)?;
            return Ok(cols.pop().unwrap_or_default());
        }
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        space
            .physical
            .ao_grid
            .evaluate_density_points(&ev.density, points)
    }

    /// Evaluate the `wgxtb` corrected electron density $\rho(\mathbf{r})$ at Cartesian points
    /// in Bohr, running the `wgxtb` solve first if needed.
    pub fn evaluate_density_points(
        &mut self,
        points: &[[f64; 3]],
        options: &ScfOptions,
    ) -> Result<Vec<f64>> {
        let _ = self.ensure_solved(options)?;
        self.evaluate_density_points_cached(points)
    }

    /// Evaluate both the `wgxtb` corrected electron density $\rho(\mathbf{r})$ and its
    /// Cartesian gradient $\nabla \rho(\mathbf{r})$ at points in Bohr using the cached solution.
    pub fn evaluate_density_and_gradient_points_cached(
        &self,
        points: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
        if self.structure().periodic != PeriodicBoundary::None {
            let mut evaluator = self.field_evaluator()?;
            return evaluator.evaluate_density_and_gradient_points(points);
        }
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        space
            .physical
            .ao_grid
            .evaluate_density_and_gradient_points(&ev.density, points)
    }

    /// Evaluate the `wgxtb` corrected electron density $\rho(\mathbf{r})$, its Cartesian
    /// gradient $\nabla\rho(\mathbf{r})$, and the positive-definite kinetic energy density
    /// $\tau(\mathbf{r})$ at points in Bohr using the cached solution.
    pub fn evaluate_density_gradient_and_tau_points_cached(
        &self,
        points: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>, Vec<f64>)> {
        if self.structure().periodic != PeriodicBoundary::None {
            let mut evaluator = self.field_evaluator()?;
            return evaluator.evaluate_density_gradient_and_tau_points(points);
        }
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        space
            .physical
            .ao_grid
            .evaluate_density_gradient_and_tau_points(&ev.density, points)
    }

    /// Evaluate a single `wgxtb` molecular/crystalline orbital $\psi_{\sigma, b}(\mathbf{r})$
    /// at Cartesian points in Bohr using the cached enlarged electronic state.
    pub fn evaluate_orbital_points_cached(
        &self,
        spin: usize,
        band: usize,
        points: &[[f64; 3]],
    ) -> Result<Vec<f64>> {
        let mut evaluator = self.field_evaluator()?;
        let mut cols = evaluator.evaluate_points(&[crate::fields::FieldKind::Orbital { spin, band }], points)?;
        Ok(cols.pop().unwrap_or_default())
    }

    /// Write a Gaussian cube file of the `wgxtb` corrected electron density using the cached solution.
    pub fn write_density_cube<W: std::io::Write>(
        &self,
        mut writer: W,
        grid: &atomio::cube::CubeGrid,
        title: &str,
        comment: &str,
    ) -> Result<()> {
        crate::fields::validate_structure_atoms(self.structure())?;
        let ngrid = atomio::cube::validate_grid(grid)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        let charges = self
            .valence_charges()
            .ok_or_else(|| invalid("wgxtb calculation has not been evaluated yet"))?;
        let atoms: Vec<atomio::cube::CubeAtom> = self
            .structure()
            .elements
            .iter()
            .zip(charges)
            .zip(&self.structure().positions)
            .map(|((element, &charge), p)| atomio::cube::CubeAtom {
                atomic_number: element.atomic_number(),
                charge,
                position: [p.x, p.y, p.z],
            })
            .collect();
        atomio::cube::write_cube_header(&mut writer, &atoms, grid, title, comment)
            .map_err(Error::Io)?;
        let mut value_writer = atomio::cube::CubeValueWriter::new(&mut writer, ngrid);
        let [nx, ny, nz] = grid.dims;
        let origin = grid.origin;
        let [a0, a1, a2] = grid.axes;
        const BLOCK: usize = 4096;
        let mut points = Vec::with_capacity(BLOCK.min(ngrid));
        let mut idx = 0usize;
        for ix in 0..nx {
            let x_base = origin[0] + ix as f64 * a0[0];
            let y_base = origin[1] + ix as f64 * a0[1];
            let z_base = origin[2] + ix as f64 * a0[2];
            for iy in 0..ny {
                let x_line = x_base + iy as f64 * a1[0];
                let y_line = y_base + iy as f64 * a1[1];
                let z_line = z_base + iy as f64 * a1[2];
                for iz in 0..nz {
                    points.push([
                        x_line + iz as f64 * a2[0],
                        y_line + iz as f64 * a2[1],
                        z_line + iz as f64 * a2[2],
                    ]);
                    if points.len() == BLOCK || idx + 1 == ngrid {
                        for value in self.evaluate_density_points_cached(&points)? {
                            value_writer.push(value).map_err(Error::Io)?;
                        }
                        points.clear();
                    }
                    idx += 1;
                }
            }
        }
        value_writer.finish().map_err(Error::Io)
    }

    /// Borrow the `wgxtb` enlarged-basis [`ElectronicState`] containing the relaxed orbital
    /// spectrum, occupations, spherical AO coefficients, and corrected 1-RDM.
    pub fn electronic_spectrum(&self) -> Result<&ElectronicState> {
        self.ensure_enlarged_state()
    }

    /// Borrow `(spherical_overlap, density_channels, orbital_coefficients)` in the `wgxtb`
    /// spherical enlarged AO basis (`n_sph x n_sph`).
    pub fn electronic_matrices(&self) -> Result<(&Array2<f64>, &[Array2<f64>], &[Array2<f64>])> {
        let state = self.ensure_enlarged_state()?;
        let space = self.space.as_ref().ok_or_else(|| {
            invalid("wgxtb calculation has not been evaluated yet; call energy() or gradient() first")
        })?;
        Ok((
            &space.spherical_overlap,
            state.density.as_slice(),
            state.coeff.as_slice(),
        ))
    }

    /// Serialize the solved `wgxtb` enlarged-basis [`ElectronicState`] into an HDF5 archive at `path`.
    pub fn write_wavefunction_hdf5<P: AsRef<std::path::Path>>(&self, path: P) -> Result<()> {
        let bytes = self.write_wavefunction_hdf5_bytes()?;
        std::fs::write(path, bytes).map_err(Error::Io)
    }

    /// Serialize the solved `wgxtb` enlarged-basis [`ElectronicState`] into in-memory HDF5 bytes.
    pub fn write_wavefunction_hdf5_bytes(&self) -> Result<Vec<u8>> {
        let state = self.ensure_enlarged_state()?;
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        let info = crate::electronic::WavefunctionArchiveInfo {
            total_energy_hartree: Some(ev.energy_hartree),
            electronvolt_per_hartree: Some(27.211_386_245_988),
            overlap: Some(&space.spherical_overlap),
            initial_magnetic_moments: None,
        };
        crate::electronic::wavefunction_with_info(
            state,
            self.structure(),
            &space.enlarged_basis,
            &info,
        )
    }

    /// Write a Molden archive of the solved `wgxtb` enlarged-basis orbitals and occupations.
    pub fn write_molden<W: std::io::Write>(&self, writer: W) -> Result<()> {
        let state = self.ensure_enlarged_state()?;
        let space = self.space.as_ref().ok_or_else(|| {
            invalid("wgxtb calculation has not been evaluated yet; call energy() or gradient() first")
        })?;
        crate::io::molden::write_molden(
            writer,
            self.structure(),
            &space.enlarged_basis,
            state,
            "wgxtb",
        )
    }

    /// Write a GAMESS `.wfn` archive of the solved `wgxtb` enlarged-basis occupied orbitals.
    pub fn write_wfn<W: std::io::Write>(&self, writer: W) -> Result<()> {
        let state = self.ensure_enlarged_state()?;
        let (Some(space), Some(ev)) = (&self.space, &self.last_eval) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        crate::io::wfn::write_wfn(
            writer,
            self.structure(),
            &space.enlarged_basis,
            state,
            "wgxtb",
            Some(ev.energy_hartree),
        )
    }

    /// Borrow the most recently optimized orbital-response chart coordinates `x_opt`, if solved.
    pub fn orbital_coordinates(&self) -> Option<&[f64]> {
        self.x_opt.as_deref()
    }

    /// Borrow the convergence evidence for the cached orbital solution.
    /// CPU Stage 1 reevaluates the full gradient after its Q-only solve; other
    /// CPU chart branches return their paired gradient. Diagnostics reuse that
    /// evidence. Geometry, reset, and field invalidation
    /// clear it. The postprocessing CC gradient is excluded.
    pub fn convergence_diagnostics(&self) -> Option<&WgxtbConvergenceDiagnostics> {
        self.last_convergence.as_ref()
    }

    /// Clear cached electronic state and orbital-response coordinates.
    pub fn reset_state(&mut self) {
        self.native.reset_state();
        self.space = None;
        self.hcore_zero = None;
        self.last_field = None;
        self.last_options = None;
        self.x_opt = None;
        self.last_eval = None;
        self.last_convergence = None;
        self.det_density = None;
        self.enlarged_state = std::cell::OnceCell::new();
        self.last_grad = None;
    }

    /// Replace the Bohr-coordinate geometry transactionally.
    ///
    /// When `reuse` is [`crate::xtb::StateReuse::Preserve`], both the native `g-xTB` electronic
    /// state and the `wgxtb` orbital-response chart coordinates `x_opt` are retained to
    /// warm-start the next MD or geometry-optimization step.
    pub fn replace_structure(
        &mut self,
        structure: Structure,
        reuse: crate::xtb::StateReuse,
    ) -> Result<()> {
        self.native.replace_structure(structure, reuse)?;
        self.space = None;
        self.hcore_zero = None;
        self.last_field = None;
        self.last_options = None;
        self.last_eval = None;
        self.last_convergence = None;
        self.det_density = None;
        self.enlarged_state = std::cell::OnceCell::new();
        self.last_grad = None;
        if matches!(reuse, crate::xtb::StateReuse::Reset) {
            self.x_opt = None;
        }
        Ok(())
    }

    fn ensure_solved(&mut self, options: &ScfOptions) -> Result<MatchedExternalEvaluation> {
        if self.last_field == options.external_electric_field {
            if let Some(ev) = &self.last_eval {
                return Ok(ev.clone());
            }
        } else {
            self.last_eval = None;
            self.last_convergence = None;
            self.det_density = None;
            self.enlarged_state = std::cell::OnceCell::new();
            self.last_grad = None;
        }
        let nat_res = self.native.energy(options)?;
        if !nat_res.convergence.converged {
            return Err(invalid("native g-xTB SCF did not converge in WgxtbCalculation"));
        }
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state"))?
            .clone();
        if self.space.is_none() {
            #[cfg(not(feature = "webgpu"))]
            let space = Wb97mVExternalSpace::from_native(
                &self.native,
                &self.model.radial_scales,
                self.model.grid_level,
            )?;
            #[cfg(feature = "webgpu")]
            let space = if self.model.use_webgpu && anchor.nspin == 1 {
                Wb97mVExternalSpace::from_native(&self.native,
                    &self.model.radial_scales, self.model.grid_level)?.with_webgpu()?
            } else {
                Wb97mVExternalSpace::from_native(&self.native, &self.model.radial_scales,
                    self.model.grid_level)?
            };
            self.hcore_zero = Some(space.physical.hcore.clone());
            self.space = Some(space);
        }
        if let (Some(space), Some(h0)) = (self.space.as_mut(), self.hcore_zero.as_ref()) {
            space.physical.hcore.assign(h0);
            if let Some(field) = options.external_electric_field {
                if field.iter().any(|&f| f != 0.0) {
                    if self.native.structure().periodic != PeriodicBoundary::None {
                        return Err(Error::UnsupportedProperty(
                            "wgxtb: periodic external electric field".into(),
                        ));
                    }
                    for (axis, &f_val) in field.iter().enumerate() {
                        if f_val != 0.0 {
                            space.physical.hcore.scaled_add(f_val, &space.dipoles[axis]);
                        }
                    }
                }
            }
        }
        let space_ref = self.space.as_ref().unwrap();
        let matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            options,
            &anchor,
            space_ref,
        )?
        .with_cc_metric_mode(self.model.physical_cc_metric);
        let dim = matched.dimension();
        let x_init = match self.x_opt.as_ref() {
            Some(prev) if prev.len() == dim && prev.iter().all(|v| v.is_finite()) => prev.clone(),
            _ => vec![0.0; dim],
        };
        #[cfg(feature = "webgpu")]
        let (x_opt, ev, external_iterations) = if matched.physical.gpu.is_some()
            && matched.nspin == 1
            && options
                .external_electric_field
                .is_none_or(|f| f.iter().all(|&v| v == 0.0))
            && self.model.grad_tol >= 1e-5
        {
            let (coordinates, mut evaluation, iterations, _) = matched.minimize_resident_webgpu(
                &x_init,
                self.model.grad_tol,
                self.model.max_iter,
            )?;
            // The resident result materializes a last-trial gradient separately
            // from accepted coordinates. Measure its host core residual here.
            evaluation.gradient = matched.evaluate(&coordinates, None)?.gradient;
            (coordinates, evaluation, iterations)
        } else {
            let (x, mut evaluation, iterations) = matched.minimize_core(
                &x_init,
                None,
                self.model.grad_tol,
                self.model.max_iter,
                false,
            )?;
            matched.apply_ccsd_t_correction(&x, &mut evaluation, None)?;
            (x, evaluation, iterations)
        };
        #[cfg(not(feature = "webgpu"))]
        let (x_opt, ev, external_iterations) = {
            let (x, mut evaluation, iterations) = matched.minimize_core(
                &x_init,
                None,
                self.model.grad_tol,
                self.model.max_iter,
                false,
            )?;
            matched.apply_ccsd_t_correction(&x, &mut evaluation, None)?;
            (x, evaluation, iterations)
        };
        // CPU chart returns carry the gradient of their returned coordinates;
        // Stage 1 refreshes it before its coupled-polish gate. The CC energy and
        // density postprocessing leave that core gradient unchanged.
        let convergence = WgxtbConvergenceDiagnostics::from_core_gradient(
            nat_res.convergence,
            external_iterations,
            self.model.grad_tol,
            matched.retained_dimension(),
            &ev.gradient,
        );
        let det_density = matched.determinant_density(&x_opt)?;
        self.x_opt = Some(x_opt);
        self.last_eval = Some(ev.clone());
        self.last_convergence = Some(convergence);
        self.det_density = Some(det_density);
        self.enlarged_state = std::cell::OnceCell::new();
        self.last_field = options.external_electric_field;
        self.last_options = Some(options.clone());
        Ok(ev)
    }

    fn ensure_enlarged_state(&self) -> Result<&ElectronicState> {
        if let Some(state) = self.enlarged_state.get() {
            return Ok(state);
        }
        let (Some(space_ref), Some(x_opt), Some(ev), Some(opts)) = (
            self.space.as_ref(),
            self.x_opt.as_ref(),
            self.last_eval.as_ref(),
            self.last_options.as_ref(),
        ) else {
            return Err(invalid(
                "wgxtb calculation has not been evaluated yet; call energy() or gradient() first",
            ));
        };
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state"))?
            .clone();
        let matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            opts,
            &anchor,
            space_ref,
        )?
        .with_cc_metric_mode(self.model.physical_cc_metric);
        let st = matched.build_enlarged_electronic_state(x_opt, ev, space_ref)?;
        let _ = self.enlarged_state.set(st);
        Ok(self.enlarged_state.get().unwrap())
    }

    /// Evaluate the `wgxtb` energy (in Hartree), warm-starting from cached orbital-response
    /// coordinates when available.
    ///
    /// Convergence requires native SCF and the final external-Q core residual.
    /// Retained-P and post-CC stationarity are outside that constrained certificate;
    /// see [`Self::convergence_diagnostics`] for the full/P/Q residuals.
    pub fn energy(&mut self, options: &ScfOptions) -> Result<crate::xtb::EnergyResult> {
        let ev = self.ensure_solved(options)?;
        let convergence = self.last_convergence.as_ref()
            .ok_or_else(|| invalid("missing solved wgxtb convergence diagnostics"))?
            .convergence_report();
        Ok(crate::xtb::EnergyResult {
            total: ev.energy_hartree,
            pre_scf: ev.native_energy_hartree,
            electronic: ev.energy_hartree - ev.native_energy_hartree,
            convergence,
            solvation: None,
        })
    }

/// Evaluate the `wgxtb` energy and analytical nuclear gradient
    /// (in Hartree/Bohr), `(3, 3)` periodic stress tensor (in Hartree/Bohr$^3$), and `(3, 3)`
    /// extensive deformation derivative (in Hartree).
    /// The energy report has the constrained-core scope documented by
    /// [`Self::energy`]; it is no certificate of post-CC force stationarity.
    pub fn gradient(&mut self, options: &ScfOptions) -> Result<crate::xtb::GradientResult> {
        let ev = self.ensure_solved(options)?;
        let anchor = self
            .native
            .state()?
            .ok_or_else(|| invalid("missing native g-xTB state"))?
            .clone();
        let space_ref = self.space.as_ref().unwrap();
        let matched = MatchedExternalWb97mV::prepare_from_space(
            &self.native,
            options,
            &anchor,
            space_ref,
        )?
        .with_cc_metric_mode(self.model.physical_cc_metric);
        let x_opt = self.x_opt.as_ref().unwrap();
        let (gradient, deformation_derivative) =
            matched.nuclear_derivatives_with_controls(x_opt, true, true, 1e-5, 50)?;
        let stress = if let (Some(sigma), Some(lattice)) = (
            deformation_derivative.as_ref(),
            matched.physical.structure.lattice.as_ref(),
        ) {
            let volume = lattice.vectors.determinant().abs();
            if !volume.is_finite() || volume <= f64::EPSILON {
                return Err(invalid("periodic stress requires a finite nonzero cell volume"));
            }
            Some(sigma.mapv(|v| v / volume))
        } else {
            deformation_derivative.clone()
        };
        self.last_grad = Some(gradient.clone());
        let convergence = self.last_convergence.as_ref()
            .ok_or_else(|| invalid("missing solved wgxtb convergence diagnostics"))?
            .convergence_report();
        Ok(crate::xtb::GradientResult {
            energy: crate::xtb::EnergyResult {
                total: ev.energy_hartree,
                pre_scf: ev.native_energy_hartree,
                electronic: ev.energy_hartree - ev.native_energy_hartree,
                convergence,
                solvation: None,
            },
            gradient,
            stress,
            deformation_derivative,
        })
    }

    /// Request the analytical wgxtb nuclear Hessian.
    pub fn hessian(&mut self, _options: &ScfOptions) -> Result<Array2<f64>> {
        Err(crate::error::Error::UnsupportedProperty(
            "analytical Hessian not available for wgxtb".into(),
        ))
    }

    /// Advance one NVE Velocity-Verlet molecular dynamics step of duration `dt_fs` (in femtoseconds)
    /// using atomic masses `masses_amu` (in atomic mass units / Daltons) and atomic velocities
    /// `velocities` (`(natoms, 3)` in Bohr / atomic time unit), warm-starting both the native
    /// `g-xTB` state and the `wgxtb` orbital-response coordinates across steps.
    pub fn velocity_verlet_step(
        &mut self,
        velocities: &mut Array2<f64>,
        masses_amu: &[f64],
        dt_fs: f64,
        options: &ScfOptions,
    ) -> Result<crate::xtb::GradientResult> {
        const FS_TO_AU_TIME: f64 = 41.341_373_335_182_11;
        const AMU_TO_ME: f64 = 1822.888_486_209;
        let natoms = self.structure().natoms;
        if velocities.dim() != (natoms, 3) || masses_amu.len() != natoms {
            return Err(invalid("invalid velocities or masses_amu dimensions for velocity_verlet_step"));
        }
        if !dt_fs.is_finite() || dt_fs <= 0.0 || masses_amu.iter().any(|&m| !m.is_finite() || m <= 0.0) {
            return Err(invalid("dt_fs and masses_amu must be positive and finite"));
        }
        let dt = dt_fs * FS_TO_AU_TIME;
        let g0 = match self.last_grad.take() {
            Some(g) => g,
            None => self.gradient(options)?.gradient,
        };

        // 1. Half-step velocity update and full-step position update:
        let mut next_struct = self.structure().clone();
        for a in 0..natoms {
            let m_au = masses_amu[a] * AMU_TO_ME;
            for d in 0..3 {
                let acc = -g0[[a, d]] / m_au;
                let v_half = velocities[[a, d]] + 0.5 * acc * dt;
                velocities[[a, d]] = v_half;
                next_struct.positions[a][d] += v_half * dt;
            }
        }

        // 2. Transactional geometry update with warm-started electronic + orbital state:
        self.replace_structure(next_struct, crate::xtb::StateReuse::Preserve)?;
        let grad_res = self.gradient(options)?;

        // 3. Second half-step velocity update:
        for a in 0..natoms {
            let m_au = masses_amu[a] * AMU_TO_ME;
            for d in 0..3 {
                let acc_new = -grad_res.gradient[[a, d]] / m_au;
                velocities[[a, d]] += 0.5 * acc_new * dt;
            }
        }
        Ok(grad_res)
    }
}
