//! Nonlinear model-driven matching in an explicit orbital chart.
//!
//! E(p,q)=E_native(p)+E_RHF(p,q)-E_RHF(p,0)+Tr(P(p,q)V).
//! This definition matches the complete native scalar for every p at q=0.
//! All three terms use determinants with the same electron number. The two
//! RHF terms use identical geometry, AO basis, Coulomb integrals and conventions.
//! This is an opt-in H/He restricted research model, NOT an accuracy-certified
//! extension of the original g-xTB fit. Its external physics is explicitly RHF.
//! The native determinant is the normalized projection of the full occupied
//! space into the native AO span. The functional is defined while that
//! projection has full occupied rank; singular projections are rejected.
//! The retained AO subspace is part of the model. Its occupied-orbital gauge
//! and rotations within the external complement cannot change the scalar.
use super::{PhysicalExternalSpace, PhysicalRHF, RevGxtbResponse};
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use crate::xtb::ScfOptions;
use nalgebra::DMatrix;
use ndarray::Array2;

/// Nonlinear scalar, its analytic orbital-coordinate gradient and physical density.
#[derive(Debug, Clone)]
pub struct MatchedExternalEvaluation {
    /// Complete matched energy including an optional one-electron perturbation.
    pub energy_hartree: f64,
    /// Native energy at the retained-space determinant, counted exactly once.
    pub native_energy_hartree: f64,
    /// Physical RHF(full)-RHF(restricted) at the same retained coordinates.
    pub external_increment_hartree: f64,
    /// Explicit Tr(P V), evaluated in the enlarged AO basis.
    pub probe_energy_hartree: f64,
    /// Exact derivative of this scalar with respect to the fixed chart.
    pub gradient: Vec<f64>,
    /// Spin-summed enlarged-space density; Tr(P S) equals the electron count.
    pub density: Array2<f64>,
    /// Retained native determinant density, with the same electron count.
    pub native_density: Array2<f64>,
}
/// Fixed-geometry native/external variational energy with no learned parameters.
/// The borrow prevents replacement of either geometry while this model is used.
pub struct MatchedExternalRHF<'a> {
    native: &'a GxtbCalculation,
    options: &'a ScfOptions,
    physical: &'a PhysicalRHF,
    native_coeff: DMatrix<f64>,
    frame: DMatrix<f64>,
    nocc: usize,
    retained: Vec<(usize, usize)>,
    external: Vec<(usize, usize)>,
    retained_cache: std::cell::RefCell<Option<(Vec<f64>, PreparedRetainedState)>>,
}
fn invalid(s: &str) -> Error {
    Error::InvalidInput(format!("revgxtb external matching: {s}"))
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
// Exact Cayley map: U = (I - K/2)^-1 (I + K/2), dU = (I - K/2)^-1 dK (I + U)/2.
fn cayley_retraction(
    n: usize,
    modes: &[(usize, usize)],
    x: &[f64],
) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    let mut k = DMatrix::<f64>::zeros(n, n);
    for (&(i, a), &v) in modes.iter().zip(x) {
        k[(a, i)] = v;
        k[(i, a)] = -v;
    }
    let id = DMatrix::<f64>::identity(n, n);
    let lu = (&id - 0.5 * &k).lu();
    let u = lu
        .solve(&(&id + 0.5 * &k))
        .ok_or_else(|| invalid("singular Cayley retraction"))?;
    Ok((k, u))
}

// Adjoint Cayley derivative: 4 Tr(M^T dU_m) = 4 Tr(W^T G_m (I + U)/2)
// where (I - K/2)^T W = (I + K/2) W = M.
fn cayley_pullback(
    k: &DMatrix<f64>,
    u: &DMatrix<f64>,
    modes: &[(usize, usize)],
    multiplier: &DMatrix<f64>,
    out: &mut Vec<f64>,
) -> Result<()> {
    if modes.is_empty() {
        return Ok(());
    }
    let n = k.nrows();
    let cols = multiplier.ncols();
    let id = DMatrix::<f64>::identity(n, n);
    let w = (&id + 0.5 * k)
        .lu()
        .solve(multiplier)
        .ok_or_else(|| invalid("singular Cayley derivative"))?;
    for &(i, a) in modes {
        let mut sum = 0.0;
        for j in 0..cols {
            let pi = 0.5 * (if i == j { 1.0 } else { 0.0 } + u[(i, j)]);
            let pa = 0.5 * (if a == j { 1.0 } else { 0.0 } + u[(a, j)]);
            sum += w[(a, j)] * pi - w[(i, j)] * pa;
        }
        out.push(4.0 * sum);
    }
    Ok(())
}

struct PreparedRetainedState {
    kp: DMatrix<f64>,
    up: DMatrix<f64>,
    reference: DMatrix<f64>,
    native_density: Array2<f64>,
    native_energy: f64,
    er: f64,
    base_minus_ref_occ: DMatrix<f64>,
}
impl<'a> MatchedExternalRHF<'a> {
    /// Bind a genuine enlarged AO space to a pure native restricted determinant.
    /// `embedding` maps native AOs into the parent basis. `external` contains
    /// the complete S-orthonormal complement of that native span. Both mappings
    /// are checked against the actual overlap and geometry. This pilot accepts
    /// H/He only; it makes no unverified frozen-core assumption for heavier atoms.
    pub fn prepare(
        native: &'a GxtbCalculation,
        options: &'a ScfOptions,
        anchor: &ElectronicState,
        physical: &'a PhysicalRHF,
        embedding: Array2<f64>,
        external: Array2<f64>,
    ) -> Result<Self> {
        let n0 = native.basis().nao();
        let n = physical.dimension();
        let a = native.structure();
        let b = &physical.structure;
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
            || embedding.dim() != (n, n0)
            || external.dim() != (n, n - n0)
            || embedding.iter().chain(&external).any(|v| !v.is_finite())
            || anchor.coeff[0].dim() != (n0, n0)
        {
            return Err(invalid(
                "incompatible geometry, restricted state or enlarged-space map",
            ));
        }
        let occupations = anchor
            .logical_occupation(0)
            .ok_or_else(|| invalid("missing occupation"))?;
        let nocc = occupations.iter().filter(|v| **v == 2.0).count();
        let electrons: f64 = b
            .elements
            .iter()
            .map(|e| f64::from(e.atomic_number()))
            .sum::<f64>()
            - b.total_charge;
        if nocc == 0
            || nocc > n0
            || occupations.len() != n0
            || (2.0 * nocc as f64 - electrons).abs() > 1e-9
            || occupations
                .iter()
                .enumerate()
                .any(|(i, v)| *v != if i < nocc { 2.0 } else { 0.0 })
        {
            return Err(invalid(
                "requires contiguous occupied 0/2 orbitals and matched electrons",
            ));
        }
        let sn = matrix(native.overlap()?);
        let sp = matrix(&physical.overlap);
        let e = matrix(&embedding);
        let c = matrix(&anchor.coeff[0]);
        if (&e.transpose() * &sp * &e - &sn)
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 2e-9)
            || !metric_identity(&c, &sn)
        {
            return Err(invalid("native embedding changes AO metric"));
        }
        let d = density(&c, nocc);
        if d.dim() != anchor.density[0].dim()
            || d.iter()
                .zip(&anchor.density[0])
                .any(|(a, b)| !b.is_finite() || (a - b).abs() > 1e-9)
        {
            return Err(invalid(
                "native mixed density is not its declared determinant",
            ));
        }
        let mut frame = DMatrix::zeros(n, n);
        frame.columns_mut(0, n0).copy_from(&(&e * &c));
        frame.columns_mut(n0, n - n0).copy_from(&matrix(&external));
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
            physical,
            native_coeff: c,
            frame,
            nocc,
            retained,
            external,
            retained_cache: std::cell::RefCell::new(None),
        })
    }
    /// Bind directly to a pure-Rust [`PhysicalExternalSpace`] constructed from `native`.
    pub fn prepare_from_space(
        native: &'a GxtbCalculation,
        options: &'a ScfOptions,
        anchor: &ElectronicState,
        space: &'a PhysicalExternalSpace,
    ) -> Result<Self> {
        Self::prepare(
            native,
            options,
            anchor,
            &space.physical,
            space.embedding.clone(),
            space.external.clone(),
        )
    }
    /// Number of native occupied/virtual coordinates, preceding all external modes.
    pub fn retained_dimension(&self) -> usize {
        self.retained.len()
    }
    /// Number of physical external occupied/virtual coordinates.
    pub fn external_dimension(&self) -> usize {
        self.external.len()
    }
    /// Total local orbital-chart dimension.
    pub fn dimension(&self) -> usize {
        self.retained.len() + self.external.len()
    }
    fn prepare_retained(&self, xp: &[f64]) -> Result<PreparedRetainedState> {
        let n0 = self.native_coeff.nrows();
        let n = self.frame.nrows();
        let (kp, up) = cayley_retraction(n0, &self.retained, xp)?;
        let mut up_full = DMatrix::<f64>::identity(n, n);
        up_full.view_mut((0, 0), (n0, n0)).copy_from(&up);
        let base = &self.native_coeff * &up;
        let reference = &self.frame * &up_full;
        let native_density = density(&base, self.nocc);
        let ref_density = density(&reference, self.nocc);
        let native = self.native.evaluate_cpu_density(
            std::slice::from_ref(&native_density),
            self.options,
            CpuDensityRequest::EnergyAndFock,
        )?;
        let (er, fr) = self.physical.energy_fock(&ref_density)?;
        let fnative = matrix(
            &native
                .fock
                .as_ref()
                .ok_or_else(|| invalid("missing native Fock"))?[0],
        );
        let fr = matrix(&fr);
        let fc_base_occ = &fnative * base.columns(0, self.nocc);
        let fc_ref_occ = &fr * reference.columns(0, self.nocc);
        let frame0 = self.frame.columns(0, n0);
        let base_minus_ref_occ =
            self.native_coeff.transpose() * fc_base_occ - frame0.transpose() * fc_ref_occ;
        Ok(PreparedRetainedState {
            kp,
            up,
            reference,
            native_density,
            native_energy: native.total_energy,
            er,
            base_minus_ref_occ,
        })
    }

    fn evaluate_with_retained(
        &self,
        retained_state: &PreparedRetainedState,
        xq: &[f64],
        potential: Option<&Array2<f64>>,
    ) -> Result<MatchedExternalEvaluation> {
        let n0 = self.native_coeff.nrows();
        let n = self.frame.nrows();
        let (kq, uq) = cayley_retraction(n, &self.external, xq)?;
        // The normalized native projection must retain every occupied mode.
        // A singular projection makes the matched density functional undefined.
        let occupied_overlap = uq.view((0, 0), (self.nocc, self.nocc));
        let projection_metric = occupied_overlap.transpose() * occupied_overlap;
        let eigenvalues = projection_metric.symmetric_eigen().eigenvalues;
        if eigenvalues.iter().any(|v| !v.is_finite() || *v <= 1e-10) {
            return Err(invalid(
                "occupied projection loses rank in the retained AO space",
            ));
        }
        let full = &retained_state.reference * &uq;
        let full_density = density(&full, self.nocc);
        let (ef, ff) = self.physical.energy_fock(&full_density)?;
        let mut ff = matrix(&ff);
        let mut probe = 0.0;
        if let Some(v) = potential {
            probe = full_density.iter().zip(v).map(|(a, b)| a * b).sum();
            ff += matrix(v);
        }
        let fc_full_occ = &ff * full.columns(0, self.nocc);
        let mut gradient = Vec::with_capacity(self.dimension());
        if !self.retained.is_empty() {
            let frame0 = self.frame.columns(0, n0);
            let uq_0_occ = uq.view((0, 0), (n0, self.nocc));
            let mut m_ret = (frame0.transpose() * &fc_full_occ) * uq_0_occ.transpose();
            let mut m_ret_occ = m_ret.columns_mut(0, self.nocc);
            m_ret_occ += &retained_state.base_minus_ref_occ;
            cayley_pullback(
                &retained_state.kp,
                &retained_state.up,
                &self.retained,
                &m_ret,
                &mut gradient,
            )?;
        }
        let m_ext = retained_state.reference.transpose() * &fc_full_occ;
        cayley_pullback(&kq, &uq, &self.external, &m_ext, &mut gradient)?;
        let increment = ef - retained_state.er;
        let energy = retained_state.native_energy + increment + probe;
        if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite matched energy/gradient"));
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

    /// Evaluate E_native(p)+E_RHF(p,q)-E_RHF(p,0)+Tr(P(p,q)V).
    /// Every derivative follows that same scalar through both Cayley maps.
    /// Zero external coordinates give exact native-subspace matching, for any
    /// retained coordinates. This is a fixed-chart model, with no added post-SCF
    /// energy and no hidden new SCF inside an evaluation.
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
    /// Differentiate the analytic gradient in this fixed chart using central
    /// differences. This research Hessian is numerical; its asymmetry must pass
    /// the explicit tolerance before symmetrization. No eigenvalue is shifted.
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
        let dim = self.frame.nrows();
        if let Some(v) = potential {
            if v.dim() != (dim, dim)
                || v.iter().any(|v| !v.is_finite())
                || v.indexed_iter()
                    .any(|((i, j), v0)| (*v0 - v[[j, i]]).abs() > 1e-11)
            {
                return Err(invalid("invalid physical one-electron perturbation"));
            }
        }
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
                    return Err(invalid("unresolved matched Hessian symmetry"));
                }
                let mean = 0.5 * h[i * n + j] + 0.5 * h[j * n + i];
                h[i * n + j] = mean;
                h[j * n + i] = mean;
            }
        }
        RevGxtbResponse::new(center.energy_hartree, center.gradient, h)
    }

    /// Approximate diagonal orbital Hessian $4(F_{aa} - F_{ii})$ at the reference frame.
    fn diagonal_preconditioner(&self) -> Result<Vec<f64>> {
        let n0 = self.native_coeff.nrows();
        let n = self.frame.nrows();
        let native_density = density(&self.native_coeff, self.nocc);
        let ref_density = density(&self.frame, self.nocc);
        let native = self.native.evaluate_cpu_density(
            std::slice::from_ref(&native_density),
            self.options,
            CpuDensityRequest::EnergyAndFock,
        )?;
        let (_, fr) = self.physical.energy_fock(&ref_density)?;
        let fnative = matrix(
            &native
                .fock
                .as_ref()
                .ok_or_else(|| invalid("missing native Fock"))?[0],
        );
        let fr = matrix(&fr);
        let f_nat_mo = self.native_coeff.transpose() * fnative * &self.native_coeff;
        let f_phys_mo = self.frame.transpose() * fr * &self.frame;
        let mut diag = Vec::with_capacity(self.dimension());
        for &(i, a) in &self.retained {
            let curv = 4.0 * (f_nat_mo[(a, a)] - f_nat_mo[(i, i)]);
            diag.push(curv.max(0.5));
        }
        for &(i, a) in &self.external {
            debug_assert!(a >= n0 && a < n);
            let curv = 4.0 * (f_phys_mo[(a, a)] - f_phys_mo[(i, i)]);
            diag.push(curv.max(0.5));
        }
        Ok(diag)
    }

    /// Minimize the matched scalar in the fixed orbital chart using Fock-preconditioned
    /// BFGS updates on the analytical orbital gradient.
    pub fn minimize(
        &self,
        initial: &[f64],
        potential: Option<&Array2<f64>>,
        grad_tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize)> {
        let diag = self.diagonal_preconditioner()?;
        minimize_orbital_chart(
            self.dimension(),
            initial,
            &diag,
            grad_tol,
            max_iter,
            |x| self.evaluate(x, potential),
        )
    }
}

pub(crate) fn minimize_orbital_chart<F>(
    dim: usize,
    initial: &[f64],
    diag_precond: &[f64],
    grad_tol: f64,
    max_iter: usize,
    mut eval_fn: F,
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
    if dim == 0 || norm(&current.gradient) < grad_tol {
        return Ok((x, current, 0));
    }

    let mut inv_h = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..dim {
        inv_h[(i, i)] = 1.0 / diag_precond[i].max(0.25);
    }

    for iteration in 0..max_iter {
        let g = nalgebra::DVector::from_column_slice(&current.gradient);
        let mut dir_vec = -&inv_h * &g;
        let mut slope = dir_vec.dot(&g);
        if !slope.is_finite() || slope >= -1e-14 * dir_vec.norm() * g.norm() {
            inv_h.fill(0.0);
            for i in 0..dim {
                inv_h[(i, i)] = 1.0 / diag_precond[i].max(0.25);
            }
            dir_vec = -&inv_h * &g;
            slope = dir_vec.dot(&g);
        }
        let step_len = dir_vec.norm();
        if step_len > 0.3 {
            let scale = 0.3 / step_len;
            dir_vec *= scale;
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
        let (next_x, next_eval) =
            accepted.ok_or_else(|| invalid("orbital-chart line search failed"))?;
        if norm(&next_eval.gradient) < grad_tol {
            return Ok((next_x, next_eval, iteration + 1));
        }
        let s = nalgebra::DVector::from_fn(dim, |i, _| next_x[i] - x[i]);
        let y = nalgebra::DVector::from_fn(dim, |i, _| next_eval.gradient[i] - current.gradient[i]);
        let sy = s.dot(&y);
        if sy.is_finite() && sy > 1e-14 * s.norm() * y.norm() {
            let rho = 1.0 / sy;
            let hy = &inv_h * &y;
            let yhy = y.dot(&hy);
            let coef = (1.0 + rho * yhy) * rho;
            for i in 0..dim {
                for j in 0..=i {
                    let val = inv_h[(i, j)] - rho * (s[i] * hy[j] + hy[i] * s[j]) + coef * s[i] * s[j];
                    inv_h[(i, j)] = val;
                    inv_h[(j, i)] = val;
                }
            }
        }
        x = next_x;
        current = next_eval;
    }
    if grad_tol >= 1e-4 {
        return Ok((x, current, max_iter));
    }
    Err(invalid("orbital-chart minimization exceeded max_iter"))
}
