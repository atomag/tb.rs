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
use super::{PhysicalRHF, RevGxtbResponse};
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use crate::xtb::ScfOptions;
use nalgebra::DMatrix;
use ndarray::Array2;

/// Nonlinear scalar, its analytic orbital-coordinate gradient and physical density.
#[derive(Debug)]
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
// Exact Cayley Jacobian: dU=(I-K/2)^-1 dK (I+U)/2.
// Factor the left matrix once, solving all derivatives with the same LU.
fn cayley(
    n: usize,
    modes: &[(usize, usize)],
    x: &[f64],
) -> Result<(DMatrix<f64>, Vec<DMatrix<f64>>)> {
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
    let plus = &id + &u;
    let mut derivatives = Vec::with_capacity(modes.len());
    for &(i, a) in modes {
        let mut rhs = DMatrix::<f64>::zeros(n, n);
        for j in 0..n {
            rhs[(a, j)] = 0.5 * plus[(i, j)];
            rhs[(i, j)] = -0.5 * plus[(a, j)];
        }
        derivatives.push(
            lu.solve(&rhs)
                .ok_or_else(|| invalid("singular Cayley derivative"))?,
        );
    }
    Ok((u, derivatives))
}
fn occupied_derivative(fc: &DMatrix<f64>, dc: &DMatrix<f64>, nocc: usize) -> f64 {
    4.0 * (0..nocc)
        .map(|j| fc.column(j).dot(&dc.column(j)))
        .sum::<f64>()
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
        })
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
        let n0 = self.native_coeff.nrows();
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
        let (up, dp) = cayley(n0, &self.retained, &x[..p])?;
        let (uq, dq) = cayley(n, &self.external, &x[p..])?;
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
        let mut up_full = DMatrix::<f64>::identity(n, n);
        up_full.view_mut((0, 0), (n0, n0)).copy_from(&up);
        let base = &self.native_coeff * &up;
        let reference = &self.frame * &up_full;
        let full = &reference * &uq;
        let native_density = density(&base, self.nocc);
        let ref_density = density(&reference, self.nocc);
        let full_density = density(&full, self.nocc);
        let native = self.native.evaluate_cpu_density(
            std::slice::from_ref(&native_density),
            self.options,
            CpuDensityRequest::EnergyAndFock,
        )?;
        let (ef, ff) = self.physical.energy_fock(&full_density)?;
        let (er, fr) = self.physical.energy_fock(&ref_density)?;
        let fnative = matrix(
            &native
                .fock
                .as_ref()
                .ok_or_else(|| invalid("missing native Fock"))?[0],
        );
        let mut ff = matrix(&ff);
        let fr = matrix(&fr);
        let mut probe = 0.0;
        if let Some(v) = potential {
            probe = full_density.iter().zip(v).map(|(a, b)| a * b).sum();
            ff += matrix(v);
        }
        let fc_full = &ff * &full;
        let fc_ref = &fr * &reference;
        let fc_base = &fnative * &base;
        let mut gradient = Vec::with_capacity(x.len());
        for du in dp {
            let db = &self.native_coeff * &du;
            let mut block = DMatrix::zeros(n, n);
            block.view_mut((0, 0), (n0, n0)).copy_from(&du);
            let dr = &self.frame * block;
            let df = &dr * &uq;
            gradient.push(
                occupied_derivative(&fc_base, &db, self.nocc)
                    + occupied_derivative(&fc_full, &df, self.nocc)
                    - occupied_derivative(&fc_ref, &dr, self.nocc),
            );
        }
        for du in dq {
            gradient.push(occupied_derivative(&fc_full, &(&reference * du), self.nocc));
        }
        let increment = ef - er;
        let energy = native.total_energy + increment + probe;
        if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite matched energy/gradient"));
        }
        Ok(MatchedExternalEvaluation {
            energy_hartree: energy,
            native_energy_hartree: native.total_energy,
            external_increment_hartree: increment,
            probe_energy_hartree: probe,
            gradient,
            density: full_density,
            native_density,
        })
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
        let center = self.evaluate(x, potential)?;
        let n = x.len();
        let mut h = vec![0.0; n * n];
        for j in 0..n {
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[j] += step;
            minus[j] -= step;
            let gp = self.evaluate(&plus, potential)?.gradient;
            let gm = self.evaluate(&minus, potential)?.gradient;
            for i in 0..n {
                h[i * n + j] = (gp[i] - gm[i]) / (2.0 * step);
            }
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
}
