//! Pure-Rust range-separated hybrid meta-GGA + VV10 ($\omega$B97M-V) external-space
//! matching with active-space `RCCSD(T)` (`wgxtb`).
#![deny(missing_docs)]

use crate::error::{Error, Result};

#[cfg(all(test, feature = "diagnostic-tests"))]
mod execution_audit;
mod gaussian_integrals;
#[allow(dead_code)]
mod deriv_integrals;
pub use gaussian_integrals::AoGridEvaluation;
pub(crate) use gaussian_integrals::RiOperator;
#[cfg(any(test, feature = "webgpu"))]
pub(crate) use gaussian_integrals::EriSource;
mod dft_grid;
pub use dft_grid::MolecularGrid;
mod vv10;
pub use vv10::{Vv10Diagnostics, Vv10Output, Vv10Parameters, Vv10Plan};
pub(crate) mod wb97mv_xc;
pub use wb97mv_xc::{
    evaluate_wb97mv_polarized, evaluate_wb97mv_unpolarized, Wb97mvPolarizedOutput,
    Wb97mvUnpolarizedOutput, WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE, WB97M_V_OMEGA,
};
mod wb97mv;
mod progress;
pub use progress::{WgxtbProgress, WgxtbProgressCallback};
pub use wb97mv::{geometry_matching, pair_completion};
pub use wb97mv::{
    MatchedExternalEvaluation, MatchedExternalWb97mV, PhysicalWb97mV, QuasiparticleBandgap,
    WgxtbCalculation, WgxtbConvergenceDiagnostics, WgxtbModel, Wb97mVExternalSpace,
    WgxtbClosedShellActiveSpace, WgxtbClosedShellResponsePoint,
};
#[cfg(feature = "webgpu")]
pub use wb97mv::WgxtbGpuReport;
mod ccsd;
pub use ccsd::{
    build_rccsd_rdm1, build_uccsd_rdm1, ccsd_t, d1_diagnostic, d2_diagnostic,
    rccsd_gamma1_unrelaxed, t1_diagnostic, transform_packed_ao_eri_pairs,
    uccsd_gamma1_unrelaxed, uccsd_t, CcDiis, Rccsd, RccsdAmplitudes, RccsdEris, RccsdGamma1,
    RccsdOptions, RccsdResult, Uccsd, UccsdAmplitudes, UccsdEris, UccsdGamma1, UccsdResult,
};

/// Primary `wgxtb` $\Delta$-matched external-space $\omega$B97M-V + active-space `RCCSD(T)` model
/// (coupled-cluster correlation and 1-RDM density correction enabled by default).
pub type Wgxtb<'a> = MatchedExternalWb97mV<'a>;

/// Enlarged physical AO + external polarization space for `wgxtb`.
pub type WgxtbSpace = Wb97mVExternalSpace;

/// Result of evaluating or minimizing [`Wgxtb`].
pub type WgxtbEvaluation = MatchedExternalEvaluation;

/// Independent model family; legacy `g-xTB` keeps its original name.
pub const MODEL_NAME: &str = "wgxtb";

/// A fixed-geometry, coupled orbital-response energy model.
#[derive(Debug, Clone)]
pub struct WgxtbResponse {
    anchor_energy: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

/// Result of eliminating stable response coordinates without a denominator floor.
#[derive(Debug, Clone)]
pub struct ResponseMinimum {
    /// Optimizing response coordinates in the supplied convention.
    pub coordinates: Vec<f64>,
    /// Total target-model energy in Hartree.
    pub energy_hartree: f64,
    /// Energy change relative to the target anchor in Hartree.
    pub relaxation_hartree: f64,
    /// Euclidean norm of `g + H x`, in the supplied coordinates.
    pub residual_norm: f64,
}

/// Unshifted row-major Cholesky factorization `A = L L^T` for strict positive-definite blocks.
pub(crate) fn cholesky_lower(
    matrix: &[f64],
    n: usize,
    min_scale: f64,
    on_unstable: impl FnOnce() -> Error,
) -> Result<Vec<f64>> {
    let scale = matrix.iter().map(|v| v.abs()).fold(min_scale, f64::max);
    let threshold = scale * f64::EPSILON * (32.0 * n as f64);
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = 0.5 * matrix[i * n + j] + 0.5 * matrix[j * n + i];
            for k in 0..j {
                value -= lower[i * n + k] * lower[j * n + k];
            }
            lower[i * n + j] = if i == j {
                if !value.is_finite() || value <= threshold {
                    return Err(on_unstable());
                }
                value.sqrt()
            } else {
                value / lower[j * n + j]
            };
        }
    }
    Ok(lower)
}

/// Solve `L L^T x = rhs` in-place using a validated lower-triangular Cholesky factor.
pub(crate) fn solve_cholesky(lower: &[f64], n: usize, rhs: &mut [f64]) {
    for i in 0..n {
        let row = &lower[i * n..i * n + i];
        let dot: f64 = row.iter().zip(&rhs[..i]).map(|(a, b)| a * b).sum();
        rhs[i] = (rhs[i] - dot) / lower[i * n + i];
    }
    for i in (0..n).rev() {
        let mut value = rhs[i];
        for j in i + 1..n {
            value -= lower[j * n + i] * rhs[j];
        }
        rhs[i] = value / lower[i * n + i];
    }
}

impl WgxtbResponse {
    /// Prepare a finite, symmetric quadratic target energy.
    ///
    /// `hessian` is square and row-major. Coordinates, gradient, and Hessian must
    /// use the same orbital-rotation normalization. Coefficients are not fitted
    /// by this constructor. The anchor includes the direct target-energy change.
    ///
    /// ```
    /// use tb::xtb::wgxtb::WgxtbResponse;
    /// let model = WgxtbResponse::new(0.0, vec![0.4], vec![2.0]).unwrap();
    /// let minimum = model.minimum().unwrap();
    /// assert!((minimum.relaxation_hartree + 0.04).abs() < 1e-14);
    /// assert!(minimum.residual_norm < 1e-14);
    /// ```
    pub fn new(anchor_energy: f64, gradient: Vec<f64>, mut hessian: Vec<f64>) -> Result<Self> {
        let n = gradient.len();
        if n == 0 || n.checked_mul(n) != Some(hessian.len()) {
            return Err(Error::InvalidInput(
                "wgxtb: invalid response dimensions".into(),
            ));
        }
        if !anchor_energy.is_finite() || gradient.iter().chain(&hessian).any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(
                "wgxtb: nonfinite target coefficients".into(),
            ));
        }
        let scale = hessian.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        for i in 0..n {
            for j in 0..i {
                if (hessian[i * n + j] - hessian[j * n + i]).abs() > 1e-12 * scale {
                    return Err(Error::InvalidInput(
                        "wgxtb: asymmetric response Hessian".into(),
                    ));
                }
                let mean = 0.5 * hessian[i * n + j] + 0.5 * hessian[j * n + i];
                hessian[i * n + j] = mean;
                hessian[j * n + i] = mean;
            }
        }
        Ok(Self {
            anchor_energy,
            gradient,
            hessian,
        })
    }

    /// Number of retained response coordinates.
    pub fn dimension(&self) -> usize {
        self.gradient.len()
    }

    /// Evaluate energy and its coordinate gradient with no internal allocation.
    ///
    /// The coordinate vector and output slice must have the prepared dimension.
    /// Changing the geometry requires rebuilding the model outside this API.
    pub fn energy_gradient(&self, x: &[f64], out: &mut [f64]) -> Result<f64> {
        let n = self.dimension();
        if x.len() != n || out.len() != n || x.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(
                "wgxtb: invalid response coordinates".into(),
            ));
        }
        for ((row, &g), result) in self
            .hessian
            .chunks_exact(n)
            .zip(&self.gradient)
            .zip(out.iter_mut())
        {
            *result = g + row.iter().zip(x).map(|(&h, &v)| h * v).sum::<f64>();
        }
        let change = x
            .iter()
            .zip(out.iter().zip(&self.gradient))
            .map(|(&v, (&gx, &g))| 0.5 * v * (gx + g))
            .sum::<f64>();
        let energy = self.anchor_energy + change;
        if !energy.is_finite() || out.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical(
                "wgxtb: overflow in response evaluation".into(),
            ));
        }
        Ok(energy)
    }

    /// Eliminate a positive-definite response block with Cholesky factorization.
    ///
    /// No pivot is clipped or shifted. Singular, negative, or numerically
    /// unresolved curvature requires an explicit variational treatment instead.
    /// Factorization is preparation work; repeated energy evaluations need none.
    pub fn minimum(&self) -> Result<ResponseMinimum> {
        let n = self.dimension();
        let lower = cholesky_lower(&self.hessian, n, 0.0, || {
            Error::Numerical("wgxtb: response curvature requires explicit low-energy modes".into())
        })?;
        let mut x: Vec<f64> = self.gradient.iter().map(|&g| -g).collect();
        solve_cholesky(&lower, n, &mut x);
        let relaxation = 0.5
            * self
                .gradient
                .iter()
                .zip(&x)
                .map(|(g, v)| g * v)
                .sum::<f64>();
        let mut residual = vec![0.0; n];
        let energy = self.energy_gradient(&x, &mut residual)?;
        let norm = residual.iter().fold(0.0_f64, |a, v| a.hypot(*v));
        if !relaxation.is_finite() || relaxation > 1e-12 {
            return Err(Error::Numerical(
                "wgxtb: invalid stable relaxation energy".into(),
            ));
        }
        Ok(ResponseMinimum {
            coordinates: x,
            energy_hartree: energy,
            relaxation_hartree: relaxation,
            residual_norm: norm,
        })
    }
}
