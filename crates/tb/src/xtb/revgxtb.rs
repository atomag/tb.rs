//! Experimental revgxtb operator compression.
//!
//! A prepared model represents the target-functional Taylor energy
//! `E(x) = E_anchor + g.x + x.H.x/2` in explicit orbital-response coordinates.
//! The caller supplies a target gradient and symmetric coupled response model.
//! Exact-target and explicitly approximated Hessians require distinct provenance.
//! In particular, the experimental frozen-VV10 Hessian remains a solver model;
//! full target energy and Fock checks are performed by the separate oracle.
//! Coefficient construction is separate work included in end-to-end timings.
//! This module does not turn the legacy g-xTB energy into a validated WB97M-V
//! calculation, and supplies no geometry transfer or nuclear-gradient claim.
//! Negative curvature is an explicit error for the unconstrained elimination.
#![deny(missing_docs)]

use crate::error::{Error, Result};

pub mod metal;
#[cfg(test)]
mod execution_audit;
mod response_compression;
pub use response_compression::{StableResponseCompression, CompressedResponseEvaluation};
mod physical_rhf;
pub use physical_rhf::PhysicalRHF;
mod gaussian_integrals;
pub use gaussian_integrals::{AoGridEvaluation, PhysicalExternalSpace};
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
pub use wb97mv::{
    MatchedExternalWb97mV, PhysicalWb97mV, QuasiparticleBandgap, RevGxtbCalculation, RevGxtbModel,
    Wb97mVExternalSpace,
};
#[cfg(feature = "webgpu")]
pub use wb97mv::RevGxtbGpuReport;
mod ccsd;
pub use ccsd::{
    build_rccsd_rdm1, build_uccsd_rdm1, ccsd_t, d1_diagnostic, d2_diagnostic,
    rccsd_gamma1_unrelaxed, t1_diagnostic, transform_packed_ao_eri_pairs,
    uccsd_gamma1_unrelaxed, uccsd_t, CcDiis, Rccsd, RccsdAmplitudes, RccsdEris, RccsdGamma1,
    RccsdOptions, RccsdResult, Uccsd, UccsdAmplitudes, UccsdEris, UccsdGamma1, UccsdResult,
};
mod external_matching;
pub use external_matching::{MatchedExternalRHF, MatchedExternalEvaluation};

/// Primary `revgxtb` $\Delta$-matched external-space $\omega$B97M-V + active-space `RCCSD(T)` model
/// (coupled-cluster correlation and 1-RDM density correction enabled by default).
pub type RevGxtb<'a> = MatchedExternalWb97mV<'a>;

/// Enlarged physical AO + external polarization space for `revgxtb`.
pub type RevGxtbSpace = Wb97mVExternalSpace;

/// Result of evaluating or minimizing [`RevGxtb`].
pub type RevGxtbEvaluation = MatchedExternalEvaluation;
mod hydrogenic_sternheimer;
pub use hydrogenic_sternheimer::HydrogenicSternheimer;
mod downfold;
pub use downfold::{PhysicalResponseBlocks, StableSchurDownfold};
mod native_response;
pub use native_response::{NativeOrbitalResponse, NativeProbeResponse, NativeResponseAccuracy,
    NativeResponseNumerics, OrbitalResponseMode};
mod product_table;
mod product_kernel;
pub use product_table::ProductTable;
pub use product_kernel::ProductCompletion;
mod native;
pub use native::{NativeProductModel,NativeProductCalculation};
mod residual;
pub use residual::{DensityPullback, MatchedEnergyFock, complete_residual_into};
mod tensor_train;
pub use tensor_train::{TensorCore, TensorTrain};
mod tensor_onsite;
pub use tensor_onsite::{TensorLocalTable,TensorOnsite};
mod tensor_native;
pub use tensor_native::{NativeTensorModel,NativeTensorCalculation};
mod tensor_io;
mod molecular_tensor;
pub use molecular_tensor::{MolecularPairCore,MolecularTensorTable,MolecularTensorCorrection};
mod molecular_native;
pub use molecular_native::{NativeMolecularTensorModel,NativeMolecularTensorCalculation};

/// Independent model family; legacy `g-xTB` keeps its original name.
pub const MODEL_NAME: &str = "revgxtb";

/// A fixed-geometry, coupled orbital-response energy model.
#[derive(Debug, Clone)]
pub struct RevGxtbResponse {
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

impl RevGxtbResponse {
    /// Prepare a finite, symmetric quadratic target energy.
    ///
    /// `hessian` is square and row-major. Coordinates, gradient, and Hessian must
    /// use the same orbital-rotation normalization. Coefficients are not fitted
    /// by this constructor. The anchor includes the direct target-energy change.
    ///
    /// ```
    /// use tb::xtb::revgxtb::RevGxtbResponse;
    /// let model = RevGxtbResponse::new(0.0, vec![0.4], vec![2.0]).unwrap();
    /// let minimum = model.minimum().unwrap();
    /// assert!((minimum.relaxation_hartree + 0.04).abs() < 1e-14);
    /// assert!(minimum.residual_norm < 1e-14);
    /// ```
    pub fn new(anchor_energy: f64, gradient: Vec<f64>, mut hessian: Vec<f64>) -> Result<Self> {
        let n = gradient.len();
        if n == 0 || n.checked_mul(n) != Some(hessian.len()) {
            return Err(Error::InvalidInput(
                "revgxtb: invalid response dimensions".into(),
            ));
        }
        if !anchor_energy.is_finite() || gradient.iter().chain(&hessian).any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(
                "revgxtb: nonfinite target coefficients".into(),
            ));
        }
        let scale = hessian.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        for i in 0..n {
            for j in 0..i {
                if (hessian[i * n + j] - hessian[j * n + i]).abs() > 1e-12 * scale {
                    return Err(Error::InvalidInput(
                        "revgxtb: asymmetric response Hessian".into(),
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
                "revgxtb: invalid response coordinates".into(),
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
                "revgxtb: overflow in response evaluation".into(),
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
            Error::Numerical("revgxtb: response curvature requires explicit low-energy modes".into())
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
                "revgxtb: invalid stable relaxation energy".into(),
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

/// Electronic energy convention shared by all voltage endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointEnergy {
    /// Zero-temperature internal energy with integer/ground-state occupations.
    ZeroTemperature,
    /// Internal energy evaluated with finite-temperature occupations.
    ThermalInternal,
    /// Electronic Helmholtz free energy, including minus temperature times entropy.
    ThermalFree,
    /// Explicit zero-temperature estimate obtained from a finite-smearing protocol.
    ExtrapolatedZeroTemperature,
}

/// A consistently normalized Li/carbon electrode energy for a formal voltage.
/// A protocol ID must identify the full target, basis, sampling and smearing recipe.
#[derive(Debug, Clone, Copy)]
pub struct CarbonLithiumEndpoint<'a> {
    /// Total energy of this cell in Hartree.
    pub energy_hartree: f64,
    /// Convention used for this energy; all endpoints must agree.
    pub energy_convention: EndpointEnergy,
    /// Electronic kT in Hartree used by the calculation or extrapolation protocol.
    pub kt_hartree: f64,
    /// Carbon count in this cell.
    pub carbon_atoms: usize,
    /// Lithium count in this cell.
    pub lithium_atoms: usize,
    /// Explicit target functional; this prototype accepts only `wb97m_v`.
    pub target: &'a str,
    /// Identity of the common, externally validated calculation protocol.
    pub protocol_id: &'a str,
    /// Whether this endpoint passed its external numerical convergence check.
    pub converged: bool,
}

/// Compute a formal insertion voltage for matched carbon cells and a pure-Li reference.
///
/// This checks bookkeeping only. It does not certify k-point convergence, the
/// electronic ground state, geometry relaxation, or agreement with experiment.
/// PBE endpoints, inconsistent host counts, and unconverged data are rejected.
pub fn formal_insertion_voltage(
    lower: CarbonLithiumEndpoint<'_>,
    upper: CarbonLithiumEndpoint<'_>,
    metal: CarbonLithiumEndpoint<'_>,
) -> Result<f64> {
    let entries = [lower, upper, metal];
    if entries.iter().any(|e| {
        !e.converged
            || !e.energy_hartree.is_finite()
            || e.target != "wb97m_v"
            || e.protocol_id.is_empty()
            || e.protocol_id != lower.protocol_id
            || e.energy_convention != lower.energy_convention
            || !e.kt_hartree.is_finite()
            || e.kt_hartree != lower.kt_hartree
            || if e.energy_convention == EndpointEnergy::ZeroTemperature {
                e.kt_hartree != 0.0
            } else {
                e.kt_hartree <= 0.0
            }
    }) || lower.carbon_atoms == 0
        || lower.carbon_atoms != upper.carbon_atoms
        || upper.lithium_atoms <= lower.lithium_atoms
        || metal.carbon_atoms != 0
        || metal.lithium_atoms == 0
    {
        return Err(Error::InvalidInput(
            "revgxtb: inconsistent voltage endpoint protocol".into(),
        ));
    }
    let delta = (upper.lithium_atoms - lower.lithium_atoms) as f64;
    let mu = metal.energy_hartree / metal.lithium_atoms as f64;
    let voltage =
        -(upper.energy_hartree - lower.energy_hartree - delta * mu) * 27.211_386_245_988 / delta;
    if !voltage.is_finite() {
        return Err(Error::Numerical(
            "revgxtb: nonfinite insertion voltage".into(),
        ));
    }
    Ok(voltage)
}
