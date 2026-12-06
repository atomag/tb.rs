//! g-xTB physical model namespace.
//!
//! Periodic g-xTB is Gamma-only (k = 0). Lattice-image sums describe periodic
//! interactions at Gamma; they do not imply k-point sampling support.
//! The local sampled/Bloch prototypes are experimental work outside this
//! supported contract and are not the Gamma-only repair or release path.
//!
//! Production concepts are organized by their role in the maintained current-release
//! g-xTB energy expression. Default preparation preserves the current-release
//! EEQBC2025 contract. An explicit EEQBC-Fragment prototype selects continuous
//! exchange between specified integer asymptotic charge sectors.
//! Paper-equation comparisons and executable
//! replay surfaces are inactive validation evidence under `audit` and require the explicit
//! `gxtb-audit` feature outside unit tests.

mod calculation;
#[cfg(feature = "webgpu")]
pub use calculation::{ForceRestart, ResidentNuclearGradient, ResidentForceTrajectory};
mod diagnostics;
mod root_search;
mod sampling;
mod periodic_calculation;
pub use periodic_calculation::{GxtbPeriodicCalculation,PeriodicSampling};
pub mod charge;
pub mod exchange;
pub mod multipole;
pub mod spin;
mod system;

pub mod environment;
mod method;
pub mod local_response;
pub(crate) mod transverse_exchange;
pub use local_response::LocalResponseTable;
pub(crate) mod model;
pub mod one_electron;
pub mod parameters;
pub mod prepare;
pub mod repulsion;
pub mod orbital_response;
pub use tb_gxtb_scalar as raman;
pub mod response;
pub mod scf;
mod support;

#[cfg(feature = "gxtb-audit")]
pub mod audit;

pub use calculation::{
    CpuDensityRequest, GxtbCalculation, GxtbImageRestart, GxtbCpuDensityEvaluation, GxtbExchangeMixedDerivative,
    GxtbFockResponse, GxtbPotentialAndExchangeMixedDerivative, GxtbPotentialSectorMixedDerivative,
    GxtbTbAesMixedDerivative, GxtbUnrestrictedFockResponse,
};
pub use sampling::{GxtbPeriodicSampling, GxtbSampledResult, GxtbPhaseTranslationCheck};
pub use root_search::{GxtbCpuRootSearch, CpuRootSeed, CpuRootDecision, CpuRootTrialReport, CpuRootThermalTrialReport,
    CpuRootCertificate, CpuRootSpinCheck, CpuRootWork, CpuRootReference, CpuRootContinuation,
    CpuRealStabilitySpace, CpuRealStabilityOptions, CpuRealStabilityReport, CpuRealStabilityTrial, CpuRealStabilityStatus,
    CpuOrbitalRecoveryOptions, CpuOrbitalRecoveryTrial,
    CPU_ROOT_PHYSICAL_TOLERANCE, CPU_ROOT_RESTART_CYCLES, CPU_ROOT_CONTINUATION_DISTANCE_LIMIT};
pub use diagnostics::{GxtbResidentScfDiagnostics, GxtbTerminalScfDiagnostics, ScfMetricCheck};
pub use environment::GeometryInput;
pub use method::{Gxtb, GxtbDispersion};
pub use exchange::periodic::truncated::Truncation as GammaExchangeTruncation;
pub use exchange::periodic::truncated::diagnostics::{
    response_bounds as gamma_exchange_response_bounds,
    ResponseBounds as GammaExchangeResponseBounds,
};
pub use model::{Model, PreparedSystem, ResponseLevel};
pub use parameters::Parameters;
pub use prepare::PrepareOptions;
pub(crate) use system::GxtbSystem;

// Crate-local compatibility retained only for the established H0 translation helper.
pub(crate) use model::gxtb_lattice_translations;
