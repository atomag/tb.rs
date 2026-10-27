//! Scalar evidence from a completed resident g-xTB solve.
//! These checks describe numerical stopping criteria, not physical error bounds.

/// One evaluated numerical check. An unevaluated check is represented by None.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(any(test, feature = "serde"), derive(serde::Serialize))]
pub struct ScfMetricCheck {
    pub value: f64,
    pub limit: f64,
    pub passed: bool,
    pub unit: &'static str,
    pub norm: &'static str,
}

/// Physical checks on the state after the terminal corrections.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(any(test, feature = "serde"), derive(serde::Serialize))]
pub struct GxtbTerminalScfDiagnostics {
    pub corrections: usize,
    /// Includes stationarity, invariants, finite energy and occupation ordering.
    pub passed: bool,
    pub stationarity: ScfMetricCheck,
    /// Only evaluated after a density-changing terminal correction.
    pub metric: Option<ScfMetricCheck>,
    /// Only evaluated after a density-changing terminal correction.
    pub electron_count: Option<ScfMetricCheck>,
    /// Only available after explicit, checked canonical orbital publication.
    pub canonical_residual: Option<ScfMetricCheck>,
}

/// Diagnostics for one completed resident solve on the current geometry.
///
/// Input Fock RMS is the historical macrocycle-input DIIS residual, in Hartree:
/// sqrt(sum((F_input - M_previous)^2) / nao^2). It is not a residual of the
/// returned state. Its comparison and the independently latched stopping flags
/// are reported separately. Terminal stationarity uses a different norm and
/// fixed limit; it does not certify the requested Fock RMS on corrected orbitals.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(any(test, feature = "serde"), derive(serde::Serialize))]
pub struct GxtbResidentScfDiagnostics {
    pub solve_generation: u64,
    pub macrocycle: usize,
    pub converged: bool,
    pub input_fock_rms: f64,
    pub input_fock_rms_limit: f64,
    pub input_fock_rms_below_limit: bool,
    pub historical_fock_passed: bool,
    pub historical_energy_passed: bool,
    pub energy_limit_hartree: f64,
    /// None if the physical terminal check did not execute this solve.
    pub terminal: Option<GxtbTerminalScfDiagnostics>,
}
