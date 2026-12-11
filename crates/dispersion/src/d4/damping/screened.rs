//! Screened damping parameters recovered from the named g-xTB release boundary.

/// Error-function-screened D4 damping, using
/// `r + (a1*r0+a2)*(1+erf(-beta*(r-rs*r0)))/2`.
/// Provenance: released `dftd4_damping_screened::get_2b_damp` and the existing
/// TB screened pair/ATM reference tests. Distances are in Bohr.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenedDampingParameters {
    /// C6 scale.
    pub s6: f64,
    /// C8 scale.
    pub s8: f64,
    /// ATM scale.
    pub s9: f64,
    /// Linear reference-radius coefficient.
    pub a1: f64,
    /// Additive damping radius in Bohr.
    pub a2: f64,
    /// Screening steepness in inverse Bohr.
    pub beta: f64,
    /// Reference-radius screening scale.
    pub rs: f64,
    /// Retained damping exponent parameter.
    pub alp: f64,
}
impl ScreenedDampingParameters {
    /// Parameters pinned to the existing g-xTB released-binary implementation.
    pub const GXTB_RELEASE: Self = Self {
        s6: 1.0,
        s8: 0.0,
        s9: 1.826_410_691,
        a1: 0.0,
        a2: 8.530_249_686_8,
        beta: 0.539_521_924_2,
        rs: 0.654,
        alp: 16.0,
    };
}
