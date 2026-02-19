//! Integral cutoff functions
//!
//! Reference: tblite/src/tblite/integral/overlap.f90

use mctc::env::Real;
use crate::basis::r#type::BasisSet;

/// Check if integral should be computed based on distance
pub fn integral_screening(
    r: Real,
    alpha1: Real,
    alpha2: Real,
    cutoff: Real,
) -> bool {
    // Estimate maximum overlap based on exponents and distance
    // Overlap ~ exp(-mu * r^2) where mu = alpha1 * alpha2 / (alpha1 + alpha2)
    let mu = alpha1 * alpha2 / (alpha1 + alpha2);
    let overlap_estimate = (-mu * r * r).exp();

    overlap_estimate > cutoff
}

/// Get integral cutoff from basis set
pub fn get_integral_cutoff(basis: &BasisSet) -> Real {
    basis.intcut
}
