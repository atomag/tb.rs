//! Integral cutoff functions
//!
//! Reference: tblite/src/tblite/integral/overlap.f90

use crate::basis::r#type::BasisSet;
use mctc::env::Real;

/// Check if integral should be computed based on distance
pub fn integral_screening(r: Real, alpha1: Real, alpha2: Real, cutoff: Real) -> bool {
    let est = alpha1 * alpha2 * r / (alpha1 + alpha2);
    (-est).exp() > cutoff
}

/// Get integral cutoff from basis set
pub fn get_integral_cutoff(basis: &BasisSet) -> Real {
    basis.intcut
}
