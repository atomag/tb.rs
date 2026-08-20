//! Paper-level g-xTB energy decomposition.

use mctc::env::Real;

/// Scalar decomposition following the physical terms in the g-xTB energy.
///
/// Recovered implementation-only KFOCK and H1 bookkeeping stays outside this
/// contract until a direct physical term mapping is established.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnergyBreakdown {
    pub atomic_increment: Real,
    pub repulsion: Real,
    pub extended_huckel: Real,
    pub atomic_correction: Real,
    pub first_order: Real,
    pub second_order: Real,
    pub multipole_electrostatics: Real,
    pub spin_polarization: Real,
    pub third_order: Real,
    pub fourth_order: Real,
    pub mulliken_exchange: Real,
    pub onsite_exchange: Real,
    pub dispersion: Real,
}
