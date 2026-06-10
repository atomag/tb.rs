//! Atomic data tables
//!
//! Reference: mctc-lib/src/mctc/data/*.f90

pub mod atomicrad;
pub mod covalent;
pub mod covalent_full;
pub mod en;
pub mod en_full;
pub mod vdw;
pub mod vdw_full;
pub mod vdw_pair;

pub use atomicrad::ATOMIC_RADII;
pub use covalent::COVALENT_RADII;
pub use covalent_full::COVALENT_RADII as COVALENT_RADII_FULL;
pub use en::PAULING_EN;
pub use en_full::PAULING_EN as PAULING_EN_FULL;
pub use vdw::VDW_RADII;
pub use vdw_full::VDW_RADII as VDW_RADII_FULL;
pub use vdw_pair::VDW_PAIR_RADII;

pub use atomicrad::atomic_radius;
pub use covalent::covalent_radius;
pub use covalent_full::covalent_radius as covalent_radius_full;
pub use en::pauling_en;
pub use en_full::electronegativity as electronegativity_full;
pub use vdw::vdw_radius;
pub use vdw_full::vdw_radius as vdw_radius_full;
pub use vdw_pair::vdw_pair_radius;

/// Get Pauling electronegativity
pub fn electronegativity(atomic_number: usize) -> f64 {
    PAULING_EN.get(atomic_number - 1).copied().unwrap_or(2.0)
}
