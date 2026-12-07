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

#[cfg(test)]
mod tests {
    use super::*;

    /// Spot values of every table against mctc-lib (Angstrom data scaled by
    /// mctc-lib's CODATA2018 aatoau), plus table completeness.
    #[test]
    fn atomic_data_tables_match_mctc_lib() {
        let aatoau = 1.889_726_124_620_440_4;
        for len in [
            ATOMIC_RADII.len(),
            COVALENT_RADII_FULL.len(),
            PAULING_EN.len(),
            PAULING_EN_FULL.len(),
            VDW_RADII.len(),
            VDW_RADII_FULL.len(),
        ] {
            assert_eq!(len, 118);
        }
        // (value, reference, absolute tolerance)
        let cases = [
            (atomic_radius(1), 0.32 * aatoau, 0.01),
            (atomic_radius(6), 0.75 * aatoau, 0.01),
            (atomic_radius(79), 1.30 * aatoau, 0.01),
            (atomic_radius(82), 1.45 * aatoau, 0.01),
            (atomic_radius(58), 1.84 * aatoau, 1.0e-15),
            (covalent_radius_full(1), 0.32 * aatoau, 1.0e-12),
            (covalent_radius_full(6), 0.75 * aatoau, 1.0e-12),
            (covalent_radius_full(69), 1.48 * aatoau, 1.0e-12),
            (covalent_radius_full(58), 1.47 * aatoau, 1.0e-15),
            (pauling_en(1), 2.20, 0.01),
            (pauling_en(6), 2.55, 0.01),
            (pauling_en(8), 3.44, 0.01),
            (pauling_en(9), 3.98, 0.01),
            (pauling_en(2), 3.00, 1.0e-12),
            (pauling_en(10), 4.50, 1.0e-12),
            (pauling_en(18), 3.50, 1.0e-12),
            (pauling_en(36), 3.00, 1.0e-12),
            (pauling_en(86), 2.20, 1.0e-12),
            (electronegativity_full(1), 2.20, 0.01),
            (electronegativity_full(6), 2.55, 0.01),
            (electronegativity_full(8), 3.44, 0.01),
            (electronegativity_full(9), 3.98, 0.01),
            (vdw_radius(1), 1.20 * 1.889726, 0.01),
            (vdw_radius(6), 1.70 * 1.889726, 0.01),
            (vdw_radius_full(1), 1.09115, 0.01),
            (vdw_radius_full(6), 1.7478, 0.01),
        ];
        for (index, (value, reference, tolerance)) in cases.into_iter().enumerate() {
            assert!(
                (value - reference).abs() < tolerance,
                "case {index}: {value} vs {reference}"
            );
        }
    }
}
