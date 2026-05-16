//! Atomic radii table (Mantina et al.)
//!
//! Reference: tblite/src/tblite/data/atomicrad.f90
//!            mctc-lib/src/mctc/data/atomicrad.f90
//!
//! Atomic radii from:
//! M. Mantina, R. Valero, C. J. Cramer, and D. G. Truhlar,
//! in CRC Handbook of Chemistry and Physics, 91st Edition (2010-2011),
//! edited by W. M. Haynes (CRC Press, Boca Raton, FL, 2010), pages 9-49-9-50;
//! corrected Nov. 17, 2010 for the 92nd edition.
//!
//! Used for CM5 charge model calculations.

use crate::env::Real;

/// Conversion factor from Angstrom to Bohr (aatoau)
const AATOAU: Real = 1.889_726_124_620_440_4;

/// Atomic radii for elements 1-118 (in Bohr)
/// Values in Angstrom from Mantina et al., converted to Bohr
pub const ATOMIC_RADII: &[Real] = &[
    // 1-10
    0.32 * AATOAU,
    0.37 * AATOAU,
    1.30 * AATOAU,
    0.99 * AATOAU,
    0.84 * AATOAU,
    0.75 * AATOAU,
    0.71 * AATOAU,
    0.64 * AATOAU,
    0.60 * AATOAU,
    0.62 * AATOAU,
    // 11-20
    1.60 * AATOAU,
    1.40 * AATOAU,
    1.24 * AATOAU,
    1.14 * AATOAU,
    1.09 * AATOAU,
    1.04 * AATOAU,
    1.00 * AATOAU,
    1.01 * AATOAU,
    2.00 * AATOAU,
    1.74 * AATOAU,
    // 21-30
    1.59 * AATOAU,
    1.48 * AATOAU,
    1.44 * AATOAU,
    1.30 * AATOAU,
    1.29 * AATOAU,
    1.24 * AATOAU,
    1.18 * AATOAU,
    1.17 * AATOAU,
    1.22 * AATOAU,
    1.20 * AATOAU,
    // 31-40
    1.23 * AATOAU,
    1.20 * AATOAU,
    1.20 * AATOAU,
    1.18 * AATOAU,
    1.17 * AATOAU,
    1.16 * AATOAU,
    2.15 * AATOAU,
    1.90 * AATOAU,
    1.76 * AATOAU,
    1.64 * AATOAU,
    // 41-50
    1.56 * AATOAU,
    1.46 * AATOAU,
    1.38 * AATOAU,
    1.36 * AATOAU,
    1.34 * AATOAU,
    1.30 * AATOAU,
    1.36 * AATOAU,
    1.40 * AATOAU,
    1.42 * AATOAU,
    1.40 * AATOAU,
    // 51-60
    1.40 * AATOAU,
    1.37 * AATOAU,
    1.36 * AATOAU,
    1.36 * AATOAU,
    2.38 * AATOAU,
    2.06 * AATOAU,
    1.94 * AATOAU,
    1.84 * AATOAU,
    1.90 * AATOAU,
    1.88 * AATOAU,
    // 61-70
    1.86 * AATOAU,
    1.85 * AATOAU,
    1.83 * AATOAU,
    1.82 * AATOAU,
    1.81 * AATOAU,
    1.80 * AATOAU,
    1.79 * AATOAU,
    1.77 * AATOAU,
    1.77 * AATOAU,
    1.78 * AATOAU,
    // 71-80
    1.74 * AATOAU,
    1.64 * AATOAU,
    1.58 * AATOAU,
    1.50 * AATOAU,
    1.41 * AATOAU,
    1.36 * AATOAU,
    1.32 * AATOAU,
    1.30 * AATOAU,
    1.30 * AATOAU,
    1.32 * AATOAU,
    // 81-90
    1.44 * AATOAU,
    1.45 * AATOAU,
    1.50 * AATOAU,
    1.42 * AATOAU,
    1.48 * AATOAU,
    1.46 * AATOAU,
    2.42 * AATOAU,
    2.11 * AATOAU,
    2.01 * AATOAU,
    1.90 * AATOAU,
    // 91-100
    1.84 * AATOAU,
    1.83 * AATOAU,
    1.80 * AATOAU,
    1.80 * AATOAU,
    1.73 * AATOAU,
    1.68 * AATOAU,
    1.68 * AATOAU,
    1.68 * AATOAU,
    1.65 * AATOAU,
    1.67 * AATOAU,
    // 101-110
    1.73 * AATOAU,
    1.76 * AATOAU,
    1.61 * AATOAU,
    1.57 * AATOAU,
    1.49 * AATOAU,
    1.43 * AATOAU,
    1.41 * AATOAU,
    1.34 * AATOAU,
    1.29 * AATOAU,
    1.28 * AATOAU,
    // 111-118
    1.21 * AATOAU,
    1.22 * AATOAU,
    1.36 * AATOAU,
    1.43 * AATOAU,
    1.62 * AATOAU,
    1.75 * AATOAU,
    1.65 * AATOAU,
    1.57 * AATOAU,
];

/// Get atomic radius for element (in Bohr)
///
/// # Arguments
/// * `atomic_number` - Atomic number of the element (1-based)
///
/// # Returns
/// Atomic radius in Bohr, or 1.0 Bohr as fallback for invalid atomic numbers
pub fn atomic_radius(atomic_number: usize) -> Real {
    ATOMIC_RADII.get(atomic_number - 1).copied().unwrap_or(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_atomic_radii_count() {
        assert_eq!(ATOMIC_RADII.len(), 118);
    }

    #[test]
    fn test_atomic_radius() {
        // Check H and C atomic radii
        let h_radius = atomic_radius(1);
        let c_radius = atomic_radius(6);

        // H should be ~0.32 A, C should be ~0.75 A
        let aatoau = AATOAU;
        assert!((h_radius - 0.32 * aatoau).abs() < 0.01);
        assert!((c_radius - 0.75 * aatoau).abs() < 0.01);
    }

    #[test]
    fn test_heavy_element_radii() {
        // Check some heavy elements
        let au_radius = atomic_radius(79);
        let pb_radius = atomic_radius(82);

        let aatoau = AATOAU;
        assert!((au_radius - 1.30 * aatoau).abs() < 0.01);
        assert!((pb_radius - 1.45 * aatoau).abs() < 0.01);
    }

    #[test]
    fn test_atomic_radius_uses_mctc_codata_aatoau() {
        let mctc_aatoau = 1.889_726_124_620_440_4;
        assert!((atomic_radius(58) - 1.84 * mctc_aatoau).abs() < 1.0e-15);
    }
}
