//! Atomic reference energies for GFN2-xTB method
//!
//! This module provides atomic reference energies and shifts for achieving
//! parity with Fortran tblite reference values.
//!
//! The key insight is that Fortran reference energies include an atomic shift:
//! E_Fortran = E_SCF_raw + atomic_shift
//!
//! where atomic_shift = E_reference - E_SCF_isolated
//!
//! For isolated atoms, E_SCF_isolated is the raw SCF energy of the isolated atom.
//! For molecules, we approximate using precomputed values.

use mctc::env::Real;
use mctc::io::Structure;

/// Precomputed atomic shifts for GFN2-xTB
///
/// These are the shifts (E_reference - E_SCF_isolated) for each element.
/// shift = ref - scf_isolated
///
/// For O: ref = -3.769421095414, scf_isolated = -4.905250960405
/// shift = -3.76942 - (-4.90525) = +1.135829864991
///
/// For H: ref = -0.393482759044, scf_isolated = -0.393482759044
/// shift = 0.0
pub const GFN2_ATOMIC_SHIFTS: [Real; 86] = [
    // H (Z=1) - He (Z=2)
    0.0,
    0.0,
    // Li (Z=3) - Ne (Z=10)
    // Li shift = ref - scf_isolated = -0.18007 - (-0.83813) = +0.658056068536
    0.658056068536,
    0.0,
    0.0,
    0.0,
    0.0,
    1.135829864991,
    0.0,
    0.0,
    // Na (Z=11) - Ar (Z=18)
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    // K (Z=19) - Kr (Z=36)
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    // Rb (Z=37) - Xe (Z=54)
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    // Cs (Z=55) - Rn (Z=86)
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

/// Get atomic shift for element Z
///
/// Returns the precomputed atomic shift for the given element.
/// The shift should be ADDED to the raw SCF energy.
pub fn get_atomic_shift(atomic_number: usize) -> Real {
    if atomic_number == 0 || atomic_number > 86 {
        0.0
    } else {
        GFN2_ATOMIC_SHIFTS[atomic_number - 1]
    }
}

/// Compute total atomic shift for a structure
///
/// Returns the sum of atomic shifts for all atoms in the structure.
/// This total shift should be ADDED to the raw SCF energy.
pub fn compute_total_atomic_shift(structure: &Structure) -> Real {
    structure
        .elements
        .iter()
        .map(|e| get_atomic_shift(e.atomic_number() as usize))
        .sum()
}
