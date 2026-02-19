//! Mulliken charge analysis
//!
//! Reference: tblite/src/tblite/wavefunction/charge.f90

use crate::env::Real;
use ndarray::{Array1, Array2};

/// Shell charges
pub type ShellCharges = Array1<Real>;

/// Atomic charges
pub type AtomicCharges = Array1<Real>;

/// Compute Mulliken charges
pub fn compute_charges(
    density: &Array2<Real>,
    overlap: &Array2<Real>,
    ao_to_atom: &[usize],
) -> AtomicCharges {
    let natoms = *ao_to_atom.iter().max().unwrap_or(&0) + 1;
    let mut charges = Array1::zeros(natoms);
    
    // Mulliken population: P * S
    let ps = density * overlap;
    
    for (mu, atom) in ao_to_atom.iter().enumerate() {
        charges[*atom] += ps[[mu, mu]];
    }
    
    charges
}
