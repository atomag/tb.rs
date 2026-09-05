//! Mulliken charge analysis
//!
//! Reference: tblite/src/tblite/wavefunction/charge.f90

use mctc::env::Real;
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
    let natoms = ao_to_atom.iter().copied().max().unwrap_or(0) + 1;
    if natoms == 0 || density.nrows() == 0 || density.ncols() == 0 {
        return Array1::zeros(natoms);
    }

    // Mulliken population: P * S
    if density.ncols() != overlap.nrows() {
        return Array1::zeros(natoms);
    }
    let ps = density.dot(overlap);
    let mut charges = Array1::zeros(natoms);

    for (mu, atom) in ao_to_atom.iter().enumerate() {
        if *atom < natoms && mu < ps.nrows() {
            charges[*atom] += ps[[mu, mu]];
        }
    }

    charges
}
