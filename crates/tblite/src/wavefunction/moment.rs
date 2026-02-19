//! Multipole moment calculations
//!
//! Reference: tblite/src/tblite/wavefunction/moment.f90

use crate::env::Real;
use ndarray::{Array2, Array3};

/// Compute dipole moments
pub fn compute_dipoles(
    density: &Array2<Real>,
    dipole_integrals: &[Array2<Real>; 3],
) -> [Real; 3] {
    let mut dipole = [0.0; 3];
    
    for i in 0..3 {
        for mu in 0..density.nrows() {
            for nu in 0..density.ncols() {
                dipole[i] += density[[mu, nu]] * dipole_integrals[i][[mu, nu]];
            }
        }
    }
    
    dipole
}

/// Compute quadrupole moments
pub fn compute_quadrupoles(
    density: &Array2<Real>,
    quadrupole_integrals: &[Array2<Real>; 6],
) -> [Real; 6] {
    let mut quadrupole = [0.0; 6];
    
    for i in 0..6 {
        for mu in 0..density.nrows() {
            for nu in 0..density.ncols() {
                quadrupole[i] += density[[mu, nu]] * quadrupole_integrals[i][[mu, nu]];
            }
        }
    }
    
    quadrupole
}
