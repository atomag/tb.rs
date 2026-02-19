//! Density matrix calculations
//!
//! Reference: tblite/src/tblite/wavefunction/density.f90

use crate::env::Real;
use ndarray::Array2;

/// Density matrix type
pub type DensityMatrix = Array2<Real>;

/// Compute density matrix from coefficients and occupation
pub fn compute_density(
    coeffs: &Array2<Real>,
    occupation: &[Real],
) -> DensityMatrix {
    let nao = coeffs.nrows();
    let mut density = Array2::zeros((nao, nao));
    
    for (i, occ) in occupation.iter().enumerate() {
        if *occ > 0.0 {
            for mu in 0..nao {
                for nu in 0..nao {
                    density[[mu, nu]] += occ * coeffs[[mu, i]] * coeffs[[nu, i]];
                }
            }
        }
    }
    
    density
}
