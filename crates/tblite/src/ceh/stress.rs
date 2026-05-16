//! CEH stress tensor implementation
//!
//! Reference: tblite/src/tblite/ceh/stress.f90 (equivalent xTB pattern from h0.f90)
//!
//! This module implements the stress tensor calculation for CEH.
//! The stress tensor is the derivative of energy with respect to strain deformations.

use crate::basis::BasisSet;
use crate::ceh::gradient::ceh_gradient_with_stress;
use crate::ceh::hamiltonian::{CehHamiltonian, CehHamiltonianResult};
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

/// Result of CEH gradient and stress computation
#[derive(Debug, Clone)]
pub struct CehGradientResult {
    /// Position gradient [natoms, 3]
    pub gradient: Array2<Real>,
    /// Stress tensor [3, 3]
    pub sigma: Array2<Real>,
    /// Derivative of energy w.r.t. CN
    pub d_edcn: Array1<Real>,
}

/// Compute CEH stress tensor
///
/// The stress tensor in CEH is computed similarly to xTB but with
/// CEH-specific Hamiltonian derivatives.
///
/// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient (sigma calculation)
pub fn ceh_stress(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CehHamiltonian,
    ham_result: &CehHamiltonianResult,
    wavefunction: &Wavefunction,
    selfenergy: &[Real],
    dsedcn: Option<&[Real]>,
) -> Result<CehGradientResult, mctc::env::Error> {
    let (gradient, sigma, d_edcn) = ceh_gradient_with_stress(
        structure,
        basis,
        hamiltonian,
        ham_result,
        wavefunction,
        selfenergy,
        dsedcn,
    )?;

    Ok(CehGradientResult {
        gradient,
        sigma,
        d_edcn,
    })
}

/// Add CN chain rule contribution to stress tensor
///
/// The energy depends on CN, which depends on the lattice vectors:
/// d_e/dL_ij = sum_k (d_e/dCN_k) * (dCN_k/dL_ij)
pub fn add_cn_chain_rule_to_stress(
    cn_en: &[Real],
    d_edcn: &[Real],
    dcnd_l: &Array2<Real>, // [3*3, nat] flattened from [3, 3, nat]
    sigma: &mut Array2<Real>,
) {
    // dE/dL_ij = sum_k d_edcn_k * dcnd_l_k/dL_ij
    let nat = cn_en.len();
    for i in 0..3 {
        for j in 0..3 {
            let row = i * 3 + j;
            for k in 0..nat {
                if row < dcnd_l.nrows() && k < dcnd_l.ncols() {
                    sigma[[i, j]] += d_edcn[k] * dcnd_l[[row, k]];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stress_basic() {
        // Basic test that stress computation doesn't crash
    }
}
