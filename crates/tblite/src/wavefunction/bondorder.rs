//! Mayer bond order routines.
//!
//! Reference: tblite/src/tblite/wavefunction/mulliken.f90 (`get_mayer_bond_orders*`).

use crate::error::{Error, Result};
use ndarray::Array2;

/// Mayer bond orders for a closed-shell (RHF-like) total density matrix.
///
/// The provided density is assumed to be spin-summed. A factor of 1/2 is
/// applied so this matches the sum-over-spins formulation used by UHF.
pub fn get_mayer_bond_orders(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Array2<f64>> {
    let ps = checked_ps(density, overlap)?;
    Ok(accumulate_from_ps(&ps, ao_to_atom, nat, 0.5))
}

/// Mayer bond orders for explicit spin channels (RHF-channel or UHF-compatible).
///
/// For `nspin=1`, this reduces to a single-channel contribution. For
/// `nspin=2`, this corresponds to the standard UHF form:
/// `BO = sum_sigma (P_sigma S)_(mu,nu) (P_sigma S)_(nu,mu)`.
pub fn get_mayer_bond_orders_by_spin(
    densities: &[&Array2<f64>],
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Array2<f64>> {
    if densities.is_empty() {
        return Err(Error::InvalidInput(
            "Mayer bond orders require at least one spin channel".to_string(),
        ));
    }

    let mut bo = Array2::<f64>::zeros((nat, nat));
    for density in densities {
        let ps = checked_ps(density, overlap)?;
        bo += &accumulate_from_ps(&ps, ao_to_atom, nat, 1.0);
    }
    Ok(bo)
}

/// Convenience wrapper for two-channel (alpha/beta) bond orders.
pub fn get_mayer_bond_orders_uhf(
    density_alpha: &Array2<f64>,
    density_beta: &Array2<f64>,
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Array2<f64>> {
    get_mayer_bond_orders_by_spin(&[density_alpha, density_beta], overlap, ao_to_atom, nat)
}

fn checked_ps(density: &Array2<f64>, overlap: &Array2<f64>) -> Result<Array2<f64>> {
    if density.nrows() != density.ncols()
        || overlap.nrows() != overlap.ncols()
        || density.ncols() != overlap.nrows()
    {
        return Err(Error::InvalidInput(format!(
            "Mayer bond order dimension mismatch: density {}x{}, overlap {}x{}",
            density.nrows(),
            density.ncols(),
            overlap.nrows(),
            overlap.ncols()
        )));
    }
    Ok(density.dot(overlap))
}

fn accumulate_from_ps(
    ps: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
    scale: f64,
) -> Array2<f64> {
    let nao = ps.nrows().min(ao_to_atom.len());
    let mut bo = Array2::<f64>::zeros((nat, nat));
    for mu in 0..nao {
        let a = ao_to_atom[mu];
        if a >= nat {
            continue;
        }
        for nu in 0..nao {
            let b = ao_to_atom[nu];
            if b >= nat {
                continue;
            }
            bo[[a, b]] += scale * ps[[mu, nu]] * ps[[nu, mu]];
        }
    }
    bo
}
