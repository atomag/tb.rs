//! Mayer bond order routines.
//!
//! Reference: tblite/src/tblite/wavefunction/mulliken.f90 (`get_mayer_bond_orders*`).

use crate::error::{Error, Result};
use ndarray::Array2;

/// Mayer bond orders for a one-channel (restricted) density matrix.
///
/// Checked-in `tblite` contracts every supplied density channel with unit
/// weight and then converts two-channel output from up/down to charge/magnet.
/// There is no restricted-only factor of one half.
pub fn get_mayer_bond_orders(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Array2<f64>> {
    let ps = checked_ps(density, overlap)?;
    Ok(accumulate_from_ps(&ps, ao_to_atom, nat, 1.0))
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

/// Released g-xTB Mayer channels in charge/magnetization representation.
///
/// This is deliberately separate from the checked-in-source routines above.
/// The released x86_64 executable
/// (`1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`)
/// selects a factor of `2.0` for a rank-3 density with two spin planes and
/// `1.0` otherwise at `get_mayer_bond_orders_.a+0x1ed` (`0x128b1cd`).
/// O13 named return-boundary captures show that the factor multiplies both
/// charge and magnetization WBO channels.  Checked-in
/// `wavefunction/mulliken.f90` has no such factor, so callers requesting source
/// theory must continue to use [`get_mayer_bond_orders`] or
/// [`get_mayer_bond_orders_by_spin`].
pub fn get_mayer_bond_order_channels_released_gxtb(
    densities: &[&Array2<f64>],
    overlap: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<Vec<Array2<f64>>> {
    match densities {
        [density] => Ok(vec![get_mayer_bond_orders(
            density, overlap, ao_to_atom, nat,
        )?]),
        [density_alpha, density_beta] => {
            let alpha = get_mayer_bond_orders_by_spin(&[density_alpha], overlap, ao_to_atom, nat)?;
            let beta = get_mayer_bond_orders_by_spin(&[density_beta], overlap, ao_to_atom, nat)?;
            Ok(vec![(&alpha + &beta) * 2.0, (&alpha - &beta) * 2.0])
        }
        _ => Err(Error::InvalidInput(format!(
            "released g-xTB Mayer bond orders require one or two density channels, got {}",
            densities.len()
        ))),
    }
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
            // Checked-in tblite source:
            // wavefunction/mulliken.f90:get_mayer_bond_orders, lines 186-188.
            // The released routine applies
            // `merge(psmat(iao,jao)*psmat(jao,iao), 0, iat /= jat)` before
            // reducing AO pairs into the atom-pair matrix.  Same-atom AO
            // products therefore never contribute to the public WBO matrix.
            if a == b {
                continue;
            }
            bo[[a, b]] += scale * ps[[mu, nu]] * ps[[nu, mu]];
        }
    }
    bo
}
