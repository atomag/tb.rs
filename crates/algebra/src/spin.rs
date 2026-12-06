//! Shared AO-matrix spin-expectation and broken-symmetry spin-flip kernels.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2};

/// Compute $\alpha$/$\beta$ populations and the spatial overlap trace
/// $(N_\alpha, N_\beta, \operatorname{Tr}(P^\alpha S P^\beta S), \langle S^2 \rangle)$
/// from unrestricted AO density matrices and the AO overlap matrix.
pub fn unrestricted_spin_expectation(
    p_alpha: ArrayView2<'_, Real>,
    p_beta: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<(Real, Real, Real, Real)> {
    let nao = overlap.nrows();
    if overlap.ncols() != nao {
        return Err(Error::InvalidInput(
            "overlap matrix must be square".to_string(),
        ));
    }
    if p_alpha.dim() != (nao, nao) || p_beta.dim() != (nao, nao) {
        return Err(Error::InvalidInput(
            "unrestricted density dimensions do not match overlap".to_string(),
        ));
    }
    let ps_alpha = p_alpha.dot(&overlap);
    let ps_beta = p_beta.dot(&overlap);
    let nalpha = ps_alpha.diag().sum();
    let nbeta = ps_beta.diag().sum();
    let mut tr_pa_s_pb_s = 0.0;
    for i in 0..nao {
        for j in 0..nao {
            tr_pa_s_pb_s += ps_alpha[[i, j]] * ps_beta[[j, i]];
        }
    }
    if !nalpha.is_finite() || !nbeta.is_finite() || !tr_pa_s_pb_s.is_finite() {
        return Err(Error::Numerical(
            "unrestricted spin expectation produced non-finite populations or overlap trace"
                .to_string(),
        ));
    }
    let sz = 0.5 * (nalpha - nbeta);
    let n_minority = nalpha.min(nbeta);
    let s_squared = (sz * (sz + 1.0) + n_minority - tr_pa_s_pb_s).max(0.0);
    Ok((nalpha, nbeta, tr_pa_s_pb_s, s_squared))
}

/// Compute total electron count $\operatorname{Tr}(P S)$ from a restricted AO density matrix.
pub fn restricted_electron_count(
    p_total: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<Real> {
    let nao = overlap.nrows();
    if overlap.ncols() != nao {
        return Err(Error::InvalidInput(
            "overlap matrix must be square".to_string(),
        ));
    }
    if p_total.dim() != (nao, nao) {
        return Err(Error::InvalidInput(
            "restricted density dimensions do not match overlap".to_string(),
        ));
    }
    let mut n_tot = 0.0;
    for i in 0..nao {
        for j in 0..nao {
            n_tot += p_total[[i, j]] * overlap[[j, i]];
        }
    }
    if !n_tot.is_finite() {
        return Err(Error::Numerical(
            "restricted electron count is non-finite".to_string(),
        ));
    }
    Ok(n_tot)
}

/// Build an atom-resolved boolean flip mask of length `natoms`, toggling each atom in `atoms`.
pub fn build_atom_flip_mask(natoms: usize, atoms: &[usize]) -> Result<Vec<bool>> {
    let mut flip_mask = vec![false; natoms];
    for &atom in atoms {
        if atom >= natoms {
            return Err(Error::InvalidInput(format!(
                "atom index {atom} out of bounds for {natoms} atoms"
            )));
        }
        flip_mask[atom] = !flip_mask[atom];
    }
    Ok(flip_mask)
}

/// Swap the $\alpha$ and $\beta$ AO density blocks for all AO pairs $(\mu, \nu)$ where both
/// $\mu$ and $\nu$ belong to atoms marked in `flip_mask`.
pub fn swap_flipped_ao_density_blocks(
    p_alpha: &mut Array2<Real>,
    p_beta: &mut Array2<Real>,
    ao_to_atom: &[usize],
    flip_mask: &[bool],
) -> Result<()> {
    let nao = p_alpha.nrows();
    if p_alpha.ncols() != nao || p_beta.dim() != (nao, nao) {
        return Err(Error::InvalidInput(
            "unrestricted density matrices must be square and have matching dimensions".to_string(),
        ));
    }
    if ao_to_atom.len() != nao {
        return Err(Error::InvalidInput(
            "ao_to_atom mapping length does not match AO dimension".to_string(),
        ));
    }
    let natoms = flip_mask.len();
    if ao_to_atom.iter().any(|&atom| atom >= natoms) {
        return Err(Error::InvalidInput(
            "ao_to_atom mapping contains an out-of-bounds atom index".to_string(),
        ));
    }
    for mu in 0..nao {
        let flip_mu = flip_mask[ao_to_atom[mu]];
        if !flip_mu {
            continue;
        }
        for nu in mu..nao {
            if flip_mask[ao_to_atom[nu]] {
                std::mem::swap(&mut p_alpha[[mu, nu]], &mut p_beta[[mu, nu]]);
                if mu != nu {
                    std::mem::swap(&mut p_alpha[[nu, mu]], &mut p_beta[[nu, mu]]);
                }
            }
        }
    }
    Ok(())
}

/// Flip the local spin polarization on `atoms` in-place in `(p_alpha, p_beta)` and return
/// the updated Mulliken populations `(nalpha, nbeta)` and rounded net unpaired electron count
/// `nuhf = (nalpha - nbeta).round()`.
pub fn flip_ao_density_atom_spins(
    p_alpha: &mut Array2<Real>,
    p_beta: &mut Array2<Real>,
    overlap: ArrayView2<'_, Real>,
    ao_to_atom: &[usize],
    natoms: usize,
    atoms: &[usize],
) -> Result<(Real, Real, Real)> {
    let nao = overlap.nrows();
    if overlap.ncols() != nao {
        return Err(Error::InvalidInput(
            "overlap matrix must be square".to_string(),
        ));
    }
    let flip_mask = build_atom_flip_mask(natoms, atoms)?;
    swap_flipped_ao_density_blocks(p_alpha, p_beta, ao_to_atom, &flip_mask)?;
    let mut nalpha = 0.0;
    let mut nbeta = 0.0;
    for i in 0..nao {
        for j in 0..nao {
            let s_ji = overlap[[j, i]];
            nalpha += p_alpha[[i, j]] * s_ji;
            nbeta += p_beta[[i, j]] * s_ji;
        }
    }
    if !nalpha.is_finite() || !nbeta.is_finite() {
        return Err(Error::Numerical(
            "flipped AO density produced non-finite electron populations".to_string(),
        ));
    }
    let nuhf = (nalpha - nbeta).round();
    Ok((nalpha, nbeta, nuhf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn spin_expectation_and_flip_preserve_orthogonal_dimer_populations() {
        let overlap = Array2::eye(2);
        let mut p_alpha = array![[1.0, 0.0], [0.0, 1.0]];
        let mut p_beta = array![[0.0, 0.0], [0.0, 0.0]];
        let (na, nb, tr, s2) =
            unrestricted_spin_expectation(p_alpha.view(), p_beta.view(), overlap.view()).unwrap();
        assert!((na - 2.0).abs() < 1e-14);
        assert!(nb.abs() < 1e-14);
        assert!(tr.abs() < 1e-14);
        assert!((s2 - 2.0).abs() < 1e-14);

        let (na_bs, nb_bs, nuhf_bs) =
            flip_ao_density_atom_spins(&mut p_alpha, &mut p_beta, overlap.view(), &[0, 1], 2, &[1])
                .unwrap();
        assert!((na_bs - 1.0).abs() < 1e-14);
        assert!((nb_bs - 1.0).abs() < 1e-14);
        assert!(nuhf_bs.abs() < 1e-14);
        let (_, _, _, s2_bs) =
            unrestricted_spin_expectation(p_alpha.view(), p_beta.view(), overlap.view()).unwrap();
        assert!((s2_bs - 1.0).abs() < 1e-14);
    }
}
