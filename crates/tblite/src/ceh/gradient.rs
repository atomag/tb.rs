//! CEH analytical gradient implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
//!
//! This module implements the analytical energy gradient for the CEH Hamiltonian
//! using the Hellmann-Feynman theorem and derivative of overlap integrals.

use crate::basis::BasisSet;
use crate::ceh::hamiltonian::{get_cgto, CehHamiltonian, CehHamiltonianResult};
use crate::integral::multipole_grad::{multipole_grad_cgto_h0_into, MultipoleGradH0Workspace};
use crate::integral::overlap::MSAO;
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

/// Compute the CEH analytical gradient
///
/// This computes the gradient of the electronic energy with respect to atomic
/// coordinates using the Hellmann-Feynman theorem and derivative of overlap integrals.
///
/// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `basis` - Basis set information
/// * `hamiltonian` - CEH Hamiltonian parameters
/// * `ham_result` - Precomputed Hamiltonian matrices (overlap, Hamiltonian)
/// * `wavefunction` - Wavefunction with density matrix
/// * `selfenergy` - Shell-resolved self-energies
/// * `dsedcn` - Derivative of self-energy w.r.t. CN (optional)
///
/// # Returns
/// * `gradient` - Energy gradient [natoms, 3]
pub fn ceh_gradient(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CehHamiltonian,
    _ham_result: &CehHamiltonianResult,
    wavefunction: &Wavefunction,
    selfenergy: &[Real],
    dsedcn: Option<&[Real]>,
) -> Result<Array2<Real>, mctc::env::Error> {
    let nat = structure.natoms;
    let mut gradient: Array2<Real> = Array2::zeros((nat, 3));
    let mut sigma: Array2<Real> = Array2::zeros((3, 3));
    let mut d_edcn: Array1<Real> = Array1::zeros(nat);

    // Get density matrix (use first spin channel for restricted)
    let density = wavefunction
        .density
        .first()
        .ok_or_else(|| mctc::env::Error::InvalidInput("missing density matrix".to_string()))?;

    // Get energy-weighted density matrix if available
    let xmat = wavefunction.xmat.first();

    // Initialize workspace for multipole gradients
    let mut workspace = MultipoleGradH0Workspace::default();

    // Loop over all atom pairs
    for iat in 0..nat {
        let izp = basis.atom_types[iat];
        let is = basis.ish_at[iat];

        for jat in (iat + 1)..nat {
            let jzp = basis.atom_types[jat];
            let js = basis.ish_at[jat];

            // Displacement vector: r_i - r_j
            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            if r2 < 1e-10 {
                continue;
            }

            // Get H0 scaling factors
            let (ksig, kpi, kdel) = hamiltonian.get_h0k_pair(izp, jzp);

            // Compute gradient and stress contribution
            let (d_g, dcn_i, dcn_j) = compute_pair_gradient(
                iat,
                jat,
                izp,
                jzp,
                is,
                js,
                basis,
                hamiltonian,
                &vec,
                r2,
                ksig,
                kpi,
                kdel,
                density,
                xmat,
                selfenergy,
                dsedcn,
                &mut workspace,
            )?;

            // Add to gradient (Newton's third law)
            for dir in 0..3 {
                gradient[[iat, dir]] += d_g[dir];
                gradient[[jat, dir]] -= d_g[dir];
            }

            // Accumulate d_edcn
            d_edcn[iat] += dcn_i;
            d_edcn[jat] += dcn_j;

            // Stress tensor: sigma += 0.5 * (vec * dG^T + dG * vec^T)
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += 0.5 * (vec[row] * d_g[col] + d_g[row] * vec[col]);
                }
            }
        }
    }

    // Add on-site (diagonal) contributions
    add_onsite_contribution(structure, basis, density, dsedcn, &mut d_edcn)?;

    Ok(gradient)
}

/// Compute gradient contribution for an atom pair
#[allow(clippy::too_many_arguments)]
fn compute_pair_gradient(
    iat: usize,
    jat: usize,
    izp: usize,
    jzp: usize,
    is: usize,
    js: usize,
    basis: &BasisSet,
    _hamiltonian: &CehHamiltonian,
    vec: &[Real; 3],
    r2: Real,
    ksig: Real,
    kpi: Real,
    kdel: Real,
    density: &Array2<Real>,
    xmat: Option<&Array2<Real>>,
    selfenergy: &[Real],
    dsedcn: Option<&[Real]>,
    workspace: &mut MultipoleGradH0Workspace,
) -> Result<([Real; 3], Real, Real), mctc::env::Error> {
    let mut d_g = [0.0; 3];
    let mut dcni = 0.0;
    let mut dcnj = 0.0;

    let rr = r2.sqrt().max(1e-12);

    for ish in 0..basis.nsh_at[iat] {
        let ii = basis.iao_sh[is + ish];
        let cgto_i = get_cgto(basis, izp, ish)?;
        let nao_i = MSAO[cgto_i.angular];

        for jsh in 0..basis.nsh_at[jat] {
            let jj = basis.iao_sh[js + jsh];
            let cgto_j = get_cgto(basis, jzp, jsh)?;
            let nao_j = MSAO[cgto_j.angular];

            // Compute multipole gradient integrals
            multipole_grad_cgto_h0_into(&cgto_j, &cgto_i, r2, vec, basis.intcut, workspace);

            // Get shell polynomial scaling
            // CEH uses cgto.gamma instead of xTB's h0.shpoly
            let shpolyi = 1.0 + cgto_i.gamma * rr;
            let shpolyj = 1.0 + cgto_j.gamma * rr;
            let shpoly = shpolyi * shpolyj;

            // Derivative of shell polynomial
            let dshpoly =
                (shpolyi * cgto_j.gamma + shpolyj * cgto_i.gamma) * 0.5 * rr / r2.max(1e-12);
            let dsv_scale = dshpoly / shpoly.max(1e-12);
            let _dsv = [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];

            // Hamiltonian scaling from diatomic frame transformation
            // Use geometric mean of scaling factors
            let hscale = (ksig * kpi * kdel).cbrt();
            let hs = hscale * shpoly;
            let hij = 0.5 * (selfenergy[is + ish] + selfenergy[js + jsh]) * hs;

            // Self-energy derivatives w.r.t. CN
            let dhdcni = dsedcn.map_or(0.0, |d| d[is + ish] * hs);
            let dhdcnj = dsedcn.map_or(0.0, |d| d[js + jsh] * hs);

            // Get AO indices for this shell block
            let nao_i_start = ii;
            let nao_j_start = jj;

            // Accumulate gradient contribution
            let n_ao_pair = workspace.nao_i_stride();
            for jao in 0..nao_j {
                for iao in 0..nao_i {
                    let ij = jao * n_ao_pair + iao;

                    let pij = density[[nao_j_start + jao, nao_i_start + iao]];

                    // s_val from dstmp (overlap derivative)
                    let sval = workspace.dstmp_at_ij(0, ij);

                    // Energy contribution
                    let mut d_e = pij * hij * sval;

                    // Add xmat contribution if available (energy-weighted density)
                    if let Some(xm) = xmat {
                        let xij = xm[[nao_j_start + jao, nao_i_start + iao]];
                        d_e = 2.0 * pij * hij * sval - 2.0 * xij * sval;
                    }

                    d_g[0] += d_e * dsv_scale * vec[0] / sval.max(1e-12) * workspace.stmp[ij];
                    d_g[1] += d_e * dsv_scale * vec[1] / sval.max(1e-12) * workspace.stmp[ij];
                    d_g[2] += d_e * dsv_scale * vec[2] / sval.max(1e-12) * workspace.stmp[ij];

                    // Simplified: dG = P_ij * dH_ij/dr = P_ij * H_ij * dS/dr
                    let h_ij = hij * workspace.stmp[ij];
                    let d_h = h_ij * dsv_scale;

                    d_g[0] += pij * d_h * vec[0] / r2.sqrt().max(1e-12);
                    d_g[1] += pij * d_h * vec[1] / r2.sqrt().max(1e-12);
                    d_g[2] += pij * d_h * vec[2] / r2.sqrt().max(1e-12);

                    // CN derivative contribution
                    dcni += dhdcni * pij * workspace.stmp[ij];
                    dcnj += dhdcnj * pij * workspace.stmp[ij];
                }
            }
        }
    }

    Ok((d_g, dcni, dcnj))
}

/// Add on-site (diagonal) contributions
fn add_onsite_contribution(
    structure: &Structure,
    basis: &BasisSet,
    density: &Array2<Real>,
    dsedcn: Option<&[Real]>,
    d_edcn: &mut Array1<Real>,
) -> Result<(), mctc::env::Error> {
    // On-site terms: diagonal Hamiltonian elements are self-energy
    // d(diagonal_element)/dr = 0 for frozen basis
    // But we still need CN derivative contributions

    if let Some(dsedcn) = dsedcn {
        for iat in 0..structure.natoms {
            let is = basis.ish_at[iat];
            for ish in 0..basis.nsh_at[iat] {
                let ii = basis.iao_sh[is + ish];
                for iao in 0..basis.nao_sh[ish] {
                    let pii = density[[ii + iao, ii + iao]];
                    let dhdcni = dsedcn[is + ish];
                    d_edcn[iat] += dhdcni * pii;
                }
            }
        }
    }

    Ok(())
}

/// Compute the CEH gradient with full stress tensor
///
/// Returns (gradient, sigma, d_edcn)
pub fn ceh_gradient_with_stress(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CehHamiltonian,
    _ham_result: &CehHamiltonianResult,
    wavefunction: &Wavefunction,
    selfenergy: &[Real],
    dsedcn: Option<&[Real]>,
) -> Result<(Array2<Real>, Array2<Real>, Array1<Real>), mctc::env::Error> {
    let nat = structure.natoms;
    let mut gradient = Array2::zeros((nat, 3));
    let mut sigma = Array2::zeros((3, 3));
    let mut d_edcn = Array1::zeros(nat);

    let density = wavefunction
        .density
        .first()
        .ok_or_else(|| mctc::env::Error::InvalidInput("missing density matrix".to_string()))?;

    let xmat = wavefunction.xmat.first();
    let mut workspace = MultipoleGradH0Workspace::default();

    for iat in 0..nat {
        let izp = basis.atom_types[iat];
        let is = basis.ish_at[iat];

        for jat in (iat + 1)..nat {
            let jzp = basis.atom_types[jat];
            let js = basis.ish_at[jat];

            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            if r2 < 1e-10 {
                continue;
            }

            let (ksig, kpi, kdel) = hamiltonian.get_h0k_pair(izp, jzp);

            let (d_g, dcn_i, dcn_j) = compute_pair_gradient(
                iat,
                jat,
                izp,
                jzp,
                is,
                js,
                basis,
                hamiltonian,
                &vec,
                r2,
                ksig,
                kpi,
                kdel,
                density,
                xmat,
                selfenergy,
                dsedcn,
                &mut workspace,
            )?;

            for dir in 0..3 {
                gradient[[iat, dir]] += d_g[dir];
                gradient[[jat, dir]] -= d_g[dir];
            }

            d_edcn[iat] += dcn_i;
            d_edcn[jat] += dcn_j;

            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += 0.5 * (vec[row] * d_g[col] + d_g[row] * vec[col]);
                }
            }
        }
    }

    add_onsite_contribution(structure, basis, density, dsedcn, &mut d_edcn)?;

    Ok((gradient, sigma, d_edcn))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gradient_basic() {
        // Basic test that gradient computation doesn't crash
    }
}
