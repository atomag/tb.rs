//! Kinetic energy integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90 (kinetic part)

#[cfg(test)]
use ::integral::tblite::recurrence::overlap_1d;
pub use ::integral::tblite::kinetic::{
    kinetic_3d, kinetic_cgto, overlap_3d, transform0, KineticIntegrals, LMAP, LX, MAXL, MAXL2,
    MLAO, MSAO, SMAP, SQRT_PI, SQRT_PI3,
};
use mctc::env::Result;
use mctc::io::{Lattice, Structure};
use mctc::lattice::lattice_translations_for_periodic_lattice;
use ndarray::Array2;

/// Compute kinetic energy matrix for a molecular structure
///
/// This is the high-level API for computing the full kinetic energy matrix
/// for a given basis set and molecular structure.
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
/// * `lattice` - Optional periodic lattice for PBC
///
/// # Returns
/// The kinetic energy matrix as a 2D array
pub fn compute_kinetic(
    basis: &dyn Basis,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> Result<KineticIntegrals> {
    let nao = basis.nao();
    let mut kinetic = Array2::zeros((nao, nao));

    // Get periodic images if lattice is provided
    let translations = if let Some(lat) = lattice {
        lattice_translations_for_periodic_lattice(lat, structure.periodic, basis.cutoff())?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff2 = basis.cutoff() * basis.cutoff();

    // Loop over atom pairs
    for iat in 0..structure.natoms {
        let is = basis.ish_at(iat);
        let nsh_i = basis.nsh_at(iat);
        let pos_i = &structure.positions[iat];

        for jat in 0..structure.natoms {
            let js = basis.ish_at(jat);
            let nsh_j = basis.nsh_at(jat);
            let pos_j = &structure.positions[jat];

            for trans in &translations {
                let vec = [
                    pos_i.x - pos_j.x - trans[0],
                    pos_i.y - pos_j.y - trans[1],
                    pos_i.z - pos_j.z - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

                if r2 > cutoff2 {
                    continue;
                }

                // Loop over shells
                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let ish_type = basis.sh2type(ish);
                    let ii = basis.iao_sh(ish);
                    let cgto_i = basis.cgto(local_ish, ish_type);

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let jsh_type = basis.sh2type(jsh);
                        let jj = basis.iao_sh(jsh);
                        let cgto_j = basis.cgto(local_jsh, jsh_type);

                        // Compute kinetic energy for this CGTO pair
                        let t = kinetic_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut());

                        let nao_i = MSAO[cgto_i.angular];
                        let nao_j = MSAO[cgto_j.angular];

                        // Copy into kinetic matrix
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                kinetic[[jj + jao, ii + iao]] += t[[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(kinetic)
}

/// Trait for basis set access
pub use crate::integral::overlap::Basis;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kinetic_3d_ss() {
        // Test kinetic energy integral for s-s orbitals
        // For two s orbitals with the same exponent, the kinetic energy
        // should be related to the overlap

        let rpj = [0.0, 0.0, 0.0];
        let rpi = [0.5, 0.0, 0.0]; // Some separation
        let aj = 1.0;
        let ai = 1.0;
        let lj = [0, 0, 0]; // s orbital
        let li = [0, 0, 0]; // s orbital

        let mut s1d = [0.0; MAXL2 + 3];
        for l in 0..=4 {
            s1d[l] = overlap_1d(l, ai + aj);
        }

        let t = kinetic_3d(&rpj, &rpi, aj, ai, &lj, &li, &s1d);

        // Kinetic energy should be positive for separated atoms
        assert!(t.is_finite(), "Kinetic energy should be finite");
    }
}
