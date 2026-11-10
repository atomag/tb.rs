//! Kinetic energy integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90 (kinetic part)

use crate::basis::r#type::Cgto;
#[cfg(test)]
use crate::integral::recurrence::{form_product, horizontal_shift, overlap_1d};
pub use ::integral::tblite::kinetic::{
    kinetic_3d, kinetic_cgto, overlap_3d, transform0, KineticIntegrals, LMAP, LX, MAXL, MAXL2,
    MLAO, MSAO, SMAP, SQRT_PI, SQRT_PI3,
};
use mctc::env::{Real, Result};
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
    use crate::integral::overlap;

    #[test]
    fn test_overlap_1d() {
        // Test 1D overlap integrals used by kinetic code
        let alpha: Real = 1.0;

        // Even moments should be non-zero
        assert!((overlap_1d(0, alpha) - 1.0).abs() < 1e-10);
        assert!(overlap_1d(2, alpha) > 0.0);
        assert!(overlap_1d(4, alpha) > 0.0);

        // Odd moments should be zero
        assert_eq!(overlap_1d(1, alpha), 0.0);
        assert_eq!(overlap_1d(3, alpha), 0.0);
    }

    #[test]
    fn test_horizontal_shift() {
        // Test horizontal shift for various angular momenta
        let mut cfs_s = [1.0, 0.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 0, &mut cfs_s);
        assert_eq!(cfs_s[0], 1.0); // s orbital unchanged

        let mut cfs_p = [0.0, 1.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 1, &mut cfs_p);
        assert!((cfs_p[0] - 0.5).abs() < 1e-10);

        let mut cfs_d = [0.0, 0.0, 1.0, 0.0, 0.0];
        horizontal_shift(0.5, 2, &mut cfs_d);
        assert!((cfs_d[0] - 0.25).abs() < 1e-10);
        assert!((cfs_d[1] - 1.0).abs() < 1e-10);
    }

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

    #[test]
    fn test_form_product() {
        // Test the form_product function for different angular momentum combinations

        // s-s: <s|s> = <s>
        let a_s = [1.0, 0.0, 0.0, 0.0, 0.0];
        let b_s = [1.0, 0.0, 0.0, 0.0, 0.0];
        let mut d = [0.0; 9];
        form_product(&a_s, &b_s, 0, 0, &mut d);
        assert!((d[0] - 1.0).abs() < 1e-10);

        // s-p: <s|p> = <s> + <p>
        let a_p = [0.0, 1.0, 0.0, 0.0, 0.0];
        let mut d = [0.0; 9];
        form_product(&a_s, &a_p, 0, 1, &mut d);
        assert!((d[1] - 1.0).abs() < 1e-10);

        // p-p: <p|p> = <s> + <p> + <d>
        let mut d = [0.0; 9];
        form_product(&a_p, &a_p, 1, 1, &mut d);
        assert!((d[2] - 1.0).abs() < 1e-10);

        // f-branch recurrence must match tblite exactly.
        let a_f = [0.7, -1.2, 2.3, -0.4, 0.0];
        let b_f = [-0.5, 1.1, 0.9, -1.7, 0.0];
        let mut d = [0.0; 9];
        form_product(&a_f, &b_f, 3, 3, &mut d);
        assert!((d[4] - (a_f[1] * b_f[3] + a_f[3] * b_f[1] + a_f[2] * b_f[2])).abs() < 1e-12);
        assert!((d[5] - (a_f[2] * b_f[3] + a_f[3] * b_f[2])).abs() < 1e-12);
        assert!((d[6] - (a_f[3] * b_f[3])).abs() < 1e-12);
    }

    #[test]
    fn test_form_product_g_branch_matches_tblite_recurrence() {
        // Current upstream xTB parametrizations do not instantiate g shells in production.
        // Keep this as a direct source-conformance test for the translated recurrence.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let mut d = [0.0; 9];
        form_product(&a, &b, 4, 4, &mut d);

        let expected = [10.0, 40.0, 100.0, 200.0, 350.0, 590.0, 460.0, 400.0, 250.0];
        for idx in 0..expected.len() {
            assert!(
                (d[idx] - expected[idx]).abs() < 1.0e-12,
                "Mismatch at d[{idx}]: got {}, expected {}",
                d[idx],
                expected[idx]
            );
        }
    }

    #[test]
    fn test_kinetic_transform_matches_overlap_for_high_l() {
        let mut cart = Array2::zeros((15, 15));
        for i in 0..15 {
            cart[[i, i]] = (i as Real + 1.0) * 0.01;
        }

        let mut kinetic_sph = Array2::zeros((13, 13));
        let mut overlap_sph = Array2::zeros((13, 13));

        transform0(4, 4, &cart, &mut kinetic_sph);
        overlap::transform0(4, 4, &cart, &mut overlap_sph);

        for i in 0..13 {
            for j in 0..13 {
                assert!(
                    (kinetic_sph[[i, j]] - overlap_sph[[i, j]]).abs() < 1e-12,
                    "Mismatch in g-g transform at ({}, {})",
                    i,
                    j
                );
            }
        }
    }
}
