//! Quadrupole integral calculation
//!
//! Reference: tblite/src/tblite/integral/multipole.f90 (quadrupole part)

use crate::basis::r#type::BasisSet;
#[cfg(test)]
use crate::basis::r#type::Cgto;
use crate::integral::overlap::MSAO;
#[cfg(test)]
use crate::integral::overlap::{overlap_1d, LMAP, LX, MAXL2, MLAO};
pub use ::integral::tblite::quadrupole::{
    moment_1d, moment_3d, quadrupole_cgto, QuadrupoleIntegrals,
};
use mctc::env::{Real, Result};
use mctc::io::{Lattice, Structure};
use mctc::lattice::lattice_translations_for_cutoff;
use ndarray::Array2;

/// Compute quadrupole integrals for a basis set on a structure
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
///
/// # Returns
/// The quadrupole integrals as an array of 6 matrices [xx, xy, xz, yy, yz, zz]
pub fn compute_quadrupole(
    basis: &BasisSet,
    structure: &Structure,
    _lattice: Option<&Lattice>,
) -> Result<QuadrupoleIntegrals> {
    let nao = basis.nao();
    let mut quadrupole = [
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
    ];

    let cutoff = basis.realspace_cutoff(None);
    let cutoff2 = cutoff * cutoff;
    let translations = lattice_translations_for_cutoff(structure, cutoff)?;
    let ntypes = basis.nsh_id.len();
    let natoms = structure.natoms;

    for iat in 0..natoms {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let pos_i = structure.positions[iat];
        for jat in 0..natoms {
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let pos_j = structure.positions[jat];

            for trans in &translations {
                let vec = [
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

                if r2 > cutoff2 {
                    continue;
                }

                for ish in 0..nsh_i {
                    let i_shell = is + ish;
                    let i_type = basis.sh2type[i_shell];
                    let ii = basis.iao_sh[i_shell];
                    let cgto_i = basis
                        .cgtos
                        .get(ish * ntypes + i_type)
                        .and_then(|shell| shell.first())
                        .expect("basis internal CGTO missing");

                    for jsh in 0..nsh_j {
                        let j_shell = js + jsh;
                        let j_type = basis.sh2type[j_shell];
                        let jj = basis.iao_sh[j_shell];
                        let cgto_j = basis
                            .cgtos
                            .get(jsh * ntypes + j_type)
                            .and_then(|shell| shell.first())
                            .expect("basis internal CGTO missing");

                        let q = quadrupole_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut);
                        let nao_i = MSAO[cgto_i.angular];
                        let nao_j = MSAO[cgto_j.angular];

                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                quadrupole[0][[jj + jao, ii + iao]] += q[0][[jao, iao]];
                                quadrupole[1][[jj + jao, ii + iao]] += q[1][[jao, iao]];
                                quadrupole[2][[jj + jao, ii + iao]] += q[2][[jao, iao]];
                                quadrupole[3][[jj + jao, ii + iao]] += q[3][[jao, iao]];
                                quadrupole[4][[jj + jao, ii + iao]] += q[4][[jao, iao]];
                                quadrupole[5][[jj + jao, ii + iao]] += q[5][[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    if diagnostic_env_var!("TB_DEBUG_MPINTEGRALS").is_ok() {
        let norm = quadrupole
            .iter()
            .flat_map(|m| m.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let q11 = if nao > 0 {
            // Internal order: [xx, xy, xz, yy, yz, zz]
            // Print in Fortran order: [xx, xy, yy, xz, yz, zz]
            [
                quadrupole[0][[0, 0]],
                quadrupole[1][[0, 0]],
                quadrupole[3][[0, 0]],
                quadrupole[2][[0, 0]],
                quadrupole[4][[0, 0]],
                quadrupole[5][[0, 0]],
            ]
        } else {
            [0.0; 6]
        };
        eprintln!(
            "DBG_MPINTEGRALS_QUAD {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            norm, q11[0], q11[1], q11[2], q11[3], q11[4], q11[5]
        );
    }

    Ok(quadrupole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::BasisSet;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn test_moment_1d() {
        let alpha: Real = 1.0;
        let mut s1d = [0.0; 16];
        for i in 0..=2 {
            s1d[i] = overlap_1d(i, alpha);
        }

        assert!((overlap_1d(0, alpha) - 1.0).abs() < 1e-10);
        assert!(overlap_1d(2, alpha) > 0.0);
        assert_eq!(overlap_1d(1, alpha), 0.0);
        assert_eq!(overlap_1d(3, alpha), 0.0);
        assert!(moment_1d(0.0, 0.0, 0, 0, &s1d, 0) > 0.0);
    }

    #[test]
    fn test_compute_quadrupole_shape() {
        let elements = vec![Element::Hydrogen, Element::Oxygen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.95, 0.0, 0.0),
            Point3::new(0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let quadrupole = compute_quadrupole(&basis, &structure, None).unwrap();

        assert_eq!(quadrupole.len(), 6);
        for component in &quadrupole {
            assert_eq!(component.shape(), &[basis.nao(), basis.nao()]);
        }
    }
}
