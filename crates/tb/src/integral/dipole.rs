//! Dipole integral calculation
//!
//! Reference: tblite/src/tblite/integral/dipole.f90

use crate::integral::overlap::MSAO;
pub use ::integral::tblite::dipole::{
    dipole_3d, dipole_cgto, dipole_cgto_ceh_layout, DipoleIntegrals,
};
use mctc::env::Result;
use mctc::io::{Lattice, Structure};
use mctc::lattice::lattice_translations_for_cutoff as get_lattice_translations;
use ndarray::Array2;

/// Compute dipole integrals for a molecular structure
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
/// * `lattice` - Optional periodic lattice for PBC
pub fn compute_dipole(
    basis: &dyn Basis,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> Result<DipoleIntegrals> {
    let nao = basis.nao();
    let mut dipole = [
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
    ];

    let translations = if lattice.is_some() {
        get_lattice_translations(structure, basis.cutoff())?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff2 = basis.cutoff() * basis.cutoff();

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
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

                if r2 > cutoff2 {
                    continue;
                }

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

                        let (_, d) = dipole_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut());

                        let nao_i = MSAO[cgto_i.angular];
                        let nao_j = MSAO[cgto_j.angular];
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                for dim in 0..3 {
                                    dipole[dim][[jj + jao, ii + iao]] += d[dim][[jao, iao]];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if diagnostic_env_var!("TB_DEBUG_MPINTEGRALS").is_ok() {
        let norm = dipole
            .iter()
            .flat_map(|m| m.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let d11 = if nao > 0 {
            [dipole[0][[0, 0]], dipole[1][[0, 0]], dipole[2][[0, 0]]]
        } else {
            [0.0, 0.0, 0.0]
        };
        let d21 = if nao > 1 {
            [dipole[0][[1, 0]], dipole[1][[1, 0]], dipole[2][[1, 0]]]
        } else {
            [0.0, 0.0, 0.0]
        };
        eprintln!(
            "DBG_MPINTEGRALS_DIP {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            norm, d11[0], d11[1], d11[2], d21[0], d21[1], d21[2]
        );
    }

    Ok(dipole)
}

/// Trait for basis set access
pub use crate::integral::overlap::Basis;
