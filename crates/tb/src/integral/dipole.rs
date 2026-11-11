//! Dipole integral calculation
//!
//! Reference: tblite/src/tblite/integral/dipole.f90

#[cfg(test)]
use crate::basis::r#type::Cgto;
use crate::integral::overlap::MSAO;
pub use ::integral::tblite::dipole::{
    dipole_3d, dipole_cgto, dipole_cgto_ceh_layout, DipoleIntegrals,
};
#[cfg(test)]
use mctc::env::Real;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integral::overlap;

    #[test]
    fn test_pair_order_identity_for_centered_dipole() {
        let cgto_i = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.9],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        let cgto_j = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.4],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        let vec = [0.8, -0.3, 0.25];
        let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let (sji, dji) = dipole_cgto(&cgto_j, &cgto_i, r2, &vec, 1.0e12);
        let (_, dij) = dipole_cgto(&cgto_i, &cgto_j, r2, &[-vec[0], -vec[1], -vec[2]], 1.0e12);

        let overlap = sji[[0, 0]];
        for dim in 0..3 {
            let lhs = dji[dim][[0, 0]] - dij[dim][[0, 0]];
            let rhs = -vec[dim] * overlap;
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_s_s_finite_difference_consistency() {
        let ai = 0.7;
        let cgto_i = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![ai],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        let cgto_j = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.1],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        let x0 = 0.6;
        let h = 1.0e-6;

        let overlap_at = |x: Real| -> Real {
            let vec = [x, 0.0, 0.0];
            let r2 = x * x;
            overlap::overlap_cgto(&cgto_j, &cgto_i, r2, &vec, 1.0e12)[[0, 0]]
        };
        let dipole_at = |x: Real| -> Real {
            let vec = [x, 0.0, 0.0];
            let r2 = x * x;
            let (_, d) = dipole_cgto(&cgto_j, &cgto_i, r2, &vec, 1.0e12);
            d[0][[0, 0]]
        };

        let dsdx = (overlap_at(x0 + h) - overlap_at(x0 - h)) / (2.0 * h);
        let dx = dipole_at(x0);

        // For primitive s-s pairs: dS/dx = 2*ai*D_x where D_x is centered on i.
        assert!((dsdx - 2.0 * ai * dx).abs() < 2.0e-7);
    }

    #[test]
    fn test_dipole_accepts_bare_struct() {
        use crate::basis::r#type::BasisSet;
        use mctc::io::Element;
        use mctc::io::Structure;
        use nalgebra::Point3;

        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let _ = compute_dipole(&basis, &structure, None).unwrap();
    }
}
