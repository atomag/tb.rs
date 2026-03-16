//! Quadrupole integral calculation
//!
//! Reference: tblite/src/tblite/integral/multipole.f90 (quadrupole part)

use crate::basis::r#type::{BasisSet, Cgto};
use crate::cutoff::get_lattice_points_cutoff;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
};
use mctc::env::Error;
use mctc::env::{Real, Result};
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::{Array2, ArrayView2};

/// Quadrupole integral type [6, nao, nao] for xx, xy, xz, yy, yz, zz components
pub type QuadrupoleIntegrals = [Array2<Real>; 6];

/// Compute 1D overlap moment around the product center.
fn moment_1d(rpj: Real, rpi: Real, lj: usize, li: usize, s1d: &[Real], order: usize) -> Real {
    let mut vv = [0.0; MAXL2 + 1];
    let mut vi = [0.0; MAXL + 1];
    let mut vj = [0.0; MAXL + 1];
    vi[li] = 1.0;
    vj[lj] = 1.0;

    horizontal_shift(rpi, li, &mut vi);
    horizontal_shift(rpj, lj, &mut vj);
    form_product(&vi, &vj, li, lj, &mut vv);

    let mut value = 0.0;
    for l in 0..=li + lj {
        let idx = l + order;
        if idx < s1d.len() {
            value += s1d[idx] * vv[l];
        }
    }
    value
}

/// Compute a 3D moment integral around the product center.
fn moment_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
    order: &[usize; 3],
) -> Real {
    let mx = moment_1d(rpj[0], rpi[0], lj[0], li[0], s1d, order[0]);
    let my = moment_1d(rpj[1], rpi[1], lj[1], li[1], s1d, order[1]);
    let mz = moment_1d(rpj[2], rpi[2], lj[2], li[2], s1d, order[2]);
    mx * my * mz
}

/// Compute quadrupole integrals for a contracted pair of CGTOs.
pub(crate) fn quadrupole_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> [Array2<Real>; 6] {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];

    let mut quadrupole_cart = [
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
    ];

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }

            let sqrt_pi = std::f64::consts::PI.sqrt();
            let pre = (-est).exp() * sqrt_pi * sqrt_pi * sqrt_pi * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];

            let mut s1d = [0.0; MAXL2 + 3];
            for l in 0..=cgto_i.angular + cgto_j.angular + 2 {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;

            for mli in 0..MLAO[cgto_i.angular] {
                for mlj in 0..MLAO[cgto_j.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgto_i.angular]],
                        LX[1][mli + LMAP[cgto_i.angular]],
                        LX[2][mli + LMAP[cgto_i.angular]],
                    ];

                    let overlap = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 0, 0]);
                    let mx1 = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[1, 0, 0]);
                    let my1 = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 1, 0]);
                    let mz1 = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 0, 1]);
                    let mxx = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[2, 0, 0]);
                    let myy = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 2, 0]);
                    let mzz = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 0, 2]);
                    let mxy = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[1, 1, 0]);
                    let mxz = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[1, 0, 1]);
                    let myz = moment_3d(&rpj, &rpi, &lj, &li, &s1d, &[0, 1, 1]);

                    // Multipole operator is centered on the last AO index (`i`),
                    // matching tblite's `multipole_3d` convention. The shift must
                    // therefore use `rpi`, not `rpj`.
                    let px = rpi[0];
                    let py = rpi[1];
                    let pz = rpi[2];

                    let xx = px * px * overlap + 2.0 * px * mx1 + mxx;
                    let yy = py * py * overlap + 2.0 * py * my1 + myy;
                    let zz = pz * pz * overlap + 2.0 * pz * mz1 + mzz;
                    let xy = px * py * overlap + px * my1 + py * mx1 + mxy;
                    let xz = px * pz * overlap + px * mz1 + pz * mx1 + mxz;
                    let yz = py * pz * overlap + py * mz1 + pz * my1 + myz;

                    quadrupole_cart[0][[mlj, mli]] += cc * xx;
                    quadrupole_cart[1][[mlj, mli]] += cc * xy;
                    quadrupole_cart[2][[mlj, mli]] += cc * xz;
                    quadrupole_cart[3][[mlj, mli]] += cc * yy;
                    quadrupole_cart[4][[mlj, mli]] += cc * yz;
                    quadrupole_cart[5][[mlj, mli]] += cc * zz;
                }
            }
        }
    }

    let mut out = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];

    for (idx, cart) in quadrupole_cart.iter().enumerate() {
        let mut transformed = Array2::zeros((nao_j, nao_i));
        transform0(cgto_j.angular, cgto_i.angular, cart, &mut transformed);
        out[idx] = transformed;
    }

    // Remove the Cartesian trace, matching tblite's spherical->Cartesian convention.
    // Internal component order is [xx, xy, xz, yy, yz, zz].
    for j in 0..nao_j {
        for i in 0..nao_i {
            let tr = 0.5 * (out[0][[j, i]] + out[3][[j, i]] + out[5][[j, i]]);

            out[0][[j, i]] = 1.5 * out[0][[j, i]] - tr; // xx
            out[1][[j, i]] = 1.5 * out[1][[j, i]]; // xy
            out[2][[j, i]] = 1.5 * out[2][[j, i]]; // xz
            out[3][[j, i]] = 1.5 * out[3][[j, i]] - tr; // yy
            out[4][[j, i]] = 1.5 * out[4][[j, i]]; // yz
            out[5][[j, i]] = 1.5 * out[5][[j, i]] - tr; // zz
        }
    }

    out
}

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

    if std::env::var("CTB_DEBUG_MPINTEGRALS").is_ok() {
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

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn lattice_translations_for_cutoff(structure: &Structure, cutoff: Real) -> Result<Vec<[Real; 3]>> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    };

    let periodic = periodic_flags(structure.periodic);
    if !periodic.iter().any(|&p| p) {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    }

    let lattice_arr = Array2::from_shape_vec(
        (3, 3),
        vec![
            lattice.vectors[(0, 0)],
            lattice.vectors[(0, 1)],
            lattice.vectors[(0, 2)],
            lattice.vectors[(1, 0)],
            lattice.vectors[(1, 1)],
            lattice.vectors[(1, 2)],
            lattice.vectors[(2, 0)],
            lattice.vectors[(2, 1)],
            lattice.vectors[(2, 2)],
        ],
    )
    .map_err(|e| Error::InvalidInput(format!("invalid lattice shape for translations: {e}")))?;

    let dtrans = get_lattice_points_cutoff(&periodic, ArrayView2::from(&lattice_arr), cutoff)?;
    let mut translations = Vec::with_capacity(dtrans.ncols());
    for i in 0..dtrans.ncols() {
        translations.push([dtrans[[0, i]], dtrans[[1, i]], dtrans[[2, i]]]);
    }
    Ok(translations)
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
