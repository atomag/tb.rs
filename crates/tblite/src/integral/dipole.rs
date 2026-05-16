//! Dipole integral calculation
//!
//! Reference: tblite/src/tblite/integral/dipole.f90

use crate::basis::r#type::Cgto;
use crate::cutoff::get_lattice_points_cutoff;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SQRT_PI3,
};
use mctc::env::{Error, Real, Result};
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::Array2;

/// Dipole integral type [3, nao, nao] for x, y, z components
pub type DipoleIntegrals = [Array2<Real>; 3];

/// Cartesian dipole moment for one Cartesian AO pair.
fn dipole_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> (Real, [Real; 3]) {
    let mut v1d = [[0.0; 2]; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);

        for l in 0..=li[k] + lj[k] {
            v1d[k][0] += s1d[l] * vv[l];
            v1d[k][1] += (s1d[l + 1] + rpi[k] * s1d[l]) * vv[l];
        }
    }

    let overlap = v1d[0][0] * v1d[1][0] * v1d[2][0];
    let dipole = [
        v1d[0][1] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][1] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * v1d[2][1],
    ];

    (overlap, dipole)
}

fn transform1(lj: usize, li: usize, cart: &[Array2<Real>; 3], sphr: &mut DipoleIntegrals) {
    for k in 0..3 {
        transform0(lj, li, &cart[k], &mut sphr[k]);
    }
}

/// Compute overlap and dipole matrices for a single CGTO pair.
pub(crate) fn dipole_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, DipoleIntegrals) {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];

    let mut overlap = Array2::zeros((nao_j, nao_i));
    let mut dpint = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];

    let mut s3d = Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular]));
    let mut d3d = [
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

            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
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

            let mut s1d = [0.0; MAXL2 + 2];
            for l in 0..=cgto_i.angular + cgto_j.angular + 1 {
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
                    let (val, dip) = dipole_3d(&rpj, &rpi, &lj, &li, &s1d);
                    s3d[[mlj, mli]] += cc * val;
                    d3d[0][[mlj, mli]] += cc * dip[0];
                    d3d[1][[mlj, mli]] += cc * dip[1];
                    d3d[2][[mlj, mli]] += cc * dip[2];
                }
            }
        }
    }

    transform0(cgto_j.angular, cgto_i.angular, &s3d, &mut overlap);
    transform1(cgto_j.angular, cgto_i.angular, &d3d, &mut dpint);

    (overlap, dpint)
}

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

    if std::env::var("CTB_DEBUG_MPINTEGRALS").is_ok() {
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
pub trait Basis {
    /// Total number of atomic orbitals
    fn nao(&self) -> usize;
    /// Number of shells on a given atom
    fn nsh_at(&self, iat: usize) -> usize;
    /// Number of shells for a given element type
    fn nsh_id(&self, izp: usize) -> usize;
    /// Shell type index for a global shell index
    fn sh2type(&self, ish: usize) -> usize;
    /// Shell offset for an atom
    fn ish_at(&self, iat: usize) -> usize;
    /// AO offset for a shell
    fn iao_sh(&self, ish: usize) -> usize;
    /// Get CGTO for a shell and element type
    fn cgto(&self, ish: usize, izp: usize) -> &Cgto;
    /// Integral cutoff
    fn intcut(&self) -> Real;
    /// Real-space cutoff for lattice sums
    fn cutoff(&self) -> Real;
}

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn get_lattice_translations(structure: &Structure, cutoff: Real) -> Result<Vec<[Real; 3]>> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    };

    let periodic = periodic_flags(structure.periodic);
    if !periodic.iter().any(|&p| p) {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    }

    let lat = Array2::from_shape_vec(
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
    .map_err(|e| {
        Error::InvalidInput(format!(
            "invalid lattice shape for dipole translations: {e}"
        ))
    })?;

    let trans = get_lattice_points_cutoff(&periodic, lat.view(), cutoff)?;
    let mut out = Vec::with_capacity(trans.ncols());
    for i in 0..trans.ncols() {
        out.push([trans[[0, i]], trans[[1, i]], trans[[2, i]]]);
    }
    Ok(out)
}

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
