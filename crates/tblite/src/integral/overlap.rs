//! Overlap integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
const PI: Real = std::f64::consts::PI;
use ndarray::Array2;
use crate::basis::r#type::{BasisSet, Cgto};

/// Overlap integral type
pub type OverlapIntegrals = Array2<Real>;

// Maximum angular momentum supported
const MAXL: usize = 6;
const MAXL2: usize = MAXL * 2;
// Number of spherical atomic orbitals per angular momentum
const MSAO: [usize; MAXL + 1] = [1, 3, 5, 7, 9, 11, 13];
// Number of Cartesian atomic orbitals per angular momentum
const MLAO: [usize; MAXL + 1] = [1, 3, 6, 10, 15, 21, 28];
// MapPIng for spherical AO indexing
const SMAP: [usize; MAXL + 1] = [0, 1, 4, 9, 16, 25, 36];
// MapPIng for Cartesian AO indexing
const LMAP: [usize; MAXL + 1] = [0, 1, 4, 10, 20, 35, 56];
// Dimension of spherical AO blocks
const SDIM: [usize; MAXL + 1] = [1, 4, 9, 16, 25, 36, 49];

// Angular momentum mapPIng for Cartesian Gaussians
// x (+1), y (-1), z (0) in [-1, 0, 1] sorting
const LX: [[usize; 252]; 3] = [
    // x-component
    [
        0,
        0,0,1,
        2,0,0,1,1,0,
        3,0,0,2,2,1,0,1,0,1,
        4,0,0,3,3,1,0,1,0,2,2,0,2,1,1,
        5,0,0,3,3,2,2,0,0,4,4,1,0,0,1,1,3,1,2,2,1,
        6,0,0,3,3,0,5,5,1,0,0,1,4,4,2,0,2,0,3,3,1,2,2,1,4,1,1,2,
        0,
        1,0,0,
        0,2,0,1,0,1,
        0,3,0,1,0,2,2,0,1,1,
        0,4,0,1,0,3,3,0,1,2,0,2,1,2,1,
        0,5,0,2,0,3,0,3,2,1,0,4,4,1,0,1,1,3,2,1,2,
        0,6,0,3,0,3,1,0,0,1,5,5,2,0,0,2,4,4,2,1,3,1,3,2,1,4,1,2,
        0,
        0,1,0,
        0,0,2,0,1,1,
        0,0,3,0,1,0,1,2,2,1,
        0,0,4,0,1,0,1,3,3,0,2,2,1,1,2,
        0,0,5,0,2,0,3,2,3,0,1,0,1,4,4,3,1,1,1,2,2,
        0,0,6,0,3,3,0,1,5,5,1,0,0,2,4,4,0,2,1,2,2,3,1,3,1,1,4,2,
    ],
    // y-component
    [
        0,
        0,1,0,
        0,2,0,0,1,1,
        0,3,0,0,1,2,2,0,1,0,1,
        0,4,0,0,1,3,2,0,1,2,2,1,1,1,2,
        0,5,0,0,2,3,3,1,1,4,1,2,0,1,0,3,2,1,1,2,2,
        0,6,0,0,3,3,1,5,1,0,1,0,4,2,2,0,2,1,3,1,2,2,1,4,1,1,2,
        0,
        0,1,0,
        2,0,0,1,0,1,
        3,0,0,2,2,1,0,1,0,1,
        4,0,0,3,3,1,0,1,0,2,2,0,2,1,1,
        5,0,0,3,3,2,2,0,0,4,4,1,0,0,1,1,3,1,2,2,1,
        6,0,0,3,3,0,5,5,1,0,0,1,4,4,2,0,2,0,3,3,1,2,2,1,4,1,1,2,
        0,
        1,0,0,
        0,0,2,0,1,1,
        0,0,3,0,1,0,1,2,2,1,
        0,0,4,0,1,0,1,3,3,0,2,2,1,1,2,
        0,0,5,0,2,0,3,2,3,0,1,0,1,4,4,3,1,1,1,2,2,
        0,0,6,0,3,3,0,1,5,5,1,0,0,2,4,4,0,2,1,2,2,3,1,3,1,1,4,2,
    ],
    // z-component
    [
        0,
        1,0,0,
        0,0,2,0,1,1,
        0,0,3,0,1,0,1,2,2,1,
        0,0,4,0,1,0,1,3,3,0,2,2,1,1,2,
        0,0,5,0,2,0,3,2,3,0,1,0,1,4,4,3,1,1,1,2,2,
        0,0,6,0,3,3,0,1,5,5,1,0,0,2,4,4,0,2,1,2,2,3,1,3,1,1,4,2,
        0,
        0,1,0,
        0,2,0,1,0,1,
        0,3,0,1,0,2,2,0,1,1,
        0,4,0,1,0,3,3,0,1,2,0,2,1,2,1,
        0,5,0,2,0,3,0,3,2,1,0,4,4,1,0,1,1,3,2,1,2,
        0,6,0,3,0,3,1,0,0,1,5,5,2,0,0,2,4,4,2,1,3,1,3,2,1,4,1,2,
        0,
        0,0,1,
        2,0,0,1,1,0,
        3,0,0,2,2,1,0,1,0,1,
        4,0,0,3,3,1,0,1,0,2,2,0,2,1,1,
        5,0,0,3,3,2,2,0,0,4,4,1,0,0,1,1,3,1,2,2,1,
        6,0,0,3,3,0,5,5,1,0,0,1,4,4,2,0,2,0,3,3,1,2,2,1,4,1,1,2,
    ],
];

// Double factorial lookup table (OEIS A001147)
const DFACTORIAL: [Real; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];

/// Compute 1D overlap integral for a given moment and exponent
fn overlap_1d(moment: usize, alpha: Real) -> Real {
    if moment % 2 == 0 {
        let half_moment = moment / 2;
        (0.5 / alpha).powi(half_moment as i32) * DFACTORIAL[half_moment]
    } else {
        0.0
    }
}

/// Horizontal shift for Gaussian coefficients
fn horizontal_shift(ae: Real, l: usize, cfs: &mut [Real]) {
    match l {
        0 => (), // s orbital, no shift
        1 => {   // p orbital
            cfs[0] += ae * cfs[1];
        }
        2 => {   // d orbital
            cfs[0] += ae * ae * cfs[2];
            cfs[1] += 2.0 * ae * cfs[2];
        }
        3 => {   // f orbital
            cfs[0] += ae * ae * ae * cfs[3];
            cfs[1] += 3.0 * ae * ae * cfs[3];
            cfs[2] += 3.0 * ae * cfs[3];
        }
        4 => {   // g orbital
            cfs[0] += ae.powi(4) * cfs[4];
            cfs[1] += 4.0 * ae.powi(3) * cfs[4];
            cfs[2] += 6.0 * ae.powi(2) * cfs[4];
            cfs[3] += 4.0 * ae * cfs[4];
        }
        _ => (), // higher orbitals not implemented
    }
}

/// Form product of two Gaussian coefficient arrays
fn form_product(a: &[Real], b: &[Real], la: usize, lb: usize, d: &mut [Real]) {
    if la >= 4 || lb >= 4 {
        // g orbitals and higher
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        d[3] = a[0] * b[3] + a[3] * b[0];
        d[4] = a[0] * b[4] + a[4] * b[0];
        if la != 0 && lb != 0 {
            d[2] += a[1] * b[1];
            d[3] += a[1] * b[2] + a[2] * b[1];
            d[4] += a[1] * b[3] + a[3] * b[1];
            d[5] = a[2] * b[3] + a[3] * b[2] + a[1] * b[4] + a[4] * b[1];
            if la > 1 && lb > 1 {
                d[4] += a[2] * b[2];
                d[5] += a[2] * b[3] + a[3] * b[2];
                d[6] = a[3] * b[3] + a[2] * b[4] + a[4] * b[2];
                if la > 2 && lb > 2 {
                    d[6] += a[3] * b[3];
                    d[7] = a[3] * b[4] + a[4] * b[3];
                    if la > 3 && lb > 3 {
                        d[8] = a[4] * b[4];
                    }
                }
            }
        }
    } else if la >= 3 || lb >= 3 {
        // f orbitals
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        d[3] = a[0] * b[3] + a[3] * b[0];
        if la != 0 && lb != 0 {
            d[2] += a[1] * b[1];
            d[3] += a[1] * b[2] + a[2] * b[1];
            d[4] = a[2] * b[2] + a[1] * b[3] + a[3] * b[1];
            if la > 1 && lb > 1 {
                d[4] += a[2] * b[2];
                d[5] = a[2] * b[3] + a[3] * b[2];
                if la > 2 && lb > 2 {
                    d[6] = a[3] * b[3];
                }
            }
        }
    } else if la >= 2 || lb >= 2 {
        // d orbitals
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        if la != 0 && lb != 0 {
            d[2] += a[1] * b[1];
            d[3] = a[1] * b[2] + a[2] * b[1];
            if la > 1 && lb > 1 {
                d[4] = a[2] * b[2];
            }
        }
    } else {
        // s and p orbitals
        d[0] = a[0] * b[0];
        if la == 0 && lb == 0 {
            return;
        }
        d[1] = a[0] * b[1] + a[1] * b[0];
        if la == 0 || lb == 0 {
            return;
        }
        d[2] = a[1] * b[1];
    }
}

/// Compute 3D overlap integral
fn overlap_3d(
    rpj: &[Real; 3],
    rPI: &[Real; 3],
    aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> Real {
    let mut v1d = [0.0; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rPI[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);
        for l in 0..=li[k] + lj[k] {
            v1d[k] += s1d[l] * vv[l];
        }
    }

    v1d[0] * v1d[1] * v1d[2]
}

/// Compute overlap between two CGTO functions
fn overlap_cgto(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> ndarray::Array2<Real> {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let mut overlap = ndarray::Array2::zeros((nao_j, nao_i));

    // Cartesian overlap storage
    let mut s3d = ndarray::Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular]));

    for ip in 0..cgtoi.nprim {
        for jp in 0..cgtoj.nprim {
            let eab = cgtoi.exponents[ip] + cgtoj.exponents[jp];
            let oab = 1.0 / eab;
            let est = cgtoi.exponents[ip] * cgtoj.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * (PI.powi(3) as Real).sqrt() * oab.sqrt().powi(3);
            let rPI = [
                -vec[0] * cgtoj.exponents[jp] * oab,
                -vec[1] * cgtoj.exponents[jp] * oab,
                -vec[2] * cgtoj.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgtoi.exponents[ip] * oab,
                vec[1] * cgtoi.exponents[ip] * oab,
                vec[2] * cgtoi.exponents[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 1];
            for l in 0..=cgtoi.angular + cgtoj.angular {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgtoi.coefficients[ip] * cgtoj.coefficients[jp] * pre;

            for mli in 0..MLAO[cgtoi.angular] {
                for mlj in 0..MLAO[cgtoj.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgtoj.angular]],
                        LX[1][mlj + LMAP[cgtoj.angular]],
                        LX[2][mlj + LMAP[cgtoj.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgtoi.angular]],
                        LX[1][mli + LMAP[cgtoi.angular]],
                        LX[2][mli + LMAP[cgtoi.angular]],
                    ];
                    let val = overlap_3d(&rpj, &rPI, cgtoj.exponents[jp], cgtoi.exponents[ip], &lj, &li, &s1d);
                    s3d[[mlj, mli]] += cc * val;
                }
            }
        }
    }

    // Transform Cartesian to spherical coordinates (placeholder - needs actual implementation)
    // For now, just copy Cartesian to spherical (will be incorrect for p and higher orbitals)
    if cgtoi.angular == 0 && cgtoj.angular == 0 {
        overlap[[0, 0]] = s3d[[0, 0]];
    } else if cgtoi.angular == 1 && cgtoj.angular == 1 {
        overlap[[0, 0]] = s3d[[0, 0]];
        overlap[[1, 1]] = s3d[[1, 1]];
        overlap[[2, 2]] = s3d[[2, 2]];
    }

    overlap
}

/// Compute overlap matrix for a basis set on a structure
pub fn compute_overlap(basis: &BasisSet, structure: &Structure) -> Result<Array2<Real>> {
    let nao = basis.nao();
    let mut overlap = Array2::zeros((nao, nao));

    let mut stmp = vec![0.0; MSAO[basis.maxl] * MSAO[basis.maxl]];

    // Loop over atom pairs
    for iat in 0..structure.natoms {
        let izp = structure.elements[iat].atomic_number() as usize;
        let is = basis.ish_at[iat];
        for jat in 0..structure.natoms {
            let jzp = structure.elements[jat].atomic_number() as usize;
            let js = basis.ish_at[jat];

            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            for ish in 0..basis.nsh_id[izp] {
                let ii = basis.iao_sh[is + ish];
                for jsh in 0..basis.nsh_id[jzp] {
                    let jj = basis.iao_sh[js + jsh];

                    // Get CGTOs for these shells
                    let cgtoi = &basis.cgtos[ish * basis.nsh_id.len() + izp][0];
                    let cgtoj = &basis.cgtos[jsh * basis.nsh_id.len() + jzp][0];

                    // Compute overlap between these CGTOs
                    let s = overlap_cgto(cgtoj, cgtoi, r2, &vec, basis.intcut);

                    let nao_i = MSAO[cgtoi.angular];
                    let nao_j = MSAO[cgtoj.angular];

                    // Copy into overlap matrix
                    for iao in 0..nao_i {
                        for jao in 0..nao_j {
                            overlap[[jj + jao, ii + iao]] += s[[jao, iao]];
                        }
                    }
                }
            }
        }
    }

    Ok(overlap)
}
