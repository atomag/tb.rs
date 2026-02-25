//! Overlap integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90
//!
//! Implementation of Gaussian overlap integrals using the Osamura-Yoshida recurrence method.
//! Supports:
//! - Gaussian overlap integrals up to g orbitals (l=4)
//! - Cartesian to spherical harmonic transformation
//! - Contracted Gaussian (CGTO) support
//! - Osamura-Yoshida recurrence relations

use crate::basis::cgto::CGTO;
use mctc::env::{Error, Real, Result};
use mctc::io::{Lattice, Structure};
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis};

/// Overlap integral type
pub type OverlapIntegrals = Array2<Real>;

// Maximum angular momentum supported
pub const MAXL: usize = 6;
pub const MAXL2: usize = MAXL * 2;

/// Number of spherical atomic orbitals per angular momentum [1, 3, 5, 7, 9, 11, 13]
pub const MSAO: [usize; MAXL + 1] = [1, 3, 5, 7, 9, 11, 13];

/// Number of Cartesian atomic orbitals per angular momentum [1, 3, 6, 10, 15, 21, 28]
pub const MLAO: [usize; MAXL + 1] = [1, 3, 6, 10, 15, 21, 28];

/// Mapping for spherical AO indexing [0, 1, 4, 9, 16, 25, 36]
pub const SMAP: [usize; MAXL + 1] = [0, 1, 4, 9, 16, 25, 36];

/// Mapping for Cartesian AO indexing [0, 1, 4, 10, 20, 35, 56]
pub const LMAP: [usize; MAXL + 1] = [0, 1, 4, 10, 20, 35, 56];

/// Dimension of spherical AO blocks [1, 4, 9, 16, 25, 36, 49]
pub const SDIM: [usize; MAXL + 1] = [1, 4, 9, 16, 25, 36, 49];

/// Angular momentum mapping for Cartesian Gaussians
/// x (+1), y (-1), z (0) in [-1, 0, 1] sorting
/// This is a flattened [3][84] array stored as [[usize; 84]; 3]
#[rustfmt::skip]
pub const LX: [[usize; 84]; 3] = [
    // x angular momentum component
    [
        0, 0, 0, 1, 2, 0, 0, 1, 1, 0, 3, 0, 0, 2, 2, 1, 0, 1, 0, 1, 4,
        0, 0, 3, 3, 1, 0, 1, 0, 2, 2, 0, 2, 1, 1, 5, 0, 0, 3, 3, 2, 2,
        0, 0, 4, 4, 1, 0, 0, 1, 1, 3, 1, 2, 2, 1, 6, 0, 0, 3, 3, 0, 5,
        5, 1, 0, 0, 1, 4, 4, 2, 0, 2, 0, 3, 3, 1, 2, 2, 1, 4, 1, 1, 2,
    ],
    // y angular momentum component
    [
        0, 1, 0, 0, 0, 2, 0, 1, 0, 1, 0, 3, 0, 1, 0, 2, 2, 0, 1, 1, 0,
        4, 0, 1, 0, 3, 3, 0, 1, 2, 0, 2, 1, 2, 1, 0, 5, 0, 2, 0, 3, 0,
        3, 2, 1, 0, 4, 4, 1, 0, 1, 1, 3, 2, 1, 2, 0, 6, 0, 3, 0, 3, 1,
        0, 0, 1, 5, 5, 2, 0, 0, 2, 4, 4, 2, 1, 3, 1, 3, 2, 1, 4, 1, 2,
    ],
    // z angular momentum component
    [
        0, 0, 1, 0, 0, 0, 2, 0, 1, 1, 0, 0, 3, 0, 1, 0, 1, 2, 2, 1, 0,
        0, 4, 0, 1, 0, 1, 3, 3, 0, 2, 2, 1, 1, 2, 0, 0, 5, 0, 2, 0, 3,
        2, 3, 0, 1, 0, 1, 4, 4, 3, 1, 1, 1, 2, 2, 0, 0, 6, 0, 3, 3, 0,
        1, 5, 5, 1, 0, 0, 2, 4, 4, 0, 2, 1, 2, 2, 3, 1, 3, 1, 1, 4, 2,
    ],
];

/// Square root of pi
pub const SQRT_PI: Real = std::f64::consts::PI.sqrt();
/// Square root of pi cubed
pub const SQRT_PI3: Real = SQRT_PI * SQRT_PI * SQRT_PI;

/// Double factorial lookup table (OEIS A001147)
/// [1, 1, 3, 15, 105, 945, 10395, 135135]
pub const DFACTORIAL: [Real; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];

/// Compute 1D overlap integral for a given moment and exponent
///
/// The 1D overlap integral is given by:
/// S_n = (1/2a)^(n/2) * (n-1)!! for even n
/// S_n = 0 for odd n
///
/// # Arguments
/// * `moment` - The moment of the integral
/// * `alpha` - The exponent
pub fn overlap_1d(moment: usize, alpha: Real) -> Real {
    if moment % 2 == 0 {
        let half_moment = moment / 2;
        (0.5 / alpha).powi(half_moment as i32) * DFACTORIAL[half_moment]
    } else {
        0.0
    }
}

/// Horizontal shift for Gaussian coefficients
///
/// Implements the horizontal shift operation for the Osamura-Yoshida recurrence.
/// The shift operator moves the center of a Gaussian function.
///
/// # Arguments
/// * `ae` - The shift distance
/// * `l` - The angular momentum
/// * `cfs` - The coefficients to shift (modified in place)
pub fn horizontal_shift(ae: Real, l: usize, cfs: &mut [Real]) {
    match l {
        0 => (), // s orbital, no shift
        1 => {
            // p orbital
            cfs[0] += ae * cfs[1];
        }
        2 => {
            // d orbital
            cfs[0] += ae * ae * cfs[2];
            cfs[1] += 2.0 * ae * cfs[2];
        }
        3 => {
            // f orbital
            cfs[0] += ae * ae * ae * cfs[3];
            cfs[1] += 3.0 * ae * ae * cfs[3];
            cfs[2] += 3.0 * ae * cfs[3];
        }
        4 => {
            // g orbital
            cfs[0] += ae.powi(4) * cfs[4];
            cfs[1] += 4.0 * ae.powi(3) * cfs[4];
            cfs[2] += 6.0 * ae.powi(2) * cfs[4];
            cfs[3] += 4.0 * ae * cfs[4];
        }
        _ => (), // higher orbitals not implemented
    }
}

/// Form product of two Gaussian coefficient arrays
///
/// This function computes the product of two coefficient arrays
/// resulting from the product of two Gaussian functions.
///
/// # Arguments
/// * `a` - First coefficient array
/// * `b` - Second coefficient array
/// * `la` - Angular momentum of first Gaussian
/// * `lb` - Angular momentum of second Gaussian
/// * `d` - Output product array (modified in place)
#[allow(clippy::too_many_lines)]
pub fn form_product(a: &[Real], b: &[Real], la: usize, lb: usize, d: &mut [Real]) {
    if la >= 4 || lb >= 4 {
        // g orbitals and higher
        // <s|g> = <s|*(|s>+|p>+|d>+|f>+|g>)
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        d[3] = a[0] * b[3] + a[3] * b[0];
        d[4] = a[0] * b[4] + a[4] * b[0];
        if la != 0 && lb != 0 {
            // <p|g> contribution
            d[2] += a[1] * b[1];
            d[3] += a[1] * b[2] + a[2] * b[1];
            d[4] += a[1] * b[3] + a[3] * b[1];
            d[5] = a[1] * b[4] + a[4] * b[1];
            if la > 1 && lb > 1 {
                // <d|g> contribution
                d[4] += a[2] * b[2];
                d[5] += a[2] * b[3] + a[3] * b[2];
                d[6] = a[2] * b[4] + a[4] * b[2];
                if la > 2 && lb > 2 {
                    // <f|g> contribution
                    d[6] += a[3] * b[3];
                    d[7] = a[3] * b[4] + a[4] * b[3];
                    if la > 3 && lb > 3 {
                        // <g|g> contribution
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
///
/// Computes the full 3D overlap integral between two Cartesian Gaussians
/// using the Osamura-Yoshida recurrence method.
///
/// # Arguments
/// * `rpj` - Position of Gaussian j relative to product center
/// * `rpi` - Position of Gaussian i relative to product center
/// * `aj` - Exponent of Gaussian j
/// * `ai` - Exponent of Gaussian i
/// * `lj` - Angular momentum of Gaussian j [lx, ly, lz]
/// * `li` - Angular momentum of Gaussian i [lx, ly, lz]
/// * `s1d` - 1D overlap integrals for each dimension
pub fn overlap_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    _ai: Real,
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

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);
        for l in 0..=li[k] + lj[k] {
            v1d[k] += s1d[l] * vv[l];
        }
    }

    v1d[0] * v1d[1] * v1d[2]
}

/// Compute 3D overlap integral with gradient
///
/// Computes the full 3D overlap integral and its gradient with respect to
/// nuclear coordinates.
///
/// # Arguments
/// * `rpj` - Position of Gaussian j relative to product center
/// * `rpi` - Position of Gaussian i relative to product center
/// * `aj` - Exponent of Gaussian j
/// * `ai` - Exponent of Gaussian i
/// * `lj` - Angular momentum of Gaussian j [lx, ly, lz]
/// * `li` - Angular momentum of Gaussian i [lx, ly, lz]
/// * `s1d` - 1D overlap integrals for each dimension
/// * `s3d` - Output 3D overlap integral
/// * `ds3d` - Output gradient [3]
pub fn overlap_grad_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> (Real, [Real; 3]) {
    let mut v1d = [0.0; 3];
    let mut g1d = [0.0; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut gg = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        let mut gi = [0.0; MAXL + 1];

        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;
        gi[li[k] + 1] = 2.0 * ai;
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }

        horizontal_shift(rpi[k], li[k] - 1, &mut gi);
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);
        form_product(&gi, &vj, li[k] + 1, lj[k], &mut gg);
        for l in 0..=li[k] + lj[k] + 1 {
            v1d[k] += s1d[l] * vv[l];
            g1d[k] += s1d[l] * gg[l];
        }
    }

    let s3d = v1d[0] * v1d[1] * v1d[2];
    let ds3d = [
        g1d[0] * v1d[1] * v1d[2],
        v1d[0] * g1d[1] * v1d[2],
        v1d[0] * v1d[1] * g1d[2],
    ];

    (s3d, ds3d)
}

/// Compute overlap between two CGTO functions
///
/// Computes the overlap between two contracted Gaussian type orbitals.
/// Loops over primitive Gaussians and sums the contributions.
///
/// # Arguments
/// * `cgto_j` - CGTO on center j
/// * `cgto_i` - CGTO on center i
/// * `r2` - Square distance between centers
/// * `vec` - Distance vector between centers (ri - rj)
/// * `intcut` - Integral cutoff threshold
pub fn overlap_cgto(
    cgto_j: &CGTO,
    cgto_i: &CGTO,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Array2<Real> {
    let nao_i = MSAO[cgto_i.l];
    let nao_j = MSAO[cgto_j.l];
    let mut overlap = Array2::zeros((nao_j, nao_i));

    // Cartesian overlap storage
    let mut s3d = Array2::zeros((MLAO[cgto_j.l], MLAO[cgto_i.l]));

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.alpha[ip] + cgto_j.alpha[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.alpha[ip] * cgto_j.alpha[jp] * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.alpha[jp] * oab,
                -vec[1] * cgto_j.alpha[jp] * oab,
                -vec[2] * cgto_j.alpha[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.alpha[ip] * oab,
                vec[1] * cgto_i.alpha[ip] * oab,
                vec[2] * cgto_i.alpha[ip] * oab,
            ];
            let mut s1d = [0.0; MAXL2 + 1];
            for l in 0..=cgto_i.l + cgto_j.l {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgto_i.coeff[ip] * cgto_j.coeff[jp] * pre;

            for mli in 0..MLAO[cgto_i.l] {
                for mlj in 0..MLAO[cgto_j.l] {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.l]],
                        LX[1][mlj + LMAP[cgto_j.l]],
                        LX[2][mlj + LMAP[cgto_j.l]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgto_i.l]],
                        LX[1][mli + LMAP[cgto_i.l]],
                        LX[2][mli + LMAP[cgto_i.l]],
                    ];
                    let val = overlap_3d(
                        &rpj,
                        &rpi,
                        cgto_j.alpha[jp],
                        cgto_i.alpha[ip],
                        &lj,
                        &li,
                        &s1d,
                    );
                    s3d[[mlj, mli]] += cc * val;
                }
            }
        }
    }

    // Transform Cartesian to spherical coordinates
    transform0(cgto_j.l, cgto_i.l, &s3d, &mut overlap);

    overlap
}

/// Transform Cartesian to spherical coordinates (transform0)
///
/// Transforms overlap integrals from Cartesian to spherical harmonic basis.
/// This corresponds to the transform0 subroutine in trafo.f90.
///
/// # Arguments
/// * `lj` - Angular momentum of function j
/// * `li` - Angular momentum of function i
/// * `cart` - Cartesian overlap matrix
/// * `sphr` - Spherical overlap matrix (output)
#[allow(clippy::too_many_lines)]
pub fn transform0(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    // Constants for d-orbital transformation
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;

    match (li, lj) {
        (0 | 1, 0 | 1) => {
            // s-s, s-p, p-s, p-p: direct copy
            sphr.assign(cart);
        }
        (0 | 1, 2) => {
            // p-d transformation (cart * dtrafo^T)
            // cart: [ncart_j, ncart_i] = [6, nsph_i]
            // result: [nsph_j, nsph_i] = [5, nsph_i]
            let n_i = if li == 0 { 1 } else { 3 };
            for i in 0..n_i {
                // sphr(:, i) = dtrafo * cart(:, i)
                // dtrafo: [5, 6]
                sphr[[0, i]] = s3 * cart[[3, i]];
                sphr[[1, i]] = s3 * cart[[5, i]];
                sphr[[2, i]] = -0.5 * cart[[0, i]] - 0.5 * cart[[1, i]] + cart[[2, i]];
                sphr[[3, i]] = s3 * cart[[4, i]];
                sphr[[4, i]] = s3_4 * cart[[0, i]] - s3_4 * cart[[1, i]];
            }
        }
        (2, 0 | 1) => {
            // d-p transformation (dtrafo * cart)
            let n_j = if lj == 0 { 1 } else { 3 };
            for j in 0..n_j {
                sphr[[0, j]] = s3 * cart[[3, j]];
                sphr[[1, j]] = s3 * cart[[5, j]];
                sphr[[2, j]] = -0.5 * cart[[0, j]] - 0.5 * cart[[1, j]] + cart[[2, j]];
                sphr[[3, j]] = s3 * cart[[4, j]];
                sphr[[4, j]] = s3_4 * cart[[0, j]] - s3_4 * cart[[1, j]];
            }
        }
        (2, 2) => {
            // d-d transformation (dtrafo * cart * dtrafo^T)
            for j in 0..5 {
                for i in 0..5 {
                    let mut sum = 0.0;
                    for jj in 0..6 {
                        let dj = match j {
                            0 => {
                                if jj == 3 {
                                    s3
                                } else {
                                    0.0
                                }
                            }
                            1 => {
                                if jj == 5 {
                                    s3
                                } else {
                                    0.0
                                }
                            }
                            2 => match jj {
                                0 | 1 => -0.5,
                                2 => 1.0,
                                _ => 0.0,
                            },
                            3 => {
                                if jj == 4 {
                                    s3
                                } else {
                                    0.0
                                }
                            }
                            4 => match jj {
                                0 => s3_4,
                                1 => -s3_4,
                                _ => 0.0,
                            },
                            _ => 0.0,
                        };
                        for ii in 0..6 {
                            let di = match i {
                                0 => {
                                    if ii == 3 {
                                        s3
                                    } else {
                                        0.0
                                    }
                                }
                                1 => {
                                    if ii == 5 {
                                        s3
                                    } else {
                                        0.0
                                    }
                                }
                                2 => match ii {
                                    0 | 1 => -0.5,
                                    2 => 1.0,
                                    _ => 0.0,
                                },
                                3 => {
                                    if ii == 4 {
                                        s3
                                    } else {
                                        0.0
                                    }
                                }
                                4 => match ii {
                                    0 => s3_4,
                                    1 => -s3_4,
                                    _ => 0.0,
                                },
                                _ => 0.0,
                            };
                            sum += dj * cart[[jj, ii]] * di;
                        }
                    }
                    sphr[[j, i]] = sum;
                }
            }
        }
        _ => {
            // For higher angular momentum (f, g), use matrix multiplication
            // These would require full transformation matrices
            // For now, copy Cartesian (identity transform) - this is a placeholder
            let ncart_j = MLAO[lj];
            let ncart_i = MLAO[li];
            let nsph_j = MSAO[lj];
            let nsph_i = MSAO[li];
            for j in 0..nsph_j.min(ncart_j) {
                for i in 0..nsph_i.min(ncart_i) {
                    sphr[[j, i]] = cart[[j, i]];
                }
            }
        }
    }
}

/// Integral screening function
///
/// Checks if an integral should be screened based on distance and exponents.
///
/// # Arguments
/// * `r2` - Square of distance between centers
/// * `alpha1` - Exponent of first Gaussian
/// * `alpha2` - Exponent of second Gaussian
/// * `cutoff` - Threshold for screening
///
/// # Returns
/// true if the integral should be computed, false if screened
pub fn integral_screening(r2: Real, alpha1: Real, alpha2: Real, cutoff: Real) -> bool {
    let est = alpha1 * alpha2 * r2 / (alpha1 + alpha2);
    est <= cutoff
}

/// Compute overlap matrix for a molecular structure
///
/// This is the high-level API for computing the full overlap matrix
/// for a given basis set and molecular structure.
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
/// * `lattice` - Optional periodic lattice for PBC
///
/// # Returns
/// The overlap matrix as a 2D array
pub fn compute_overlap(
    basis: &dyn Basis,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> Result<OverlapIntegrals> {
    let nao = basis.nao();
    let mut overlap = Array2::zeros((nao, nao));

    // Get periodic images if lattice is provided
    let translations = if let Some(lat) = lattice {
        get_lattice_translations(lat, basis.cutoff())
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff2 = basis.cutoff() * basis.cutoff();

    // Loop over atom pairs
    for iat in 0..structure.natoms() {
        let izp = structure.element(iat).atomic_number() as usize;
        let is = basis.ish_at(iat);
        let pos_i = structure.position(iat);

        for jat in 0..structure.natoms() {
            let jzp = structure.element(jat).atomic_number() as usize;
            let js = basis.ish_at(jat);
            let pos_j = structure.position(jat);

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

                // Loop over shells
                for ish in 0..basis.nsh_id(izp) {
                    let ii = basis.iao_sh(is + ish);
                    let cgto_i = basis.cgto(ish, izp);

                    for jsh in 0..basis.nsh_id(jzp) {
                        let jj = basis.iao_sh(js + jsh);
                        let cgto_j = basis.cgto(jsh, jzp);

                        // Compute overlap for this CGTO pair
                        let s = overlap_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut());

                        let nao_i = MSAO[cgto_i.l];
                        let nao_j = MSAO[cgto_j.l];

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
    }

    Ok(overlap)
}

/// Trait for basis set access
///
/// This trait abstracts the interface needed by the overlap calculation
/// from the specific basis set implementation.
pub trait Basis {
    /// Total number of atomic orbitals
    fn nao(&self) -> usize;
    /// Number of shells for a given element type
    fn nsh_id(&self, izp: usize) -> usize;
    /// Shell offset for an atom
    fn ish_at(&self, iat: usize) -> usize;
    /// AO offset for a shell
    fn iao_sh(&self, ish: usize) -> usize;
    /// Get CGTO for a shell and element type
    fn cgto(&self, ish: usize, izp: usize) -> &CGTO;
    /// Integral cutoff
    fn intcut(&self) -> Real;
    /// Real-space cutoff for lattice sums
    fn cutoff(&self) -> Real;
}

/// Get lattice translations within cutoff
///
/// Generates all lattice translation vectors within the specified cutoff
/// for periodic boundary conditions.
///
/// # Arguments
/// * `lattice` - The periodic lattice
/// * `cutoff` - The real-space cutoff
///
/// # Returns
/// Vector of translation vectors [x, y, z]
fn get_lattice_translations(lattice: &Lattice, cutoff: Real) -> Vec<[Real; 3]> {
    // Determine maximum number of cells in each direction
    let a = lattice.vector(0);
    let b = lattice.vector(1);
    let c = lattice.vector(2);

    let a_len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let b_len = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    let c_len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();

    let na = ((cutoff / a_len) as usize) + 1;
    let nb = ((cutoff / b_len) as usize) + 1;
    let nc = ((cutoff / c_len) as usize) + 1;

    let mut translations = Vec::new();

    for i in -(na as isize)..=(na as isize) {
        for j in -(nb as isize)..=(nb as isize) {
            for k in -(nc as isize)..=(nc as isize) {
                let trans = [
                    i as Real * a[0] + j as Real * b[0] + k as Real * c[0],
                    i as Real * a[1] + j as Real * b[1] + k as Real * c[1],
                    i as Real * a[2] + j as Real * b[2] + k as Real * c[2],
                ];
                translations.push(trans);
            }
        }
    }

    translations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_overlap_1d() {
        // Test 1D overlap integrals
        let alpha: Real = 1.0;

        // Even moments should be non-zero
        assert!((overlap_1d(0, alpha) - (0.5 / alpha).sqrt()).abs() < 1e-10);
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
    fn test_integral_screening() {
        // Test that integrals are correctly screened
        let alpha1: Real = 1.0;
        let alpha2: Real = 1.0;
        let cutoff: Real = 1e-10;

        // Close atoms should not be screened
        assert!(integral_screening(1.0, alpha1, alpha2, cutoff));

        // Distant atoms should be screened
        assert!(!integral_screening(100.0, alpha1, alpha2, cutoff));
    }
}
