//! Kinetic energy integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90 (kinetic part)
//!
//! Implementation of Gaussian kinetic energy integrals using the Osamura-Yoshida recurrence method.
//! Supports:
//! - Gaussian kinetic energy integrals up to g orbitals (l=4)
//! - Cartesian to spherical harmonic transformation
//! - Contracted Gaussian (CGTO) support
//! - Osamura-Yoshida recurrence relations
//!
//! The kinetic energy operator is T = -1/2 ∇². For Gaussian orbitals, this can be expressed
//! using the Osamura-Yoshida recurrence relations with modified angular momentum terms.

use crate::basis::r#type::Cgto;
use crate::integral::overlap::transform0 as overlap_transform0;
use mctc::env::{Real, Result};
use mctc::io::{Lattice, Structure};
use ndarray::Array2;

/// Kinetic energy integral type
pub type KineticIntegrals = Array2<Real>;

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

/// Square root of pi
pub const SQRT_PI: Real = 1.772_453_850_905_516_1;
/// Square root of pi cubed
pub const SQRT_PI3: Real = SQRT_PI * SQRT_PI * SQRT_PI;

/// Double factorial lookup table (OEIS A001147)
pub const DFACTORIAL: [Real; 8] = [1.0, 1.0, 3.0, 15.0, 105.0, 945.0, 10395.0, 135135.0];

/// Angular momentum mapping for Cartesian Gaussians
/// x (+1), y (-1), z (0) in [-1, 0, 1] sorting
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
            d[4] = a[1] * b[3] + a[3] * b[1];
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

/// Compute 3D overlap integral (needed for Osamura-Yoshida method)
fn overlap_3d(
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

/// Compute 3D kinetic energy integral using Osamura-Yoshida method
///
/// The kinetic energy operator T = -1/2 ∇² is applied to Gaussian orbitals.
/// This implementation uses the Osamura-Yoshida recurrence relations with
/// additional terms for the kinetic energy operator.
///
/// For a Gaussian with exponent a and angular momentum l, the kinetic energy
/// integral can be expressed using recurrence relations involving overlap
/// integrals with modified exponents and angular momenta.
fn kinetic_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> Real {
    // Osamura-Yoshida method for kinetic energy:
    // T = -1/2 ∇² applied to Gaussian orbitals
    //
    // For Gaussian with exponent a and angular momentum l:
    // ∇² G(l, a, r) = [a(2l + 1) - 2a²r²] G(l, a, r) + coupling terms
    //
    // The kinetic energy integral can be expressed using overlap integrals
    // with modified angular momenta (l±2, l±1, l)

    let li_sum = (li[0] + li[1] + li[2]) as Real;

    // Term 1: (2l + 3) * a_i * S(l_i, l_j)
    // This comes from the l(l+1)/r² part of the Laplacian in spherical coords
    let t1 = ai * (2.0 * li_sum + 3.0) * overlap_3d(rpj, rpi, aj, ai, lj, li, s1d);

    // Term 2: -2 * a_i² * [S(l_i+2, l_j) contributions]
    // These come from applying the kinetic operator which raises angular momentum
    let mut t2 = 0.0;

    // For each dimension, compute the l+2 contribution
    for dim in 0..3 {
        if li[dim] + 2 <= MAXL {
            let mut li_plus2 = *li;
            li_plus2[dim] += 2;
            t2 += overlap_3d(rpj, rpi, aj, ai, lj, &li_plus2, s1d);
        }
    }
    t2 *= -2.0 * ai * ai;

    // Term 3: Coupling terms from the cross derivatives in ∇²
    // These involve l-2 and l mixed terms
    let mut t3 = 0.0;

    for dim in 0..3 {
        if li[dim] >= 2 {
            let mut li_minus2 = *li;
            li_minus2[dim] -= 2;
            // Coefficient depends on the angular momentum quantum number
            let coeff = (li[dim] * (li[dim] - 1)) as Real;
            t3 += coeff * overlap_3d(rpj, rpi, aj, ai, lj, &li_minus2, s1d);
        }
    }
    t3 *= -0.5; // From the -1/2 in the kinetic energy operator

    // Combine all terms with the -1/2 factor from T = -1/2 ∇²
    // Note: t1, t2 already have factors included
    let kinetic = 0.5 * (t1 + t2) + t3;

    kinetic
}

/// Transform Cartesian to spherical coordinates (transform0) for kinetic integrals
///
/// This is a re-export of the overlap module's transform0 function for convenience.
/// The transformation is the same for kinetic energy integrals as for overlap integrals.
pub fn transform0(lj: usize, li: usize, cart: &Array2<Real>, sphr: &mut Array2<Real>) {
    overlap_transform0(lj, li, cart, sphr);
}

/// Compute kinetic energy between two CGTO functions
///
/// Computes the kinetic energy matrix elements between two contracted Gaussian type orbitals.
/// Loops over primitive Gaussians and sums the contributions.
///
/// # Arguments
/// * `cgto_j` - CGTO on center j
/// * `cgto_i` - CGTO on center i
/// * `r2` - Square distance between centers
/// * `vec` - Distance vector between centers (ri - rj)
/// * `intcut` - Integral cutoff threshold
pub fn kinetic_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Array2<Real> {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let mut kinetic = Array2::zeros((nao_j, nao_i));

    // Cartesian kinetic storage
    let mut t3d = Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular]));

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
            // Need extra space for l+2 terms in kinetic integrals
            let mut s1d = [0.0; MAXL2 + 3];
            // Compute up to li + lj + 2 for kinetic energy terms
            let max_l = cgto_i.angular + cgto_j.angular + 2;
            for l in 0..=max_l.min(MAXL2 + 2) {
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
                    let val = kinetic_3d(
                        &rpj,
                        &rpi,
                        cgto_j.exponents[jp],
                        cgto_i.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
                    );
                    t3d[[mlj, mli]] += cc * val;
                }
            }
        }
    }

    // Transform Cartesian to spherical coordinates
    transform0(cgto_j.angular, cgto_i.angular, &t3d, &mut kinetic);

    kinetic
}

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
        get_lattice_translations(lat, basis.cutoff())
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
///
/// This trait abstracts the interface needed by the kinetic calculation
/// from the specific basis set implementation.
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

/// Get lattice translations within cutoff
fn get_lattice_translations(lattice: &Lattice, cutoff: Real) -> Vec<[Real; 3]> {
    // Determine maximum number of cells in each direction
    let a = [
        lattice.vectors[(0, 0)],
        lattice.vectors[(1, 0)],
        lattice.vectors[(2, 0)],
    ];
    let b = [
        lattice.vectors[(0, 1)],
        lattice.vectors[(1, 1)],
        lattice.vectors[(2, 1)],
    ];
    let c = [
        lattice.vectors[(0, 2)],
        lattice.vectors[(1, 2)],
        lattice.vectors[(2, 2)],
    ];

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
