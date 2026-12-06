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

use super::overlap;
use super::recurrence::{form_product, horizontal_shift, overlap_1d};
use super::{Cgto, Real};
use ndarray::Array2;

/// Kinetic energy integral type
pub type KineticIntegrals = Array2<Real>;

// Maximum angular momentum supported
pub const MAXL: usize = overlap::MAXL;
pub const MAXL2: usize = overlap::MAXL2;

/// Number of spherical atomic orbitals per angular momentum [1, 3, 5, 7, 9, 11, 13]
pub const MSAO: [usize; MAXL + 1] = overlap::MSAO;

/// Number of Cartesian atomic orbitals per angular momentum [1, 3, 6, 10, 15, 21, 28]
pub const MLAO: [usize; MAXL + 1] = overlap::MLAO;

/// Mapping for spherical AO indexing [0, 1, 4, 9, 16, 25, 36]
pub const SMAP: [usize; MAXL + 1] = overlap::SMAP;

/// Mapping for Cartesian AO indexing [0, 1, 4, 10, 20, 35, 56]
pub const LMAP: [usize; MAXL + 1] = overlap::LMAP;

/// Square root of pi
pub const SQRT_PI: Real = overlap::SQRT_PI;
/// Square root of pi cubed
pub const SQRT_PI3: Real = overlap::SQRT_PI3;

/// Angular momentum mapping for Cartesian Gaussians
/// x (+1), y (-1), z (0) in [-1, 0, 1] sorting
pub const LX: [[usize; 84]; 3] = overlap::LX;

/// Compute 3D overlap integral (needed for Osamura-Yoshida method)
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

/// Compute 3D kinetic energy integral using Osamura-Yoshida method
///
/// The kinetic energy operator T = -1/2 ∇² is applied to Gaussian orbitals.
/// This implementation uses the Osamura-Yoshida recurrence relations with
/// additional terms for the kinetic energy operator.
///
/// For a Gaussian with exponent a and angular momentum l, the kinetic energy
/// integral can be expressed using recurrence relations involving overlap
/// integrals with modified exponents and angular momenta.
pub fn kinetic_3d(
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
    overlap::transform0(lj, li, cart, sphr);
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
