//! Quadrupole integral calculation
//!
//! Reference: tblite/src/tblite/integral/multipole.f90 (quadrupole part)

use super::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
};
use super::{Cgto, Real};
use ndarray::Array2;

/// Quadrupole integral type [6, nao, nao] for xx, xy, xz, yy, yz, zz components
pub type QuadrupoleIntegrals = [Array2<Real>; 6];

/// Compute 1D overlap moment around the product center.
pub fn moment_1d(rpj: Real, rpi: Real, lj: usize, li: usize, s1d: &[Real], order: usize) -> Real {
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
pub fn moment_3d(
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
pub fn quadrupole_cgto(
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
            out[1][[j, i]] *= 1.5; // xy
            out[2][[j, i]] *= 1.5; // xz
            out[3][[j, i]] = 1.5 * out[3][[j, i]] - tr; // yy
            out[4][[j, i]] *= 1.5; // yz
            out[5][[j, i]] = 1.5 * out[5][[j, i]] - tr; // zz
        }
    }

    out
}
