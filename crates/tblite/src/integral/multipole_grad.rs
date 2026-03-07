//! Multipole integral gradients
//!
//! Reference: tblite/src/tblite/integral/multipole.f90::multipole_grad_cgto
//!
//! Calculates gradients of overlap, dipole, and quadrupole integrals with respect to atomic positions
//! using Gaussian type orbitals. These gradients are essential for stress tensor calculations.

use crate::basis::r#type::Cgto;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
};
use mctc::env::Real;
use ndarray::Array2;

/// Computes multipole integral gradients between two contracted Gaussian type orbitals
///
/// Calculates gradients of overlap, dipole, and quadrupole integrals with respect to atomic positions.
/// These gradients are used in the stress tensor formula: sigma += 0.5 * (vec ⊗ dG + dG ⊗ vec)
///
/// # Arguments
/// * `cgtoi` - Contracted Gaussian type orbital on center i
/// * `cgtoj` - Contracted Gaussian type orbital on center j
/// * `r2` - Squared distance between centers
/// * `vec` - Displacement vector (center i - center j)
/// * `intcut` - Integral cutoff threshold
///
/// # Output
/// Various integral buffers as described in the function body
pub fn multipole_grad_cgto(
    cgtoi: &Cgto,
    cgtoj: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (
    Array2<Real>,          // stmp: Overlap integral
    [Array2<Real>; 3],     // dtmp: Dipole integral
    [Array2<Real>; 6],     // qtmp: Quadrupole integral
    [Array2<Real>; 3],     // dstmp: Gradient of overlap (3 components)
    [[Array2<Real>; 3]; 3], // ddtmpi: Gradient of dipole (3x3 components for center i)
    [[Array2<Real>; 3]; 3], // ddtmpj: Gradient of dipole (3x3 components for center j)
    [[Array2<Real>; 6]; 3], // dqtmpi: Gradient of quadrupole (3x6 components for center i)
    [[Array2<Real>; 6]; 3], // dqtmpj: Gradient of quadrupole (3x6 components for center j)
) {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];

    // Initialize output buffers
    let mut stmp = Array2::zeros((nao_j, nao_i));
    let mut dtmp = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];
    let mut qtmp = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];
    let mut dstmp = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];
    let mut ddtmpi = [
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
    ];
    let mut ddtmpj = [
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
    ];
    let mut dqtmpi = [
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
    ];
    let mut dqtmpj = [
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
        [
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
            Array2::zeros((nao_j, nao_i)),
        ],
    ];

    // Cartesian integral storage
    let mut s3d = Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular]));
    let mut d3d = [
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
    ];
    let mut q3d = [
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
    ];
    let mut ds3d = [
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
        Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])),
    ];
    let mut dds3di = [[Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])); 3]; 3];
    let mut dds3dj = [[Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])); 3]; 3];
    let mut dq3di = [[Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])); 6]; 3];
    let mut dq3dj = [[Array2::zeros((MLAO[cgtoj.angular], MLAO[cgtoi.angular])); 6]; 3];

    for ip in 0..cgtoi.nprim {
        for jp in 0..cgtoj.nprim {
            let eab = cgtoi.exponents[ip] + cgtoj.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgtoi.exponents[ip] * cgtoj.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }

            let sqrt_pi = std::f64::consts::PI.sqrt();
            let pre = (-est).exp() * sqrt_pi * sqrt_pi * sqrt_pi * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgtoj.exponents[jp] * oab,
                -vec[1] * cgtoj.exponents[jp] * oab,
                -vec[2] * cgtoj.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgtoi.exponents[ip] * oab,
                vec[1] * cgtoi.exponents[ip] * oab,
                vec[2] * cgtoi.exponents[ip] * oab,
            ];

            let mut s1d = [0.0; MAXL2 + 3];
            for l in 0..=cgtoi.angular + cgtoj.angular + 2 {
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

                    // Compute overlap, dipole, quadrupole, and their gradients
                    let (s, ds_i, ds_j, d, dd_i, dd_j, q, dq_i, dq_j) =
                        compute_multipole_gradients_3d(&rpj, &rpi, &lj, &li, &s1d, eab, oab);

                    s3d[[mlj, mli]] += cc * s;
                    for k in 0..3 {
                        d3d[k][[mlj, mli]] += cc * d[k];
                        ds3d[k][[mlj, mli]] += cc * (ds_i[k] + ds_j[k]);
                        for l in 0..3 {
                            dds3di[k][l][[mlj, mli]] += cc * dd_i[k][l];
                            dds3dj[k][l][[mlj, mli]] += cc * dd_j[k][l];
                        }
                    }
                    for k in 0..6 {
                        q3d[k][[mlj, mli]] += cc * q[k];
                        for l in 0..3 {
                            dq3di[l][k][[mlj, mli]] += cc * dq_i[l][k];
                            dq3dj[l][k][[mlj, mli]] += cc * dq_j[l][k];
                        }
                    }
                }
            }
        }
    }

    // Transform Cartesian integrals to spherical coordinates
    transform_cart_to_spherical(
        cgtoi.angular,
        cgtoj.angular,
        &s3d,
        &d3d,
        &q3d,
        &ds3d,
        &dds3di,
        &dds3dj,
        &dq3di,
        &dq3dj,
        &mut stmp,
        &mut dtmp,
        &mut qtmp,
        &mut dstmp,
        &mut ddtmpi,
        &mut ddtmpj,
        &mut dqtmpi,
        &mut dqtmpj,
    );

    (stmp, dtmp, qtmp, dstmp, ddtmpi, ddtmpj, dqtmpi, dqtmpj)
}

/// Computes 3D multipole gradients for a single primitive Gaussian pair
fn compute_multipole_gradients_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
    eab: Real,
    oab: Real,
) -> (
    Real,                                  // s: overlap
    [Real; 3],                             // ds_i: overlap gradient i
    [Real; 3],                             // ds_j: overlap gradient j
    [Real; 3],                             // d: dipole
    [[Real; 3]; 3],                        // dd_i: dipole gradient i
    [[Real; 3]; 3],                        // dd_j: dipole gradient j
    [Real; 6],                             // q: quadrupole
    [[Real; 6]; 3],                        // dq_i: quadrupole gradient i
    [[Real; 6]; 3],                        // dq_j: quadrupole gradient j
) {
    let mut s = 1.0;
    let mut ds_i = [0.0; 3];
    let mut ds_j = [0.0; 3];
    let mut d = [0.0; 3];
    let mut dd_i = [[0.0; 3]; 3];
    let mut dd_j = [[0.0; 3]; 3];
    let mut q = [0.0; 6];
    let mut dq_i = [[0.0; 6]; 3];
    let mut dq_j = [[0.0; 6]; 3];

    let mut v1d = [[[0.0; 2]; 2]; 3]; // [dim][order][deriv]
    let mut g1d = [[[0.0; 2]; 2]; 3]; // [dim][order][deriv]

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 2];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);

        // Compute overlap and dipole contributions
        for l in 0..=li[k] + lj[k] {
            v1d[k][0][0] += s1d[l] * vv[l];
            v1d[k][1][0] += (s1d[l + 1] + rpi[k] * s1d[l]) * vv[l];
        }

        // Compute overlap gradient contributions
        let mut gi = [0.0; MAXL + 2];
        gi[li[k] + 1] = 2.0 * eab * oab; // Derivative of Gaussian with respect to center i
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k] - 1, &mut gi);

        let mut gg = [0.0; MAXL2 + 2];
        form_product(&gi, &vj, li[k] + 1, lj[k], &mut gg);

        for l in 0..=li[k] + lj[k] + 1 {
            g1d[k][0][0] += s1d[l] * gg[l];
            g1d[k][1][0] += (s1d[l + 1] + rpi[k] * s1d[l]) * gg[l];
        }

        // Similarly for center j
        let mut gj = [0.0; MAXL + 2];
        gj[lj[k] + 1] = 2.0 * eab * oab;
        if lj[k] > 0 {
            gj[lj[k] - 1] = -(lj[k] as Real);
        }
        horizontal_shift(rpj[k], lj[k] + 1, &mut gj);
        horizontal_shift(rpj[k], lj[k] - 1, &mut gj);

        let mut gg_j = [0.0; MAXL2 + 2];
        form_product(&vi, &gj, li[k], lj[k] + 1, &mut gg_j);

        for l in 0..=li[k] + lj[k] + 1 {
            g1d[k][0][1] += s1d[l] * gg_j[l];
            g1d[k][1][1] += (s1d[l + 1] + rpi[k] * s1d[l]) * gg_j[l];
        }
    }

    // Combine 1D results to 3D integrals
    s = v1d[0][0][0] * v1d[1][0][0] * v1d[2][0][0];

    for k in 0..3 {
        ds_i[k] = g1d[k][0][0]
            * v1d[(k + 1) % 3][0][0]
            * v1d[(k + 2) % 3][0][0];
        ds_j[k] = g1d[k][0][1]
            * v1d[(k + 1) % 3][0][0]
            * v1d[(k + 2) % 3][0][0];
        d[k] = v1d[k][1][0]
            * v1d[(k + 1) % 3][0][0]
            * v1d[(k + 2) % 3][0][0];
        for l in 0..3 {
            if k == l {
                dd_i[k][l] = g1d[k][1][0]
                    * v1d[(k + 1) % 3][0][0]
                    * v1d[(k + 2) % 3][0][0];
                dd_j[k][l] = g1d[k][1][1]
                    * v1d[(k + 1) % 3][0][0]
                    * v1d[(k + 2) % 3][0][0];
            } else {
                dd_i[k][l] = g1d[l][0][0]
                    * v1d[k][1][0]
                    * v1d[(3 - k - l) % 3][0][0];
                dd_j[k][l] = g1d[l][0][1]
                    * v1d[k][1][0]
                    * v1d[(3 - k - l) % 3][0][0];
            }
        }
    }

    // Compute quadrupole integrals and their gradients
    let (q_cart, dq_i_cart, dq_j_cart) = compute_quadrupole_cart(rpj, rpi, lj, li, s1d, s, &d);

    // Quadrupole components: xx, xy, xz, yy, yz, zz
    q = q_cart;

    for l in 0..3 {
        for k in 0..6 {
            dq_i[l][k] = dq_i_cart[l][k];
            dq_j[l][k] = dq_j_cart[l][k];
        }
    }

    (s, ds_i, ds_j, d, dd_i, dd_j, q, dq_i, dq_j)
}

/// Computes quadrupole integrals in Cartesian coordinates and their gradients
fn compute_quadrupole_cart(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
    overlap: Real,
    dipole: &[Real; 3],
) -> ([Real; 6], [[Real; 6]; 3], [[Real; 6]; 3]) {
    let mut q = [0.0; 6];
    let mut dq_i = [[0.0; 6]; 3];
    let mut dq_j = [[0.0; 6]; 3];

    // Compute moments around product center
    let mut m1d = [[0.0; 3]; 3]; // [dim][order]
    let mut gm1d = [[[0.0; 3]; 2]; 3]; // [dim][order][deriv]

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 3];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);

        for l in 0..=li[k] + lj[k] {
            m1d[k][0] += s1d[l] * vv[l];
            m1d[k][1] += s1d[l + 1] * vv[l];
            m1d[k][2] += s1d[l + 2] * vv[l];
        }

        // Compute moment gradients
        let mut gi = [0.0; MAXL + 2];
        gi[li[k] + 1] = 2.0;
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k] - 1, &mut gi);

        let mut gg = [0.0; MAXL2 + 3];
        form_product(&gi, &vj, li[k] + 1, lj[k], &mut gg);

        for l in 0..=li[k] + lj[k] + 1 {
            gm1d[k][0][0] += s1d[l] * gg[l];
            gm1d[k][1][0] += s1d[l + 1] * gg[l];
            gm1d[k][2][0] += s1d[l + 2] * gg[l];
        }

        let mut gj = [0.0; MAXL + 2];
        gj[lj[k] + 1] = 2.0;
        if lj[k] > 0 {
            gj[lj[k] - 1] = -(lj[k] as Real);
        }
        horizontal_shift(rpj[k], lj[k] + 1, &mut gj);
        horizontal_shift(rpj[k], lj[k] - 1, &mut gj);

        let mut gg_j = [0.0; MAXL2 + 3];
        form_product(&vi, &gj, li[k], lj[k] + 1, &mut gg_j);

        for l in 0..=li[k] + lj[k] + 1 {
            gm1d[k][0][1] += s1d[l] * gg_j[l];
            gm1d[k][1][1] += s1d[l + 1] * gg_j[l];
            gm1d[k][2][1] += s1d[l + 2] * gg_j[l];
        }
    }

    let mx1 = m1d[0][1] * m1d[1][0] * m1d[2][0];
    let my1 = m1d[0][0] * m1d[1][1] * m1d[2][0];
    let mz1 = m1d[0][0] * m1d[1][0] * m1d[2][1];
    let mxx = m1d[0][2] * m1d[1][0] * m1d[2][0];
    let myy = m1d[0][0] * m1d[1][2] * m1d[2][0];
    let mzz = m1d[0][0] * m1d[1][0] * m1d[2][2];
    let mxy = m1d[0][1] * m1d[1][1] * m1d[2][0];
    let mxz = m1d[0][1] * m1d[1][0] * m1d[2][1];
    let myz = m1d[0][0] * m1d[1][1] * m1d[2][1];

    let px = rpj[0];
    let py = rpj[1];
    let pz = rpj[2];

    q[0] = px * px * overlap + 2.0 * px * mx1 + mxx;
    q[1] = px * py * overlap + px * my1 + py * mx1 + mxy;
    q[2] = px * pz * overlap + px * mz1 + pz * mx1 + mxz;
    q[3] = py * py * overlap + 2.0 * py * my1 + myy;
    q[4] = py * pz * overlap + py * mz1 + pz * my1 + myz;
    q[5] = pz * pz * overlap + 2.0 * pz * mz1 + mzz;

    // Compute quadrupole gradients
    for l in 0..3 {
        let dpx = if l == 0 { 1.0 } else { 0.0 };
        let dpy = if l == 1 { 1.0 } else { 0.0 };
        let dpz = if l == 2 { 1.0 } else { 0.0 };

        let dom = gm1d[l][0][0]
            * m1d[(l + 1) % 3][0]
            * m1d[(l + 2) % 3][0];
        let dmx1 = if l == 0 {
            gm1d[0][1][0] * m1d[1][0] * m1d[2][0]
        } else {
            gm1d[l][0][0] * m1d[1 - l][1] * m1d[2][0]
        };
        let dmy1 = if l == 1 {
            m1d[0][0] * gm1d[1][1][0] * m1d[2][0]
        } else {
            gm1d[l][0][0] * m1d[0][0] * m1d[2 - l][1]
        };
        let dmz1 = if l == 2 {
            m1d[0][0] * m1d[1][0] * gm1d[2][1][0]
        } else {
            gm1d[l][0][0] * m1d[0][0] * m1d[1][0]
        };
        let dmxx = if l == 0 {
            gm1d[0][2][0] * m1d[1][0] * m1d[2][0]
        } else {
            gm1d[l][0][0] * m1d[1 - l][2] * m1d[2][0]
        };
        let dmyy = if l == 1 {
            m1d[0][0] * gm1d[1][2][0] * m1d[2][0]
        } else {
            gm1d[l][0][0] * m1d[0][0] * m1d[2 - l][2]
        };
        let dmzz = if l == 2 {
            m1d[0][0] * m1d[1][0] * gm1d[2][2][0]
        } else {
            gm1d[l][0][0] * m1d[0][0] * m1d[1][0]
        };
        let dmxy = if l == 0 {
            gm1d[0][1][0] * m1d[1][1] * m1d[2][0]
        } else if l == 1 {
            m1d[0][1] * gm1d[1][1][0] * m1d[2][0]
        } else {
            gm1d[2][0][0] * m1d[0][1] * m1d[1][1]
        };
        let dmxz = if l == 0 {
            gm1d[0][1][0] * m1d[1][0] * m1d[2][1]
        } else if l == 2 {
            m1d[0][1] * m1d[1][0] * gm1d[2][1][0]
        } else {
            gm1d[1][0][0] * m1d[0][1] * m1d[2][1]
        };
        let dmyz = if l == 1 {
            m1d[0][0] * gm1d[1][1][0] * m1d[2][1]
        } else if l == 2 {
            m1d[0][0] * m1d[1][1] * gm1d[2][1][0]
        } else {
            gm1d[0][0][0] * m1d[1][1] * m1d[2][1]
        };

        dq_i[l][0] = 2.0 * px * dpx * overlap
            + 2.0 * dpx * mx1
            + 2.0 * px * dmx1
            + dmxx;
        dq_i[l][1] = dpx * py * overlap
            + px * dpy * overlap
            + px * dpx * dom
            + dpx * my1
            + px * dmy1
            + dpy * mx1
            + py * dmx1
            + dmxy;
        dq_i[l][2] = dpx * pz * overlap
            + px * dpz * overlap
            + px * dpx * dom
            + dpx * mz1
            + px * dmz1
            + dpz * mx1
            + pz * dmx1
            + dmxz;
        dq_i[l][3] = 2.0 * py * dpy * overlap
            + 2.0 * dpy * my1
            + 2.0 * py * dmy1
            + dmyy;
        dq_i[l][4] = dpy * pz * overlap
            + py * dpz * overlap
            + py * dpy * dom
            + dpy * mz1
            + py * dmz1
            + dpz * my1
            + pz * dmy1
            + dmyz;
        dq_i[l][5] = 2.0 * pz * dpz * overlap
            + 2.0 * dpz * mz1
            + 2.0 * pz * dmz1
            + dmzz;

        // Similarly for center j
        let dom_j = gm1d[l][0][1]
            * m1d[(l + 1) % 3][0]
            * m1d[(l + 2) % 3][0];
        let dmx1_j = if l == 0 {
            gm1d[0][1][1] * m1d[1][0] * m1d[2][0]
        } else {
            gm1d[l][0][1] * m1d[1 - l][1] * m1d[2][0]
        };
        let dmy1_j = if l == 1 {
            m1d[0][0] * gm1d[1][1][1] * m1d[2][0]
        } else {
            gm1d[l][0][1] * m1d[0][0] * m1d[2 - l][1]
        };
        let dmz1_j = if l == 2 {
            m1d[0][0] * m1d[1][0] * gm1d[2][1][1]
        } else {
            gm1d[l][0][1] * m1d[0][0] * m1d[1][0]
        };
        let dmxx_j = if l == 0 {
            gm1d[0][2][1] * m1d[1][0] * m1d[2][0]
        } else {
            gm1d[l][0][1] * m1d[1 - l][2] * m1d[2][0]
        };
        let dmyy_j = if l == 1 {
            m1d[0][0] * gm1d[1][2][1] * m1d[2][0]
        } else {
            gm1d[l][0][1] * m1d[0][0] * m1d[2 - l][2]
        };
        let dmzz_j = if l == 2 {
            m1d[0][0] * m1d[1][0] * gm1d[2][2][1]
        } else {
            gm1d[l][0][1] * m1d[0][0] * m1d[1][0]
        };
        let dmxy_j = if l == 0 {
            gm1d[0][1][1] * m1d[1][1] * m1d[2][0]
        } else if l == 1 {
            m1d[0][1] * gm1d[1][1][1] * m1d[2][0]
        } else {
            gm1d[2][0][1] * m1d[0][1] * m1d[1][1]
        };
        let dmxz_j = if l == 0 {
            gm1d[0][1][1] * m1d[1][0] * m1d[2][1]
        } else if l == 2 {
            m1d[0][1] * m1d[1][0] * gm1d[2][1][1]
        } else {
            gm1d[1][0][1] * m1d[0][1] * m1d[2][1]
        };
        let dmyz_j = if l == 1 {
            m1d[0][0] * gm1d[1][1][1] * m1d[2][1]
        } else if l == 2 {
            m1d[0][0] * m1d[1][1] * gm1d[2][1][1]
        } else {
            gm1d[0][0][1] * m1d[1][1] * m1d[2][1]
        };

        dq_j[l][0] = 2.0 * px * dpx * dom_j
            + 2.0 * dpx * mx1_j
            + 2.0 * px * dmx1_j
            + dmxx_j;
        dq_j[l][1] = dpx * py * dom_j
            + px * dpy * dom_j
            + px * dpx * dom_j
            + dpx * my1_j
            + px * dmy1_j
            + dpy * mx1_j
            + py * dmx1_j
            + dmxy_j;
        dq_j[l][2] = dpx * pz * dom_j
            + px * dpz * dom_j
            + px * dpx * dom_j
            + dpx * mz1_j
            + px * dmz1_j
            + dpz * mx1_j
            + pz * dmx1_j
            + dmxz_j;
        dq_j[l][3] = 2.0 * py * dpy * dom_j
            + 2.0 * dpy * my1_j
            + 2.0 * py * dmy1_j
            + dmyy_j;
        dq_j[l][4] = dpy * pz * dom_j
            + py * dpz * dom_j
            + py * dpy * dom_j
            + dpy * mz1_j
            + py * dmz1_j
            + dpz * my1_j
            + pz * dmy1_j
            + dmyz_j;
        dq_j[l][5] = 2.0 * pz * dpz * dom_j
            + 2.0 * dpz * mz1_j
            + 2.0 * pz * dmz1_j
            + dmzz_j;
    }

    (q, dq_i, dq_j)
}

/// Transforms Cartesian integrals to spherical coordinates
fn transform_cart_to_spherical(
    li: usize,
    lj: usize,
    s3d: &Array2<Real>,
    d3d: &[Array2<Real>; 3],
    q3d: &[Array2<Real>; 6],
    ds3d: &[Array2<Real>; 3],
    dds3di: &[[Array2<Real>; 3]; 3],
    dds3dj: &[[Array2<Real>; 3]; 3],
    dq3di: &[[Array2<Real>; 6]; 3],
    dq3dj: &[[Array2<Real>; 6]; 3],
    stmp: &mut Array2<Real>,
    dtmp: &mut [Array2<Real>; 3],
    qtmp: &mut [Array2<Real>; 6],
    dstmp: &mut [Array2<Real>; 3],
    ddtmpi: &mut [[Array2<Real>; 3]; 3],
    ddtmpj: &mut [[Array2<Real>; 3]; 3],
    dqtmpi: &mut [[Array2<Real>; 6]; 3],
    dqtmpj: &mut [[Array2<Real>; 6]; 3],
) {
    use crate::integral::overlap::transform0;

    transform0(lj, li, s3d, stmp);

    for k in 0..3 {
        transform0(lj, li, &d3d[k], &mut dtmp[k]);
        transform0(lj, li, &ds3d[k], &mut dstmp[k]);
        for l in 0..3 {
            transform0(lj, li, &dds3di[k][l], &mut ddtmpi[k][l]);
            transform0(lj, li, &dds3dj[k][l], &mut ddtmpj[k][l]);
            for m in 0..6 {
                transform0(lj, li, &dq3di[k][m], &mut dqtmpi[k][m]);
                transform0(lj, li, &dq3dj[k][m], &mut dqtmpj[k][m]);
            }
        }
    }

    for k in 0..6 {
        transform0(lj, li, &q3d[k], &mut qtmp[k]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use mctc::io::Element;
    use mctc::io::Structure;
    use nalgebra::Point3;

    /// Creates a minimal basis set for testing
    fn create_test_basis() -> (Cgto, Cgto) {
        // s orbital
        let cgto_s = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
        };

        // p orbital
        let cgto_p = Cgto {
            angular: 1,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
        };

        (cgto_s, cgto_p)
    }

    #[test]
    fn test_s_s_overlap_gradient() {
        let (cgto_s, _) = create_test_basis();
        let r2 = 0.0;
        let vec = [0.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, _, _, dstmp, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, r2, &vec, intcut);

        // s-s overlap should be 1.0 at zero distance
        assert!((stmp[[0, 0]] - 1.0).abs() < 1e-8);

        // s-s gradient should be zero (symmetric)
        for k in 0..3 {
            assert!(dstmp[k][[0, 0]].abs() < 1e-8);
        }
    }

    #[test]
    fn test_s_p_overlap_gradient() {
        let (cgto_s, cgto_p) = create_test_basis();
        let r2 = 1.0;
        let vec = [1.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, dtmp, _, dstmp, _, _, _, _) = multipole_grad_cgto(&cgto_p, &cgto_s, r2, &vec, intcut);

        // Check overlap is non-zero
        assert!(stmp[[0, 0]].abs() > 1e-8);
        assert!(stmp[[1, 0]].abs() > 1e-8);

        // Check dipole integral
        assert!(dtmp[0][[0, 0]].abs() > 1e-8);

        // Check overlap gradient
        assert!(dstmp[0][[0, 0]].abs() > 1e-8);
    }

    #[test]
    fn test_p_p_overlap_gradient() {
        let (_, cgto_p) = create_test_basis();
        let r2 = 1.0;
        let vec = [1.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, dtmp, qtmp, _, _, _, _, _) = multipole_grad_cgto(&cgto_p, &cgto_p, r2, &vec, intcut);

        // Check all integrals are computed
        assert!(stmp.iter().any(|&x| x.abs() > 1e-8));
        assert!(dtmp.iter().any(|d| d.iter().any(|&x| x.abs() > 1e-8)));
        assert!(qtmp.iter().any(|q| q.iter().any(|&x| x.abs() > 1e-8)));
    }

    #[test]
    fn test_finite_difference_gradient() {
        let (cgto_s, _) = create_test_basis();
        let r = 1.0;
        let vec = [r, 0.0, 0.0];
        let intcut = 1e12;

        // Compute analytical gradient
        let (stmp, _, _, dstmp, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, r * r, &vec, intcut);
        let analytical = dstmp[0][[0, 0]];

        // Compute finite difference gradient
        let h = 1e-5;
        let vec_plus = [r + h, 0.0, 0.0];
        let vec_minus = [r - h, 0.0, 0.0];

        let (s_plus, _, _, _, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, (r + h) * (r + h), &vec_plus, intcut);
        let (s_minus, _, _, _, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, (r - h) * (r - h), &vec_minus, intcut);

        let finite_diff = (s_plus[[0, 0]] - s_minus[[0, 0]]) / (2.0 * h);

        // Check if analytical and finite difference gradients agree
        assert!((analytical - finite_diff).abs() < 1e-3);
    }

    #[test]
    fn test_integral_cutoff() {
        let (cgto_s, _) = create_test_basis();
        let r2 = 1000.0; // Very large distance
        let vec = [31.6, 0.0, 0.0]; // sqrt(1000) ≈ 31.6
        let intcut = 10.0; // Tight cutoff

        let (stmp, _, _, _, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, r2, &vec, intcut);

        // Integral should be effectively zero due to cutoff
        assert!(stmp[[0, 0]].abs() < 1e-10);
    }
}
