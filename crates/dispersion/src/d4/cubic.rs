// SPDX-License-Identifier: LGPL-3.0-or-later
//! Analytical third-order directional derivatives (matrix-free cubic products)
//! for the coupled EEQ2019-D4(BJ)-ATM dispersion energy.
//!
//! Given direction pairs `(u_s, v_s)` at the $\Gamma$ point, this module evaluates
//! `out[[s, 3*i + a]] = ∂_u ∂_v (∂E / ∂R_{i,a})` in Hartree / Bohr³ without
//! rebuilding `Eeq2019State`, repeating the $O(N^3)$ EEQ factorization, or
//! forming dense $O(N^3)$ force-constant tensors.

use std::collections::HashMap;

use mctc::hyperdual::HyperDual;
use nalgebra::DMatrix;
use ndarray::Array2;

use crate::d4::charges::{
    build_coulomb_psi3_table, coulomb_grad3_shared_left_shared_zq, coulomb_psi3_pair_index,
    periodic::ewald_worker_count,
};
use crate::d4::hessian::{
    atm_radial_switch_0123, hd_partial, AtmTriple, C6PairDerivs, D4AnalyticalHessian, GammaAtmJet,
    GammaPairJet, RadialEdge, WeightJets,
};

/// Upper-bound atom count for caching the compact `N*(N-1)/2 x 10` Gamma Coulomb
/// third-derivative tensor `gamma_psi3` (`256*255/2 * 80 B ≈ 2.6 MB`).
const PSI3_CACHE_MAX_NAT: usize = 256;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn is_zero3(v: [f64; 3]) -> bool {
    v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0
}

#[inline]
fn hd_is_finite(h: HyperDual) -> bool {
    h.value.is_finite() && h.x.is_finite() && h.y.is_finite() && h.xy.is_finite()
}

#[inline]
fn tri_index(i: usize, j: usize) -> usize {
    debug_assert!(i >= j);
    i * (i + 1) / 2 + j
}

/// Accumulate exact 0th, 1st, 2nd, and 3rd Cartesian partial derivatives of
/// $g(v) = f(\|v\|)$ with respect to $v \in \mathbb{R}^3$ from scalar radial
/// derivatives `(f0, f1, f2, f3)`, unit vector `unit = v / r`, and `inv_r = 1 / r`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_radial_edge_cartesian_0123(
    unit: [f64; 3],
    inv_r: f64,
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    out_f0: &mut f64,
    out_g1: &mut [f64; 3],
    out_h2: &mut [f64; 6],
    out_t3: &mut [f64; 10],
) {
    let [ux, uy, uz] = unit;
    let b1 = f1 * inv_r;
    let c2 = f2 - b1;
    let b2 = c2 * inv_r;
    let b3 = f3 - 3.0 * b2;

    let uxx = ux * ux;
    let uxy = ux * uy;
    let uxz = ux * uz;
    let uyy = uy * uy;
    let uyz = uy * uz;
    let uzz = uz * uz;

    *out_f0 += f0;

    out_g1[0] += f1 * ux;
    out_g1[1] += f1 * uy;
    out_g1[2] += f1 * uz;

    // [xx, xy, xz, yy, yz, zz]
    out_h2[0] += b1 + c2 * uxx;
    out_h2[1] += c2 * uxy;
    out_h2[2] += c2 * uxz;
    out_h2[3] += b1 + c2 * uyy;
    out_h2[4] += c2 * uyz;
    out_h2[5] += b1 + c2 * uzz;

    // [xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]
    let b3_ux = b3 * ux;
    let b3_uy = b3 * uy;
    let b3_uz = b3 * uz;
    out_t3[0] += 3.0 * b2 * ux + b3_ux * uxx;
    out_t3[1] += b2 * uy + b3_uy * uxx;
    out_t3[2] += b2 * uz + b3_uz * uxx;
    out_t3[3] += b2 * ux + b3_ux * uyy;
    out_t3[4] += b3_ux * uyz;
    out_t3[5] += b2 * ux + b3_ux * uzz;
    out_t3[6] += 3.0 * b2 * uy + b3_uy * uyy;
    out_t3[7] += b2 * uz + b3_uz * uyy;
    out_t3[8] += b2 * uy + b3_uy * uzz;
    out_t3[9] += 3.0 * b2 * uz + b3_uz * uzz;
}

/// Contract a collapsed 3D Cartesian pair jet `(f0, g1, h2, t3)` along linear
/// relative displacement tangents `(du, dv)` to obtain `(f_hd, df_dv_hd)`.
#[inline]
fn contract_pair_0123(
    f0: f64,
    g1: [f64; 3],
    h2: [f64; 6],
    t3: [f64; 10],
    du: [f64; 3],
    dv: [f64; 3],
) -> (HyperDual, [HyperDual; 3]) {
    let du_zero = du[0] == 0.0 && du[1] == 0.0 && du[2] == 0.0;
    let dv_zero = dv[0] == 0.0 && dv[1] == 0.0 && dv[2] == 0.0;
    if du_zero && dv_zero {
        return (HyperDual::constant(f0), g1.map(HyperDual::constant));
    }

    let (fx, gx0, gx1, gx2) = if du_zero {
        (0.0, 0.0, 0.0, 0.0)
    } else {
        let [du0, du1, du2] = du;
        (
            g1[0] * du0 + g1[1] * du1 + g1[2] * du2,
            h2[0] * du0 + h2[1] * du1 + h2[2] * du2,
            h2[1] * du0 + h2[3] * du1 + h2[4] * du2,
            h2[2] * du0 + h2[4] * du1 + h2[5] * du2,
        )
    };

    let (fy, gy0, gy1, gy2) = if dv_zero {
        (0.0, 0.0, 0.0, 0.0)
    } else {
        let [dv0, dv1, dv2] = dv;
        (
            g1[0] * dv0 + g1[1] * dv1 + g1[2] * dv2,
            h2[0] * dv0 + h2[1] * dv1 + h2[2] * dv2,
            h2[1] * dv0 + h2[3] * dv1 + h2[4] * dv2,
            h2[2] * dv0 + h2[4] * dv1 + h2[5] * dv2,
        )
    };

    if du_zero || dv_zero {
        return (
            HyperDual {
                value: f0,
                x: fx,
                y: fy,
                xy: 0.0,
            },
            [
                HyperDual {
                    value: g1[0],
                    x: gx0,
                    y: gy0,
                    xy: 0.0,
                },
                HyperDual {
                    value: g1[1],
                    x: gx1,
                    y: gy1,
                    xy: 0.0,
                },
                HyperDual {
                    value: g1[2],
                    x: gx2,
                    y: gy2,
                    xy: 0.0,
                },
            ],
        );
    }

    let [du0, du1, du2] = du;
    let [dv0, dv1, dv2] = dv;
    let fxy = gx0 * dv0 + gx1 * dv1 + gx2 * dv2;

    let p00 = du0 * dv0;
    let p01 = du0 * dv1 + du1 * dv0;
    let p02 = du0 * dv2 + du2 * dv0;
    let p11 = du1 * dv1;
    let p12 = du1 * dv2 + du2 * dv1;
    let p22 = du2 * dv2;

    let d0_xy = t3[0] * p00 + t3[1] * p01 + t3[2] * p02 + t3[3] * p11 + t3[4] * p12 + t3[5] * p22;
    let d1_xy = t3[1] * p00 + t3[3] * p01 + t3[4] * p02 + t3[6] * p11 + t3[7] * p12 + t3[8] * p22;
    let d2_xy = t3[2] * p00 + t3[4] * p01 + t3[5] * p02 + t3[7] * p11 + t3[8] * p12 + t3[9] * p22;

    (
        HyperDual {
            value: f0,
            x: fx,
            y: fy,
            xy: fxy,
        },
        [
            HyperDual {
                value: g1[0],
                x: gx0,
                y: gy0,
                xy: d0_xy,
            },
            HyperDual {
                value: g1[1],
                x: gx1,
                y: gy1,
                xy: d1_xy,
            },
            HyperDual {
                value: g1[2],
                x: gx2,
                y: gy2,
                xy: d2_xy,
            },
        ],
    )
}

/// Upper-triangle index for `0 <= a <= b < 6` into a 21-element symmetric 6×6 array.
#[inline]
const fn h2_idx6(a: usize, b: usize) -> usize {
    debug_assert!(a <= b && b < 6);
    a * (11 - a) / 2 + b
}

/// Lift edge-length derivatives `(f0, f1[3], f2[6], f3[10])` wrt `(r0, r1, r2)`
/// into exact 6D Cartesian derivatives `(out_f0, out_g1[6], out_h2[21], out_t3[56])`
/// with respect to `x = (v0, v1) ∈ ℝ⁶` where `v2 = v1 - v0`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_atm_cartesian_0123(
    distances: [f64; 3],
    units: [[f64; 3]; 3],
    f0: f64,
    f1: [f64; 3],
    f2: [f64; 6],
    f3: [f64; 10],
    out_f0: &mut f64,
    out_g1: &mut [f64; 6],
    out_h2: &mut [f64; 21],
    out_t3: &mut [f64; 56],
) {
    let [r0, r1, r2] = distances;
    let [u0, u1, u2] = units;
    let v0 = [r0 * u0[0], r0 * u0[1], r0 * u0[2]];
    let v1 = [r1 * u1[0], r1 * u1[1], r1 * u1[2]];
    let v2 = [r2 * u2[0], r2 * u2[1], r2 * u2[2]];

    let ir0 = r0.recip();
    let ir1 = r1.recip();
    let ir2 = r2.recip();
    let ir0_2 = ir0 * ir0;
    let ir1_2 = ir1 * ir1;
    let ir2_2 = ir2 * ir2;

    // 1. Convert (f1, f2, f3) wrt (r0, r1, r2) -> (p1, p2, p3) wrt s_e = 0.5 * r_e^2.
    let p0 = ir0 * f1[0];
    let p1 = ir1 * f1[1];
    let p2 = ir2 * f1[2];

    let p00 = ir0_2 * (f2[0] - p0);
    let p01 = ir0 * ir1 * f2[1];
    let p02 = ir0 * ir2 * f2[2];
    let p11 = ir1_2 * (f2[3] - p1);
    let p12 = ir1 * ir2 * f2[4];
    let p22 = ir2_2 * (f2[5] - p2);

    let p000 = (ir0_2 * ir0) * (f3[0] - 3.0 * r0 * p00);
    let p001 = ir0_2 * (ir1 * f3[1] - p01);
    let p002 = ir0_2 * (ir2 * f3[2] - p02);
    let p011 = ir1_2 * (ir0 * f3[3] - p01);
    let p012 = ir0 * ir1 * ir2 * f3[4];
    let p022 = ir2_2 * (ir0 * f3[5] - p02);
    let p111 = (ir1_2 * ir1) * (f3[6] - 3.0 * r1 * p11);
    let p112 = ir1_2 * (ir2 * f3[7] - p12);
    let p122 = ir2_2 * (ir1 * f3[8] - p12);
    let p222 = (ir2_2 * ir2) * (f3[9] - 3.0 * r2 * p22);

    // 2. 0th and 1st partials wrt x = (v0, v1).
    *out_f0 += f0;
    for ax in 0..3 {
        out_g1[ax] += p0 * v0[ax] - p2 * v2[ax];
        out_g1[3 + ax] += p1 * v1[ax] + p2 * v2[ax];
    }

    // 3. Q[e][b] = sum_f p_{ef} J_{f, b}.
    let p2_rows = [[p00, p01, p02], [p01, p11, p12], [p02, p12, p22]];
    let mut q = [[0.0_f64; 6]; 3];
    for e in 0..3 {
        let [pe0, pe1, pe2] = p2_rows[e];
        for ax in 0..3 {
            q[e][ax] = pe0 * v0[ax] - pe2 * v2[ax];
            q[e][3 + ax] = pe1 * v1[ax] + pe2 * v2[ax];
        }
    }

    // 4. 2nd partials h2[21] (0 <= a <= b < 6).
    let c00 = p0 + p2;
    let c11 = p1 + p2;
    let c01 = -p2;
    let mut idx = 0usize;
    for a in 0..3 {
        let v0a = v0[a];
        let v2a = v2[a];
        for b in a..6 {
            let mut val = v0a * q[0][b] - v2a * q[2][b];
            if b == a {
                val += c00;
            } else if b == a + 3 {
                val += c01;
            }
            out_h2[idx] += val;
            idx += 1;
        }
    }
    for a in 3..6 {
        let ax = a - 3;
        let v1a = v1[ax];
        let v2a = v2[ax];
        for b in a..6 {
            let mut val = v1a * q[1][b] + v2a * q[2][b];
            if b == a {
                val += c11;
            }
            out_h2[idx] += val;
            idx += 1;
        }
    }

    // 5. 3rd partials t3[56] (0 <= a <= b <= c < 6).
    let p3_rows = [
        [p000, p001, p002], // 00
        [p001, p011, p012], // 01
        [p002, p012, p022], // 02
        [p011, p111, p112], // 11
        [p012, p112, p122], // 12
        [p022, p122, p222], // 22
    ];
    let mut r_mat = [[0.0_f64; 6]; 6];
    for ef in 0..6 {
        let [rg0, rg1, rg2] = p3_rows[ef];
        for ax in 0..3 {
            r_mat[ef][ax] = rg0 * v0[ax] - rg2 * v2[ax];
            r_mat[ef][3 + ax] = rg1 * v1[ax] + rg2 * v2[ax];
        }
    }

    const EF_IDX: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
    let mut s_mat = [[0.0_f64; 21]; 3];
    for e in 0..3 {
        let [i0, i1, i2] = EF_IDX[e];
        let r0_row = &r_mat[i0];
        let r1_row = &r_mat[i1];
        let r2_row = &r_mat[i2];
        let mut bc = 0usize;
        for b in 0..3 {
            let v0b = v0[b];
            let v2b = v2[b];
            for c in b..6 {
                s_mat[e][bc] = v0b * r0_row[c] - v2b * r2_row[c];
                bc += 1;
            }
        }
        for b in 3..6 {
            let bx = b - 3;
            let v1b = v1[bx];
            let v2b = v2[bx];
            for c in b..6 {
                s_mat[e][bc] = v1b * r1_row[c] + v2b * r2_row[c];
                bc += 1;
            }
        }
    }

    let mut m00 = [0.0_f64; 6];
    let mut m11 = [0.0_f64; 6];
    let mut m01 = [0.0_f64; 6];
    for c in 0..6 {
        m00[c] = q[0][c] + q[2][c];
        m11[c] = q[1][c] + q[2][c];
        m01[c] = -q[2][c];
    }

    let hq_term = |i: usize, j: usize, k: usize| -> f64 {
        let ai = if i < 3 { i } else { i - 3 };
        let aj = if j < 3 { j } else { j - 3 };
        if ai != aj {
            return 0.0;
        }
        match (i < 3, j < 3) {
            (true, true) => m00[k],
            (false, false) => m11[k],
            _ => m01[k],
        }
    };

    let mut t_idx = 0usize;
    for a in 0..3 {
        let v0a = v0[a];
        let v2a = v2[a];
        for b in a..6 {
            let bc_base = h2_idx6(b, b);
            for c in b..6 {
                let bc = bc_base + (c - b);
                out_t3[t_idx] += v0a * s_mat[0][bc] - v2a * s_mat[2][bc]
                    + hq_term(a, b, c)
                    + hq_term(a, c, b)
                    + hq_term(b, c, a);
                t_idx += 1;
            }
        }
    }
    for a in 3..6 {
        let ax = a - 3;
        let v1a = v1[ax];
        let v2a = v2[ax];
        for b in a..6 {
            let bc_base = h2_idx6(b, b);
            for c in b..6 {
                let bc = bc_base + (c - b);
                out_t3[t_idx] += v1a * s_mat[1][bc]
                    + v2a * s_mat[2][bc]
                    + hq_term(a, b, c)
                    + hq_term(a, c, b)
                    + hq_term(b, c, a);
                t_idx += 1;
            }
        }
    }
}

/// Contract a collapsed 6D Cartesian ATM jet `(f0, g1[6], h2[21], t3[56])` along
/// displacement tangents `du6 = [du_v0, du_v1]` and `dv6 = [dv_v0, dv_v1]`,
/// returning `(f_hd, grad_x_hd)`.
#[inline]
fn contract_atm_cartesian_0123(
    f0: f64,
    g1: &[f64; 6],
    h2: &[f64; 21],
    t3: &[f64; 56],
    du6: [f64; 6],
    dv6: [f64; 6],
) -> (HyperDual, [HyperDual; 6]) {
    let du_zero = du6[0] == 0.0
        && du6[1] == 0.0
        && du6[2] == 0.0
        && du6[3] == 0.0
        && du6[4] == 0.0
        && du6[5] == 0.0;
    let dv_zero = dv6[0] == 0.0
        && dv6[1] == 0.0
        && dv6[2] == 0.0
        && dv6[3] == 0.0
        && dv6[4] == 0.0
        && dv6[5] == 0.0;

    if du_zero && dv_zero {
        return (HyperDual::constant(f0), g1.map(HyperDual::constant));
    }

    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut gx = [0.0_f64; 6];
    let mut gy = [0.0_f64; 6];

    if !du_zero {
        for a in 0..6 {
            fx += g1[a] * du6[a];
        }
        let mut idx = 0usize;
        for a in 0..6 {
            gx[a] += h2[idx] * du6[a];
            idx += 1;
            for b in (a + 1)..6 {
                let h_ab = h2[idx];
                gx[a] += h_ab * du6[b];
                gx[b] += h_ab * du6[a];
                idx += 1;
            }
        }
    }

    if !dv_zero {
        for a in 0..6 {
            fy += g1[a] * dv6[a];
        }
        let mut idx = 0usize;
        for a in 0..6 {
            gy[a] += h2[idx] * dv6[a];
            idx += 1;
            for b in (a + 1)..6 {
                let h_ab = h2[idx];
                gy[a] += h_ab * dv6[b];
                gy[b] += h_ab * dv6[a];
                idx += 1;
            }
        }
    }

    if du_zero || dv_zero {
        return (
            HyperDual {
                value: f0,
                x: fx,
                y: fy,
                xy: 0.0,
            },
            std::array::from_fn(|a| HyperDual {
                value: g1[a],
                x: gx[a],
                y: gy[a],
                xy: 0.0,
            }),
        );
    }

    let fxy = gx[0] * dv6[0]
        + gx[1] * dv6[1]
        + gx[2] * dv6[2]
        + gx[3] * dv6[3]
        + gx[4] * dv6[4]
        + gx[5] * dv6[5];

    let mut p = [0.0_f64; 21];
    let mut idx = 0usize;
    for b in 0..6 {
        p[idx] = du6[b] * dv6[b];
        idx += 1;
        for c in (b + 1)..6 {
            p[idx] = du6[b] * dv6[c] + du6[c] * dv6[b];
            idx += 1;
        }
    }

    let mut gxy = [0.0_f64; 6];
    let mut t_idx = 0usize;
    for a in 0..6 {
        let aa = h2_idx6(a, a);
        gxy[a] += t3[t_idx] * p[aa];
        t_idx += 1;
        for c in (a + 1)..6 {
            let val = t3[t_idx];
            gxy[a] += val * p[h2_idx6(a, c)];
            gxy[c] += val * p[aa];
            t_idx += 1;
        }
        for b in (a + 1)..6 {
            let ab = h2_idx6(a, b);
            let bb = h2_idx6(b, b);
            let val = t3[t_idx];
            gxy[a] += val * p[bb];
            gxy[b] += val * p[ab];
            t_idx += 1;
            for c in (b + 1)..6 {
                let val = t3[t_idx];
                gxy[a] += val * p[h2_idx6(b, c)];
                gxy[b] += val * p[h2_idx6(a, c)];
                gxy[c] += val * p[ab];
                t_idx += 1;
            }
        }
    }

    (
        HyperDual {
            value: f0,
            x: fx,
            y: fy,
            xy: fxy,
        },
        std::array::from_fn(|a| HyperDual {
            value: g1[a],
            x: gx[a],
            y: gy[a],
            xy: gxy[a],
        }),
    )
}

/// Scatter `(c9_hd * grad_x_hd).xy` to atomic cubic-gradient buffer `grad_out`
/// using the `v0 = R_i - R_j - T_j`, `v1 = R_i - R_k - T_k`, `v2 = v1 - v0` convention.
#[inline]
fn scatter_atm_grad_xy(
    atoms: [usize; 3],
    grad_x_hd: [HyperDual; 6],
    c9_hd: HyperDual,
    grad_out: &mut [[f64; 3]],
) {
    let [ai, aj, ak] = atoms;
    if ai == aj && aj == ak {
        return;
    }
    if ai == aj {
        for ax in 0..3 {
            let dg = (grad_x_hd[3 + ax] * c9_hd).xy;
            grad_out[ai][ax] += dg;
            grad_out[ak][ax] -= dg;
        }
    } else if aj == ak {
        for ax in 0..3 {
            let dg = ((grad_x_hd[ax] + grad_x_hd[3 + ax]) * c9_hd).xy;
            grad_out[ai][ax] += dg;
            grad_out[aj][ax] -= dg;
        }
    } else if ai == ak {
        for ax in 0..3 {
            let dg = (grad_x_hd[ax] * c9_hd).xy;
            grad_out[ai][ax] += dg;
            grad_out[aj][ax] -= dg;
        }
    } else {
        for ax in 0..3 {
            let g0 = (grad_x_hd[ax] * c9_hd).xy;
            let g1 = (grad_x_hd[3 + ax] * c9_hd).xy;
            grad_out[ai][ax] += g0 + g1;
            grad_out[aj][ax] -= g0;
            grad_out[ak][ax] -= g1;
        }
    }
}

/// Pure FMA evaluation of a 3-variable scalar function and its 3 first partials
/// as `HyperDual`s along `(u, v)` from precomputed equilibrium `(val, d1, d2, d3)`.
///
/// `d3` stores the 10 symmetric 3rd partials `[000, 001, 002, 011, 012, 022, 111, 112, 122, 222]`.
#[inline]
fn eval_sym3_jet(
    val: f64,
    d1: [f64; 3],
    d2: [[f64; 3]; 3],
    d3: [f64; 10],
    arg: [HyperDual; 3],
) -> (HyperDual, [HyperDual; 3]) {
    let dx0 = arg[0].x;
    let dx1 = arg[1].x;
    let dx2 = arg[2].x;
    let dy0 = arg[0].y;
    let dy1 = arg[1].y;
    let dy2 = arg[2].y;
    let dxy0 = arg[0].xy;
    let dxy1 = arg[1].xy;
    let dxy2 = arg[2].xy;

    let gx0 = d2[0][0] * dx0 + d2[0][1] * dx1 + d2[0][2] * dx2;
    let gx1 = d2[1][0] * dx0 + d2[1][1] * dx1 + d2[1][2] * dx2;
    let gx2 = d2[2][0] * dx0 + d2[2][1] * dx1 + d2[2][2] * dx2;

    let gy0 = d2[0][0] * dy0 + d2[0][1] * dy1 + d2[0][2] * dy2;
    let gy1 = d2[1][0] * dy0 + d2[1][1] * dy1 + d2[1][2] * dy2;
    let gy2 = d2[2][0] * dy0 + d2[2][1] * dy1 + d2[2][2] * dy2;

    let f_hd = HyperDual {
        value: val,
        x: d1[0] * dx0 + d1[1] * dx1 + d1[2] * dx2,
        y: d1[0] * dy0 + d1[1] * dy1 + d1[2] * dy2,
        xy: d1[0] * dxy0 + d1[1] * dxy1 + d1[2] * dxy2 + gx0 * dy0 + gx1 * dy1 + gx2 * dy2,
    };

    let p00 = dx0 * dy0;
    let p01 = dx0 * dy1 + dx1 * dy0;
    let p02 = dx0 * dy2 + dx2 * dy0;
    let p11 = dx1 * dy1;
    let p12 = dx1 * dy2 + dx2 * dy1;
    let p22 = dx2 * dy2;

    let df0_xy = d2[0][0] * dxy0
        + d2[0][1] * dxy1
        + d2[0][2] * dxy2
        + d3[0] * p00
        + d3[1] * p01
        + d3[2] * p02
        + d3[3] * p11
        + d3[4] * p12
        + d3[5] * p22;
    let df1_xy = d2[1][0] * dxy0
        + d2[1][1] * dxy1
        + d2[1][2] * dxy2
        + d3[1] * p00
        + d3[3] * p01
        + d3[4] * p02
        + d3[6] * p11
        + d3[7] * p12
        + d3[8] * p22;
    let df2_xy = d2[2][0] * dxy0
        + d2[2][1] * dxy1
        + d2[2][2] * dxy2
        + d3[2] * p00
        + d3[4] * p01
        + d3[5] * p02
        + d3[7] * p11
        + d3[8] * p12
        + d3[9] * p22;

    let df_hd = [
        HyperDual {
            value: d1[0],
            x: gx0,
            y: gy0,
            xy: df0_xy,
        },
        HyperDual {
            value: d1[1],
            x: gx1,
            y: gy1,
            xy: df1_xy,
        },
        HyperDual {
            value: d1[2],
            x: gx2,
            y: gy2,
            xy: df2_xy,
        },
    ];
    (f_hd, df_hd)
}

/// Evaluate neutral `C6(c_a, c_b)` and its two first partials as `HyperDual`s at zero perturbation
/// offset `(da, db)` using precomputed equilibrium derivatives
/// `[v, c0, c1, c0c0, c0c1, c1c1, c0c0c0, c0c0c1, c0c1c1, c1c1c1]`.
#[inline]
fn eval_c6_neutral_3_hd(c: [f64; 10], da: HyperDual, db: HyperDual) -> [HyperDual; 3] {
    let val = HyperDual {
        value: c[0],
        x: c[1] * da.x + c[2] * db.x,
        y: c[1] * da.y + c[2] * db.y,
        xy: c[1] * da.xy
            + c[2] * db.xy
            + c[3] * da.x * da.y
            + c[4] * (da.x * db.y + db.x * da.y)
            + c[5] * db.x * db.y,
    };
    let dc0 = HyperDual {
        value: c[1],
        x: c[3] * da.x + c[4] * db.x,
        y: c[3] * da.y + c[4] * db.y,
        xy: c[3] * da.xy
            + c[4] * db.xy
            + c[6] * da.x * da.y
            + c[7] * (da.x * db.y + db.x * da.y)
            + c[8] * db.x * db.y,
    };
    let dc1 = HyperDual {
        value: c[2],
        x: c[4] * da.x + c[5] * db.x,
        y: c[4] * da.y + c[5] * db.y,
        xy: c[4] * da.xy
            + c[5] * db.xy
            + c[7] * da.x * da.y
            + c[8] * (da.x * db.y + db.x * da.y)
            + c[9] * db.x * db.y,
    };
    [val, dc0, dc1]
}

/// Collapse periodic images of radial edges (`pair_edges`, `d4_cn_edges`, or `eeq_cn_edges`)
/// into Γ-point 3D Cartesian Taylor jets keyed by canonical `(ai, aj)` (`ai >= aj`).
fn build_gamma_pair_jets(edges: &[RadialEdge], include_self: bool) -> Vec<GammaPairJet> {
    let mut jets: Vec<GammaPairJet> = Vec::new();
    for edge in edges {
        let ai = edge.i;
        let aj = edge.j;
        if ai == aj && !include_self {
            continue;
        }
        let jet = match jets.last_mut() {
            Some(last) if last.ai == ai && last.aj == aj => last,
            _ => {
                jets.push(GammaPairJet {
                    ai,
                    aj,
                    f0: 0.0,
                    g1: [0.0; 3],
                    h2: [0.0; 6],
                    t3: [0.0; 10],
                });
                jets.last_mut().expect("non-empty jets")
            }
        };
        if ai == aj {
            jet.f0 += edge.f0;
        } else {
            add_radial_edge_cartesian_0123(
                edge.unit,
                edge.distance.recip(),
                edge.f0,
                edge.f1,
                edge.f2,
                edge.f3,
                &mut jet.f0,
                &mut jet.g1,
                &mut jet.h2,
                &mut jet.t3,
            );
        }
    }
    jets
}

/// Collapse periodic images of ATM triples into Γ-point 6D Cartesian Taylor jets keyed by
/// canonical `atoms = [ai, aj, ak]` (`ai >= aj >= ak`). Parallelized across disjoint `atoms`
/// slices with zero HashMap or thread-merge overhead.
fn build_gamma_atm_jets(hess: &D4AnalyticalHessian) -> Vec<GammaAtmJet> {
    if hess.atm_triples.is_empty() {
        return Vec::new();
    }
    let nat = hess.nat;
    let nspec = hess.ref_count.len();
    let mref = hess.ref_count.iter().copied().max().unwrap_or(0);

    // 1. Precompute neutral `c6_0_3` (10 derivatives up to 3rd order) for all `j <= i`.
    let stride_sp = nat * mref;
    let block_stride = mref * mref;
    let mut s0 = vec![[0.0_f64; 4]; nspec * stride_sp];
    for izp in 0..nspec {
        let ni = hess.ref_count[izp];
        let sp_base = izp * stride_sp;
        for j in 0..nat {
            let jzp = hess.species[j];
            let nj = hess.ref_count[jzp];
            let block = &hess.ref_c6[(izp * nspec + jzp) * block_stride..][..block_stride];
            let jets_j = &hess.gw_jets[j];
            let dst_base = sp_base + j * mref;
            for iref in 0..ni {
                let row = &block[iref * mref..iref * mref + nj];
                let mut acc = [0.0_f64; 4];
                for jref in 0..nj {
                    let r = row[jref] * jets_j[jref].z0;
                    let g = jets_j[jref].g;
                    acc[0] += r * g[0];
                    acc[1] += r * g[1];
                    acc[2] += r * g[2];
                    acc[3] += r * g[3];
                }
                s0[dst_base + iref] = acc;
            }
        }
    }

    let n_tri = nat * (nat + 1) / 2;
    let mut c6_0_3 = vec![[0.0_f64; 10]; n_tri];
    for i in 0..nat {
        let izp = hess.species[i];
        let ni = hess.ref_count[izp];
        let jets_i = &hess.gw_jets[i];
        let sp_base = izp * stride_sp;
        for j in 0..=i {
            let pre_base = sp_base + j * mref;
            let mut c = [0.0_f64; 10];
            for iref in 0..ni {
                let zi = jets_i[iref].z0;
                let gi = jets_i[iref].g;
                let g0 = gi[0] * zi;
                let g1 = gi[1] * zi;
                let g2 = gi[2] * zi;
                let g3 = gi[3] * zi;
                let sj = s0[pre_base + iref];
                c[0] += g0 * sj[0];
                c[1] += g1 * sj[0];
                c[2] += g0 * sj[1];
                c[3] += g2 * sj[0];
                c[4] += g1 * sj[1];
                c[5] += g0 * sj[2];
                c[6] += g3 * sj[0];
                c[7] += g2 * sj[1];
                c[8] += g1 * sj[2];
                c[9] += g0 * sj[3];
            }
            c6_0_3[tri_index(i, j)] = c;
        }
    }

    let lookup_pair = |a: usize, b: usize| -> [f64; 10] {
        if a >= b {
            c6_0_3[tri_index(a, b)]
        } else {
            let c = c6_0_3[tri_index(b, a)];
            [c[0], c[2], c[1], c[5], c[4], c[3], c[9], c[8], c[7], c[6]]
        }
    };

    // Exact 3rd partials `c9_3` for one canonical `(ai, aj, ak)` using 4 `eval_pair` calls.
    let compute_c9_3 = |atoms: [usize; 3]| -> [f64; 10] {
        let [ai, aj, ak] = atoms;
        let cij = lookup_pair(ai, aj);
        let cik = lookup_pair(ai, ak);
        let cjk = lookup_pair(aj, ak);
        let prod_val = cij[0] * cik[0] * cjk[0];
        if prod_val == 0.0 || prod_val.abs() <= 1.0e-30 {
            return [0.0; 10];
        }
        let c6_sign = prod_val.signum();
        let eval_pair = |x: usize, y: usize| -> [HyperDual; 3] {
            let d0 = hd_partial(0.0, 0, x, y);
            let d1 = hd_partial(0.0, 1, x, y);
            let d2 = hd_partial(0.0, 2, x, y);
            let [a, a_0, a_1] = eval_c6_neutral_3_hd(cij, d0, d1);
            let [b, b_0, b_2] = eval_c6_neutral_3_hd(cik, d0, d2);
            let [c, c_1, c_2] = eval_c6_neutral_3_hd(cjk, d1, d2);
            let ab = a * b;
            let bc = b * c;
            let ac = a * c;
            let signed_prod = (ab * c) * c6_sign;
            let c9 = signed_prod.sqrt();
            if !hd_is_finite(c9) {
                return [HyperDual::constant(0.0); 3];
            }
            let inv_2c9 = (c9 * 2.0).recip() * c6_sign;
            [
                (a_0 * bc + b_0 * ac) * inv_2c9,
                (a_1 * bc + c_1 * ab) * inv_2c9,
                (b_2 * ac + c_2 * ab) * inv_2c9,
            ]
        };
        let d00 = eval_pair(0, 0);
        let d11 = eval_pair(1, 1);
        let d22 = eval_pair(2, 2);
        let d01 = eval_pair(0, 1);
        [
            d00[0].xy, // 000
            d00[1].xy, // 001
            d00[2].xy, // 002
            d11[0].xy, // 011
            d01[2].xy, // 012
            d22[0].xy, // 022
            d11[1].xy, // 111
            d11[2].xy, // 112
            d22[1].xy, // 122
            d22[2].xy, // 222
        ]
    };

    let collapse_slice = |slice: &[AtmTriple]| -> Vec<GammaAtmJet> {
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < slice.len() {
            let first = &slice[idx];
            let atoms = first.atoms;
            let mut end = idx + 1;
            while end < slice.len() && slice[end].atoms == atoms {
                end += 1;
            }
            if first.c9_val != 0.0 {
                let c9_3 = compute_c9_3(atoms);
                let mut f0 = 0.0;
                let mut g1 = [0.0_f64; 6];
                let mut h2 = [0.0_f64; 21];
                let mut t3 = [0.0_f64; 56];
                if atoms[0] == atoms[1] && atoms[1] == atoms[2] {
                    for triple in &slice[idx..end] {
                        f0 += triple.radial_val;
                    }
                } else {
                    for triple in &slice[idx..end] {
                        let (rf0, rf1, rf2, rf3) = atm_radial_switch_0123(
                            triple.distances,
                            triple.tau_v,
                            hess.damping_alp,
                            triple.scale,
                            hess.cutoff_disp3,
                            hess.cutoff_width_disp3,
                        );
                        add_atm_cartesian_0123(
                            triple.distances,
                            triple.units,
                            rf0,
                            rf1,
                            rf2,
                            rf3,
                            &mut f0,
                            &mut g1,
                            &mut h2,
                            &mut t3,
                        );
                    }
                }
                out.push(GammaAtmJet {
                    atoms,
                    c9_val: first.c9_val,
                    c9_1: first.c9_1,
                    c9_2: first.c9_2,
                    c9_3,
                    f0,
                    g1,
                    h2,
                    t3,
                });
            }
            idx = end;
        }
        out
    };

    // 2. Partition `atm_triples` at `atoms` boundaries so each thread owns disjoint canonical triples.
    let triples = hess.atm_triples.as_slice();
    let n_threads = ewald_worker_count(triples.len(), 256);
    if n_threads <= 1 {
        return collapse_slice(triples);
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
    let mut start = 0usize;
    for t in 1..n_threads {
        if start >= triples.len() {
            break;
        }
        let mut split = (t * triples.len()) / n_threads;
        if split <= start {
            split = start + 1;
        }
        while split < triples.len() && triples[split].atoms == triples[split - 1].atoms {
            split += 1;
        }
        ranges.push((start, split.min(triples.len())));
        start = split;
    }
    if start < triples.len() {
        ranges.push((start, triples.len()));
    }

    let chunks: Vec<Vec<GammaAtmJet>> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges
            .iter()
            .map(|&(lo, hi)| {
                let collapse_slice = &collapse_slice;
                s.spawn(move || collapse_slice(&triples[lo..hi]))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("gamma ATM jet worker thread panicked"))
            .collect()
    });
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut jets = Vec::with_capacity(total);
    for chunk in chunks {
        jets.extend(chunk);
    }
    jets
}

/// Precomputed SoA primal & per-unique-direction 1st-order C6 weight/pair tables.
/// Reused across all `(u, v)` pairs so the inner sweep loop computes ONLY the 5 scalar `.xy` entries.
struct C6TangentTables {
    mref: usize,
    stride_sp: usize,
    n_tri: usize,
    // Primal site weights `[nat * mref]` and precontracted `M * w0` `[nspec * nat * mref]`.
    w0: Vec<f64>,
    wc0: Vec<f64>,
    wq0: Vec<f64>,
    mw0: Vec<f64>,
    mwc0: Vec<f64>,
    mwq0: Vec<f64>,
    // Per-unique-direction 1st tangents `[n_unique * nat * mref]` and `[n_unique * nspec * nat * mref]`.
    w1: Vec<f64>,
    wc1: Vec<f64>,
    wq1: Vec<f64>,
    mw1: Vec<f64>,
    mwc1: Vec<f64>,
    mwq1: Vec<f64>,
    // Per-unique-direction pairwise C6 1st tangents `[n_unique * n_tri]` of `[c6, c0, q0, c1, q1]`.
    c6_1: Vec<[f64; 5]>,
}

impl C6TangentTables {
    fn build(
        gw_jets: &[Vec<WeightJets>],
        species: &[usize],
        ref_count: &[usize],
        ref_c6: &[f64],
        c6_pairs: &[C6PairDerivs],
        dc_d4_1: &[Vec<f64>],
        q1_mat: &DMatrix<f64>,
    ) -> Self {
        let nat = species.len();
        let nspec = ref_count.len();
        let mref = ref_count.iter().copied().max().unwrap_or(0);
        let n_unique = dc_d4_1.len();
        let site_len = nat * mref;
        let stride_sp = site_len;
        let pre_len = nspec * stride_sp;
        let n_tri = nat * (nat + 1) / 2;

        // 1. Primal site weights & precontracted reference products.
        let mut w0 = vec![0.0_f64; site_len];
        let mut wc0 = vec![0.0_f64; site_len];
        let mut wq0 = vec![0.0_f64; site_len];
        for i in 0..nat {
            let nref = ref_count[species[i]];
            let base = i * mref;
            let jets = &gw_jets[i];
            for iref in 0..nref {
                let jet = jets[iref];
                w0[base + iref] = jet.g[0] * jet.z[0];
                wc0[base + iref] = jet.g[1] * jet.z[0];
                wq0[base + iref] = jet.g[0] * jet.z[1];
            }
        }
        let mut mw0 = vec![0.0_f64; pre_len];
        let mut mwc0 = vec![0.0_f64; pre_len];
        let mut mwq0 = vec![0.0_f64; pre_len];
        precontract_scalar_weights(
            species, ref_count, ref_c6, mref, &w0, &wc0, &wq0, &mut mw0, &mut mwc0, &mut mwq0,
        );

        // 2. Per-unique-direction 1st tangents.
        let mut w1 = vec![0.0_f64; n_unique * site_len];
        let mut wc1 = vec![0.0_f64; n_unique * site_len];
        let mut wq1 = vec![0.0_f64; n_unique * site_len];
        let mut mw1 = vec![0.0_f64; n_unique * pre_len];
        let mut mwc1 = vec![0.0_f64; n_unique * pre_len];
        let mut mwq1 = vec![0.0_f64; n_unique * pre_len];
        let mut c6_1 = vec![[0.0_f64; 5]; n_unique * n_tri];

        for d in 0..n_unique {
            let s_off = d * site_len;
            let p_off = d * pre_len;
            let dc_d = &dc_d4_1[d];
            for i in 0..nat {
                let nref = ref_count[species[i]];
                let base = s_off + i * mref;
                let jets = &gw_jets[i];
                let dc = dc_d[i];
                let dq = q1_mat[(i, d)];
                for iref in 0..nref {
                    let jet = jets[iref];
                    let g_d = jet.g[1] * dc;
                    let gc_d = jet.g[2] * dc;
                    let z_d = jet.z[1] * dq;
                    let zq_d = jet.z[2] * dq;
                    w1[base + iref] = g_d * jet.z[0] + jet.g[0] * z_d;
                    wc1[base + iref] = gc_d * jet.z[0] + jet.g[1] * z_d;
                    wq1[base + iref] = g_d * jet.z[1] + jet.g[0] * zq_d;
                }
            }
            precontract_scalar_weights(
                species,
                ref_count,
                ref_c6,
                mref,
                &w1[s_off..s_off + site_len],
                &wc1[s_off..s_off + site_len],
                &wq1[s_off..s_off + site_len],
                &mut mw1[p_off..p_off + pre_len],
                &mut mwc1[p_off..p_off + pre_len],
                &mut mwq1[p_off..p_off + pre_len],
            );

            let c6_off = d * n_tri;
            for i in 0..nat {
                let dc0 = dc_d[i];
                let dq0 = q1_mat[(i, d)];
                let row = i * nat;
                for j in 0..=i {
                    let dc1 = dc_d[j];
                    let dq1 = q1_mat[(j, d)];
                    let c = c6_pairs[row + j];
                    c6_1[c6_off + tri_index(i, j)] = [
                        dc0 * c.c0 + dq0 * c.q0 + dc1 * c.c1 + dq1 * c.q1,
                        dc0 * c.c0c0 + dq0 * c.c0q0 + dc1 * c.c0c1 + dq1 * c.c0q1,
                        dc0 * c.c0q0 + dq0 * c.q0q0 + dc1 * c.q0c1 + dq1 * c.q0q1,
                        dc0 * c.c0c1 + dq0 * c.q0c1 + dc1 * c.c1c1 + dq1 * c.c1q1,
                        dc0 * c.c0q1 + dq0 * c.q0q1 + dc1 * c.c1q1 + dq1 * c.q1q1,
                    ];
                }
            }
        }

        Self {
            mref,
            stride_sp,
            n_tri,
            w0,
            wc0,
            wq0,
            mw0,
            mwc0,
            mwq0,
            w1,
            wc1,
            wq1,
            mw1,
            mwc1,
            mwq1,
            c6_1,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn precontract_scalar_weights(
    species: &[usize],
    ref_count: &[usize],
    ref_c6: &[f64],
    mref: usize,
    w: &[f64],
    wc: &[f64],
    wq: &[f64],
    mw: &mut [f64],
    mwc: &mut [f64],
    mwq: &mut [f64],
) {
    let nat = species.len();
    let nspec = ref_count.len();
    let stride_sp = nat * mref;
    let block_stride = mref * mref;
    for izp in 0..nspec {
        let ni = ref_count[izp];
        let sp_base = izp * stride_sp;
        for j in 0..nat {
            let jzp = species[j];
            let nj = ref_count[jzp];
            let block = &ref_c6[(izp * nspec + jzp) * block_stride..][..block_stride];
            let j_base = j * mref;
            let dst_base = sp_base + j_base;
            for iref in 0..ni {
                let row = &block[iref * mref..iref * mref + nj];
                let mut av = 0.0;
                let mut ac = 0.0;
                let mut aq = 0.0;
                for jref in 0..nj {
                    let r = row[jref];
                    av += r * w[j_base + jref];
                    ac += r * wc[j_base + jref];
                    aq += r * wq[j_base + jref];
                }
                mw[dst_base + iref] = av;
                mwc[dst_base + iref] = ac;
                mwq[dst_base + iref] = aq;
            }
        }
    }
}

/// Lightweight per-worker scratch for Phase-2 `(u, v_l)` dispersion sweeps.
struct SweepWorkspace {
    nat: usize,
    mref: usize,
    c_d4_hd: Vec<HyperDual>,
    mu_d4_hd: Vec<HyperDual>,
    mu_d4_xy: Vec<f64>,
    v_q_xy: Vec<f64>,
    // Scalar mixed-2nd site weights `[nat * mref]` and precontracted `M * w_uv` `[nspec * nat * mref]`.
    w_uv: Vec<f64>,
    wc_uv: Vec<f64>,
    wq_uv: Vec<f64>,
    mw_uv: Vec<f64>,
    mwc_uv: Vec<f64>,
    mwq_uv: Vec<f64>,
    // Triangular `[nat * (nat + 1) / 2]` mixed scalar `.xy` C6 entries `[c6, c0, q0, c1, q1]`.
    c6_xy: Vec<[f64; 5]>,
}

impl SweepWorkspace {
    fn new(nat: usize, nspec: usize, mref: usize) -> Self {
        let zero = HyperDual::constant(0.0);
        let site_len = nat * mref;
        let pre_len = nspec * site_len;
        let n_tri = nat * (nat + 1) / 2;
        Self {
            nat,
            mref,
            c_d4_hd: vec![zero; nat],
            mu_d4_hd: vec![zero; nat],
            mu_d4_xy: vec![0.0; nat],
            v_q_xy: vec![0.0; nat],
            w_uv: vec![0.0; site_len],
            wc_uv: vec![0.0; site_len],
            wq_uv: vec![0.0; site_len],
            mw_uv: vec![0.0; pre_len],
            mwc_uv: vec![0.0; pre_len],
            mwq_uv: vec![0.0; pre_len],
            c6_xy: vec![[0.0; 5]; n_tri],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_c6_xy(
        &mut self,
        gw_jets: &[Vec<WeightJets>],
        species: &[usize],
        ref_count: &[usize],
        ref_c6: &[f64],
        tangents: &C6TangentTables,
        u_id: usize,
        v_id: usize,
        dc_u: &[f64],
        dc_v: &[f64],
        dc_d4_uv_l: &[f64],
        q1_mat: &DMatrix<f64>,
        q_uv_mat: &DMatrix<f64>,
        l_col: usize,
    ) {
        let nat = self.nat;
        let mref = self.mref;
        let site_len = nat * mref;
        let pre_len = ref_count.len() * site_len;

        // 1. Scalar mixed-2nd site weights `w_uv, wc_uv, wq_uv`.
        for i in 0..nat {
            let nref = ref_count[species[i]];
            let base = i * mref;
            let jets = &gw_jets[i];
            let dcu = dc_u[i];
            let dcv = dc_v[i];
            let dcuv = dc_d4_uv_l[i];
            let dqu = q1_mat[(i, u_id)];
            let dqv = q1_mat[(i, v_id)];
            let dquv = q_uv_mat[(i, l_col)];
            let dc_prod = dcu * dcv;
            let dq_prod = dqu * dqv;

            for iref in 0..nref {
                let jet = jets[iref];
                let g0 = jet.g[0];
                let g1 = jet.g[1];
                let g2 = jet.g[2];
                let g3 = jet.g[3];
                let z0 = jet.z[0];
                let z1 = jet.z[1];
                let z2 = jet.z[2];
                let z3 = jet.z[3];

                let g_u = g1 * dcu;
                let g_v = g1 * dcv;
                let g_uv = g1 * dcuv + g2 * dc_prod;
                let gc_u = g2 * dcu;
                let gc_v = g2 * dcv;
                let gc_uv = g2 * dcuv + g3 * dc_prod;

                let z_u = z1 * dqu;
                let z_v = z1 * dqv;
                let z_uv = z1 * dquv + z2 * dq_prod;
                let zq_u = z2 * dqu;
                let zq_v = z2 * dqv;
                let zq_uv = z2 * dquv + z3 * dq_prod;

                self.w_uv[base + iref] = g_uv * z0 + g_u * z_v + g_v * z_u + g0 * z_uv;
                self.wc_uv[base + iref] = gc_uv * z0 + gc_u * z_v + gc_v * z_u + g1 * z_uv;
                self.wq_uv[base + iref] = g_uv * z1 + g_u * zq_v + g_v * zq_u + g0 * zq_uv;
            }
        }

        // 2. Scalar precontraction `M * w_uv`.
        precontract_scalar_weights(
            species,
            ref_count,
            ref_c6,
            mref,
            &self.w_uv,
            &self.wc_uv,
            &self.wq_uv,
            &mut self.mw_uv,
            &mut self.mwc_uv,
            &mut self.mwq_uv,
        );

        // 3. Bilinear 4-term scalar `.xy` contraction for `j <= i` using cached `w0/w1/Mw0/Mw1`.
        let wu = &tangents.w1[u_id * site_len..(u_id + 1) * site_len];
        let wcu = &tangents.wc1[u_id * site_len..(u_id + 1) * site_len];
        let wqu = &tangents.wq1[u_id * site_len..(u_id + 1) * site_len];
        let wv = &tangents.w1[v_id * site_len..(v_id + 1) * site_len];
        let wcv = &tangents.wc1[v_id * site_len..(v_id + 1) * site_len];
        let wqv = &tangents.wq1[v_id * site_len..(v_id + 1) * site_len];

        let mwu = &tangents.mw1[u_id * pre_len..(u_id + 1) * pre_len];
        let mwcu = &tangents.mwc1[u_id * pre_len..(u_id + 1) * pre_len];
        let mwqu = &tangents.mwq1[u_id * pre_len..(u_id + 1) * pre_len];
        let mwv = &tangents.mw1[v_id * pre_len..(v_id + 1) * pre_len];
        let mwcv = &tangents.mwc1[v_id * pre_len..(v_id + 1) * pre_len];
        let mwqv = &tangents.mwq1[v_id * pre_len..(v_id + 1) * pre_len];

        let stride_sp = tangents.stride_sp;
        for i in 0..nat {
            let izp = species[i];
            let ni = ref_count[izp];
            let i_base = i * mref;
            let sp_base = izp * stride_sp;
            for j in 0..=i {
                let p_base = sp_base + j * mref;
                let mut xy_val = 0.0;
                let mut xy_c0 = 0.0;
                let mut xy_q0 = 0.0;
                let mut xy_c1 = 0.0;
                let mut xy_q1 = 0.0;
                for iref in 0..ni {
                    let ii = i_base + iref;
                    let pp = p_base + iref;

                    let w0_i = tangents.w0[ii];
                    let wu_i = wu[ii];
                    let wv_i = wv[ii];
                    let wuv_i = self.w_uv[ii];

                    let mw0_j = tangents.mw0[pp];
                    let mwu_j = mwu[pp];
                    let mwv_j = mwv[pp];
                    let mwuv_j = self.mw_uv[pp];

                    xy_val += wuv_i * mw0_j + wu_i * mwv_j + wv_i * mwu_j + w0_i * mwuv_j;
                    xy_c0 += self.wc_uv[ii] * mw0_j
                        + wcu[ii] * mwv_j
                        + wcv[ii] * mwu_j
                        + tangents.wc0[ii] * mwuv_j;
                    xy_q0 += self.wq_uv[ii] * mw0_j
                        + wqu[ii] * mwv_j
                        + wqv[ii] * mwu_j
                        + tangents.wq0[ii] * mwuv_j;
                    xy_c1 += wuv_i * tangents.mwc0[pp]
                        + wu_i * mwcv[pp]
                        + wv_i * mwcu[pp]
                        + w0_i * self.mwc_uv[pp];
                    xy_q1 += wuv_i * tangents.mwq0[pp]
                        + wu_i * mwqv[pp]
                        + wv_i * mwqu[pp]
                        + w0_i * self.mwq_uv[pp];
                }
                self.c6_xy[tri_index(i, j)] = [xy_val, xy_c0, xy_q0, xy_c1, xy_q1];
            }
        }
    }
}

fn forward_cn_jets_first(
    jets: &[GammaPairJet],
    dirs: &[Vec<[f64; 3]>],
    nat: usize,
) -> Vec<Vec<f64>> {
    let ndirs = dirs.len();
    let mut out = vec![vec![0.0_f64; nat]; ndirs];
    for jet in jets {
        let i = jet.ai;
        let j = jet.aj;
        let g1 = jet.g1;
        for (d, dir) in dirs.iter().enumerate() {
            let dc = dot3(sub3(dir[i], dir[j]), g1);
            out[d][i] += dc;
            out[d][j] += dc;
        }
    }
    out
}

fn forward_cn_jets_mixed_shared_left(
    jets: &[GammaPairJet],
    u_dir: &[[f64; 3]],
    v_list: &[&[[f64; 3]]],
    nat: usize,
    out: &mut [f64],
) {
    let n_right = v_list.len();
    out[..n_right * nat].fill(0.0);
    for jet in jets {
        let i = jet.ai;
        let j = jet.aj;
        let du = sub3(u_dir[i], u_dir[j]);
        if is_zero3(du) {
            continue;
        }
        let h2 = jet.h2;
        let hu = [
            h2[0] * du[0] + h2[1] * du[1] + h2[2] * du[2],
            h2[1] * du[0] + h2[3] * du[1] + h2[4] * du[2],
            h2[2] * du[0] + h2[4] * du[1] + h2[5] * du[2],
        ];
        for (l, v_dir) in v_list.iter().enumerate() {
            let dv = sub3(v_dir[i], v_dir[j]);
            if is_zero3(dv) {
                continue;
            }
            let dc_uv = dot3(hu, dv);
            let base = l * nat;
            out[base + i] += dc_uv;
            out[base + j] += dc_uv;
        }
    }
}

fn backward_cn_jets_hd(
    jets: &[GammaPairJet],
    mu_hd: &[HyperDual],
    u_dir: &[[f64; 3]],
    v_dir: &[[f64; 3]],
    grad_out: &mut [[f64; 3]],
) {
    for jet in jets {
        let i = jet.ai;
        let j = jet.aj;
        let du = sub3(u_dir[i], u_dir[j]);
        let dv = sub3(v_dir[i], v_dir[j]);
        let mu_sum = mu_hd[i] + mu_hd[j];
        if is_zero3(du) && is_zero3(dv) {
            let mxy = mu_sum.xy;
            if mxy != 0.0 {
                grad_out[i][0] += mxy * jet.g1[0];
                grad_out[i][1] += mxy * jet.g1[1];
                grad_out[i][2] += mxy * jet.g1[2];
                grad_out[j][0] -= mxy * jet.g1[0];
                grad_out[j][1] -= mxy * jet.g1[1];
                grad_out[j][2] -= mxy * jet.g1[2];
            }
            continue;
        }
        let (_, df_dv_hd) = contract_pair_0123(jet.f0, jet.g1, jet.h2, jet.t3, du, dv);
        for axis in 0..3 {
            let dg = (mu_sum * df_dv_hd[axis]).xy;
            grad_out[i][axis] += dg;
            grad_out[j][axis] -= dg;
        }
    }
}

impl D4AnalyticalHessian {
    /// Evaluate exact analytical third-order directional derivatives
    /// `out[[s, 3*i + a]] = ∂_u (H(R) @ v)_{i,a}` in Hartree / Bohr³ for `s = 0..S`,
    /// where `left` and `right` have shape `(S, 3 * natoms)` in Bohr.
    pub fn cubic_products(
        &self,
        left: &Array2<f64>,
        right: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let nat = self.nat;
        let dof = 3 * nat;
        if left.ncols() != dof || right.ncols() != dof || left.nrows() != right.nrows() {
            return Err(format!(
                "DFT-D4 cubic_products expects left and right with identical shape (npairs, {dof}); got {:?} and {:?}",
                left.dim(),
                right.dim()
            ));
        }
        if left.iter().chain(right.iter()).any(|x| !x.is_finite()) {
            return Err("DFT-D4 cubic_products directions must be finite".into());
        }
        let npairs = left.nrows();
        if npairs == 0 {
            return Ok(Array2::zeros((0, dof)));
        }

        // 1. Deduplicate unique direction vectors (normalizing -0.0 -> +0.0, reusing one key buffer),
        //    deduplicate unordered pairs `{u, v}`, and group by whichever side has fewer unique dirs.
        let mut dir_map: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut unique_dirs: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut key_buf: Vec<u64> = Vec::with_capacity(dof);
        let mut intern_dir = |row: ndarray::ArrayView1<'_, f64>| -> usize {
            key_buf.clear();
            key_buf.extend(row.iter().map(|&x| {
                if x == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    x.to_bits()
                }
            }));
            if let Some(&id) = dir_map.get(&key_buf) {
                id
            } else {
                let id = unique_dirs.len();
                let mut vec3 = Vec::with_capacity(nat);
                for i in 0..nat {
                    vec3.push([row[3 * i], row[3 * i + 1], row[3 * i + 2]]);
                }
                dir_map.insert(key_buf.clone(), id);
                unique_dirs.push(vec3);
                id
            }
        };

        let mut pair_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut unique_pairs: Vec<(usize, usize)> = Vec::new();
        let mut pair_targets: Vec<Vec<usize>> = Vec::new();
        for s in 0..npairs {
            let uid = intern_dir(left.row(s));
            let vid = intern_dir(right.row(s));
            let canon = if uid <= vid { (uid, vid) } else { (vid, uid) };
            if let Some(&pidx) = pair_map.get(&canon) {
                pair_targets[pidx].push(s);
            } else {
                let pidx = unique_pairs.len();
                pair_map.insert(canon, pidx);
                unique_pairs.push((uid, vid));
                pair_targets.push(vec![s]);
            }
        }

        let n_unique = unique_dirs.len();
        let mut seen_left = vec![false; n_unique];
        let mut seen_right = vec![false; n_unique];
        let mut n_distinct_left = 0usize;
        let mut n_distinct_right = 0usize;
        for &(uid, vid) in &unique_pairs {
            if !std::mem::replace(&mut seen_left[uid], true) {
                n_distinct_left += 1;
            }
            if !std::mem::replace(&mut seen_right[vid], true) {
                n_distinct_right += 1;
            }
        }
        let group_by_left = n_distinct_left <= n_distinct_right;

        let mut group_index: HashMap<usize, usize> = HashMap::new();
        let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (pidx, &(uid, vid)) in unique_pairs.iter().enumerate() {
            let (shared, other) = if group_by_left {
                (uid, vid)
            } else {
                (vid, uid)
            };
            if let Some(&gidx) = group_index.get(&shared) {
                groups[gidx].1.push((pidx, other));
            } else {
                let gidx = groups.len();
                group_index.insert(shared, gidx);
                groups.push((shared, vec![(pidx, other)]));
            }
        }

        let q0 = self.eeq.charges();
        let z0 = &self.z0;

        // 2. Lazy-cache Γ-point collapsed Cartesian Taylor tables & psi3 (built ONCE per Hessian).
        let psi3_table: Option<&[[f64; 10]]> = if nat <= PSI3_CACHE_MAX_NAT {
            let table = if let Some(cached) = self.gamma_psi3.get() {
                cached.as_slice()
            } else {
                let built = build_coulomb_psi3_table(&self.eeq)?;
                let _ = self.gamma_psi3.set(built);
                self.gamma_psi3
                    .get()
                    .ok_or_else(|| "failed to initialize gamma_psi3 cache".to_string())?
                    .as_slice()
            };
            Some(table)
        } else {
            None
        };

        let d4_cn_jets = self
            .gamma_d4_cn_jets
            .get_or_init(|| build_gamma_pair_jets(&self.d4_cn_edges, false))
            .as_slice();
        let eeq_cn_jets = self
            .gamma_eeq_cn_jets
            .get_or_init(|| build_gamma_pair_jets(&self.eeq_cn_edges, false))
            .as_slice();
        let pair_jets = self
            .gamma_pair_jets
            .get_or_init(|| build_gamma_pair_jets(&self.pair_edges, true))
            .as_slice();
        let atm_jets = self
            .gamma_atm_jets
            .get_or_init(|| build_gamma_atm_jets(self))
            .as_slice();

        // 3. Phase 1: First-order CN, charge, dispersion potentials (`v_q_1`, `mu_d4_1`),
        //    EEQ adjoint, and SoA C6 tangents across all unique directions.
        let active_atoms: Vec<Vec<usize>> = unique_dirs
            .iter()
            .map(|dir| (0..nat).filter(|&i| !is_zero3(dir[i])).collect())
            .collect();

        let dc_d4_1 = forward_cn_jets_first(d4_cn_jets, &unique_dirs, nat);
        let dc_eeq_1 = forward_cn_jets_first(eeq_cn_jets, &unique_dirs, nat);

        let mut rhs_q1 = DMatrix::<f64>::zeros(nat, n_unique);
        let mut rhs_z1 = DMatrix::<f64>::zeros(nat, n_unique);
        for d in 0..n_unique {
            for i in 0..nat {
                rhs_q1[(i, d)] = self.eeq_db1[i] * dc_eeq_1[d][i];
            }
        }
        // Direct Coulomb 1st apply against cached `self.gamma_psi1` (ZERO Ewald calls):
        // sparse O(k*N) path for localized directions, lower-triangle O(N^2) path for dense ones.
        let mut dense_dirs: Vec<usize> = Vec::new();
        for d in 0..n_unique {
            if active_atoms[d].len() * 2 < nat {
                let dir = &unique_dirs[d];
                for &i in &active_atoms[d] {
                    let ui = dir[i];
                    let qi = q0[i];
                    let zi = z0[i];
                    let row = i * nat;
                    let mut sum_q = 0.0;
                    let mut sum_z = 0.0;
                    for j in 0..nat {
                        if j == i {
                            continue;
                        }
                        let g = self.gamma_psi1[row + j];
                        let s = g[0] * ui[0] + g[1] * ui[1] + g[2] * ui[2];
                        if s != 0.0 {
                            sum_q += s * q0[j];
                            sum_z += s * z0[j];
                            rhs_q1[(j, d)] += s * qi;
                            rhs_z1[(j, d)] += s * zi;
                        }
                    }
                    rhs_q1[(i, d)] += sum_q;
                    rhs_z1[(i, d)] += sum_z;
                }
            } else {
                dense_dirs.push(d);
            }
        }
        if !dense_dirs.is_empty() {
            for i in 0..nat {
                let row = i * nat;
                let qi = q0[i];
                let zi = z0[i];
                for b in 0..i {
                    let g = self.gamma_psi1[row + b];
                    let qb = q0[b];
                    let zb = z0[b];
                    for &d in &dense_dirs {
                        let dir = &unique_dirs[d];
                        let du = sub3(dir[b], dir[i]);
                        let s = g[0] * du[0] + g[1] * du[1] + g[2] * du[2];
                        if s != 0.0 {
                            rhs_q1[(i, d)] -= s * qb;
                            rhs_q1[(b, d)] -= s * qi;
                            rhs_z1[(i, d)] -= s * zb;
                            rhs_z1[(b, d)] -= s * zi;
                        }
                    }
                }
            }
        }
        let q1_mat = self.eeq.solve_zero_sum_batch(&rhs_q1).ok_or_else(|| {
            "DFT-D4 EEQ first-order batched charge tangent solve failed".to_string()
        })?;

        // First-order dispersion CN and charge potentials:
        //   `mu_d4_1[d][i] = ∂_d (∂E_disp / ∂cn_i)` and `v_q_1[d][i] = ∂_d (∂E_disp / ∂q_i)`.
        let mut mu_d4_1 = vec![vec![0.0_f64; nat]; n_unique];
        for jet in pair_jets {
            let i = jet.ai;
            let j = jet.aj;
            let c6 = self.c6_pairs[i * nat + j];
            let f0 = jet.f0;
            let g1 = jet.g1;
            for (d, dir) in unique_dirs.iter().enumerate() {
                let df0 = if i != j {
                    dot3(sub3(dir[i], dir[j]), g1)
                } else {
                    0.0
                };
                let dc0 = dc_d4_1[d][i];
                let dq0 = q1_mat[(i, d)];
                let dc1 = dc_d4_1[d][j];
                let dq1 = q1_mat[(j, d)];
                let d_dc0 = df0 * c6.c0
                    + (dc0 * c6.c0c0 + dq0 * c6.c0q0 + dc1 * c6.c0c1 + dq1 * c6.c0q1) * f0;
                let d_dc1 = df0 * c6.c1
                    + (dc0 * c6.c0c1 + dq0 * c6.q0c1 + dc1 * c6.c1c1 + dq1 * c6.c1q1) * f0;
                let d_dq0 = df0 * c6.q0
                    + (dc0 * c6.c0q0 + dq0 * c6.q0q0 + dc1 * c6.q0c1 + dq1 * c6.q0q1) * f0;
                let d_dq1 = df0 * c6.q1
                    + (dc0 * c6.c0q1 + dq0 * c6.q0q1 + dc1 * c6.c1q1 + dq1 * c6.q1q1) * f0;
                mu_d4_1[d][i] += d_dc0;
                mu_d4_1[d][j] += d_dc1;
                rhs_z1[(i, d)] += d_dq0;
                rhs_z1[(j, d)] += d_dq1;
            }
        }
        for jet in atm_jets {
            let [ai, aj, ak] = jet.atoms;
            let f0 = jet.f0;
            let g0 = [jet.g1[0], jet.g1[1], jet.g1[2]];
            let g1 = [jet.g1[3], jet.g1[4], jet.g1[5]];
            for (d, dir) in unique_dirs.iter().enumerate() {
                let df_rad = dot3(sub3(dir[ai], dir[aj]), g0) + dot3(sub3(dir[ai], dir[ak]), g1);
                let dc0 = dc_d4_1[d][ai];
                let dc1 = dc_d4_1[d][aj];
                let dc2 = dc_d4_1[d][ak];
                for s in 0..3 {
                    let d_c9_s = dc0 * jet.c9_2[s][0] + dc1 * jet.c9_2[s][1] + dc2 * jet.c9_2[s][2];
                    mu_d4_1[d][jet.atoms[s]] += df_rad * jet.c9_1[s] + d_c9_s * f0;
                }
            }
        }
        let z1_mat = self
            .eeq
            .solve_zero_sum_batch(&rhs_z1)
            .ok_or_else(|| "DFT-D4 EEQ first-order batched adjoint solve failed".to_string())?;

        // Precompute primal + per-unique-direction SoA C6 tangent tables ONCE.
        let c6_tangents = C6TangentTables::build(
            &self.gw_jets,
            &self.species,
            &self.ref_count,
            &self.ref_c6,
            &self.c6_pairs,
            &dc_d4_1,
            &q1_mat,
        );

        // 4. Phase 2: Shared-left batched evaluation across each group `(u, [(pidx, v_l)])`.
        let max_group_len = groups
            .iter()
            .map(|(_, items)| items.len())
            .max()
            .unwrap_or(0);
        let nspec = self.ref_count.len();
        let mut seq_ws = SweepWorkspace::new(nat, nspec, c6_tangents.mref);
        let mut dc_d4_uv = vec![0.0_f64; max_group_len * nat];
        let mut dc_eeq_uv = vec![0.0_f64; max_group_len * nat];
        let mut grad_group = vec![[0.0_f64; 3]; max_group_len * nat];
        let mut coulomb_z_uv = vec![0.0_f64; max_group_len * nat];
        let mut mu_eeq_hd = vec![HyperDual::constant(0.0); nat];
        let mut v_list: Vec<&[[f64; 3]]> = Vec::with_capacity(max_group_len);
        let mut rhs_q_uv_buf: Vec<f64> = Vec::with_capacity(max_group_len * nat);
        let mut rhs_z_uv_buf: Vec<f64> = Vec::with_capacity(max_group_len * nat);
        let mut g3_fallback_buf: Vec<Vec<[f64; 3]>> = if psi3_table.is_none() {
            vec![vec![[0.0; 3]; nat]; max_group_len]
        } else {
            Vec::new()
        };
        let mut out = Array2::<f64>::zeros((npairs, dof));

        for (u_id, items) in &groups {
            let u_id = *u_id;
            let u_dir = unique_dirs[u_id].as_slice();
            let n_right = items.len();
            v_list.clear();
            v_list.extend(items.iter().map(|&(_, vid)| unique_dirs[vid].as_slice()));

            // 4a. Mixed 2nd-order CN tangents on collapsed Γ-point CN jets.
            forward_cn_jets_mixed_shared_left(d4_cn_jets, u_dir, &v_list, nat, &mut dc_d4_uv);
            forward_cn_jets_mixed_shared_left(eeq_cn_jets, u_dir, &v_list, nat, &mut dc_eeq_uv);

            // 4b. Direct O(N^2) lower-triangle Coulomb 1st & 2nd applies against `gamma_psi1`/`gamma_psi2`.
            rhs_q_uv_buf.clear();
            rhs_q_uv_buf.resize(nat * n_right, 0.0);
            let mut rhs_q_uv = DMatrix::from_vec(nat, n_right, std::mem::take(&mut rhs_q_uv_buf));
            coulomb_z_uv[..nat * n_right].fill(0.0);
            for (l, &(_, vid)) in items.iter().enumerate() {
                let dc_eeq_uv_l = &dc_eeq_uv[l * nat..(l + 1) * nat];
                for i in 0..nat {
                    rhs_q_uv[(i, l)] = self.eeq_db2[i] * dc_eeq_1[u_id][i] * dc_eeq_1[vid][i]
                        + self.eeq_db1[i] * dc_eeq_uv_l[i];
                }
            }
            for i in 0..nat {
                let row = i * nat;
                let qi = q0[i];
                let zi = z0[i];
                let qu_i = q1_mat[(i, u_id)];
                let zu_i = z1_mat[(i, u_id)];
                for b in 0..i {
                    let g = self.gamma_psi1[row + b];
                    let h = self.gamma_psi2[row + b];
                    let qb = q0[b];
                    let zb = z0[b];
                    let qu_b = q1_mat[(b, u_id)];
                    let zu_b = z1_mat[(b, u_id)];
                    let du = sub3(u_dir[b], u_dir[i]);
                    let du_nonzero = !is_zero3(du);
                    let su = if du_nonzero {
                        g[0] * du[0] + g[1] * du[1] + g[2] * du[2]
                    } else {
                        0.0
                    };
                    let hu = if du_nonzero {
                        [
                            h[(0, 0)] * du[0] + h[(0, 1)] * du[1] + h[(0, 2)] * du[2],
                            h[(1, 0)] * du[0] + h[(1, 1)] * du[1] + h[(1, 2)] * du[2],
                            h[(2, 0)] * du[0] + h[(2, 1)] * du[1] + h[(2, 2)] * du[2],
                        ]
                    } else {
                        [0.0; 3]
                    };

                    for (l, &(_, vid)) in items.iter().enumerate() {
                        let v_dir = v_list[l];
                        let dv = sub3(v_dir[b], v_dir[i]);
                        let sv = g[0] * dv[0] + g[1] * dv[1] + g[2] * dv[2];
                        let z_col = l * nat;
                        if du_nonzero {
                            let s2 = hu[0] * dv[0] + hu[1] * dv[1] + hu[2] * dv[2];
                            rhs_q_uv[(i, l)] -= s2 * qb + su * q1_mat[(b, vid)] + sv * qu_b;
                            rhs_q_uv[(b, l)] -= s2 * qi + su * q1_mat[(i, vid)] + sv * qu_i;
                            coulomb_z_uv[z_col + i] += s2 * zb + su * z1_mat[(b, vid)] + sv * zu_b;
                            coulomb_z_uv[z_col + b] += s2 * zi + su * z1_mat[(i, vid)] + sv * zu_i;
                        } else if sv != 0.0 {
                            rhs_q_uv[(i, l)] -= sv * qu_b;
                            rhs_q_uv[(b, l)] -= sv * qu_i;
                            coulomb_z_uv[z_col + i] += sv * zu_b;
                            coulomb_z_uv[z_col + b] += sv * zu_i;
                        }
                    }
                }
            }
            let q_uv_mat = self.eeq.solve_zero_sum_batch(&rhs_q_uv).ok_or_else(|| {
                "DFT-D4 EEQ second-order batched charge tangent solve failed".to_string()
            })?;
            rhs_q_uv_buf = Vec::from(rhs_q_uv.data);

            // 4c. Dispersion 2-body + 3-body ATM (collapsed Γ-point jets, scalar `.xy` potentials)
            //     + backward D4 CN chain, parallelized across `l in 0..n_right`.
            grad_group[..n_right * nat].fill([0.0; 3]);
            rhs_z_uv_buf.clear();
            rhs_z_uv_buf.resize(nat * n_right, 0.0);
            let mut rhs_z_uv = DMatrix::from_vec(nat, n_right, std::mem::take(&mut rhs_z_uv_buf));
            let c6_u_slice =
                &c6_tangents.c6_1[u_id * c6_tangents.n_tri..(u_id + 1) * c6_tangents.n_tri];

            let run_sweep = |l: usize,
                             vid: usize,
                             ws: &mut SweepWorkspace,
                             dc_d4_uv_l: &[f64],
                             coulomb_z_uv_l: &[f64],
                             grad_l: &mut [[f64; 3]],
                             rhs_z_col: &mut [f64]| {
                let v_dir = v_list[l];
                for i in 0..nat {
                    ws.c_d4_hd[i] = HyperDual {
                        value: self.cn_d4[i],
                        x: dc_d4_1[u_id][i],
                        y: dc_d4_1[vid][i],
                        xy: dc_d4_uv_l[i],
                    };
                }
                ws.mu_d4_xy.fill(0.0);
                ws.v_q_xy.fill(0.0);

                // Compute ONLY the 5 scalar `.xy` C6 entries for this `(u, v_l)` pair!
                ws.compute_c6_xy(
                    &self.gw_jets,
                    &self.species,
                    &self.ref_count,
                    &self.ref_c6,
                    &c6_tangents,
                    u_id,
                    vid,
                    &dc_d4_1[u_id],
                    &dc_d4_1[vid],
                    dc_d4_uv_l,
                    &q1_mat,
                    &q_uv_mat,
                    l,
                );

                let c6_v_slice =
                    &c6_tangents.c6_1[vid * c6_tangents.n_tri..(vid + 1) * c6_tangents.n_tri];

                // Two-body dispersion on collapsed Γ-point pair jets (accumulating scalar `.xy`).
                for jet in pair_jets {
                    let i = jet.ai;
                    let j = jet.aj;
                    let tidx = tri_index(i, j);
                    let c0 = self.c6_pairs[i * nat + j];
                    let cu = c6_u_slice[tidx];
                    let cv = c6_v_slice[tidx];
                    let cxy = ws.c6_xy[tidx];

                    if i == j {
                        let f0 = jet.f0;
                        ws.mu_d4_xy[i] += (cxy[1] + cxy[3]) * f0;
                        ws.v_q_xy[i] += (cxy[2] + cxy[4]) * f0;
                        continue;
                    }

                    let du = sub3(u_dir[i], u_dir[j]);
                    let dv = sub3(v_dir[i], v_dir[j]);
                    if is_zero3(du) && is_zero3(dv) {
                        let c_xy = cxy[0];
                        if c_xy != 0.0 {
                            grad_l[i][0] += c_xy * jet.g1[0];
                            grad_l[i][1] += c_xy * jet.g1[1];
                            grad_l[i][2] += c_xy * jet.g1[2];
                            grad_l[j][0] -= c_xy * jet.g1[0];
                            grad_l[j][1] -= c_xy * jet.g1[1];
                            grad_l[j][2] -= c_xy * jet.g1[2];
                        }
                        let f0 = jet.f0;
                        ws.mu_d4_xy[i] += cxy[1] * f0;
                        ws.mu_d4_xy[j] += cxy[3] * f0;
                        ws.v_q_xy[i] += cxy[2] * f0;
                        ws.v_q_xy[j] += cxy[4] * f0;
                    } else {
                        let c6_hd = HyperDual {
                            value: c0.val,
                            x: cu[0],
                            y: cv[0],
                            xy: cxy[0],
                        };
                        let (f_hd, df_dv_hd) =
                            contract_pair_0123(jet.f0, jet.g1, jet.h2, jet.t3, du, dv);
                        for axis in 0..3 {
                            let dg = (c6_hd * df_dv_hd[axis]).xy;
                            grad_l[i][axis] += dg;
                            grad_l[j][axis] -= dg;
                        }
                        ws.mu_d4_xy[i] +=
                            f_hd.value * cxy[1] + f_hd.x * cv[1] + f_hd.y * cu[1] + f_hd.xy * c0.c0;
                        ws.mu_d4_xy[j] +=
                            f_hd.value * cxy[3] + f_hd.x * cv[3] + f_hd.y * cu[3] + f_hd.xy * c0.c1;
                        ws.v_q_xy[i] +=
                            f_hd.value * cxy[2] + f_hd.x * cv[2] + f_hd.y * cu[2] + f_hd.xy * c0.q0;
                        ws.v_q_xy[j] +=
                            f_hd.value * cxy[4] + f_hd.x * cv[4] + f_hd.y * cu[4] + f_hd.xy * c0.q1;
                    }
                }

                // Three-body ATM on collapsed Γ-point 6D Cartesian jets.
                // Skip guards are 100% mathematically exact because Phase 2 only accumulates `.xy`
                // while primal `mu_d4` and 1st tangents `mu_d4_1` come from `self.mu_d4` & Phase 1!
                for jet in atm_jets {
                    let [ai, aj, ak] = jet.atoms;
                    let c0 = ws.c_d4_hd[ai];
                    let c1 = ws.c_d4_hd[aj];
                    let c2 = ws.c_d4_hd[ak];
                    let u_same = u_dir[ai] == u_dir[aj] && u_dir[ai] == u_dir[ak];
                    let v_same = v_dir[ai] == v_dir[aj] && v_dir[ai] == v_dir[ak];

                    if u_same
                        && c0.x == 0.0
                        && c1.x == 0.0
                        && c2.x == 0.0
                        && c0.xy == 0.0
                        && c1.xy == 0.0
                        && c2.xy == 0.0
                    {
                        continue;
                    }
                    if v_same
                        && c0.y == 0.0
                        && c1.y == 0.0
                        && c2.y == 0.0
                        && c0.xy == 0.0
                        && c1.xy == 0.0
                        && c2.xy == 0.0
                    {
                        continue;
                    }

                    let (c9_hd, c9_c) =
                        eval_sym3_jet(jet.c9_val, jet.c9_1, jet.c9_2, jet.c9_3, [c0, c1, c2]);

                    if u_same && v_same {
                        let c9_xy = c9_hd.xy;
                        if c9_xy != 0.0 {
                            scatter_atm_grad_xy(
                                jet.atoms,
                                jet.g1.map(HyperDual::constant),
                                HyperDual {
                                    value: 0.0,
                                    x: 0.0,
                                    y: 0.0,
                                    xy: c9_xy,
                                },
                                grad_l,
                            );
                        }
                        let f0 = jet.f0;
                        ws.mu_d4_xy[ai] += c9_c[0].xy * f0;
                        ws.mu_d4_xy[aj] += c9_c[1].xy * f0;
                        ws.mu_d4_xy[ak] += c9_c[2].xy * f0;
                    } else {
                        let du0 = sub3(u_dir[ai], u_dir[aj]);
                        let du1 = sub3(u_dir[ai], u_dir[ak]);
                        let dv0 = sub3(v_dir[ai], v_dir[aj]);
                        let dv1 = sub3(v_dir[ai], v_dir[ak]);
                        let du6 = [du0[0], du0[1], du0[2], du1[0], du1[1], du1[2]];
                        let dv6 = [dv0[0], dv0[1], dv0[2], dv1[0], dv1[1], dv1[2]];
                        let (f_rad, grad_x_hd) = contract_atm_cartesian_0123(
                            jet.f0, &jet.g1, &jet.h2, &jet.t3, du6, dv6,
                        );
                        scatter_atm_grad_xy(jet.atoms, grad_x_hd, c9_hd, grad_l);
                        ws.mu_d4_xy[ai] += (f_rad * c9_c[0]).xy;
                        ws.mu_d4_xy[aj] += (f_rad * c9_c[1]).xy;
                        ws.mu_d4_xy[ak] += (f_rad * c9_c[2]).xy;
                    }
                }

                // Assemble full `mu_d4_hd` from primal `self.mu_d4`, Phase-1 `mu_d4_1`, and Phase-2 `mu_d4_xy`.
                for i in 0..nat {
                    ws.mu_d4_hd[i] = HyperDual {
                        value: self.mu_d4[i],
                        x: mu_d4_1[u_id][i],
                        y: mu_d4_1[vid][i],
                        xy: ws.mu_d4_xy[i],
                    };
                }

                // Backward D4 CN chain + radial curvature on collapsed CN jets.
                backward_cn_jets_hd(d4_cn_jets, &ws.mu_d4_hd, u_dir, v_dir, grad_l);

                // Assemble RHS column for mixed 2nd-order EEQ adjoint z_uv.
                for i in 0..nat {
                    rhs_z_col[i] = ws.v_q_xy[i] - coulomb_z_uv_l[i];
                }
            };

            let sweep_work = n_right * (pair_jets.len() + atm_jets.len() * 4 + nat * nat);
            let n_sweep_threads = if n_right >= 2 && sweep_work >= 4096 {
                ewald_worker_count(n_right, 2).min(n_right)
            } else {
                1
            };

            if n_sweep_threads <= 1 {
                let rhs_z_slice = rhs_z_uv.as_mut_slice();
                for (l, &(_, vid)) in items.iter().enumerate() {
                    let base = l * nat;
                    run_sweep(
                        l,
                        vid,
                        &mut seq_ws,
                        &dc_d4_uv[base..base + nat],
                        &coulomb_z_uv[base..base + nat],
                        &mut grad_group[base..base + nat],
                        &mut rhs_z_slice[base..base + nat],
                    );
                }
            } else {
                let chunk_l = n_right.div_ceil(n_sweep_threads);
                let chunk_elems = chunk_l * nat;
                let rhs_z_slice = rhs_z_uv.as_mut_slice();
                let grad_active = &mut grad_group[..n_right * nat];
                let dc_d4_active = &dc_d4_uv[..n_right * nat];
                let coulomb_z_active = &coulomb_z_uv[..n_right * nat];
                std::thread::scope(|s| {
                    for (chunk_idx, ((items_chunk, grad_chunk), rhs_chunk)) in items
                        .chunks(chunk_l)
                        .zip(grad_active.chunks_mut(chunk_elems))
                        .zip(rhs_z_slice.chunks_mut(chunk_elems))
                        .enumerate()
                    {
                        let l_start = chunk_idx * chunk_l;
                        let dc_chunk =
                            &dc_d4_active[l_start * nat..(l_start + items_chunk.len()) * nat];
                        let cz_chunk =
                            &coulomb_z_active[l_start * nat..(l_start + items_chunk.len()) * nat];
                        let run_sweep = &run_sweep;
                        let mref = c6_tangents.mref;
                        s.spawn(move || {
                            let mut ws = SweepWorkspace::new(nat, nspec, mref);
                            for (local_l, &(_, vid)) in items_chunk.iter().enumerate() {
                                let off = local_l * nat;
                                run_sweep(
                                    l_start + local_l,
                                    vid,
                                    &mut ws,
                                    &dc_chunk[off..off + nat],
                                    &cz_chunk[off..off + nat],
                                    &mut grad_chunk[off..off + nat],
                                    &mut rhs_chunk[off..off + nat],
                                );
                            }
                        });
                    }
                });
            }

            // 4d. Mixed 2nd-order EEQ adjoint solve z_uv.
            let z_uv_mat = self.eeq.solve_zero_sum_batch(&rhs_z_uv).ok_or_else(|| {
                "DFT-D4 EEQ second-order batched adjoint solve failed".to_string()
            })?;
            rhs_z_uv_buf = Vec::from(rhs_z_uv.data);

            // 4e. Backward EEQ CN chain + smooth-cap 3rd derivative + radial curvature.
            for (l, &(_, vid)) in items.iter().enumerate() {
                let v_dir = v_list[l];
                let dc_eeq_uv_l = &dc_eeq_uv[l * nat..(l + 1) * nat];
                for i in 0..nat {
                    let c_eeq_hd = HyperDual {
                        value: self.cn_eeq_raw[i],
                        x: dc_eeq_1[u_id][i],
                        y: dc_eeq_1[vid][i],
                        xy: dc_eeq_uv_l[i],
                    };
                    let db1_hd =
                        c_eeq_hd.compose(self.eeq_db1[i], self.eeq_db2[i], self.eeq_db3[i]);
                    let z_hd = HyperDual {
                        value: z0[i],
                        x: z1_mat[(i, u_id)],
                        y: z1_mat[(i, vid)],
                        xy: z_uv_mat[(i, l)],
                    };
                    mu_eeq_hd[i] = z_hd * db1_hd;
                }
                let grad_l = &mut grad_group[l * nat..(l + 1) * nat];
                backward_cn_jets_hd(eeq_cn_jets, &mu_eeq_hd, u_dir, v_dir, grad_l);
            }

            // 4f. FUSED 9-term EEQ Coulomb gradient Leibniz contraction (parallelized across `l`).
            let run_coulomb_leibniz =
                |l_start: usize, items_chunk: &[(usize, usize)], grad_chunk: &mut [[f64; 3]]| {
                    for i in 0..nat {
                        let row = i * nat;
                        let qi = q0[i];
                        let zi = z0[i];
                        let qu_i = q1_mat[(i, u_id)];
                        let zu_i = z1_mat[(i, u_id)];
                        for j in (i + 1)..nat {
                            let g = self.gamma_psi1[row + j];
                            let k = self.gamma_psi2[row + j];
                            let qj = q0[j];
                            let zj = z0[j];
                            let qu_j = q1_mat[(j, u_id)];
                            let zu_j = z1_mat[(j, u_id)];

                            let w0 = zi * qj + qi * zj;
                            let w_u = zu_i * qj + qi * zu_j + zi * qu_j + qu_i * zj;
                            let du = sub3(u_dir[j], u_dir[i]);
                            let du_nonzero = !is_zero3(du);

                            let k_du = if du_nonzero {
                                [
                                    k[(0, 0)] * du[0] + k[(0, 1)] * du[1] + k[(0, 2)] * du[2],
                                    k[(1, 0)] * du[0] + k[(1, 1)] * du[1] + k[(1, 2)] * du[2],
                                    k[(2, 0)] * du[0] + k[(2, 1)] * du[1] + k[(2, 2)] * du[2],
                                ]
                            } else {
                                [0.0; 3]
                            };

                            // Fused symmetric 3x3 matrix B_u = w_u * K_{ij} + w0 * T_{ij}[Δu, ·].
                            let mut b_xx = w_u * k[(0, 0)];
                            let mut b_xy = w_u * k[(0, 1)];
                            let mut b_xz = w_u * k[(0, 2)];
                            let mut b_yy = w_u * k[(1, 1)];
                            let mut b_yz = w_u * k[(1, 2)];
                            let mut b_zz = w_u * k[(2, 2)];

                            if du_nonzero {
                                if let Some(psi3) = psi3_table {
                                    let t = psi3[coulomb_psi3_pair_index(nat, i, j)];
                                    let a0 = du[0];
                                    let a1 = du[1];
                                    let a2 = du[2];
                                    b_xx += w0 * (t[0] * a0 + t[1] * a1 + t[2] * a2);
                                    b_xy += w0 * (t[1] * a0 + t[3] * a1 + t[4] * a2);
                                    b_xz += w0 * (t[2] * a0 + t[4] * a1 + t[5] * a2);
                                    b_yy += w0 * (t[3] * a0 + t[6] * a1 + t[7] * a2);
                                    b_yz += w0 * (t[4] * a0 + t[7] * a1 + t[8] * a2);
                                    b_zz += w0 * (t[5] * a0 + t[8] * a1 + t[9] * a2);
                                }
                            }

                            for (local_l, &(_, vid)) in items_chunk.iter().enumerate() {
                                let l = l_start + local_l;
                                let qv_i = q1_mat[(i, vid)];
                                let qv_j = q1_mat[(j, vid)];
                                let zv_i = z1_mat[(i, vid)];
                                let zv_j = z1_mat[(j, vid)];

                                let w_uv = (z_uv_mat[(i, l)] * qj + qi * z_uv_mat[(j, l)])
                                    + (zu_i * qv_j + qv_i * zu_j)
                                    + (zv_i * qu_j + qu_i * zv_j)
                                    + (zi * q_uv_mat[(j, l)] + q_uv_mat[(i, l)] * zj);

                                let mut fx = w_uv * g[0];
                                let mut fy = w_uv * g[1];
                                let mut fz = w_uv * g[2];

                                if du_nonzero {
                                    let w_v = zv_i * qj + qi * zv_j + zi * qv_j + qv_i * zj;
                                    fx += w_v * k_du[0];
                                    fy += w_v * k_du[1];
                                    fz += w_v * k_du[2];
                                }

                                let v_dir = v_list[l];
                                let dv = sub3(v_dir[j], v_dir[i]);
                                if !is_zero3(dv) {
                                    fx += b_xx * dv[0] + b_xy * dv[1] + b_xz * dv[2];
                                    fy += b_xy * dv[0] + b_yy * dv[1] + b_yz * dv[2];
                                    fz += b_xz * dv[0] + b_yz * dv[1] + b_zz * dv[2];
                                }

                                let base = local_l * nat;
                                grad_chunk[base + i][0] += fx;
                                grad_chunk[base + i][1] += fy;
                                grad_chunk[base + i][2] += fz;
                                grad_chunk[base + j][0] -= fx;
                                grad_chunk[base + j][1] -= fy;
                                grad_chunk[base + j][2] -= fz;
                            }
                        }
                    }
                };

            let n_coul_threads = if n_right >= 2 && nat >= 24 {
                ewald_worker_count(n_right, 2).min(n_right)
            } else {
                1
            };
            if n_coul_threads <= 1 {
                run_coulomb_leibniz(0, items, &mut grad_group[..n_right * nat]);
            } else {
                let chunk_l = n_right.div_ceil(n_coul_threads);
                let chunk_elems = chunk_l * nat;
                let grad_active = &mut grad_group[..n_right * nat];
                std::thread::scope(|s| {
                    for (chunk_idx, (items_chunk, grad_chunk)) in items
                        .chunks(chunk_l)
                        .zip(grad_active.chunks_mut(chunk_elems))
                        .enumerate()
                    {
                        let l_start = chunk_idx * chunk_l;
                        let run_coulomb_leibniz = &run_coulomb_leibniz;
                        s.spawn(move || {
                            run_coulomb_leibniz(l_start, items_chunk, grad_chunk);
                        });
                    }
                });
            }

            // Large-system fallback (`nat > PSI3_CACHE_MAX_NAT`): stream 3rd-order Coulomb directly.
            if psi3_table.is_none() {
                let g3_slice = &mut g3_fallback_buf[..n_right];
                for buf in g3_slice.iter_mut() {
                    buf.fill([0.0; 3]);
                }
                coulomb_grad3_shared_left_shared_zq(&self.eeq, u_dir, &v_list, z0, q0, g3_slice)?;
                for (l, g3_l) in g3_slice.iter().enumerate() {
                    let base = l * nat;
                    for i in 0..nat {
                        grad_group[base + i][0] -= g3_l[i][0];
                        grad_group[base + i][1] -= g3_l[i][1];
                        grad_group[base + i][2] -= g3_l[i][2];
                    }
                }
            }

            // 4g. Scatter final total third-order directional derivatives to all matching output rows.
            for (l, &(pidx, _)) in items.iter().enumerate() {
                let src = &grad_group[l * nat..(l + 1) * nat];
                for &s in &pair_targets[pidx] {
                    for i in 0..nat {
                        out[[s, 3 * i]] = src[i][0];
                        out[[s, 3 * i + 1]] = src[i][1];
                        out[[s, 3 * i + 2]] = src[i][2];
                    }
                }
            }
        }

        if out.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite DFT-D4 analytical third-order response".into());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d4::damping::RationalDampingParameters;
    use crate::d4::dispersion::RealspaceCutoff;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};

    fn pbe_damping(atm: bool) -> RationalDampingParameters {
        let mut d = RationalDampingParameters::new(1.0, 0.95948085, 1.0, 0.38574991, 4.80688534);
        if !atm {
            d.s9 = 0.0;
        }
        d
    }

    fn make_dir(dof: usize, seed: f64) -> Vec<f64> {
        let mut v = vec![0.0_f64; dof];
        for (k, slot) in v.iter_mut().enumerate() {
            let x = (k as f64 + 1.0) * seed;
            *slot = x.sin() + 0.37 * (1.7 * x + 0.5).cos();
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for slot in &mut v {
            *slot /= norm;
        }
        v
    }

    fn fd_cubic_from_hvp(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        widths: [f64; 2],
        u: &[f64],
        v: &[f64],
        step: f64,
    ) -> Vec<f64> {
        let nat = structure.natoms;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        for i in 0..nat {
            for a in 0..3 {
                plus.positions[i][a] += step * u[3 * i + a];
                minus.positions[i][a] -= step * u[3 * i + a];
            }
        }
        let v_mat = Array2::from_shape_vec((nat, 3), v.to_vec()).unwrap();
        let hp = D4AnalyticalHessian::new(&plus, damping, cutoff, widths)
            .unwrap()
            .hessian_vector(&v_mat)
            .unwrap();
        let hm = D4AnalyticalHessian::new(&minus, damping, cutoff, widths)
            .unwrap()
            .hessian_vector(&v_mat)
            .unwrap();
        let mut out = vec![0.0_f64; 3 * nat];
        for i in 0..nat {
            for a in 0..3 {
                out[3 * i + a] = (hp[[i, a]] - hm[[i, a]]) / (2.0 * step);
            }
        }
        out
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn verify_cubic_suite(
        label: &str,
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        widths: [f64; 2],
        fd_tol: f64,
    ) {
        let nat = structure.natoms;
        let dof = 3 * nat;
        let eval = D4AnalyticalHessian::new(structure, damping, cutoff, widths).unwrap();

        let u = make_dir(dof, 0.73);
        let v = make_dir(dof, 1.29);
        let w = make_dir(dof, 2.11);

        // Shared-left batch with multiple right directions and swapped pair (tests unordered dedup).
        let mut left = Array2::<f64>::zeros((5, dof));
        let mut right = Array2::<f64>::zeros((5, dof));
        for k in 0..dof {
            left[[0, k]] = u[k];
            right[[0, k]] = v[k];
            left[[1, k]] = u[k];
            right[[1, k]] = w[k];
            left[[2, k]] = v[k];
            right[[2, k]] = u[k];
            left[[3, k]] = v[k];
            right[[3, k]] = w[k];
            left[[4, k]] = w[k];
            right[[4, k]] = u[k];
        }
        let batch = eval.cubic_products(&left, &right).unwrap();
        let uv: Vec<f64> = batch.row(0).to_vec();
        let uw: Vec<f64> = batch.row(1).to_vec();
        let vu_batch: Vec<f64> = batch.row(2).to_vec();
        let vw: Vec<f64> = batch.row(3).to_vec();
        let wu: Vec<f64> = batch.row(4).to_vec();

        // Single-pair parity + independent (v, u) call (verifies true mathematical symmetry, not dedup).
        let single_u = Array2::from_shape_vec((1, dof), u.clone()).unwrap();
        let single_v = Array2::from_shape_vec((1, dof), v.clone()).unwrap();
        let uv_single = eval.cubic_products(&single_u, &single_v).unwrap();
        let vu_single = eval.cubic_products(&single_v, &single_u).unwrap();
        let single_err = max_abs_diff(&uv, &uv_single.row(0).to_vec());
        let dedup_err = max_abs_diff(&uv, &vu_batch);
        assert!(
            single_err < 1.0e-14 && dedup_err == 0.0,
            "{label}: batch vs single mismatch={single_err:.3e}, dedup={dedup_err:.3e}"
        );

        // Exact permutation symmetry: Φ^(3)[u, v, :] == Φ^(3)[v, u, :].
        let sym_err = max_abs_diff(&uv, &vu_single.row(0).to_vec());
        assert!(
            sym_err < 1.0e-13,
            "{label}: (u, v) vs (v, u) symmetry error = {sym_err:.3e}"
        );

        // Also test right-shared grouping (n_distinct_right < n_distinct_left).
        let mut r_left = Array2::<f64>::zeros((3, dof));
        let mut r_right = Array2::<f64>::zeros((3, dof));
        for k in 0..dof {
            r_left[[0, k]] = u[k];
            r_right[[0, k]] = w[k];
            r_left[[1, k]] = v[k];
            r_right[[1, k]] = w[k];
            r_left[[2, k]] = w[k];
            r_right[[2, k]] = w[k];
        }
        let r_batch = eval.cubic_products(&r_left, &r_right).unwrap();
        assert!(max_abs_diff(&uw, &r_batch.row(0).to_vec()) < 1.0e-13);
        assert!(max_abs_diff(&vw, &r_batch.row(1).to_vec()) < 1.0e-13);

        // Full 3-index permutation symmetry: w·Φ[u,v] == u·Φ[v,w] == v·Φ[w,u] == v·Φ[u,w].
        let t_uvw = dot_slice(&w, &uv);
        let t_vwu = dot_slice(&u, &vw);
        let t_wuv = dot_slice(&v, &wu);
        let t_uwv = dot_slice(&v, &uw);
        let sym3_err = (t_uvw - t_vwu)
            .abs()
            .max((t_uvw - t_wuv).abs())
            .max((t_uvw - t_uwv).abs());
        assert!(
            sym3_err < 1.0e-13,
            "{label}: 3-index symmetry mismatch={sym3_err:.3e}"
        );

        // Acoustic Sum Rule (ASR): rigid translations annihilate cubic products and output sums to 0.
        let mut trans = vec![0.0_f64; dof];
        for i in 0..nat {
            trans[3 * i] = 0.5;
            trans[3 * i + 1] = -0.3;
            trans[3 * i + 2] = 0.8;
        }
        let mut asr_l = Array2::<f64>::zeros((2, dof));
        let mut asr_r = Array2::<f64>::zeros((2, dof));
        for k in 0..dof {
            asr_l[[0, k]] = trans[k];
            asr_r[[0, k]] = v[k];
            asr_l[[1, k]] = u[k];
            asr_r[[1, k]] = trans[k];
        }
        let asr_out = eval.cubic_products(&asr_l, &asr_r).unwrap();
        let asr_left_err = asr_out
            .row(0)
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let asr_right_err = asr_out
            .row(1)
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            asr_left_err < 1.0e-12 && asr_right_err < 1.0e-12,
            "{label}: ASR translation error left={asr_left_err:.3e}, right={asr_right_err:.3e}"
        );
        let mut asr_sum_err = 0.0_f64;
        for axis in 0..3 {
            let sum: f64 = (0..nat).map(|i| uv[3 * i + axis]).sum();
            asr_sum_err = asr_sum_err.max(sum.abs());
        }
        assert!(
            asr_sum_err < 1.0e-12,
            "{label}: output force ASR sum = {asr_sum_err:.3e}"
        );

        // Sparse single-atom perturbation check (exercises sparse skip & constant-radial fast paths).
        let mut sp_u = vec![0.0_f64; dof];
        let mut sp_v = vec![0.0_f64; dof];
        sp_u[0] = 1.0;
        sp_v[dof - 1] = 1.0;
        let sp_l = Array2::from_shape_vec((1, dof), sp_u.clone()).unwrap();
        let sp_r = Array2::from_shape_vec((1, dof), sp_v.clone()).unwrap();
        let sp_out = eval.cubic_products(&sp_l, &sp_r).unwrap();
        let sp_fd = fd_cubic_from_hvp(structure, damping, cutoff, widths, &sp_u, &sp_v, 2.5e-4);
        let sp_err = max_abs_diff(&sp_out.row(0).to_vec(), &sp_fd);
        assert!(
            sp_err < fd_tol,
            "{label}: sparse single-atom cubic FD error = {sp_err:.3e}"
        );

        // Central FD of analytical HVP at h, h/2, h/4 verifying O(h^2) convergence.
        let h0 = 1.0e-3;
        let fd0 = fd_cubic_from_hvp(structure, damping, cutoff, widths, &u, &v, h0);
        let fd1 = fd_cubic_from_hvp(structure, damping, cutoff, widths, &u, &v, 0.5 * h0);
        let fd2 = fd_cubic_from_hvp(structure, damping, cutoff, widths, &u, &v, 0.25 * h0);
        let e0 = max_abs_diff(&uv, &fd0);
        let e1 = max_abs_diff(&uv, &fd1);
        let e2 = max_abs_diff(&uv, &fd2);
        let ratio01 = e0 / e1.max(1.0e-16);
        let ratio12 = e1 / e2.max(1.0e-16);
        eprintln!(
            "[{label}] e(h)={e0:.3e} e(h/2)={e1:.3e} e(h/4)={e2:.3e} r01={ratio01:.2} r12={ratio12:.2} sym={sym_err:.3e} sym3={sym3_err:.3e} asr=({asr_left_err:.3e},{asr_right_err:.3e},{asr_sum_err:.3e}) sp_err={sp_err:.3e}"
        );
        assert!(
            e2 < fd_tol,
            "{label}: FD-HVP residual too large: e(h)={e0:.3e}, e(h/2)={e1:.3e}, e(h/4)={e2:.3e}"
        );
        if e0 > 1.0e-10 {
            assert!(
                ratio01 > 3.5,
                "{label}: expected O(h^2) convergence ratio ~4, got {ratio01:.2} (e0={e0:.3e}, e1={e1:.3e}, e2={e2:.3e})"
            );
        }
    }

    #[test]
    fn molecular_d4_atm_cubic_matches_fd_hvp() {
        let mut mol = Structure::new(
            vec![
                Element::Oxygen,
                Element::Carbon,
                Element::Nitrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.1, -0.2),
                Point3::new(2.35, -0.15, 0.1),
                Point3::new(4.55, 0.4, -0.25),
                Point3::new(-1.75, 0.85, 0.45),
            ],
        )
        .unwrap();
        mol.total_charge = -0.35;

        let cutoff = RealspaceCutoff {
            disp2: 12.0,
            disp3: 9.0,
            cn: 10.0,
        };
        verify_cubic_suite(
            "0D charged ATM+smooth",
            &mol,
            pbe_damping(true),
            cutoff,
            [2.5, 2.0],
            1.0e-9,
        );
        verify_cubic_suite(
            "0D charged no-ATM hard",
            &mol,
            pbe_damping(false),
            cutoff,
            [0.0, 0.0],
            1.0e-9,
        );
    }

    #[test]
    fn periodic_3d_d4_atm_cubic_matches_fd_hvp() {
        let vectors = Matrix3::new(7.4, 0.35, -0.2, 0.15, 7.8, 0.4, -0.25, 0.1, 8.1);
        let lattice = Lattice::new(vectors);
        let cell = Structure::new(
            vec![Element::Silicon, Element::Carbon, Element::Oxygen],
            vec![
                Point3::new(0.2, 0.3, 0.1),
                Point3::new(3.1, 2.4, 1.9),
                Point3::new(5.2, 4.9, 5.4),
            ],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);

        let cutoff = RealspaceCutoff {
            disp2: 14.0,
            disp3: 10.0,
            cn: 10.0,
        };
        verify_cubic_suite(
            "3D PBC neutral ATM+smooth",
            &cell,
            pbe_damping(true),
            cutoff,
            [2.0, 1.5],
            1.0e-9,
        );
        verify_cubic_suite(
            "3D PBC neutral no-ATM hard",
            &cell,
            pbe_damping(false),
            cutoff,
            [0.0, 0.0],
            1.0e-9,
        );

        // Wrapped coordinates + nonzero net cell charge (2-atom LiF cell with periodic self-images).
        let lif_lat = Lattice::new(Matrix3::new(5.6, 0.4, 0.2, 0.1, 5.8, -0.3, 0.0, 0.2, 6.1));
        let mut lif = Structure::new(
            vec![Element::Lithium, Element::Fluorine],
            vec![Point3::new(5.8, -5.5, 0.4), Point3::new(2.9, 8.5, -3.0)],
        )
        .unwrap()
        .with_lattice(lif_lat, PeriodicBoundary::Bulk);
        lif.total_charge = 0.25;
        verify_cubic_suite(
            "3D PBC wrapped charged LiF ATM+smooth",
            &lif,
            pbe_damping(true),
            RealspaceCutoff {
                disp2: 14.0,
                disp3: 9.5,
                cn: 11.0,
            },
            [1.5, 1.5],
            1.0e-9,
        );

        // Single-atom primitive cell: all displacements are pure translations -> identically zero.
        let mono_lat = Lattice::new(Matrix3::new(5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0));
        let mono = Structure::new(vec![Element::Silicon], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(mono_lat, PeriodicBoundary::Bulk);
        let mono_eval = D4AnalyticalHessian::new(
            &mono,
            pbe_damping(true),
            RealspaceCutoff {
                disp2: 12.0,
                disp3: 9.0,
                cn: 10.0,
            },
            [0.0, 0.0],
        )
        .unwrap();
        let l1 = Array2::from_shape_vec((1, 3), vec![0.3, -0.5, 0.8]).unwrap();
        let r1 = Array2::from_shape_vec((1, 3), vec![-0.4, 0.7, 0.2]).unwrap();
        let out1 = mono_eval.cubic_products(&l1, &r1).unwrap();
        assert!(out1.iter().all(|x| x.abs() < 1.0e-15));
    }

    #[test]
    fn cubic_products_axis_aligned_orthogonal_atm_matches_fd() {
        // Exercises axis-aligned orthogonal perturbations `u = e_x`, `v = e_y` on atom 0
        // where untouched ATM triples have `u_same = true`, `c*.x = 0`, `c*.xy = 0`,
        // but nonzero `mu_d4` and `∂_v mu_d4` (`c*.y != 0`).
        let check_case =
            |label: &str, structure: &Structure, cutoff: RealspaceCutoff, widths: [f64; 2]| {
                let nat = structure.natoms;
                let dof = 3 * nat;
                let damping = pbe_damping(true);
                let eval = D4AnalyticalHessian::new(structure, damping, cutoff, widths).unwrap();

                let mut u = vec![0.0_f64; dof];
                let mut v = vec![0.0_f64; dof];
                u[0] = 1.0; // e_x on atom 0
                v[1] = 1.0; // e_y on atom 0

                let l_uv = Array2::from_shape_vec((1, dof), u.clone()).unwrap();
                let r_uv = Array2::from_shape_vec((1, dof), v.clone()).unwrap();
                let out_uv = eval.cubic_products(&l_uv, &r_uv).unwrap();
                let out_vu = eval.cubic_products(&r_uv, &l_uv).unwrap();

                let uv_vec = out_uv.row(0).to_vec();
                let vu_vec = out_vu.row(0).to_vec();
                let sym_err = max_abs_diff(&uv_vec, &vu_vec);
                assert!(
                    sym_err < 1.0e-13,
                    "{label}: (u, v) vs (v, u) symmetry error = {sym_err:.3e}"
                );

                let fd = fd_cubic_from_hvp(structure, damping, cutoff, widths, &u, &v, 2.5e-4);
                let err = max_abs_diff(&uv_vec, &fd);
                assert!(
                    err < 1.0e-8,
                    "{label}: axis-aligned orthogonal ATM cubic FD error = {err:.3e}"
                );
            };

        // 1. Orthogonal 4-atom molecule lying in the yz-plane (`x = 0`).
        let mut mol = Structure::new(
            vec![
                Element::Carbon,
                Element::Nitrogen,
                Element::Oxygen,
                Element::Fluorine,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 2.0, 0.0),
                Point3::new(0.0, 5.0, 0.0),
                Point3::new(0.0, 2.0, 3.0),
            ],
        )
        .unwrap();
        mol.total_charge = -0.2;
        check_case(
            "0D orthogonal 4-atom ATM",
            &mol,
            RealspaceCutoff {
                disp2: 12.0,
                disp3: 9.0,
                cn: 10.0,
            },
            [1.5, 1.5],
        );

        // 2. 8-atom conventional cubic NaCl periodic crystal (`a = 10.6` Bohr).
        let a = 10.6;
        let h = 0.5 * a;
        let nacl_lat = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let nacl = Structure::new(
            vec![
                Element::Sodium,
                Element::Sodium,
                Element::Sodium,
                Element::Sodium,
                Element::Chlorine,
                Element::Chlorine,
                Element::Chlorine,
                Element::Chlorine,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, h, h),
                Point3::new(h, 0.0, h),
                Point3::new(h, h, 0.0),
                Point3::new(h, 0.0, 0.0),
                Point3::new(0.0, h, 0.0),
                Point3::new(0.0, 0.0, h),
                Point3::new(h, h, h),
            ],
        )
        .unwrap()
        .with_lattice(nacl_lat, PeriodicBoundary::Bulk);
        check_case(
            "3D cubic 8-atom NaCl ATM",
            &nacl,
            RealspaceCutoff {
                disp2: 14.0,
                disp3: 10.0,
                cn: 10.0,
            },
            [1.5, 1.5],
        );
    }

    #[test]
    fn cubic_products_validates_empty_and_invalid_inputs() {
        let mol = Structure::new(
            vec![Element::Hydrogen, Element::Fluorine],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.75, 0.0, 0.0)],
        )
        .unwrap();
        let eval = D4AnalyticalHessian::new(
            &mol,
            pbe_damping(true),
            RealspaceCutoff::default(),
            [0.0, 0.0],
        )
        .unwrap();

        let empty = Array2::<f64>::zeros((0, 6));
        let out = eval.cubic_products(&empty, &empty).unwrap();
        assert_eq!(out.dim(), (0, 6));

        let bad_shape = Array2::<f64>::zeros((1, 5));
        assert!(eval.cubic_products(&bad_shape, &bad_shape).is_err());

        let mut nan_dir = Array2::<f64>::zeros((1, 6));
        nan_dir[[0, 0]] = f64::NAN;
        let zero_dir = Array2::<f64>::zeros((1, 6));
        assert!(eval.cubic_products(&nan_dir, &zero_dir).is_err());
    }
}
