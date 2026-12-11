// SPDX-License-Identifier: LGPL-3.0-or-later
//! Exact analytical Cartesian second derivatives and periodic Bloch dynamical matrices for DFT-D4.
//!
//! This module differentiates the full coupled EEQ2019-D4(BJ)-ATM dispersion energy
//! analytically for isolated molecules (`PeriodicBoundary::None`) and three-dimensional
//! periodic crystals (`PeriodicBoundary::Bulk`), including:
//! - Electronegativity-weighted D4 error-function coordination numbers,
//! - EEQ2019 error-function coordination numbers, smooth CN cap, and constrained linear solve
//!   (0D Gaussian Coulomb and 3D Ewald summation, including $\mathbf{K} = \mathbf{G} + \mathbf{k}_{\mathbf{q}}$
//!   Bloch electrostatics away from $\Gamma$),
//! - Gaussian CN/charge reference weights and atom-pair $C_6$/$C_8$ coefficients,
//! - Rational Becke-Johnson two-body damping and optional quintic smooth distance cutoffs,
//! - Variational three-body Axilrod-Teller-Muto (ATM) dispersion with neutral reference weights.
//!
//! No finite-difference approximations are used anywhere in production evaluation.

use std::f64::consts::{FRAC_2_SQRT_PI, PI, TAU};
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};
use std::sync::OnceLock;

use mctc::data::covalent_radius_full;
use mctc::hyperdual::HyperDual;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::{Complex, DMatrix, Matrix3, Vector3};
use ndarray::{Array2, Array4};

use crate::d4::charges::{
    coulomb3::{phi_erf_123, phi_ewald_direct_123},
    get_eeq_chi, get_eeq_eta, get_eeq_kcnchi, get_eeq_rad, periodic, Eeq2019State, EEQ_CN_MAX,
    EEQ_CUTOFF, EEQ_KCN, EEQ_REG, SQRT_2_OVER_PI,
};
use crate::d4::damping::RationalDampingParameters;
use crate::d4::dispersion::RealspaceCutoff;
use crate::d4::model::{D4Model, D4QMod, DispersionModel};

/// Steepness of D4 error-function coordination counting.
const D4_KCN: f64 = 7.5;
/// Electronegativity scaling prefactor for D4 coordination counting.
const D4_K4: f64 = 4.10451;
/// Electronegativity scaling shift for D4 coordination counting.
const D4_K5: f64 = 19.08857;
/// Electronegativity scaling denominator (`2 * 11.28174^2`) for D4 coordination counting.
const D4_K6: f64 = 2.0 * 11.28174_f64 * 11.28174_f64;

/// Real or complex linear-response scalar for $\Gamma$-point and finite-$\mathbf{q}$ Bloch derivatives.
trait ResponseScalar:
    'static
    + Copy
    + Default
    + PartialEq
    + std::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
    + SubAssign
{
    fn zero() -> Self;
    fn from_real(value: f64) -> Self;
    fn conj(self) -> Self;
    fn phase(angle: f64) -> Self;
    fn is_finite_scalar(self) -> bool;
}

impl ResponseScalar for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn from_real(value: f64) -> Self {
        value
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn phase(_angle: f64) -> Self {
        1.0
    }
    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
}

impl ResponseScalar for Complex<f64> {
    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    #[inline]
    fn from_real(value: f64) -> Self {
        Complex::new(value, 0.0)
    }
    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline]
    fn phase(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Complex::new(c, s)
    }
    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RadialEdge {
    pub(crate) i: usize,
    pub(crate) j: usize,
    pub(crate) shift: [i32; 3],
    pub(crate) distance: f64,
    pub(crate) unit: [f64; 3],
    pub(crate) f0: f64,
    pub(crate) f1: f64,
    pub(crate) f2: f64,
    pub(crate) f3: f64,
}

#[derive(Clone, Copy)]
struct AtmNeighborImage {
    shift: [i32; 3],
    vector_from_center: [f64; 3],
    squared: f64,
}

struct AtmNeighborRow {
    atom: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct GammaPairJet {
    pub(crate) ai: usize,
    pub(crate) aj: usize,
    pub(crate) f0: f64,
    pub(crate) g1: [f64; 3],
    pub(crate) h2: [f64; 6],
    pub(crate) t3: [f64; 10],
}

#[derive(Clone, Copy)]
pub(crate) struct GammaAtmJet {
    pub(crate) atoms: [usize; 3],
    pub(crate) c9_val: f64,
    pub(crate) c9_1: [f64; 3],
    pub(crate) c9_2: [[f64; 3]; 3],
    pub(crate) c9_3: [f64; 10],
    pub(crate) f0: f64,
    pub(crate) g1: [f64; 6],
    pub(crate) h2: [f64; 21],
    pub(crate) t3: [f64; 56],
}

#[derive(Clone, Copy)]
pub(crate) struct AtmTriple {
    pub(crate) atoms: [usize; 3],
    pub(crate) shift_j: [i32; 3],
    pub(crate) shift_k: [i32; 3],
    pub(crate) distances: [f64; 3],
    pub(crate) units: [[f64; 3]; 3],
    pub(crate) tau_v: f64,
    pub(crate) scale: f64,
    pub(crate) radial_val: f64,
    pub(crate) radial_1: [f64; 3],
    pub(crate) radial_2: [[f64; 3]; 3],
    pub(crate) c9_val: f64,
    pub(crate) c9_1: [f64; 3],
    pub(crate) c9_2: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct WeightJets {
    /// Gaussian CN weight derivatives `(g, g', g'', g''')` wrt `cn_d4`.
    pub(crate) g: [f64; 4],
    /// Charge scaling derivatives `(zeta, zeta', zeta'', zeta''')` wrt `q`.
    pub(crate) z: [f64; 4],
    /// Neutral charge scaling `zeta(z_eff)`.
    pub(crate) z0: f64,
}

#[derive(Clone, Copy, Default)]
struct WeightDerivs {
    v: f64,
    c: f64,
    q: f64,
    cc: f64,
    cq: f64,
    qq: f64,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct C6PairDerivs {
    pub(crate) val: f64,
    pub(crate) c0: f64,
    pub(crate) q0: f64,
    pub(crate) c1: f64,
    pub(crate) q1: f64,
    pub(crate) c0c0: f64,
    pub(crate) c0q0: f64,
    pub(crate) q0q0: f64,
    pub(crate) c1c1: f64,
    pub(crate) c1q1: f64,
    pub(crate) q1q1: f64,
    pub(crate) c0c1: f64,
    pub(crate) c0q1: f64,
    pub(crate) q0c1: f64,
    pub(crate) q0q1: f64,
}

/// Univariate 3rd-order derivative jet `(v, d1, d2, d3)`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Jet1 {
    pub(crate) v: f64,
    pub(crate) d1: f64,
    pub(crate) d2: f64,
    pub(crate) d3: f64,
}

impl Jet1 {
    #[inline]
    pub(crate) fn constant(v: f64) -> Self {
        Self {
            v,
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
        }
    }

    #[inline]
    pub(crate) fn var(v: f64) -> Self {
        Self {
            v,
            d1: 1.0,
            d2: 0.0,
            d3: 0.0,
        }
    }

    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        self.v.is_finite() && self.d1.is_finite() && self.d2.is_finite() && self.d3.is_finite()
    }

    #[inline]
    pub(crate) fn compose(self, g0: f64, g1: f64, g2: f64, g3: f64) -> Self {
        let a1 = self.d1;
        let a2 = self.d2;
        let a3 = self.d3;
        Self {
            v: g0,
            d1: g1 * a1,
            d2: g2 * a1 * a1 + g1 * a2,
            d3: g3 * a1 * a1 * a1 + 3.0 * g2 * a1 * a2 + g1 * a3,
        }
    }

    #[inline]
    pub(crate) fn recip(self) -> Self {
        let r = self.v.recip();
        let r2 = r * r;
        let r3 = r2 * r;
        let r4 = r2 * r2;
        self.compose(r, -r2, 2.0 * r3, -6.0 * r4)
    }

    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        let inv_s = s.recip();
        let inv_s3 = inv_s / self.v;
        let inv_s5 = inv_s3 / self.v;
        self.compose(s, 0.5 * inv_s, -0.25 * inv_s3, 0.375 * inv_s5)
    }

    #[inline]
    pub(crate) fn exp(self) -> Self {
        let e = self.v.exp();
        self.compose(e, e, e, e)
    }

    #[inline]
    pub(crate) fn erf(self) -> Self {
        let g1 = FRAC_2_SQRT_PI * (-self.v * self.v).exp();
        let g2 = -2.0 * self.v * g1;
        let g3 = (4.0 * self.v * self.v - 2.0) * g1;
        self.compose(libm::erf(self.v), g1, g2, g3)
    }
}

impl Add for Jet1 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d1: self.d1 + rhs.d1,
            d2: self.d2 + rhs.d2,
            d3: self.d3 + rhs.d3,
        }
    }
}

impl Sub for Jet1 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d1: self.d1 - rhs.d1,
            d2: self.d2 - rhs.d2,
            d3: self.d3 - rhs.d3,
        }
    }
}

impl Neg for Jet1 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d1: -self.d1,
            d2: -self.d2,
            d3: -self.d3,
        }
    }
}

impl Mul<f64> for Jet1 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            v: self.v * rhs,
            d1: self.d1 * rhs,
            d2: self.d2 * rhs,
            d3: self.d3 * rhs,
        }
    }
}

impl Mul for Jet1 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d1: self.d1 * rhs.v + self.v * rhs.d1,
            d2: self.d2 * rhs.v + 2.0 * self.d1 * rhs.d1 + self.v * rhs.d2,
            d3: self.d3 * rhs.v + 3.0 * self.d2 * rhs.d1 + 3.0 * self.d1 * rhs.d2 + self.v * rhs.d3,
        }
    }
}

#[inline]
fn hd_var(value: f64) -> HyperDual {
    HyperDual {
        value,
        x: 1.0,
        y: 1.0,
        xy: 0.0,
    }
}

#[inline]
pub(crate) fn hd_partial(value: f64, index: usize, x: usize, y: usize) -> HyperDual {
    HyperDual {
        value,
        x: f64::from(u8::from(index == x)),
        y: f64::from(u8::from(index == y)),
        xy: 0.0,
    }
}

#[inline]
fn hd_erfc(arg: HyperDual) -> HyperDual {
    let first = -FRAC_2_SQRT_PI * (-arg.value * arg.value).exp();
    arg.compose(libm::erfc(arg.value), first, -2.0 * arg.value * first)
}

/// Quintic C² smooth cutoff switch and its exact 1st, 2nd, and 3rd derivatives wrt `r`.
#[inline]
pub(crate) fn smooth_switch_0123(r: f64, cutoff: f64, width: f64) -> [f64; 4] {
    if width == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let w = width.min(cutoff);
    if r <= cutoff - w {
        [1.0, 0.0, 0.0, 0.0]
    } else if r >= cutoff {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        let inv_w = w.recip();
        let inv_w2 = inv_w * inv_w;
        let inv_w3 = inv_w2 * inv_w;
        let x = (cutoff - r) * inv_w;
        let omx = 1.0 - x;
        let x2 = x * x;
        let s0 = (x2 * x) * (10.0 + x * (-15.0 + 6.0 * x));
        let s1 = -30.0 * x2 * (omx * omx) * inv_w;
        let s2 = 60.0 * x * omx * (1.0 - 2.0 * x) * inv_w2;
        let s3 = -60.0 * (1.0 - 6.0 * x + 6.0 * x2) * inv_w3;
        [s0, s1, s2, s3]
    }
}

/// Multiply a 3-variable symmetric jet `(f0, f1[3], f2[6], f3[10])` by a
/// univariate jet `u(r_axis)` with derivatives `[u0, u1, u2, u3]`.
#[inline]
fn mul_sym3_by_univariate(
    f0: f64,
    f1: [f64; 3],
    f2: [f64; 6],
    f3: [f64; 10],
    axis: usize,
    sw: [f64; 4],
) -> (f64, [f64; 3], [f64; 6], [f64; 10]) {
    let [u0, u1, u2, u3] = sw;
    match axis {
        0 => (
            f0 * u0,
            [f1[0] * u0 + f0 * u1, f1[1] * u0, f1[2] * u0],
            [
                f2[0] * u0 + 2.0 * f1[0] * u1 + f0 * u2, // 00
                f2[1] * u0 + f1[1] * u1,                 // 01
                f2[2] * u0 + f1[2] * u1,                 // 02
                f2[3] * u0,                              // 11
                f2[4] * u0,                              // 12
                f2[5] * u0,                              // 22
            ],
            [
                f3[0] * u0 + 3.0 * f2[0] * u1 + 3.0 * f1[0] * u2 + f0 * u3, // 000
                f3[1] * u0 + 2.0 * f2[1] * u1 + f1[1] * u2,                 // 001
                f3[2] * u0 + 2.0 * f2[2] * u1 + f1[2] * u2,                 // 002
                f3[3] * u0 + f2[3] * u1,                                    // 011
                f3[4] * u0 + f2[4] * u1,                                    // 012
                f3[5] * u0 + f2[5] * u1,                                    // 022
                f3[6] * u0,                                                 // 111
                f3[7] * u0,                                                 // 112
                f3[8] * u0,                                                 // 122
                f3[9] * u0,                                                 // 222
            ],
        ),
        1 => (
            f0 * u0,
            [f1[0] * u0, f1[1] * u0 + f0 * u1, f1[2] * u0],
            [
                f2[0] * u0,                              // 00
                f2[1] * u0 + f1[0] * u1,                 // 01
                f2[2] * u0,                              // 02
                f2[3] * u0 + 2.0 * f1[1] * u1 + f0 * u2, // 11
                f2[4] * u0 + f1[2] * u1,                 // 12
                f2[5] * u0,                              // 22
            ],
            [
                f3[0] * u0,                                                 // 000
                f3[1] * u0 + f2[0] * u1,                                    // 001
                f3[2] * u0,                                                 // 002
                f3[3] * u0 + 2.0 * f2[1] * u1 + f1[0] * u2,                 // 011
                f3[4] * u0 + f2[2] * u1,                                    // 012
                f3[5] * u0,                                                 // 022
                f3[6] * u0 + 3.0 * f2[3] * u1 + 3.0 * f1[1] * u2 + f0 * u3, // 111
                f3[7] * u0 + 2.0 * f2[4] * u1 + f1[2] * u2,                 // 112
                f3[8] * u0 + f2[5] * u1,                                    // 122
                f3[9] * u0,                                                 // 222
            ],
        ),
        _ => (
            f0 * u0,
            [f1[0] * u0, f1[1] * u0, f1[2] * u0 + f0 * u1],
            [
                f2[0] * u0,                              // 00
                f2[1] * u0,                              // 01
                f2[2] * u0 + f1[0] * u1,                 // 02
                f2[3] * u0,                              // 11
                f2[4] * u0 + f1[1] * u1,                 // 12
                f2[5] * u0 + 2.0 * f1[2] * u1 + f0 * u2, // 22
            ],
            [
                f3[0] * u0,                                                 // 000
                f3[1] * u0,                                                 // 001
                f3[2] * u0 + f2[0] * u1,                                    // 002
                f3[3] * u0,                                                 // 011
                f3[4] * u0 + f2[1] * u1,                                    // 012
                f3[5] * u0 + 2.0 * f2[2] * u1 + f1[0] * u2,                 // 022
                f3[6] * u0,                                                 // 111
                f3[7] * u0 + f2[3] * u1,                                    // 112
                f3[8] * u0 + 2.0 * f2[4] * u1 + f1[1] * u2,                 // 122
                f3[9] * u0 + 3.0 * f2[5] * u1 + 3.0 * f1[2] * u2 + f0 * u3, // 222
            ],
        ),
    }
}

/// Exact closed-form 0th, 1st, 2nd, and 3rd partial derivatives of
/// `F(r0, r1, r2) = scale * atm_radial(r0, r1, r2, rational_r0, alp) * s(r0) * s(r1) * s(r2)`
/// with respect to `(r0, r1, r2)`, given precomputed
/// `tau_v = (rational_r0 / (r0 * r1 * r2)).powf(alp / 3.0)`.
#[inline]
pub(crate) fn atm_radial_switch_0123(
    distances: [f64; 3],
    tau_v: f64,
    alp: f64,
    scale: f64,
    cutoff: f64,
    width: f64,
) -> (f64, [f64; 3], [f64; 6], [f64; 10]) {
    let [r0, r1, r2] = distances;
    let w_cut = if width > 0.0 { width.min(cutoff) } else { 0.0 };
    if width > 0.0 && (r0 >= cutoff || r1 >= cutoff || r2 >= cutoff) {
        return (0.0, [0.0; 3], [0.0; 6], [0.0; 10]);
    }

    let a = r0 * r0;
    let b = r1 * r1;
    let c = r2 * r2;
    let p = r0 * r1 * r2;
    let ir0 = r0.recip();
    let ir1 = r1.recip();
    let ir2 = r2.recip();
    let inv_p = ir0 * ir1 * ir2;
    let inv_p2 = inv_p * inv_p;
    let inv_p3 = inv_p2 * inv_p;
    let inv_p5 = inv_p3 * inv_p2;

    // D(t) = scale / (1 + 6 * tau(t)) and its 1st..3rd derivatives wrt t = ln(p).
    let gamma = alp / 3.0;
    let damp = (1.0 + 6.0 * tau_v).recip();
    let w = 6.0 * tau_v * damp;
    let d0 = scale * damp;
    let gdw = gamma * d0 * w;
    let d1 = gdw;
    let d2 = gamma * gdw * (2.0 * w - 1.0);
    let d3 = (gamma * gamma) * gdw * (6.0 * w * w - 6.0 * w + 1.0);

    // U(t) = p^-3 D(t), V(t) = (3/8) p^-5 D(t).
    let u0 = inv_p3 * d0;
    let u1 = inv_p3 * (d1 - 3.0 * d0);
    let u2 = inv_p3 * (d2 - 6.0 * d1 + 9.0 * d0);
    let u3 = inv_p3 * (d3 - 9.0 * d2 + 27.0 * d1 - 27.0 * d0);

    let c_v = 0.375 * inv_p5;
    let v0 = c_v * d0;
    let v1 = c_v * (d1 - 5.0 * d0);
    let v2 = c_v * (d2 - 10.0 * d1 + 25.0 * d0);
    let v3 = c_v * (d3 - 15.0 * d2 + 75.0 * d1 - 125.0 * d0);

    // Symmetric angular polynomial q = (b+c-a)(a+c-b)(a+b-c) and exact partials wrt (r0, r1, r2).
    let s0 = b + c - a;
    let s1 = a + c - b;
    let s2 = a + b - c;
    let q = s0 * s1 * s2;

    let w0 = u0 + q * v0;
    let w1 = u1 + q * v1;
    let w2 = u2 + q * v2;
    let w3 = u3 + q * v3;

    let qa = s0 * (s1 + s2) - s1 * s2;
    let qb = s1 * (s0 + s2) - s0 * s2;
    let qc = s2 * (s0 + s1) - s0 * s1;

    let q1_0 = 2.0 * r0 * qa;
    let q1_1 = 2.0 * r1 * qb;
    let q1_2 = 2.0 * r2 * qc;

    let q2_00 = 2.0 * qa + 8.0 * a * (s0 - 2.0 * a);
    let q2_11 = 2.0 * qb + 8.0 * b * (s1 - 2.0 * b);
    let q2_22 = 2.0 * qc + 8.0 * c * (s2 - 2.0 * c);
    let q2_01 = 8.0 * r0 * r1 * s2;
    let q2_02 = 8.0 * r0 * r2 * s1;
    let q2_12 = 8.0 * r1 * r2 * s0;

    let q3_000 = 24.0 * r0 * (s0 - 4.0 * a);
    let q3_111 = 24.0 * r1 * (s1 - 4.0 * b);
    let q3_222 = 24.0 * r2 * (s2 - 4.0 * c);
    let q3_001 = 8.0 * r1 * (s2 + 2.0 * a);
    let q3_002 = 8.0 * r2 * (s1 + 2.0 * a);
    let q3_011 = 8.0 * r0 * (s2 + 2.0 * b);
    let q3_112 = 8.0 * r2 * (s0 + 2.0 * b);
    let q3_022 = 8.0 * r0 * (s1 + 2.0 * c);
    let q3_122 = 8.0 * r1 * (s0 + 2.0 * c);
    let q3_012 = -16.0 * p;

    let ir0_2 = ir0 * ir0;
    let ir1_2 = ir1 * ir1;
    let ir2_2 = ir2 * ir2;
    let ir01 = ir0 * ir1;
    let ir02 = ir0 * ir2;
    let ir12 = ir1 * ir2;

    let w21 = w2 - w1;
    let w32 = w3 - w2;
    let w321 = w3 - 3.0 * w2 + 2.0 * w1;
    let v21 = v2 - v1;

    let mut f0 = w0;
    let mut f1 = [
        w1 * ir0 + q1_0 * v0,
        w1 * ir1 + q1_1 * v0,
        w1 * ir2 + q1_2 * v0,
    ];
    let mut f2 = [
        w21 * ir0_2 + q2_00 * v0 + 2.0 * q1_0 * v1 * ir0,
        w2 * ir01 + q2_01 * v0 + (q1_0 * ir1 + q1_1 * ir0) * v1,
        w2 * ir02 + q2_02 * v0 + (q1_0 * ir2 + q1_2 * ir0) * v1,
        w21 * ir1_2 + q2_11 * v0 + 2.0 * q1_1 * v1 * ir1,
        w2 * ir12 + q2_12 * v0 + (q1_1 * ir2 + q1_2 * ir1) * v1,
        w21 * ir2_2 + q2_22 * v0 + 2.0 * q1_2 * v1 * ir2,
    ];
    let mut f3 = [
        // 000
        w321 * (ir0_2 * ir0) + q3_000 * v0 + 3.0 * q2_00 * v1 * ir0 + 3.0 * q1_0 * v21 * ir0_2,
        // 001
        w32 * (ir0_2 * ir1)
            + q3_001 * v0
            + (q2_00 * ir1 + 2.0 * q2_01 * ir0) * v1
            + 2.0 * q1_0 * v2 * ir01
            + q1_1 * v21 * ir0_2,
        // 002
        w32 * (ir0_2 * ir2)
            + q3_002 * v0
            + (q2_00 * ir2 + 2.0 * q2_02 * ir0) * v1
            + 2.0 * q1_0 * v2 * ir02
            + q1_2 * v21 * ir0_2,
        // 011
        w32 * (ir1_2 * ir0)
            + q3_011 * v0
            + (q2_11 * ir0 + 2.0 * q2_01 * ir1) * v1
            + 2.0 * q1_1 * v2 * ir01
            + q1_0 * v21 * ir1_2,
        // 012
        w3 * inv_p
            + q3_012 * v0
            + (q2_01 * ir2 + q2_02 * ir1 + q2_12 * ir0) * v1
            + (q1_0 * ir12 + q1_1 * ir02 + q1_2 * ir01) * v2,
        // 022
        w32 * (ir2_2 * ir0)
            + q3_022 * v0
            + (q2_22 * ir0 + 2.0 * q2_02 * ir2) * v1
            + 2.0 * q1_2 * v2 * ir02
            + q1_0 * v21 * ir2_2,
        // 111
        w321 * (ir1_2 * ir1) + q3_111 * v0 + 3.0 * q2_11 * v1 * ir1 + 3.0 * q1_1 * v21 * ir1_2,
        // 112
        w32 * (ir1_2 * ir2)
            + q3_112 * v0
            + (q2_11 * ir2 + 2.0 * q2_12 * ir1) * v1
            + 2.0 * q1_1 * v2 * ir12
            + q1_2 * v21 * ir1_2,
        // 122
        w32 * (ir2_2 * ir1)
            + q3_122 * v0
            + (q2_22 * ir1 + 2.0 * q2_12 * ir2) * v1
            + 2.0 * q1_2 * v2 * ir12
            + q1_1 * v21 * ir2_2,
        // 222
        w321 * (ir2_2 * ir2) + q3_222 * v0 + 3.0 * q2_22 * v1 * ir2 + 3.0 * q1_2 * v21 * ir2_2,
    ];

    // Apply univariate smooth switches ONLY for edges inside the transition window.
    if width > 0.0 {
        let r_start = cutoff - w_cut;
        for (axis, &re) in distances.iter().enumerate() {
            if re > r_start {
                let sw = smooth_switch_0123(re, cutoff, width);
                (f0, f1, f2, f3) = mul_sym3_by_univariate(f0, f1, f2, f3, axis, sw);
            }
        }
    }

    (f0, f1, f2, f3)
}

/// Convenience wrapper computing `tau_v = (rational_r0 / (r0*r1*r2)).powf(alp / 3.0)`
/// once and returning `(tau_v, f0, f1, f2, f3)`.
#[inline]
pub(crate) fn atm_radial_switch_from_r0_0123(
    distances: [f64; 3],
    rational_r0: f64,
    alp: f64,
    scale: f64,
    cutoff: f64,
    width: f64,
) -> (f64, f64, [f64; 3], [f64; 6], [f64; 10]) {
    let p = distances[0] * distances[1] * distances[2];
    let tau_v = (rational_r0 / p).powf(alp / 3.0);
    let (f0, f1, f2, f3) = atm_radial_switch_0123(distances, tau_v, alp, scale, cutoff, width);
    (tau_v, f0, f1, f2, f3)
}

#[inline]
pub(crate) fn smooth_switch_jet1(distance: Jet1, cutoff: f64, width: f64) -> Jet1 {
    if width == 0.0 {
        return Jet1::constant(1.0);
    }
    let w = width.min(cutoff);
    if distance.v <= cutoff - w {
        Jet1::constant(1.0)
    } else if distance.v >= cutoff {
        Jet1::constant(0.0)
    } else {
        let x = (cutoff - distance.v) / w;
        let value = x.powi(3) * (10.0 + x * (-15.0 + 6.0 * x));
        let first = -30.0 * x.powi(2) * (1.0 - x).powi(2) / w;
        let second = 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (w * w);
        let third = -60.0 * (1.0 - 6.0 * x + 6.0 * x * x) / (w * w * w);
        distance.compose(value, first, second, third)
    }
}

#[inline]
fn zeta_jet1(ga: f64, gi: f64, q_ref: f64, q_mod: Jet1) -> Jet1 {
    if q_mod.v < 0.0 {
        return Jet1::constant(ga.exp());
    }
    if q_mod.v <= 1.0e-12 {
        return Jet1::constant(if q_ref >= 0.0 { ga.exp() } else { 0.0 });
    }
    let arg_val = gi * (1.0 - q_ref / q_mod.v);
    if arg_val < -500.0 {
        return Jet1::constant(ga.exp());
    }
    if arg_val > 8.0 {
        return Jet1::constant(0.0);
    }
    let exp_term = ((Jet1::constant(1.0) - q_mod.recip() * q_ref) * gi).exp();
    let outer = (Jet1::constant(1.0) - exp_term) * ga;
    if !outer.v.is_finite() || outer.v < -500.0 {
        return Jet1::constant(0.0);
    }
    let res = outer.exp();
    if res.is_finite() {
        res
    } else {
        Jet1::constant(if outer.v > 0.0 { ga.exp() } else { 0.0 })
    }
}

#[inline]
fn c6_neutral_hd([c6, ci, cj, cii, cij, cjj]: [f64; 6], di: HyperDual, dj: HyperDual) -> HyperDual {
    HyperDual {
        value: c6,
        x: ci * di.x + cj * dj.x,
        y: ci * di.y + cj * dj.y,
        xy: ci * di.xy
            + cj * dj.xy
            + cii * di.x * di.y
            + cij * (di.x * dj.y + dj.x * di.y)
            + cjj * dj.x * dj.y,
    }
}

#[inline]
fn compute_c9_012(
    c6_ij: [f64; 6],
    c6_ik: [f64; 6],
    c6_jk: [f64; 6],
    c6_prod_val: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let c6_sign = c6_prod_val.signum();
    let mut c9_val = 0.0;
    let mut c9_1 = [0.0_f64; 3];
    let mut c9_2 = [[0.0_f64; 3]; 3];
    for x in 0..3 {
        for y in 0..=x {
            let [ci, cj, ck] = std::array::from_fn(|s| hd_partial(0.0, s, x, y));
            let prod = c6_neutral_hd(c6_ij, ci, cj)
                * c6_neutral_hd(c6_ik, ci, ck)
                * c6_neutral_hd(c6_jk, cj, ck);
            let signed_prod = prod * c6_sign;
            let c9_hd = if signed_prod.value > 1.0e-30 {
                let r = signed_prod.sqrt();
                if r.value.is_finite() && r.x.is_finite() && r.y.is_finite() && r.xy.is_finite() {
                    r
                } else {
                    HyperDual::constant(0.0)
                }
            } else {
                HyperDual::constant(0.0)
            };
            if x == 0 && y == 0 {
                c9_val = c9_hd.value;
            }
            if x == y {
                c9_1[x] = c9_hd.x;
            }
            c9_2[x][y] = c9_hd.xy;
            c9_2[y][x] = c9_hd.xy;
        }
    }
    (c9_val, c9_1, c9_2)
}

use crate::d3::geometry::{lattice_translations_with_indices, triple_scale};

/// Prepared analytical second-derivative and Bloch force-matrix evaluator for standard EEQ-D4(BJ)-ATM.
pub struct D4AnalyticalHessian {
    pub(crate) nat: usize,
    periodic: PeriodicBoundary,
    wrap_shifts: Vec<[i32; 3]>,
    canonical: Structure,
    pub(crate) eeq: Eeq2019State,
    energy_two_body: f64,
    energy_three_body: f64,
    gradient: Array2<f64>,
    pub(crate) d4_cn_edges: Vec<RadialEdge>,
    pub(crate) eeq_cn_edges: Vec<RadialEdge>,
    pub(crate) pair_edges: Vec<RadialEdge>,
    pub(crate) atm_triples: Vec<AtmTriple>,
    pub(crate) c6_pairs: Vec<C6PairDerivs>,
    pub(crate) mu_d4: Vec<f64>,
    pub(crate) z0: Vec<f64>,
    pub(crate) eeq_db1: Vec<f64>,
    pub(crate) eeq_db2: Vec<f64>,
    pub(crate) eeq_db3: Vec<f64>,
    pub(crate) cn_d4: Vec<f64>,
    pub(crate) cn_eeq_raw: Vec<f64>,
    pub(crate) species: Vec<usize>,
    pub(crate) ref_count: Vec<usize>,
    pub(crate) ref_c6: Vec<f64>,
    pub(crate) gw_jets: Vec<Vec<WeightJets>>,
    pub(crate) damping_alp: f64,
    pub(crate) cutoff_disp3: f64,
    pub(crate) cutoff_width_disp3: f64,
    pub(crate) gamma_psi1: Vec<Vector3<f64>>,
    pub(crate) gamma_psi2: Vec<Matrix3<f64>>,
    pub(crate) gamma_psi3: OnceLock<Vec<[f64; 10]>>,
    pub(crate) gamma_pair_jets: OnceLock<Vec<GammaPairJet>>,
    pub(crate) gamma_d4_cn_jets: OnceLock<Vec<GammaPairJet>>,
    pub(crate) gamma_eeq_cn_jets: OnceLock<Vec<GammaPairJet>>,
    pub(crate) gamma_atm_jets: OnceLock<Vec<GammaAtmJet>>,
}

impl D4AnalyticalHessian {
    /// Prepare the analytical D4 second-derivative state at `structure`.
    pub fn new(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        cutoff_widths: [f64; 2],
    ) -> Result<Self, String> {
        Self::with_scaling(
            structure,
            damping,
            cutoff,
            cutoff_widths,
            D4Model::GA_DEFAULT,
            D4Model::GC_DEFAULT,
            D4Model::WF_DEFAULT,
        )
    }

    /// Build a D4 analytical Hessian evaluator with explicit `(ga, gc, wf)` model parameters.
    pub fn with_scaling(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        cutoff_widths: [f64; 2],
        ga: f64,
        gc: f64,
        wf: f64,
    ) -> Result<Self, String> {
        let nat = structure.natoms;
        if nat == 0
            || structure.elements.len() != nat
            || structure.positions.len() != nat
            || !structure.total_charge.is_finite()
        {
            return Err("DFT-D4 requires a non-empty structure with finite total charge".into());
        }
        if !matches!(
            structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) {
            return Err(
                "DFT-D4 EEQ analytical derivatives support molecules and 3D periodic cells only"
                    .into(),
            );
        }
        if [cutoff.disp2, cutoff.disp3, cutoff.cn]
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err("DFT-D4 cutoff radii must be finite and positive".into());
        }
        if cutoff_widths.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("DFT-D4 cutoff widths must be finite and nonnegative".into());
        }
        if [
            damping.s6,
            damping.s8,
            damping.s9,
            damping.a1,
            damping.a2,
            damping.alp,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("DFT-D4 damping parameters must be finite".into());
        }

        let canonical = structure
            .central_cell_canonicalized()
            .map_err(|e| e.to_string())?;
        let mut wrap_shifts = vec![[0_i32; 3]; nat];
        if canonical.periodic == PeriodicBoundary::Bulk {
            let cell = canonical
                .lattice
                .as_ref()
                .ok_or_else(|| "periodic D4 structure requires lattice vectors".to_string())?
                .vectors;
            let inv = cell
                .try_inverse()
                .ok_or_else(|| "periodic D4 lattice is singular".to_string())?;
            for i in 0..nat {
                let diff = inv * (structure.positions[i].coords - canonical.positions[i].coords);
                for axis in 0..3 {
                    let r = diff[axis].round();
                    if !r.is_finite() || (diff[axis] - r).abs() > 1.0e-5 {
                        return Err("failed to resolve integer periodic cell wrap shift".into());
                    }
                    wrap_shifts[i][axis] = r as i32;
                }
            }
        }

        let model = D4Model::with_scaling(&canonical, D4QMod::Eeq, ga, gc, wf);
        let species = model.element_indices(&canonical);
        let eeq = Eeq2019State::new(&canonical, canonical.total_charge)
            .ok_or_else(|| "native DFT-D4 EEQ solve failed".to_string())?;
        let q0 = eeq.charges();

        // 1. D4 coordination numbers and radial derivatives.
        let trans_cn = lattice_translations_with_indices(&canonical, cutoff.cn)?;
        let cn_cut2 = cutoff.cn * cutoff.cn;
        let mut cn_d4 = vec![0.0_f64; nat];
        let mut d4_cn_edges = Vec::new();
        for i in 0..nat {
            let izp = species[i];
            for j in 0..=i {
                let jzp = species[j];
                let en_diff = (model.en()[izp] - model.en()[jzp]).abs();
                let den = D4_K4 * (-((en_diff + D4_K5).powi(2)) / D4_K6).exp();
                let rc = model.rcov()[izp] + model.rcov()[jzp];
                let w_pair = if i == j { 0.5 } else { 1.0 };
                for &(shift, tr) in &trans_cn {
                    let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                    let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                    let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                    let r2 = vx * vx + vy * vy + vz * vz;
                    if r2 > cn_cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let r_j = Jet1::var(dist);
                    let arg = (r_j - Jet1::constant(rc)) * (-D4_KCN / rc);
                    let count = (Jet1::constant(1.0) + arg.erf()) * (0.5 * w_pair * den);
                    cn_d4[i] += count.v;
                    cn_d4[j] += count.v;
                    d4_cn_edges.push(RadialEdge {
                        i,
                        j,
                        shift,
                        distance: dist,
                        unit: [vx / dist, vy / dist, vz / dist],
                        f0: count.v,
                        f1: count.d1,
                        f2: count.d2,
                        f3: count.d3,
                    });
                }
            }
        }

        // 2. EEQ2019 coordination numbers and smooth CN cap derivatives.
        let trans_eeq = lattice_translations_with_indices(&canonical, EEQ_CUTOFF)?;
        let eeq_cut2 = EEQ_CUTOFF * EEQ_CUTOFF;
        let mut cn_eeq_raw = vec![0.0_f64; nat];
        let mut eeq_cn_edges = Vec::new();
        for i in 0..nat {
            let zi = canonical.elements[i].atomic_number() as usize;
            let ri = (4.0 / 3.0) * covalent_radius_full(zi);
            for j in 0..=i {
                let zj = canonical.elements[j].atomic_number() as usize;
                let rcov = ri + (4.0 / 3.0) * covalent_radius_full(zj);
                let w_pair = if i == j { 0.5 } else { 1.0 };
                for &(shift, tr) in &trans_eeq {
                    let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                    let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                    let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                    let r2 = vx * vx + vy * vy + vz * vz;
                    if r2 > eeq_cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let r_j = Jet1::var(dist);
                    let arg = (r_j - Jet1::constant(rcov)) * (-EEQ_KCN / rcov);
                    let count = (Jet1::constant(1.0) + arg.erf()) * (0.5 * w_pair);
                    cn_eeq_raw[i] += count.v;
                    cn_eeq_raw[j] += count.v;
                    eeq_cn_edges.push(RadialEdge {
                        i,
                        j,
                        shift,
                        distance: dist,
                        unit: [vx / dist, vy / dist, vz / dist],
                        f0: count.v,
                        f1: count.d1,
                        f2: count.d2,
                        f3: count.d3,
                    });
                }
            }
        }

        let cap_limit = EEQ_CN_MAX.exp().ln_1p();
        let mut eeq_db1 = vec![0.0_f64; nat];
        let mut eeq_db2 = vec![0.0_f64; nat];
        let mut eeq_db3 = vec![0.0_f64; nat];
        for i in 0..nat {
            let z = canonical.elements[i].atomic_number();
            let chi = get_eeq_chi(z);
            let kcnchi = get_eeq_kcnchi(z);
            let raw = cn_eeq_raw[i];
            let capped = cap_limit - (EEQ_CN_MAX - raw).exp().ln_1p();
            let c1 = -(capped - cap_limit).exp_m1();
            let c2 = -c1 * (1.0 - c1);
            let c3 = c1 * (1.0 - c1) * (1.0 - 2.0 * c1);
            let c_j = Jet1::var(raw).compose(capped, c1, c2, c3);
            let rhs_j = Jet1::constant(-chi)
                + c_j * kcnchi * (c_j + Jet1::constant(EEQ_REG)).sqrt().recip();
            eeq_db1[i] = rhs_j.d1;
            eeq_db2[i] = rhs_j.d2;
            eeq_db3[i] = rhs_j.d3;
        }

        // 3. Site-local reference weight derivatives (charge-coupled and neutral ATM).
        let mref = model.max_reference_count();
        let mut gw = vec![vec![WeightDerivs::default(); mref]; nat];
        let mut gw_jets = vec![vec![WeightJets::default(); mref]; nat];
        let mut gw_neutral = vec![vec![[0.0_f64; 3]; mref]; nat];
        for i in 0..nat {
            let izp = species[i];
            let nref = model.ref_count[izp];
            let cn_j = Jet1::var(cn_d4[i]);
            let mut e_min = f64::INFINITY;
            for iref in 0..nref {
                let cn_ref = model.ref_cn(izp, iref);
                let d0 = cn_d4[i] - cn_ref;
                for igw in 1..=model.ref_ngw(izp, iref) {
                    let wf = (igw as f64) * model.wf;
                    e_min = e_min.min(wf * d0 * d0);
                }
            }
            if !e_min.is_finite() {
                e_min = 0.0;
            }
            let shift_j = Jet1::constant(e_min);
            let mut norm = Jet1::constant(0.0);
            for iref in 0..nref {
                let cn_ref = model.ref_cn(izp, iref);
                for igw in 1..=model.ref_ngw(izp, iref) {
                    let wf = (igw as f64) * model.wf;
                    let diff = cn_j - Jet1::constant(cn_ref);
                    norm = norm + (diff * diff * (-wf) + shift_j).exp();
                }
            }
            let inv_norm_finite = norm.v > 0.0 && norm.is_finite();
            let inv_norm = if inv_norm_finite {
                norm.recip()
            } else {
                Jet1::constant(0.0)
            };
            let maxcn = (0..nref)
                .map(|jref| model.ref_cn(izp, jref))
                .fold(0.0_f64, f64::max);

            let zi = model.zeff[izp];
            let gi = model.eta[izp] * model.gc;
            let q_j = Jet1::var(q0[i] + zi);
            let q0_j = Jet1::var(zi);

            for iref in 0..nref {
                let cn_ref = model.ref_cn(izp, iref);
                let gwk = if inv_norm_finite {
                    let mut expw = Jet1::constant(0.0);
                    for igw in 1..=model.ref_ngw(izp, iref) {
                        let wf = (igw as f64) * model.wf;
                        let diff = cn_j - Jet1::constant(cn_ref);
                        expw = expw + (diff * diff * (-wf) + shift_j).exp();
                    }
                    let val = expw * inv_norm;
                    if val.is_finite() {
                        val
                    } else {
                        Jet1::constant(if (maxcn - cn_ref).abs() < 1.0e-12 {
                            1.0
                        } else {
                            0.0
                        })
                    }
                } else {
                    Jet1::constant(if (maxcn - cn_ref).abs() < 1.0e-12 {
                        1.0
                    } else {
                        0.0
                    })
                };

                let q_ref = model.ref_q(izp, iref) + zi;
                let z_j = zeta_jet1(model.ga, gi, q_ref, q_j);
                let z0_val = zeta_jet1(model.ga, gi, q_ref, q0_j).v;

                gw_jets[i][iref] = WeightJets {
                    g: [gwk.v, gwk.d1, gwk.d2, gwk.d3],
                    z: [z_j.v, z_j.d1, z_j.d2, z_j.d3],
                    z0: z0_val,
                };
                gw[i][iref] = WeightDerivs {
                    v: gwk.v * z_j.v,
                    c: gwk.d1 * z_j.v,
                    q: gwk.v * z_j.d1,
                    cc: gwk.d2 * z_j.v,
                    cq: gwk.d1 * z_j.d1,
                    qq: gwk.v * z_j.d2,
                };
                gw_neutral[i][iref] = [gwk.v * z0_val, gwk.d1 * z0_val, gwk.d2 * z0_val];
            }
        }

        // 4. Pairwise C6 tables (charge-coupled for 2-body and neutral for 3-body ATM).
        //    Precontract reference C6 against site weights by `(izp, j, iref)` so the
        //    O(nat^2) pair loop only performs an O(mref) inner contraction (triangular + mirrored).
        let nspec = model.ref_count.len();
        let stride_sp = nat * mref;
        let mut mw_pair = vec![WeightDerivs::default(); nspec * stride_sp];
        let mut mw_neutral = vec![[0.0_f64; 3]; nspec * stride_sp];
        for izp in 0..nspec {
            let ni = model.ref_count[izp];
            let sp_base = izp * stride_sp;
            for j in 0..nat {
                let jzp = species[j];
                let nj = model.ref_count[jzp];
                let block = model.c6_block(izp, jzp);
                let gw_j = &gw[j];
                let gw0_j = &gw_neutral[j];
                let dst_base = sp_base + j * mref;
                for iref in 0..ni {
                    let row = &block[iref * mref..iref * mref + nj];
                    let mut s = WeightDerivs::default();
                    let mut s0 = [0.0_f64; 3];
                    for jref in 0..nj {
                        let refc6 = row[jref];
                        let gj = gw_j[jref];
                        s.v += refc6 * gj.v;
                        s.c += refc6 * gj.c;
                        s.q += refc6 * gj.q;
                        s.cc += refc6 * gj.cc;
                        s.cq += refc6 * gj.cq;
                        s.qq += refc6 * gj.qq;
                        let gj0 = gw0_j[jref];
                        s0[0] += refc6 * gj0[0];
                        s0[1] += refc6 * gj0[1];
                        s0[2] += refc6 * gj0[2];
                    }
                    mw_pair[dst_base + iref] = s;
                    mw_neutral[dst_base + iref] = s0;
                }
            }
        }

        let mut c6_pairs = vec![C6PairDerivs::default(); nat * nat];
        let mut c6_neutral = vec![[0.0_f64; 6]; nat * nat];
        for i in 0..nat {
            let izp = species[i];
            let ni = model.ref_count[izp];
            let gw_i = &gw[i];
            let gw0_i = &gw_neutral[i];
            let sp_base = izp * stride_sp;
            for j in 0..=i {
                let pre_base = sp_base + j * mref;
                let mut acc = C6PairDerivs::default();
                let mut acc0 = [0.0_f64; 6];
                for iref in 0..ni {
                    let gi = gw_i[iref];
                    let gi0 = gw0_i[iref];
                    let sj = mw_pair[pre_base + iref];
                    let sj0 = mw_neutral[pre_base + iref];

                    acc.val += gi.v * sj.v;
                    acc.c0 += gi.c * sj.v;
                    acc.q0 += gi.q * sj.v;
                    acc.c1 += gi.v * sj.c;
                    acc.q1 += gi.v * sj.q;
                    acc.c0c0 += gi.cc * sj.v;
                    acc.c0q0 += gi.cq * sj.v;
                    acc.q0q0 += gi.qq * sj.v;
                    acc.c1c1 += gi.v * sj.cc;
                    acc.c1q1 += gi.v * sj.cq;
                    acc.q1q1 += gi.v * sj.qq;
                    acc.c0c1 += gi.c * sj.c;
                    acc.c0q1 += gi.c * sj.q;
                    acc.q0c1 += gi.q * sj.c;
                    acc.q0q1 += gi.q * sj.q;

                    acc0[0] += gi0[0] * sj0[0];
                    acc0[1] += gi0[1] * sj0[0];
                    acc0[2] += gi0[0] * sj0[1];
                    acc0[3] += gi0[2] * sj0[0];
                    acc0[4] += gi0[1] * sj0[1];
                    acc0[5] += gi0[0] * sj0[2];
                }
                c6_pairs[i * nat + j] = acc;
                c6_neutral[i * nat + j] = acc0;
                if i != j {
                    c6_pairs[j * nat + i] = C6PairDerivs {
                        val: acc.val,
                        c0: acc.c1,
                        q0: acc.q1,
                        c1: acc.c0,
                        q1: acc.q0,
                        c0c0: acc.c1c1,
                        c0q0: acc.c1q1,
                        q0q0: acc.q1q1,
                        c1c1: acc.c0c0,
                        c1q1: acc.c0q0,
                        q1q1: acc.q0q0,
                        c0c1: acc.c0c1,
                        c0q1: acc.q0c1,
                        q0c1: acc.c0q1,
                        q0q1: acc.q0q1,
                    };
                    c6_neutral[j * nat + i] =
                        [acc0[0], acc0[2], acc0[1], acc0[5], acc0[4], acc0[3]];
                }
            }
        }

        // 5. Two-body BJ dispersion edges and primal accumulations.
        let mut energy_two_body = 0.0_f64;
        let mut gradient = Array2::<f64>::zeros((nat, 3));
        let mut mu_d4 = vec![0.0_f64; nat];
        let mut v0 = vec![0.0_f64; nat];
        let mut pair_edges = Vec::new();
        if !(nat < 2 && canonical.periodic == PeriodicBoundary::None) {
            let trans_disp2 = lattice_translations_with_indices(&canonical, cutoff.disp2)?;
            let disp2_cut2 = cutoff.disp2 * cutoff.disp2;
            for i in 0..nat {
                let izp = species[i];
                for j in 0..=i {
                    let jzp = species[j];
                    let rrij = 3.0 * model.r4r2()[izp] * model.r4r2()[jzp];
                    let r0ij = damping.a1 * rrij.sqrt() + damping.a2;
                    let r0ij6 = r0ij.powi(6);
                    let r0ij8 = r0ij.powi(8);
                    let w_pair = if i == j { 0.5 } else { 1.0 };
                    let c6 = c6_pairs[i * nat + j];
                    for &(shift, tr) in &trans_disp2 {
                        let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                        let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                        let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                        let r2 = vx * vx + vy * vy + vz * vz;
                        if r2 > disp2_cut2 || r2 < f64::EPSILON {
                            continue;
                        }
                        let dist = r2.sqrt();
                        let r_j = Jet1::var(dist);
                        let r2_j = r_j * r_j;
                        let r4_j = r2_j * r2_j;
                        let r6_j = r4_j * r2_j;
                        let r8_j = r4_j * r4_j;
                        let t6 = (r6_j + Jet1::constant(r0ij6)).recip();
                        let t8 = (r8_j + Jet1::constant(r0ij8)).recip();
                        let sw = smooth_switch_jet1(r_j, cutoff.disp2, cutoff_widths[0]);
                        let kern = (t6 * damping.s6 + t8 * (damping.s8 * rrij)) * sw * (-w_pair);

                        let unit = [vx / dist, vy / dist, vz / dist];
                        energy_two_body += c6.val * kern.v;
                        let g_pref = c6.val * kern.d1;
                        for axis in 0..3 {
                            gradient[[i, axis]] += g_pref * unit[axis];
                            gradient[[j, axis]] -= g_pref * unit[axis];
                        }
                        mu_d4[i] += kern.v * c6.c0;
                        mu_d4[j] += kern.v * c6.c1;
                        v0[i] += kern.v * c6.q0;
                        v0[j] += kern.v * c6.q1;

                        pair_edges.push(RadialEdge {
                            i,
                            j,
                            shift,
                            distance: dist,
                            unit,
                            f0: kern.v,
                            f1: kern.d1,
                            f2: kern.d2,
                            f3: kern.d3,
                        });
                    }
                }
            }
        }

        // 6. Three-body ATM dispersion triples and primal accumulations.
        //    Hoists `(i, j, k)` C9 evaluation outside the periodic image loops, uses the
        //    single-`powf` closed-form `atm_radial_switch_from_r0_0123` kernel, and
        //    parallelizes across outer `i` with deterministic lexicographic `(i, j, k)` merge.
        let mut energy_three_body = 0.0_f64;
        let mut atm_triples = Vec::new();
        if !(nat < 2 && canonical.periodic == PeriodicBoundary::None)
            && damping.s9.abs() >= f64::EPSILON
        {
            let trans_disp3 = lattice_translations_with_indices(&canonical, cutoff.disp3)?;
            let disp3_cut2 = cutoff.disp3 * cutoff.disp3;
            let r4r2 = model.r4r2();
            const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

            let process_center =
                |i: usize,
                 rows: &mut Vec<AtmNeighborRow>,
                 images: &mut Vec<AtmNeighborImage>,
                 e_acc: &mut f64,
                 grad_acc: &mut [[f64; 3]],
                 mu_acc: &mut [f64],
                 triples_out: &mut Vec<AtmTriple>| {
                    rows.clear();
                    images.clear();
                    let origin = canonical.positions[i];
                    for atom in 0..=i {
                        let pos = canonical.positions[atom];
                        let start = images.len();
                        for &(shift, tr) in &trans_disp3 {
                            let vec_from_center = [
                                pos.x + tr[0] - origin.x,
                                pos.y + tr[1] - origin.y,
                                pos.z + tr[2] - origin.z,
                            ];
                            let sq = vec_from_center[0] * vec_from_center[0]
                                + vec_from_center[1] * vec_from_center[1]
                                + vec_from_center[2] * vec_from_center[2];
                            if !(sq > disp3_cut2 || sq < f64::EPSILON) {
                                images.push(AtmNeighborImage {
                                    shift,
                                    vector_from_center: vec_from_center,
                                    squared: sq,
                                });
                            }
                        }
                        if images.len() != start {
                            rows.push(AtmNeighborRow {
                                atom,
                                start,
                                end: images.len(),
                            });
                        }
                    }

                    let izp = species[i];
                    let r4r2_i = r4r2[izp];
                    for (jrow, row_j) in rows.iter().enumerate() {
                        let j = row_j.atom;
                        let jzp = species[j];
                        let r4r2_j = r4r2[jzp];
                        let r0_01 = damping.a1 * (3.0 * r4r2_i * r4r2_j).sqrt() + damping.a2;
                        let imgs_j = &images[row_j.start..row_j.end];

                        for row_k in &rows[..=jrow] {
                            let k = row_k.atom;
                            let c6_ij = c6_neutral[i * nat + j];
                            let c6_ik = c6_neutral[i * nat + k];
                            let c6_jk = c6_neutral[j * nat + k];
                            let c6_prod_val = c6_ij[0] * c6_ik[0] * c6_jk[0];
                            if c6_prod_val == 0.0 {
                                continue;
                            }
                            let kzp = species[k];
                            let r4r2_k = r4r2[kzp];
                            let r0_02 = damping.a1 * (3.0 * r4r2_i * r4r2_k).sqrt() + damping.a2;
                            let r0_12 = damping.a1 * (3.0 * r4r2_j * r4r2_k).sqrt() + damping.a2;
                            let rational_r0 = r0_01 * r0_02 * r0_12;
                            let scale = damping.s9 * triple_scale(i, j, k);
                            let imgs_k = &images[row_k.start..row_k.end];

                            // Neutral C9 derivatives depend only on `(i, j, k)`, computed lazily ONCE.
                            let mut c9_cached: Option<(f64, [f64; 3], [[f64; 3]; 3])> = None;
                            let atoms = [i, j, k];

                            for img_j in imgs_j {
                                let r0 = img_j.squared.sqrt();
                                let inv_r0 = r0.recip();
                                // v_0 = R_i - (R_j + T_j) = -vector_from_center(j)
                                let u0 = [
                                    -img_j.vector_from_center[0] * inv_r0,
                                    -img_j.vector_from_center[1] * inv_r0,
                                    -img_j.vector_from_center[2] * inv_r0,
                                ];

                                for img_k in imgs_k {
                                    // v_2 = (R_j + T_j) - (R_k + T_k) = vec_j - vec_k
                                    let v2 = [
                                        img_j.vector_from_center[0] - img_k.vector_from_center[0],
                                        img_j.vector_from_center[1] - img_k.vector_from_center[1],
                                        img_j.vector_from_center[2] - img_k.vector_from_center[2],
                                    ];
                                    let r2_sq = v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2];
                                    if r2_sq > disp3_cut2 || r2_sq < f64::EPSILON {
                                        continue;
                                    }
                                    let (c9_val, c9_1, c9_2) =
                                        *c9_cached.get_or_insert_with(|| {
                                            compute_c9_012(c6_ij, c6_ik, c6_jk, c6_prod_val)
                                        });

                                    let r1 = img_k.squared.sqrt();
                                    let r2 = r2_sq.sqrt();
                                    let inv_r1 = r1.recip();
                                    let inv_r2 = r2.recip();
                                    let u1 = [
                                        -img_k.vector_from_center[0] * inv_r1,
                                        -img_k.vector_from_center[1] * inv_r1,
                                        -img_k.vector_from_center[2] * inv_r1,
                                    ];
                                    let u2 = [v2[0] * inv_r2, v2[1] * inv_r2, v2[2] * inv_r2];
                                    let distances = [r0, r1, r2];
                                    let units = [u0, u1, u2];

                                    let (tau_v, radial_val, radial_1, r2_sym, _r3) =
                                        atm_radial_switch_from_r0_0123(
                                            distances,
                                            rational_r0,
                                            damping.alp,
                                            scale,
                                            cutoff.disp3,
                                            cutoff_widths[1],
                                        );
                                    let radial_2 = [
                                        [r2_sym[0], r2_sym[1], r2_sym[2]],
                                        [r2_sym[1], r2_sym[3], r2_sym[4]],
                                        [r2_sym[2], r2_sym[4], r2_sym[5]],
                                    ];

                                    *e_acc += radial_val * c9_val;
                                    for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                                        let df = radial_1[e] * c9_val;
                                        let aa = atoms[sa];
                                        let ab = atoms[sb];
                                        for axis in 0..3 {
                                            grad_acc[aa][axis] += df * units[e][axis];
                                            grad_acc[ab][axis] -= df * units[e][axis];
                                        }
                                    }
                                    for s in 0..3 {
                                        mu_acc[atoms[s]] += radial_val * c9_1[s];
                                    }

                                    triples_out.push(AtmTriple {
                                        atoms,
                                        shift_j: img_j.shift,
                                        shift_k: img_k.shift,
                                        distances,
                                        units,
                                        tau_v,
                                        scale,
                                        radial_val,
                                        radial_1,
                                        radial_2,
                                        c9_val,
                                        c9_1,
                                        c9_2,
                                    });
                                }
                            }
                        }
                    }
                };

            let n_threads = periodic::ewald_worker_count(nat, 8).min(nat);
            if n_threads <= 1 {
                let mut rows: Vec<AtmNeighborRow> = Vec::with_capacity(nat);
                let mut images: Vec<AtmNeighborImage> = Vec::new();
                let mut grad_atm = vec![[0.0_f64; 3]; nat];
                for i in 0..nat {
                    process_center(
                        i,
                        &mut rows,
                        &mut images,
                        &mut energy_three_body,
                        &mut grad_atm,
                        &mut mu_d4,
                        &mut atm_triples,
                    );
                }
                for i in 0..nat {
                    for axis in 0..3 {
                        gradient[[i, axis]] += grad_atm[i][axis];
                    }
                }
            } else {
                // Round-robin assignment balances O(i^2) work per center `i`;
                // per-`i` triple buckets are flattened in ascending `i` order for determinism.
                let mut per_i_triples: Vec<Vec<AtmTriple>> = vec![Vec::new(); nat];
                let worker_results: Vec<(
                    f64,
                    Vec<[f64; 3]>,
                    Vec<f64>,
                    Vec<(usize, Vec<AtmTriple>)>,
                )> = std::thread::scope(|s| {
                    let handles: Vec<_> = (0..n_threads)
                        .map(|tid| {
                            let process_center = &process_center;
                            s.spawn(move || {
                                let mut rows: Vec<AtmNeighborRow> = Vec::with_capacity(nat);
                                let mut images: Vec<AtmNeighborImage> = Vec::new();
                                let mut e_local = 0.0_f64;
                                let mut grad_local = vec![[0.0_f64; 3]; nat];
                                let mut mu_local = vec![0.0_f64; nat];
                                let mut buckets = Vec::new();
                                for i in (tid..nat).step_by(n_threads) {
                                    let mut i_triples = Vec::new();
                                    process_center(
                                        i,
                                        &mut rows,
                                        &mut images,
                                        &mut e_local,
                                        &mut grad_local,
                                        &mut mu_local,
                                        &mut i_triples,
                                    );
                                    buckets.push((i, i_triples));
                                }
                                (e_local, grad_local, mu_local, buckets)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("ATM worker thread panicked"))
                        .collect()
                });

                let mut total_triples = 0usize;
                for (e_local, grad_local, mu_local, buckets) in worker_results {
                    energy_three_body += e_local;
                    for i in 0..nat {
                        mu_d4[i] += mu_local[i];
                        for axis in 0..3 {
                            gradient[[i, axis]] += grad_local[i][axis];
                        }
                    }
                    for (i, i_triples) in buckets {
                        total_triples += i_triples.len();
                        per_i_triples[i] = i_triples;
                    }
                }
                atm_triples.reserve(total_triples);
                for bucket in per_i_triples {
                    atm_triples.extend(bucket);
                }
            }
        }

        // 7. Primal D4 CN chain gradient.
        for edge in &d4_cn_edges {
            if edge.i != edge.j {
                let pref = (mu_d4[edge.i] + mu_d4[edge.j]) * edge.f1;
                for axis in 0..3 {
                    gradient[[edge.i, axis]] += pref * edge.unit[axis];
                    gradient[[edge.j, axis]] -= pref * edge.unit[axis];
                }
            }
        }

        // 8. Primal EEQ adjoint z0, EEQ CN chain gradient, and Gamma EEQ Coulomb tables.
        let z0 = eeq
            .solve_zero_sum(&v0)
            .ok_or_else(|| "native DFT-D4 EEQ adjoint solve failed".to_string())?;
        for edge in &eeq_cn_edges {
            if edge.i != edge.j {
                let pref = (z0[edge.i] * eeq_db1[edge.i] + z0[edge.j] * eeq_db1[edge.j]) * edge.f1;
                for axis in 0..3 {
                    gradient[[edge.i, axis]] += pref * edge.unit[axis];
                    gradient[[edge.j, axis]] -= pref * edge.unit[axis];
                }
            }
        }

        let (gamma_psi1, gamma_psi2) = build_gamma_coulomb_tables(&canonical, &eeq)?;
        for i in 0..nat {
            for b in 0..nat {
                let w = z0[i] * q0[b] + q0[i] * z0[b];
                let g = gamma_psi1[i * nat + b];
                for axis in 0..3 {
                    gradient[[i, axis]] += w * g[axis];
                }
            }
        }

        Ok(Self {
            nat,
            periodic: canonical.periodic,
            wrap_shifts,
            canonical,
            eeq,
            energy_two_body,
            energy_three_body,
            gradient,
            d4_cn_edges,
            eeq_cn_edges,
            pair_edges,
            atm_triples,
            c6_pairs,
            mu_d4,
            z0,
            eeq_db1,
            eeq_db2,
            eeq_db3,
            cn_d4,
            cn_eeq_raw,
            species,
            ref_count: model.ref_count,
            ref_c6: model.c6,
            gw_jets,
            damping_alp: damping.alp,
            cutoff_disp3: cutoff.disp3,
            cutoff_width_disp3: cutoff_widths[1],
            gamma_psi1,
            gamma_psi2,
            gamma_psi3: OnceLock::new(),
            gamma_pair_jets: OnceLock::new(),
            gamma_d4_cn_jets: OnceLock::new(),
            gamma_eeq_cn_jets: OnceLock::new(),
            gamma_atm_jets: OnceLock::new(),
        })
    }

    /// Total analytical D4 dispersion energy (`two_body + three_body`) in Hartree.
    pub fn energy(&self) -> f64 {
        self.energy_two_body + self.energy_three_body
    }

    /// Two-body and three-body dispersion energy components in Hartree.
    pub fn energy_components(&self) -> (f64, f64) {
        (self.energy_two_body, self.energy_three_body)
    }

    /// Analytical Cartesian energy gradient `(natoms, 3)` in Hartree/Bohr.
    pub fn gradient(&self) -> &Array2<f64> {
        &self.gradient
    }

    /// Analytical Cartesian Hessian `(natoms, natoms, 3, 3)` in Hartree/Bohr².
    pub fn hessian(&self) -> Result<Array4<f64>, String> {
        let dof = 3 * self.nat;
        let mat = self.assemble_gamma_real_matrix()?;
        let mut out = Array4::<f64>::zeros((self.nat, self.nat, 3, 3));
        for a in 0..self.nat {
            for alpha in 0..3 {
                let row = 3 * a + alpha;
                for b in 0..self.nat {
                    for beta in 0..3 {
                        let col = 3 * b + beta;
                        // Symmetrize floating-point roundoff (~1e-16).
                        out[[a, b, alpha, beta]] =
                            0.5 * (mat[row * dof + col] + mat[col * dof + row]);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Apply the analytical Cartesian Hessian to one `(natoms, 3)` displacement vector.
    pub fn hessian_vector(&self, direction: &Array2<f64>) -> Result<Array2<f64>, String> {
        if direction.dim() != (self.nat, 3) || direction.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "DFT-D4 Hessian direction must be finite with shape ({}, 3)",
                self.nat
            ));
        }
        let mut v = vec![0.0_f64; 3 * self.nat];
        for i in 0..self.nat {
            for axis in 0..3 {
                v[3 * i + axis] = direction[[i, axis]];
            }
        }
        let out = self.apply_gamma_real(&v, 1)?;
        Array2::from_shape_vec((self.nat, 3), out).map_err(|e| e.to_string())
    }

    /// Apply the analytical Cartesian Hessian to `nrhs` row directions `(nrhs, 3 * natoms)`.
    pub fn hessian_block(&self, directions: &Array2<f64>) -> Result<Array2<f64>, String> {
        let dof = 3 * self.nat;
        if directions.ncols() != dof || directions.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "DFT-D4 Hessian block directions must be finite with shape (nrhs, {dof})"
            ));
        }
        let nrhs = directions.nrows();
        if nrhs == 0 {
            return Ok(Array2::zeros((0, dof)));
        }
        // Pack into column-major input `v` of shape `(dof, nrhs)` stored row-major `v[d * nrhs + r]`.
        let mut v = vec![0.0_f64; dof * nrhs];
        for r in 0..nrhs {
            for d in 0..dof {
                v[d * nrhs + r] = directions[[r, d]];
            }
        }
        let hv = self.apply_gamma_real(&v, nrhs)?;
        let mut out = Array2::<f64>::zeros((nrhs, dof));
        for r in 0..nrhs {
            for d in 0..dof {
                out[[r, d]] = hv[d * nrhs + r];
            }
        }
        Ok(out)
    }

    /// Analytical primitive-cell Bloch dynamical force-constant matrix `(3 * natoms, 3 * natoms)`
    /// in Hartree/Bohr² at fractional wavevector `q_fractional`, using the phase convention
    /// $\Phi_{\alpha\beta}(\mathbf{q}) = \sum_{\mathbf{S}} H_{(a,\mathbf{0}),(b,\mathbf{S})} e^{-2\pi i \mathbf{q}\cdot\mathbf{S}}$.
    pub fn force_matrix_at_q(
        &self,
        q_fractional: [f64; 3],
    ) -> Result<Array2<Complex<f64>>, String> {
        if q_fractional.iter().any(|x| !x.is_finite()) {
            return Err("DFT-D4 force matrix q-point must be finite".into());
        }
        if self.periodic == PeriodicBoundary::None && q_fractional.iter().any(|&q| q != 0.0) {
            return Err(
                "nonzero q component along a nonperiodic DFT-D4 molecular direction".into(),
            );
        }
        let q_red = if self.periodic == PeriodicBoundary::Bulk {
            q_fractional.map(|q| q - q.round())
        } else {
            [0.0; 3]
        };
        let is_gamma = q_red.iter().all(|q| q.abs() <= 1.0e-14);
        let dof = 3 * self.nat;

        let mut matrix = if is_gamma {
            let real_mat = self.assemble_gamma_real_matrix()?;
            Array2::from_shape_fn((dof, dof), |(r, c)| {
                Complex::new(0.5 * (real_mat[r * dof + c] + real_mat[c * dof + r]), 0.0)
            })
        } else {
            let (q_psi0, q_psi1, q_psi2) =
                build_bloch_coulomb_tables(&self.canonical, &self.eeq, q_red)?;
            let a_q = DMatrix::from_fn(self.nat, self.nat, |r, c| q_psi0[r * self.nat + c]);
            let lu_q = a_q.lu();
            let solve_q =
                |rhs: &[Complex<f64>], nrhs: usize| -> Result<Vec<Complex<f64>>, String> {
                    let rhs_mat = DMatrix::from_fn(self.nat, nrhs, |r, k| rhs[r * nrhs + k]);
                    let sol = lu_q
                        .solve(&rhs_mat)
                        .ok_or_else(|| "periodic Bloch EEQ linear solve failed".to_string())?;
                    let mut out = vec![Complex::new(0.0, 0.0); self.nat * nrhs];
                    for r in 0..self.nat {
                        for k in 0..nrhs {
                            let val = sol[(r, k)];
                            if !val.re.is_finite() || !val.im.is_finite() {
                                return Err("nonfinite periodic Bloch EEQ charge response".into());
                            }
                            out[r * nrhs + k] = val;
                        }
                    }
                    Ok(out)
                };
            let raw = self.assemble_bloch_matrix(q_red, &q_psi1, &q_psi2, &solve_q)?;
            let mut m = Array2::from_shape_fn((dof, dof), |(r, c)| raw[r * dof + c]);
            // Apply origin-cell unitary gauge if input coordinates crossed periodic boundaries.
            if self.wrap_shifts.iter().any(|s| *s != [0, 0, 0]) {
                let atom_phases: Vec<Complex<f64>> = self
                    .wrap_shifts
                    .iter()
                    .map(|s| {
                        let angle = -TAU
                            * (q_fractional[0] * f64::from(s[0])
                                + q_fractional[1] * f64::from(s[1])
                                + q_fractional[2] * f64::from(s[2]));
                        Complex::<f64>::phase(angle)
                    })
                    .collect();
                for i in 0..self.nat {
                    let pi = atom_phases[i];
                    for j in 0..self.nat {
                        let factor = pi * atom_phases[j].conj();
                        for a in 0..3 {
                            for b in 0..3 {
                                m[[3 * i + a, 3 * j + b]] *= factor;
                            }
                        }
                    }
                }
            }
            // Enforce exact numerical Hermiticity (removing ~1e-16 roundoff).
            for r in 0..dof {
                m[[r, r]] = Complex::new(m[[r, r]].re, 0.0);
                for c in 0..r {
                    let avg = (m[[r, c]] + m[[c, r]].conj()) * 0.5;
                    m[[r, c]] = avg;
                    m[[c, r]] = avg.conj();
                }
            }
            m
        };

        if matrix
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("nonfinite DFT-D4 monochromatic force matrix".into());
        }
        for r in 0..dof {
            matrix[[r, r]].im = 0.0;
        }
        Ok(matrix)
    }

    fn solve_gamma_real_batch(&self, rhs: &[f64], cols: usize) -> Result<Vec<f64>, String> {
        let rhs_mat = DMatrix::from_fn(self.nat, cols, |i, k| rhs[i * cols + k]);
        let sol = self
            .eeq
            .solve_zero_sum_batch(&rhs_mat)
            .ok_or_else(|| "DFT-D4 EEQ batched tangent linear solve failed".to_string())?;
        let mut out = vec![0.0_f64; self.nat * cols];
        for i in 0..self.nat {
            let row = i * cols;
            for k in 0..cols {
                out[row + k] = sol[(i, k)];
            }
        }
        Ok(out)
    }

    fn assemble_gamma_real_matrix(&self) -> Result<Vec<f64>, String> {
        let solve_real = |rhs: &[f64], cols: usize| self.solve_gamma_real_batch(rhs, cols);
        self.assemble_bloch_matrix([0.0; 3], &self.gamma_psi1, &self.gamma_psi2, &solve_real)
    }

    /// Factored analytical `(3*nat, 3*nat)` Bloch / Gamma force-constant matrix assembly.
    ///
    /// Exploits the exact sparse-stencil + `(nat, nat)` intermediate CN/charge bottleneck
    /// of DFT-D4 so 2-body pairs and 3-body ATM triples scatter in `O(N_pairs + N_triples)`
    /// independent of `3*nat`, followed by dense `(dof, nat) * (nat, dof)` contractions.
    fn assemble_bloch_matrix<T, F>(
        &self,
        q_red: [f64; 3],
        q_psi1: &[Vector3<T>],
        q_psi2: &[Matrix3<T>],
        solve_eeq: &F,
    ) -> Result<Vec<T>, String>
    where
        T: ResponseScalar,
        F: Fn(&[T], usize) -> Result<Vec<T>, String>,
    {
        let nat = self.nat;
        let dof = 3 * nat;
        let shift_phase = |s: [i32; 3]| -> T {
            let angle = -TAU
                * (q_red[0] * f64::from(s[0])
                    + q_red[1] * f64::from(s[1])
                    + q_red[2] * f64::from(s[2]));
            T::phase(angle)
        };

        // 1. Forward D4 and EEQ CN Jacobians on identity displacements: O(N_edges).
        let mut d_cn_d4 = vec![T::zero(); nat * dof];
        forward_cn_edges_identity(&self.d4_cn_edges, dof, &shift_phase, &mut d_cn_d4);

        let mut d_cn_eeq = vec![T::zero(); nat * dof];
        forward_cn_edges_identity(&self.eeq_cn_edges, dof, &shift_phase, &mut d_cn_eeq);

        let q0 = self.eeq.charges();
        let m_q_v = apply_coulomb_first_deriv_identity(nat, q0, &self.gamma_psi1, q_psi1);
        let mut rhs_q = vec![T::zero(); nat * dof];
        for i in 0..nat {
            let db1 = self.eeq_db1[i];
            let base = i * dof;
            for k in 0..dof {
                rhs_q[base + k] = d_cn_eeq[base + k] * db1 - m_q_v[base + k];
            }
        }
        let d_q = solve_eeq(&rhs_q, dof)?;

        // 2. Factored O(N_pairs + N_triples) pass accumulating direct r-r blocks and
        //    compact (dof x nat) / (nat x nat) CN & charge coupling matrices.
        let mut out_r = vec![T::zero(); dof * dof];
        let mut j_rc = vec![T::zero(); dof * nat];
        let mut j_rq = vec![T::zero(); dof * nat];
        let mut out_cn = vec![T::zero(); nat * dof];
        let mut out_q = vec![T::zero(); nat * dof];
        let mut h_cc = vec![T::zero(); nat * nat];
        let mut h_cq = vec![T::zero(); nat * nat];
        let mut h_qc = vec![T::zero(); nat * nat];
        let mut h_qq = vec![T::zero(); nat * nat];

        for edge in &self.pair_edges {
            let i = edge.i;
            let j = edge.j;
            let psi = shift_phase(edge.shift);
            let psi_conj = psi.conj();
            let c6 = self.c6_pairs[i * nat + j];
            let lateral_scale = c6.val * edge.f1 / edge.distance;
            let rad2_scale = c6.val * edge.f2;
            let u = edge.unit;

            for &(col_atom, mult) in &[(i, T::from_real(1.0)), (j, -psi)] {
                for beta in 0..3 {
                    let k = 3 * col_atom + beta;
                    let dot_r = mult * u[beta];
                    let dot_p_r = dot_r * rad2_scale;
                    for alpha in 0..3 {
                        let dw_alpha = if alpha == beta { mult } else { T::zero() };
                        let dg = dot_p_r * u[alpha] + (dw_alpha - dot_r * u[alpha]) * lateral_scale;
                        out_r[(3 * i + alpha) * dof + k] += dg;
                        out_r[(3 * j + alpha) * dof + k] -= psi_conj * dg;
                    }
                    let dk0 = dot_r * edge.f1;
                    out_cn[i * dof + k] += dk0 * c6.c0;
                    out_q[i * dof + k] += dk0 * c6.q0;
                    out_cn[j * dof + k] += psi_conj * (dk0 * c6.c1);
                    out_q[j * dof + k] += psi_conj * (dk0 * c6.q1);
                }
            }

            for alpha in 0..3 {
                let fu = edge.f1 * u[alpha];
                let ri = (3 * i + alpha) * nat;
                let rj = (3 * j + alpha) * nat;
                j_rc[ri + i] += T::from_real(fu * c6.c0);
                j_rc[ri + j] += psi * (fu * c6.c1);
                j_rc[rj + i] -= psi_conj * (fu * c6.c0);
                j_rc[rj + j] -= T::from_real(fu * c6.c1);

                j_rq[ri + i] += T::from_real(fu * c6.q0);
                j_rq[ri + j] += psi * (fu * c6.q1);
                j_rq[rj + i] -= psi_conj * (fu * c6.q0);
                j_rq[rj + j] -= T::from_real(fu * c6.q1);
            }

            let f0 = edge.f0;
            h_cc[i * nat + i] += T::from_real(c6.c0c0 * f0);
            h_cc[i * nat + j] += psi * (c6.c0c1 * f0);
            h_cc[j * nat + i] += psi_conj * (c6.c0c1 * f0);
            h_cc[j * nat + j] += T::from_real(c6.c1c1 * f0);

            h_cq[i * nat + i] += T::from_real(c6.c0q0 * f0);
            h_cq[i * nat + j] += psi * (c6.c0q1 * f0);
            h_cq[j * nat + i] += psi_conj * (c6.q0c1 * f0);
            h_cq[j * nat + j] += T::from_real(c6.c1q1 * f0);

            h_qc[i * nat + i] += T::from_real(c6.c0q0 * f0);
            h_qc[i * nat + j] += psi * (c6.q0c1 * f0);
            h_qc[j * nat + i] += psi_conj * (c6.c0q1 * f0);
            h_qc[j * nat + j] += T::from_real(c6.c1q1 * f0);

            h_qq[i * nat + i] += T::from_real(c6.q0q0 * f0);
            h_qq[i * nat + j] += psi * (c6.q0q1 * f0);
            h_qq[j * nat + i] += psi_conj * (c6.q0q1 * f0);
            h_qq[j * nat + j] += T::from_real(c6.q1q1 * f0);
        }

        const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for triple in &self.atm_triples {
            let psi = [
                T::from_real(1.0),
                shift_phase(triple.shift_j),
                shift_phase(triple.shift_k),
            ];
            let psi_conj = [psi[0].conj(), psi[1].conj(), psi[2].conj()];
            let atoms = triple.atoms;

            // Direct coordinate perturbation along each of the 3 vertex slots x 3 axes (9 columns).
            for slot_p in 0..3 {
                let ps_p = psi[slot_p];
                for beta in 0..3 {
                    let k = 3 * atoms[slot_p] + beta;
                    let mut dw = [[T::zero(); 3]; 3];
                    let mut dot_r = [T::zero(); 3];
                    for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                        if sa == slot_p {
                            dw[e][beta] += ps_p;
                        }
                        if sb == slot_p {
                            dw[e][beta] -= ps_p;
                        }
                        dot_r[e] = dw[e][beta] * triple.units[e][beta];
                    }
                    let dot_frad = dot_r[0] * triple.radial_1[0]
                        + dot_r[1] * triple.radial_1[1]
                        + dot_r[2] * triple.radial_1[2];

                    for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                        let d_rad_e = dot_r[0] * triple.radial_2[e][0]
                            + dot_r[1] * triple.radial_2[e][1]
                            + dot_r[2] * triple.radial_2[e][2];
                        let dot_p = d_rad_e * triple.c9_val;
                        let lat = triple.radial_1[e] * triple.c9_val / triple.distances[e];
                        let u = triple.units[e];
                        let dg0 = dot_p * u[0] + (dw[e][0] - dot_r[e] * u[0]) * lat;
                        let dg1 = dot_p * u[1] + (dw[e][1] - dot_r[e] * u[1]) * lat;
                        let dg2 = dot_p * u[2] + (dw[e][2] - dot_r[e] * u[2]) * lat;

                        let ca = psi_conj[sa];
                        let cb = psi_conj[sb];
                        let aa = atoms[sa];
                        let ab = atoms[sb];
                        out_r[(3 * aa) * dof + k] += ca * dg0;
                        out_r[(3 * aa + 1) * dof + k] += ca * dg1;
                        out_r[(3 * aa + 2) * dof + k] += ca * dg2;
                        out_r[(3 * ab) * dof + k] -= cb * dg0;
                        out_r[(3 * ab + 1) * dof + k] -= cb * dg1;
                        out_r[(3 * ab + 2) * dof + k] -= cb * dg2;
                    }
                    for s in 0..3 {
                        out_cn[atoms[s] * dof + k] += psi_conj[s] * (dot_frad * triple.c9_1[s]);
                    }
                }
            }

            // CN-coupled blocks (no column loop).
            for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                let ca = psi_conj[sa];
                let cb = psi_conj[sb];
                let aa = atoms[sa];
                let ab = atoms[sb];
                let u = triple.units[e];
                let r1 = triple.radial_1[e];
                for t in 0..3 {
                    let coeff = r1 * triple.c9_1[t];
                    let ca_pt = ca * psi[t];
                    let cb_pt = cb * psi[t];
                    let at = atoms[t];
                    for alpha in 0..3 {
                        let c_alpha = coeff * u[alpha];
                        j_rc[(3 * aa + alpha) * nat + at] += ca_pt * c_alpha;
                        j_rc[(3 * ab + alpha) * nat + at] -= cb_pt * c_alpha;
                    }
                }
            }
            for s in 0..3 {
                let cs = psi_conj[s];
                let r_s = atoms[s] * nat;
                for t in 0..3 {
                    h_cc[r_s + atoms[t]] += (cs * psi[t]) * (triple.radial_val * triple.c9_2[s][t]);
                }
            }
        }

        // Cache-friendly row-major sparse-outer / SIMD-inner contractions for CN & charge couplings.
        matmul_add(&mut out_r, &j_rc, &d_cn_d4, dof, nat, dof);
        matmul_add(&mut out_r, &j_rq, &d_q, dof, nat, dof);
        matmul_add(&mut out_cn, &h_cc, &d_cn_d4, nat, nat, dof);
        matmul_add(&mut out_cn, &h_cq, &d_q, nat, nat, dof);
        matmul_add(&mut out_q, &h_qc, &d_cn_d4, nat, nat, dof);
        matmul_add(&mut out_q, &h_qq, &d_q, nat, nat, dof);

        // 3. Backward D4 CN chain + CN radial curvature.
        backward_cn_edges_identity(
            &self.d4_cn_edges,
            &self.mu_d4,
            &out_cn,
            dof,
            &shift_phase,
            &mut out_r,
        );

        // 4. EEQ adjoint tangent solve: A(q) d_z = out_q - M_z(q).
        let m_z_v = apply_coulomb_first_deriv_identity(nat, &self.z0, &self.gamma_psi1, q_psi1);
        let mut rhs_z = vec![T::zero(); nat * dof];
        for idx in 0..(nat * dof) {
            rhs_z[idx] = out_q[idx] - m_z_v[idx];
        }
        let d_z = solve_eeq(&rhs_z, dof)?;

        // 5. Backward EEQ CN chain + smooth-cap second derivative + CN radial curvature.
        let mut mu_eeq0 = vec![0.0_f64; nat];
        let mut d_mu_eeq = vec![T::zero(); nat * dof];
        for i in 0..nat {
            mu_eeq0[i] = self.z0[i] * self.eeq_db1[i];
            let z_db2 = self.z0[i] * self.eeq_db2[i];
            let db1 = self.eeq_db1[i];
            let base = i * dof;
            for k in 0..dof {
                d_mu_eeq[base + k] = d_z[base + k] * db1 + d_cn_eeq[base + k] * z_db2;
            }
        }
        backward_cn_edges_identity(
            &self.eeq_cn_edges,
            &mu_eeq0,
            &d_mu_eeq,
            dof,
            &shift_phase,
            &mut out_r,
        );

        // 6. Factored EEQ Coulomb variation (O(nat^2) direct + row-major remote coupling).
        let mut gq_z_mat = vec![T::zero(); dof * nat];
        let mut gq_q_mat = vec![T::zero(); dof * nat];
        for i in 0..nat {
            let qi0 = q0[i];
            let zi0 = self.z0[i];
            let mut g_gamma_q_sum = Vector3::<f64>::zeros();
            let mut g_gamma_z_sum = Vector3::<f64>::zeros();
            let mut h_gamma_w_sum = Matrix3::<f64>::zeros();

            for b in 0..nat {
                let qb0 = q0[b];
                let zb0 = self.z0[b];
                let w0 = zi0 * qb0 + qi0 * zb0;
                let g_gamma = self.gamma_psi1[i * nat + b];
                let g_q = q_psi1[i * nat + b];
                let h_gamma = self.gamma_psi2[i * nat + b];
                let h_q = q_psi2[i * nat + b];

                g_gamma_q_sum += g_gamma * qb0;
                g_gamma_z_sum += g_gamma * zb0;
                h_gamma_w_sum += h_gamma * w0;

                for axis in 0..3 {
                    let r = 3 * i + axis;
                    gq_z_mat[r * nat + b] = g_q[axis] * zi0;
                    gq_q_mat[r * nat + b] = g_q[axis] * qi0;
                    let row_base = r * dof;
                    for beta in 0..3 {
                        out_r[row_base + 3 * b + beta] += h_q[(axis, beta)] * w0;
                    }
                }
            }

            for axis in 0..3 {
                let row_base = (3 * i + axis) * dof;
                for beta in 0..3 {
                    out_r[row_base + 3 * i + beta] -= T::from_real(h_gamma_w_sum[(axis, beta)]);
                }
                let gq_s = g_gamma_q_sum[axis];
                let gz_s = g_gamma_z_sum[axis];
                let i_base = i * dof;
                for k in 0..dof {
                    out_r[row_base + k] += d_z[i_base + k] * gq_s + d_q[i_base + k] * gz_s;
                }
            }
        }

        matmul_add(&mut out_r, &gq_z_mat, &d_q, dof, nat, dof);
        matmul_add(&mut out_r, &gq_q_mat, &d_z, dof, nat, dof);

        if out_r.iter().any(|x| !x.is_finite_scalar()) {
            return Err("nonfinite DFT-D4 analytical second-derivative response".into());
        }
        Ok(out_r)
    }

    fn apply_gamma_real(&self, v: &[f64], nrhs: usize) -> Result<Vec<f64>, String> {
        let solve_real = |rhs: &[f64], cols: usize| self.solve_gamma_real_batch(rhs, cols);
        self.apply_bloch_operator(
            [0.0; 3],
            v,
            nrhs,
            &self.gamma_psi1,
            &self.gamma_psi2,
            &solve_real,
        )
    }

    fn apply_bloch_operator<T, F>(
        &self,
        q_red: [f64; 3],
        v: &[T],
        nrhs: usize,
        q_psi1: &[Vector3<T>],
        q_psi2: &[Matrix3<T>],
        solve_eeq: &F,
    ) -> Result<Vec<T>, String>
    where
        T: ResponseScalar,
        F: Fn(&[T], usize) -> Result<Vec<T>, String>,
    {
        let nat = self.nat;
        let dof = 3 * nat;
        debug_assert_eq!(v.len(), dof * nrhs);

        let shift_phase = |s: [i32; 3]| -> T {
            let angle = -TAU
                * (q_red[0] * f64::from(s[0])
                    + q_red[1] * f64::from(s[1])
                    + q_red[2] * f64::from(s[2]));
            T::phase(angle)
        };

        // 1. Forward D4 CN tangent: d_cn_d4 = J_cn(q) * V.
        let mut d_cn_d4 = vec![T::zero(); nat * nrhs];
        forward_cn_edges(&self.d4_cn_edges, v, nrhs, &shift_phase, &mut d_cn_d4);

        // 2. Forward EEQ CN tangent & charge tangent solve: A(q) d_q = diag(db1) d_cn_eeq - M_q(q) V.
        let mut d_cn_eeq = vec![T::zero(); nat * nrhs];
        forward_cn_edges(&self.eeq_cn_edges, v, nrhs, &shift_phase, &mut d_cn_eeq);

        let q0 = self.eeq.charges();
        let m_q_v = apply_coulomb_first_deriv(nat, q0, &self.gamma_psi1, q_psi1, v, nrhs);
        let mut rhs_q = vec![T::zero(); nat * nrhs];
        for i in 0..nat {
            let db1 = self.eeq_db1[i];
            let base = i * nrhs;
            for k in 0..nrhs {
                rhs_q[base + k] = d_cn_eeq[base + k] * db1 - m_q_v[base + k];
            }
        }
        let d_q = solve_eeq(&rhs_q, nrhs)?;

        // 3. Single pass over 2-body dispersion pairs and 3-body ATM triples.
        let mut out_r = vec![T::zero(); dof * nrhs];
        let mut out_cn = vec![T::zero(); nat * nrhs];
        let mut out_q = vec![T::zero(); nat * nrhs];

        for edge in &self.pair_edges {
            let i = edge.i;
            let j = edge.j;
            let psi = shift_phase(edge.shift);
            let psi_conj = psi.conj();
            let c6 = self.c6_pairs[i * nat + j];
            let inv_r = 1.0 / edge.distance;
            let lateral_scale = c6.val * edge.f1 * inv_r;
            let u = edge.unit;

            for k in 0..nrhs {
                let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
                let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
                let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
                let dot_r = dw0 * u[0] + dw1 * u[1] + dw2 * u[2];

                let dc0 = d_cn_d4[i * nrhs + k];
                let dq0 = d_q[i * nrhs + k];
                let dc1 = psi * d_cn_d4[j * nrhs + k];
                let dq1 = psi * d_q[j * nrhs + k];

                let dot_c6 = dc0 * c6.c0 + dq0 * c6.q0 + dc1 * c6.c1 + dq1 * c6.q1;
                let dot_p = dot_r * (c6.val * edge.f2) + dot_c6 * edge.f1;

                let dg0 = dot_p * u[0] + (dw0 - dot_r * u[0]) * lateral_scale;
                let dg1 = dot_p * u[1] + (dw1 - dot_r * u[1]) * lateral_scale;
                let dg2 = dot_p * u[2] + (dw2 - dot_r * u[2]) * lateral_scale;

                out_r[(3 * i) * nrhs + k] += dg0;
                out_r[(3 * i + 1) * nrhs + k] += dg1;
                out_r[(3 * i + 2) * nrhs + k] += dg2;
                out_r[(3 * j) * nrhs + k] -= psi_conj * dg0;
                out_r[(3 * j + 1) * nrhs + k] -= psi_conj * dg1;
                out_r[(3 * j + 2) * nrhs + k] -= psi_conj * dg2;

                let dk0 = dot_r * edge.f1;
                let d_dc0 = dk0 * c6.c0
                    + (dc0 * c6.c0c0 + dq0 * c6.c0q0 + dc1 * c6.c0c1 + dq1 * c6.c0q1) * edge.f0;
                let d_dq0 = dk0 * c6.q0
                    + (dc0 * c6.c0q0 + dq0 * c6.q0q0 + dc1 * c6.q0c1 + dq1 * c6.q0q1) * edge.f0;
                let d_dc1 = dk0 * c6.c1
                    + (dc0 * c6.c0c1 + dq0 * c6.q0c1 + dc1 * c6.c1c1 + dq1 * c6.c1q1) * edge.f0;
                let d_dq1 = dk0 * c6.q1
                    + (dc0 * c6.c0q1 + dq0 * c6.q0q1 + dc1 * c6.c1q1 + dq1 * c6.q1q1) * edge.f0;

                out_cn[i * nrhs + k] += d_dc0;
                out_q[i * nrhs + k] += d_dq0;
                out_cn[j * nrhs + k] += psi_conj * d_dc1;
                out_q[j * nrhs + k] += psi_conj * d_dq1;
            }
        }

        const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for triple in &self.atm_triples {
            let psi = [
                T::from_real(1.0),
                shift_phase(triple.shift_j),
                shift_phase(triple.shift_k),
            ];
            let psi_conj = [psi[0].conj(), psi[1].conj(), psi[2].conj()];
            let atoms = triple.atoms;

            for k in 0..nrhs {
                let mut w = [[T::zero(); 3]; 3];
                let mut dc = [T::zero(); 3];
                for s in 0..3 {
                    let ps = psi[s];
                    let a = atoms[s];
                    w[s][0] = ps * v[(3 * a) * nrhs + k];
                    w[s][1] = ps * v[(3 * a + 1) * nrhs + k];
                    w[s][2] = ps * v[(3 * a + 2) * nrhs + k];
                    dc[s] = ps * d_cn_d4[a * nrhs + k];
                }

                let mut dw = [[T::zero(); 3]; 3];
                let mut dot_r = [T::zero(); 3];
                for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                    dw[e][0] = w[sa][0] - w[sb][0];
                    dw[e][1] = w[sa][1] - w[sb][1];
                    dw[e][2] = w[sa][2] - w[sb][2];
                    let u = triple.units[e];
                    dot_r[e] = dw[e][0] * u[0] + dw[e][1] * u[1] + dw[e][2] * u[2];
                }

                let dot_frad = dot_r[0] * triple.radial_1[0]
                    + dot_r[1] * triple.radial_1[1]
                    + dot_r[2] * triple.radial_1[2];
                let dot_c9 =
                    dc[0] * triple.c9_1[0] + dc[1] * triple.c9_1[1] + dc[2] * triple.c9_1[2];

                for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                    let d_rad_e = dot_r[0] * triple.radial_2[e][0]
                        + dot_r[1] * triple.radial_2[e][1]
                        + dot_r[2] * triple.radial_2[e][2];
                    let dot_p = d_rad_e * triple.c9_val + dot_c9 * triple.radial_1[e];
                    let lat = triple.radial_1[e] * triple.c9_val / triple.distances[e];
                    let u = triple.units[e];
                    let dg0 = dot_p * u[0] + (dw[e][0] - dot_r[e] * u[0]) * lat;
                    let dg1 = dot_p * u[1] + (dw[e][1] - dot_r[e] * u[1]) * lat;
                    let dg2 = dot_p * u[2] + (dw[e][2] - dot_r[e] * u[2]) * lat;

                    let ca = psi_conj[sa];
                    let cb = psi_conj[sb];
                    let aa = atoms[sa];
                    let ab = atoms[sb];
                    out_r[(3 * aa) * nrhs + k] += ca * dg0;
                    out_r[(3 * aa + 1) * nrhs + k] += ca * dg1;
                    out_r[(3 * aa + 2) * nrhs + k] += ca * dg2;
                    out_r[(3 * ab) * nrhs + k] -= cb * dg0;
                    out_r[(3 * ab + 1) * nrhs + k] -= cb * dg1;
                    out_r[(3 * ab + 2) * nrhs + k] -= cb * dg2;
                }

                for s in 0..3 {
                    let d_c9_s = dc[0] * triple.c9_2[s][0]
                        + dc[1] * triple.c9_2[s][1]
                        + dc[2] * triple.c9_2[s][2];
                    let dot_ds = dot_frad * triple.c9_1[s] + d_c9_s * triple.radial_val;
                    out_cn[atoms[s] * nrhs + k] += psi_conj[s] * dot_ds;
                }
            }
        }

        // 4. Backward D4 CN chain + CN radial curvature.
        backward_cn_edges(
            &self.d4_cn_edges,
            &self.mu_d4,
            &out_cn,
            v,
            nrhs,
            &shift_phase,
            &mut out_r,
        );

        // 5. EEQ adjoint tangent solve: A(q) d_z = out_q - M_z(q) V.
        let m_z_v = apply_coulomb_first_deriv(nat, &self.z0, &self.gamma_psi1, q_psi1, v, nrhs);
        let mut rhs_z = vec![T::zero(); nat * nrhs];
        for idx in 0..(nat * nrhs) {
            rhs_z[idx] = out_q[idx] - m_z_v[idx];
        }
        let d_z = solve_eeq(&rhs_z, nrhs)?;

        // 6. Backward EEQ CN chain + smooth-cap second derivative + CN radial curvature.
        let mut mu_eeq0 = vec![0.0_f64; nat];
        let mut d_mu_eeq = vec![T::zero(); nat * nrhs];
        for i in 0..nat {
            mu_eeq0[i] = self.z0[i] * self.eeq_db1[i];
            let z_db2 = self.z0[i] * self.eeq_db2[i];
            let db1 = self.eeq_db1[i];
            let base = i * nrhs;
            for k in 0..nrhs {
                d_mu_eeq[base + k] = d_z[base + k] * db1 + d_cn_eeq[base + k] * z_db2;
            }
        }
        backward_cn_edges(
            &self.eeq_cn_edges,
            &mu_eeq0,
            &d_mu_eeq,
            v,
            nrhs,
            &shift_phase,
            &mut out_r,
        );

        // 7. EEQ Coulomb variation (charge-adjoint variations + second derivative of Coulomb kernel).
        for i in 0..nat {
            let qi0 = q0[i];
            let zi0 = self.z0[i];
            for b in 0..nat {
                let qb0 = q0[b];
                let zb0 = self.z0[b];
                let w0 = zi0 * qb0 + qi0 * zb0;
                let g_gamma = self.gamma_psi1[i * nat + b];
                let g_q = q_psi1[i * nat + b];
                let h_gamma = self.gamma_psi2[i * nat + b];
                let h_q = q_psi2[i * nat + b];

                for k in 0..nrhs {
                    let dzi = d_z[i * nrhs + k];
                    let dqi = d_q[i * nrhs + k];
                    let dzb = d_z[b * nrhs + k];
                    let dqb = d_q[b * nrhs + k];

                    let w_local = dzi * qb0 + dqi * zb0;
                    let w_remote = dqb * zi0 + dzb * qi0;

                    let ui0 = v[(3 * i) * nrhs + k];
                    let ui1 = v[(3 * i + 1) * nrhs + k];
                    let ui2 = v[(3 * i + 2) * nrhs + k];
                    let ub0 = v[(3 * b) * nrhs + k];
                    let ub1 = v[(3 * b + 1) * nrhs + k];
                    let ub2 = v[(3 * b + 2) * nrhs + k];

                    for axis in 0..3 {
                        let h_ub =
                            h_q[(axis, 0)] * ub0 + h_q[(axis, 1)] * ub1 + h_q[(axis, 2)] * ub2;
                        let h_ui = ui0 * h_gamma[(axis, 0)]
                            + ui1 * h_gamma[(axis, 1)]
                            + ui2 * h_gamma[(axis, 2)];
                        out_r[(3 * i + axis) * nrhs + k] +=
                            w_local * g_gamma[axis] + g_q[axis] * w_remote + (h_ub - h_ui) * w0;
                    }
                }
            }
        }

        if out_r.iter().any(|x| !x.is_finite_scalar()) {
            return Err("nonfinite DFT-D4 analytical second-derivative response".into());
        }
        Ok(out_r)
    }
}

fn matmul_add<T: ResponseScalar>(
    out: &mut [T],
    a: &[T],
    b: &[T],
    m: usize,
    k_dim: usize,
    n: usize,
) {
    let zero = T::zero();
    for r in 0..m {
        let out_row = &mut out[r * n..(r + 1) * n];
        let a_row = &a[r * k_dim..(r + 1) * k_dim];
        for (p, &a_rp) in a_row.iter().enumerate() {
            if a_rp == zero {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (dst, &b_pc) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += a_rp * b_pc;
            }
        }
    }
}

fn forward_cn_edges_identity<T: ResponseScalar>(
    edges: &[RadialEdge],
    dof: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    d_cn: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let f1 = edge.f1;
        for alpha in 0..3 {
            let dc_i = T::from_real(f1 * u[alpha]);
            let ki = 3 * i + alpha;
            d_cn[i * dof + ki] += dc_i;
            d_cn[j * dof + ki] += psi_conj * dc_i;

            let dc_j = -psi * (f1 * u[alpha]);
            let kj = 3 * j + alpha;
            d_cn[i * dof + kj] += dc_j;
            d_cn[j * dof + kj] += psi_conj * dc_j;
        }
    }
}

fn backward_cn_edges_identity<T: ResponseScalar>(
    edges: &[RadialEdge],
    mu0: &[f64],
    d_mu: &[T],
    dof: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    out_r: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let mu_sum = mu0[i] + mu0[j];
        let lat = mu_sum * edge.f1 / edge.distance;
        let rad2 = mu_sum * edge.f2;

        // Direct coordinate curvature touches only 6 columns (3*i..+3 and 3*j..+3).
        for &(col_atom, mult) in &[(i, T::from_real(1.0)), (j, -psi)] {
            for beta in 0..3 {
                let k = 3 * col_atom + beta;
                let dot_r = mult * u[beta];
                let dot_p_r = dot_r * rad2;
                for alpha in 0..3 {
                    let dw_alpha = if alpha == beta { mult } else { T::zero() };
                    let dg = dot_p_r * u[alpha] + (dw_alpha - dot_r * u[alpha]) * lat;
                    out_r[(3 * i + alpha) * dof + k] += dg;
                    out_r[(3 * j + alpha) * dof + k] -= psi_conj * dg;
                }
            }
        }

        // CN-chain gradient scatter across all columns k.
        let i_mu = i * dof;
        let j_mu = j * dof;
        let f1_u = [edge.f1 * u[0], edge.f1 * u[1], edge.f1 * u[2]];
        for k in 0..dof {
            let dot_mu = d_mu[i_mu + k] + psi * d_mu[j_mu + k];
            let dg0 = dot_mu * f1_u[0];
            let dg1 = dot_mu * f1_u[1];
            let dg2 = dot_mu * f1_u[2];
            out_r[(3 * i) * dof + k] += dg0;
            out_r[(3 * i + 1) * dof + k] += dg1;
            out_r[(3 * i + 2) * dof + k] += dg2;
            out_r[(3 * j) * dof + k] -= psi_conj * dg0;
            out_r[(3 * j + 1) * dof + k] -= psi_conj * dg1;
            out_r[(3 * j + 2) * dof + k] -= psi_conj * dg2;
        }
    }
}

fn apply_coulomb_first_deriv_identity<T: ResponseScalar>(
    nat: usize,
    y: &[f64],
    gamma_psi1: &[Vector3<f64>],
    q_psi1: &[Vector3<T>],
) -> Vec<T> {
    let dof = 3 * nat;
    let mut out = vec![T::zero(); nat * dof];
    for i in 0..nat {
        let mut local_sum = Vector3::<f64>::zeros();
        let row_out = i * dof;
        for b in 0..nat {
            let yb = y[b];
            if yb == 0.0 {
                continue;
            }
            local_sum += gamma_psi1[i * nat + b] * yb;
            let gq = q_psi1[i * nat + b];
            out[row_out + 3 * b] += gq[0] * yb;
            out[row_out + 3 * b + 1] += gq[1] * yb;
            out[row_out + 3 * b + 2] += gq[2] * yb;
        }
        out[row_out + 3 * i] -= T::from_real(local_sum[0]);
        out[row_out + 3 * i + 1] -= T::from_real(local_sum[1]);
        out[row_out + 3 * i + 2] -= T::from_real(local_sum[2]);
    }
    out
}

fn forward_cn_edges<T: ResponseScalar>(
    edges: &[RadialEdge],
    v: &[T],
    nrhs: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    d_cn: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let f1 = edge.f1;
        for k in 0..nrhs {
            let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
            let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
            let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
            let dc = (dw0 * u[0] + dw1 * u[1] + dw2 * u[2]) * f1;
            d_cn[i * nrhs + k] += dc;
            d_cn[j * nrhs + k] += psi_conj * dc;
        }
    }
}

fn backward_cn_edges<T: ResponseScalar>(
    edges: &[RadialEdge],
    mu0: &[f64],
    d_mu: &[T],
    v: &[T],
    nrhs: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    out_r: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let mu_sum = mu0[i] + mu0[j];
        let lat = mu_sum * edge.f1 / edge.distance;
        let rad2 = mu_sum * edge.f2;
        for k in 0..nrhs {
            let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
            let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
            let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
            let dot_r = dw0 * u[0] + dw1 * u[1] + dw2 * u[2];
            let dot_mu = d_mu[i * nrhs + k] + psi * d_mu[j * nrhs + k];
            let dot_p = dot_r * rad2 + dot_mu * edge.f1;

            let dg0 = dot_p * u[0] + (dw0 - dot_r * u[0]) * lat;
            let dg1 = dot_p * u[1] + (dw1 - dot_r * u[1]) * lat;
            let dg2 = dot_p * u[2] + (dw2 - dot_r * u[2]) * lat;

            out_r[(3 * i) * nrhs + k] += dg0;
            out_r[(3 * i + 1) * nrhs + k] += dg1;
            out_r[(3 * i + 2) * nrhs + k] += dg2;
            out_r[(3 * j) * nrhs + k] -= psi_conj * dg0;
            out_r[(3 * j + 1) * nrhs + k] -= psi_conj * dg1;
            out_r[(3 * j + 2) * nrhs + k] -= psi_conj * dg2;
        }
    }
}

fn apply_coulomb_first_deriv<T: ResponseScalar>(
    nat: usize,
    y: &[f64],
    gamma_psi1: &[Vector3<f64>],
    q_psi1: &[Vector3<T>],
    v: &[T],
    nrhs: usize,
) -> Vec<T> {
    let mut out = vec![T::zero(); nat * nrhs];
    for i in 0..nat {
        for b in 0..nat {
            let yb = y[b];
            if yb == 0.0 {
                continue;
            }
            let g0 = gamma_psi1[i * nat + b];
            let gq = q_psi1[i * nat + b];
            for k in 0..nrhs {
                let ui0 = v[(3 * i) * nrhs + k];
                let ui1 = v[(3 * i + 1) * nrhs + k];
                let ui2 = v[(3 * i + 2) * nrhs + k];
                let ub0 = v[(3 * b) * nrhs + k];
                let ub1 = v[(3 * b + 1) * nrhs + k];
                let ub2 = v[(3 * b + 2) * nrhs + k];

                let remote = gq[0] * ub0 + gq[1] * ub1 + gq[2] * ub2;
                let local = ui0 * g0[0] + ui1 * g0[1] + ui2 * g0[2];
                out[i * nrhs + k] += (remote - local) * yb;
            }
        }
    }
    out
}

#[inline]
fn radial_tensor(
    vector: Vector3<f64>,
    dist: f64,
    f1: f64,
    f2: f64,
) -> (Vector3<f64>, Matrix3<f64>) {
    let u = vector / dist;
    let g = u * f1;
    let slope = f1 / dist;
    let diff = f2 - slope;
    let h = Matrix3::identity() * slope + (u * u.transpose()) * diff;
    (g, h)
}

fn build_gamma_coulomb_tables(
    canonical: &Structure,
    eeq: &Eeq2019State,
) -> Result<(Vec<Vector3<f64>>, Vec<Matrix3<f64>>), String> {
    let nat = canonical.natoms;
    let mut psi1 = vec![Vector3::zeros(); nat * nat];
    let mut psi2 = vec![Matrix3::zeros(); nat * nat];

    if canonical.periodic == PeriodicBoundary::None {
        for i in 0..nat {
            let ri = get_eeq_rad(canonical.elements[i].atomic_number());
            let ri2 = ri * ri;
            let pi = canonical.positions[i];
            for b in 0..i {
                let rb = get_eeq_rad(canonical.elements[b].atomic_number());
                let vec_ib = canonical.positions[b] - pi;
                let dist = vec_ib.norm();
                if dist < 1.0e-10 {
                    continue;
                }
                let gamma = 1.0 / (ri2 + rb * rb).sqrt();
                let (p1, p2, _) = phi_erf_123(dist, gamma);
                let g = vec_ib * p1;
                let h = Matrix3::identity() * p1 + (vec_ib * vec_ib.transpose()) * p2;
                psi1[i * nat + b] = g;
                psi1[b * nat + i] = -g;
                psi2[i * nat + b] = h;
                psi2[b * nat + i] = h;
            }
        }
        return Ok((psi1, psi2));
    }

    let ewald = eeq
        .ewald_ref()
        .ok_or_else(|| "missing 3D Ewald state for periodic DFT-D4".to_string())?;
    if ewald.positions.len() != nat
        || ewald.radii.len() != nat
        || ewald.phases.len() != ewald.reciprocal_terms.len() * nat
    {
        return Err("inconsistent cached 3D Ewald state for periodic DFT-D4".into());
    }

    // 1. Direct-space Ewald pair sums (parallelized across triangular pairs `0 <= b <= i`).
    let n_pairs = nat * (nat + 1) / 2;
    let pairs_flat: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| (0..=i).map(move |b| (i, b)))
        .collect();
    let eval_direct_pair =
        |&(i, b): &(usize, usize)| -> Result<(Vector3<f64>, Matrix3<f64>), String> {
            let disp = ewald.positions[b] - ewald.positions[i];
            let gamma = 1.0 / (ewald.radii[i].powi(2) + ewald.radii[b].powi(2)).sqrt();
            let mut g_acc = Vector3::zeros();
            let mut h_acc = Matrix3::zeros();
            periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                let (p1, p2, _) = phi_ewald_direct_123(r, ewald.alpha, gamma);
                g_acc += vec_img * p1;
                h_acc += Matrix3::identity() * p1 + (vec_img * vec_img.transpose()) * p2;
            })
            .ok_or_else(|| "failed to enumerate periodic EEQ direct Ewald images".to_string())?;
            Ok((g_acc, h_acc))
        };

    let n_direct_threads = periodic::ewald_worker_count(nat, 48);
    let direct_vals: Vec<(Vector3<f64>, Matrix3<f64>)> = if n_direct_threads <= 1 || n_pairs == 0 {
        let mut out = Vec::with_capacity(n_pairs);
        for pair in &pairs_flat {
            out.push(eval_direct_pair(pair)?);
        }
        out
    } else {
        let chunk_size = n_pairs.div_ceil(n_direct_threads);
        let chunks_res: Vec<Result<Vec<(Vector3<f64>, Matrix3<f64>)>, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = pairs_flat
                    .chunks(chunk_size)
                    .map(|chunk| {
                        let eval_direct_pair = &eval_direct_pair;
                        s.spawn(move || {
                            let mut sub = Vec::with_capacity(chunk.len());
                            for pair in chunk {
                                sub.push(eval_direct_pair(pair)?);
                            }
                            Ok(sub)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("direct Ewald worker thread panicked".into()))
                    })
                    .collect()
            });
        let mut out = Vec::with_capacity(n_pairs);
        for sub in chunks_res {
            out.extend(sub?);
        }
        out
    };

    for (&(i, b), (g_acc, h_acc)) in pairs_flat.iter().zip(direct_vals) {
        psi1[i * nat + b] = g_acc;
        psi2[i * nat + b] = h_acc;
        if i != b {
            psi1[b * nat + i] = -g_acc;
            psi2[b * nat + i] = h_acc;
        }
    }

    // 2. Reciprocal-space contribution reusing cached `ewald.reciprocal_terms` and `ewald.phases`
    //    via column-major SIMD GEMMs:
    //    - psi1[i,b][a] += (M_a - M_a^T)_{i,b}, where M_a = (W_a * S)^T * C, W_a[k] = w_k G_{k,a}.
    //    - psi2[i,b][a,c] -= ((W_ac * C)^T * C + (W_ac * S)^T * S)_{i,b}, W_ac[k] = w_k G_{k,a} G_{k,c}.
    let ng = ewald.reciprocal_terms.len();
    if ng > 0 && nat > 0 {
        let mut c_mat = DMatrix::<f64>::zeros(ng, nat);
        let mut s_mat = DMatrix::<f64>::zeros(ng, nat);
        {
            let c_data = c_mat.as_mut_slice();
            let s_data = s_mat.as_mut_slice();
            for k in 0..ng {
                let phase_row = &ewald.phases[k * nat..(k + 1) * nat];
                for j in 0..nat {
                    let [c, s] = phase_row[j];
                    c_data[j * ng + k] = c;
                    s_data[j * ng + k] = s;
                }
            }
        }

        const H2_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

        let compute_component = |comp: usize,
                                 weights: &mut [f64],
                                 w_mat: &mut DMatrix<f64>,
                                 p1: &mut DMatrix<f64>,
                                 p2: &mut DMatrix<f64>| {
            if comp < 3 {
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    weights[k] = w * g[comp];
                }
                let s_data = s_mat.as_slice();
                let w_data = w_mat.as_mut_slice();
                for j in 0..nat {
                    let s_col = &s_data[j * ng..(j + 1) * ng];
                    let w_col = &mut w_data[j * ng..(j + 1) * ng];
                    for k in 0..ng {
                        w_col[k] = weights[k] * s_col[k];
                    }
                }
                w_mat.tr_mul_to(&c_mat, p1);
            } else {
                let (a, c) = H2_AXES[comp - 3];
                for (k, &(g, w)) in ewald.reciprocal_terms.iter().enumerate() {
                    weights[k] = w * g[a] * g[c];
                }
                let c_data = c_mat.as_slice();
                let s_data = s_mat.as_slice();
                {
                    let w_data = w_mat.as_mut_slice();
                    for j in 0..nat {
                        let c_col = &c_data[j * ng..(j + 1) * ng];
                        let w_col = &mut w_data[j * ng..(j + 1) * ng];
                        for k in 0..ng {
                            w_col[k] = weights[k] * c_col[k];
                        }
                    }
                }
                w_mat.tr_mul_to(&c_mat, p1);
                {
                    let w_data = w_mat.as_mut_slice();
                    for j in 0..nat {
                        let s_col = &s_data[j * ng..(j + 1) * ng];
                        let w_col = &mut w_data[j * ng..(j + 1) * ng];
                        for k in 0..ng {
                            w_col[k] = weights[k] * s_col[k];
                        }
                    }
                }
                w_mat.tr_mul_to(&s_mat, p2);
                *p1 += &*p2;
            }
        };

        let apply_component = |comp: usize,
                               mat: &DMatrix<f64>,
                               psi1: &mut [Vector3<f64>],
                               psi2: &mut [Matrix3<f64>]| {
            if comp < 3 {
                for i in 0..nat {
                    for b in 0..i {
                        let v = mat[(i, b)] - mat[(b, i)];
                        psi1[i * nat + b][comp] += v;
                        psi1[b * nat + i][comp] -= v;
                    }
                }
            } else {
                let (a, c) = H2_AXES[comp - 3];
                for i in 0..nat {
                    for b in 0..=i {
                        let v = mat[(i, b)];
                        psi2[i * nat + b][(a, c)] -= v;
                        if a != c {
                            psi2[i * nat + b][(c, a)] -= v;
                        }
                        if i != b {
                            psi2[b * nat + i][(a, c)] -= v;
                            if a != c {
                                psi2[b * nat + i][(c, a)] -= v;
                            }
                        }
                    }
                }
            }
        };

        let workers = periodic::ewald_worker_count(ng.saturating_mul(nat), 2048).min(9);
        if workers <= 1 {
            let mut weights = vec![0.0_f64; ng];
            let mut w_mat = DMatrix::<f64>::zeros(ng, nat);
            let mut p1 = DMatrix::<f64>::zeros(nat, nat);
            let mut p2 = DMatrix::<f64>::zeros(nat, nat);
            for comp in 0..9 {
                compute_component(comp, &mut weights, &mut w_mat, &mut p1, &mut p2);
                apply_component(comp, &p1, &mut psi1, &mut psi2);
            }
        } else {
            let mats: Vec<Vec<(usize, DMatrix<f64>)>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..workers)
                    .map(|tid| {
                        let compute_component = &compute_component;
                        s.spawn(move || {
                            let mut weights = vec![0.0_f64; ng];
                            let mut w_mat = DMatrix::<f64>::zeros(ng, nat);
                            let mut p1 = DMatrix::<f64>::zeros(nat, nat);
                            let mut p2 = DMatrix::<f64>::zeros(nat, nat);
                            let mut out = Vec::new();
                            for comp in (tid..9).step_by(workers) {
                                compute_component(comp, &mut weights, &mut w_mat, &mut p1, &mut p2);
                                out.push((comp, p1.clone()));
                            }
                            out
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("reciprocal Ewald worker thread panicked"))
                    .collect()
            });
            for worker_out in mats {
                for (comp, mat) in worker_out {
                    apply_component(comp, &mat, &mut psi1, &mut psi2);
                }
            }
        }
    }

    Ok((psi1, psi2))
}

#[allow(clippy::type_complexity)]
fn build_bloch_coulomb_tables(
    canonical: &Structure,
    eeq: &Eeq2019State,
    q_red: [f64; 3],
) -> Result<
    (
        Vec<Complex<f64>>,
        Vec<Vector3<Complex<f64>>>,
        Vec<Matrix3<Complex<f64>>>,
    ),
    String,
> {
    let nat = canonical.natoms;
    let ewald = eeq
        .ewald_ref()
        .ok_or_else(|| "missing 3D Ewald state for periodic Bloch DFT-D4".to_string())?;
    let alpha = ewald.alpha;
    let volume = ewald.cell.determinant().abs();
    let tail = (-1.0e-15_f64.ln()).sqrt();
    let reciprocal = ewald.inverse.transpose() * TAU;
    let k_q = reciprocal * Vector3::new(q_red[0], q_red[1], q_red[2]);
    let rec_radius = 2.0 * alpha * tail;
    let rec_radius2 = rec_radius * rec_radius;

    // Include k_q.norm() padding so every ||G + k_q|| <= rec_radius is visited.
    let k_terms: Vec<(Vector3<f64>, f64)> =
        periodic::translations(&reciprocal, rec_radius + k_q.norm())
            .ok_or_else(|| "failed to enumerate periodic Bloch reciprocal lattice".to_string())?
            .into_iter()
            .filter_map(|g| {
                let k_vec = g + k_q;
                let sq = k_vec.norm_squared();
                (sq > 1.0e-20 && sq <= rec_radius2).then(|| {
                    (
                        k_vec,
                        4.0 * PI / volume * (-sq / (4.0 * alpha * alpha)).exp() / sq,
                    )
                })
            })
            .collect();

    let n_k = k_terms.len();
    let mut sf_sin = vec![0.0_f64; n_k * nat];
    let mut sf_cos = vec![0.0_f64; n_k * nat];
    for (m, &(k_vec, _)) in k_terms.iter().enumerate() {
        let base = m * nat;
        for i in 0..nat {
            let (s, c) = k_vec.dot(&canonical.positions[i].coords).sin_cos();
            sf_sin[base + i] = s;
            sf_cos[base + i] = c;
        }
    }

    let mut psi0 = vec![Complex::new(0.0, 0.0); nat * nat];
    let mut psi1 = vec![Vector3::from_element(Complex::new(0.0, 0.0)); nat * nat];
    let mut psi2 = vec![Matrix3::from_element(Complex::new(0.0, 0.0)); nat * nat];

    for i in 0..nat {
        for b in 0..=i {
            let disp = canonical.positions[b] - canonical.positions[i];
            let gamma = 1.0 / (ewald.radii[i].powi(2) + ewald.radii[b].powi(2)).sqrt();
            let mut p0 = Complex::new(0.0, 0.0);
            let mut p1 = Vector3::from_element(Complex::new(0.0, 0.0));
            let mut p2 = Matrix3::from_element(Complex::new(0.0, 0.0));

            periodic::visit_direct_images_indexed(ewald, disp, |shift, vec_img, r| {
                let angle = -TAU
                    * (q_red[0] * f64::from(shift[0])
                        + q_red[1] * f64::from(shift[1])
                        + q_red[2] * f64::from(shift[2]));
                let phase = Complex::<f64>::phase(angle);
                let r_hd = hd_var(r);
                let val = (hd_erfc(r_hd * alpha) - hd_erfc(r_hd * gamma)) / r_hd;
                let (g, h) = radial_tensor(vec_img, r, val.x, val.xy);
                p0 += phase * val.value;
                for a in 0..3 {
                    p1[a] += phase * g[a];
                    for c in 0..3 {
                        p2[(a, c)] += phase * h[(a, c)];
                    }
                }
            })
            .ok_or_else(|| "failed to enumerate periodic Bloch direct Ewald images".to_string())?;

            for (m, &(k_vec, weight)) in k_terms.iter().enumerate() {
                let base = m * nat;
                let si = sf_sin[base + i];
                let ci = sf_cos[base + i];
                let sb = sf_sin[base + b];
                let cb = sf_cos[base + b];
                let s = sb * ci - cb * si;
                let c = cb * ci + sb * si;
                let zeta = Complex::new(weight * c, weight * s);
                let i_zeta = Complex::new(-zeta.im, zeta.re);
                p0 += zeta;
                for a in 0..3 {
                    p1[a] += i_zeta * k_vec[a];
                    for col in 0..3 {
                        p2[(a, col)] -= zeta * (k_vec[a] * k_vec[col]);
                    }
                }
            }

            if i == b {
                let self_term = get_eeq_eta(canonical.elements[i].atomic_number())
                    + SQRT_2_OVER_PI / ewald.radii[i]
                    - 2.0 * alpha / PI.sqrt();
                p0 += Complex::new(self_term, 0.0);
            }

            psi0[i * nat + b] = p0;
            psi1[i * nat + b] = p1;
            psi2[i * nat + b] = p2;
            if i != b {
                psi0[b * nat + i] = p0.conj();
                psi1[b * nat + i] = p1.map(|z| -z.conj());
                psi2[b * nat + i] = p2.map(|z| z.conj());
            }
        }
    }

    Ok((psi0, psi1, psi2))
}

/// Compute the analytical Cartesian Hessian `(natoms, natoms, 3, 3)` in Hartree/Bohr²
/// for standard EEQ2019-D4(BJ)-ATM dispersion.
pub fn compute_d4_hessian(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
) -> Result<Array4<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian()
}

/// Apply the analytical Cartesian Hessian to one `(natoms, 3)` displacement vector.
pub fn compute_d4_hessian_vector(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    direction: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian_vector(direction)
}

/// Apply the analytical Cartesian Hessian to `nrhs` row directions `(nrhs, 3 * natoms)`.
pub fn compute_d4_hessian_block(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    directions: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian_block(directions)
}

/// Compute the analytical primitive-cell Bloch force-constant matrix `(3 * natoms, 3 * natoms)`
/// in Hartree/Bohr² at fractional wavevector `q_fractional`.
pub fn compute_d4_force_matrix_at_q(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    q_fractional: [f64; 3],
) -> Result<Array2<Complex<f64>>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?
        .force_matrix_at_q(q_fractional)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::Point3;

    fn pbe_damping(atm: bool) -> RationalDampingParameters {
        let mut d = RationalDampingParameters::new(1.0, 0.95948085, 1.0, 0.38574991, 4.80688534);
        if !atm {
            d.s9 = 0.0;
        }
        d
    }

    fn standard_cutoff() -> RealspaceCutoff {
        RealspaceCutoff {
            disp2: 50.0,
            disp3: 25.0,
            cn: 30.0,
        }
    }

    fn fd_hessian_from_analytical_gradient(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        widths: [f64; 2],
        step: f64,
    ) -> Array4<f64> {
        let nat = structure.natoms;
        let mut fd = Array4::<f64>::zeros((nat, nat, 3, 3));
        for b in 0..nat {
            for beta in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[b][beta] += step;
                minus.positions[b][beta] -= step;
                let gp = D4AnalyticalHessian::new(&plus, damping, cutoff, widths)
                    .unwrap()
                    .gradient()
                    .clone();
                let gm = D4AnalyticalHessian::new(&minus, damping, cutoff, widths)
                    .unwrap()
                    .gradient()
                    .clone();
                for a in 0..nat {
                    for alpha in 0..3 {
                        fd[[a, b, alpha, beta]] = (gp[[a, alpha]] - gm[[a, alpha]]) / (2.0 * step);
                    }
                }
            }
        }
        fd
    }

    #[test]
    fn molecular_d4_atm_hessian_and_block_match_central_fd() {
        // Charged, asymmetric heteronuclear 4-atom molecule exercising CN, EEQ, BJ, smooth switch, and ATM.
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

        let damping = pbe_damping(true);
        let cutoff = RealspaceCutoff {
            disp2: 12.0,
            disp3: 9.0,
            cn: 10.0,
        };
        let widths = [2.5, 2.0];
        let eval = D4AnalyticalHessian::new(&mol, damping, cutoff, widths).unwrap();

        // Check analytical gradient against energy FD first.
        let step_e = 1.0e-5;
        for a in 0..mol.natoms {
            for alpha in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                plus.positions[a][alpha] += step_e;
                minus.positions[a][alpha] -= step_e;
                let ep = D4AnalyticalHessian::new(&plus, damping, cutoff, widths)
                    .unwrap()
                    .energy();
                let em = D4AnalyticalHessian::new(&minus, damping, cutoff, widths)
                    .unwrap()
                    .energy();
                let fd_g = (ep - em) / (2.0 * step_e);
                assert!(
                    (eval.gradient()[[a, alpha]] - fd_g).abs() < 1.0e-9,
                    "gradient mismatch at ({a}, {alpha}): analytic={} fd={fd_g}",
                    eval.gradient()[[a, alpha]]
                );
            }
        }

        let analytic = eval.hessian().unwrap();
        let fd = fd_hessian_from_analytical_gradient(&mol, damping, cutoff, widths, 1.0e-5);
        let mut max_diff = 0.0_f64;
        for ((idx, &val), &ref_val) in analytic.indexed_iter().zip(fd.iter()) {
            max_diff = max_diff.max((val - ref_val).abs());
            assert!(
                (val - ref_val).abs() < 1.0e-8,
                "molecular Hessian mismatch at {idx:?}: analytic={val} fd={ref_val}"
            );
        }
        assert!(
            max_diff < 1.0e-8,
            "max molecular Hessian diff = {max_diff:e}"
        );

        // Verify hessian_vector and hessian_block match dense Hessian contraction to machine precision.
        let dof = 3 * mol.natoms;
        let dirs = Array2::from_shape_fn((2, dof), |(r, c)| {
            ((r * 13 + c * 7 + 3) as f64 * 0.37).sin()
        });
        let block = eval.hessian_block(&dirs).unwrap();
        for r in 0..2 {
            let dir_nx3 = Array2::from_shape_fn((mol.natoms, 3), |(i, a)| dirs[[r, 3 * i + a]]);
            let single = eval.hessian_vector(&dir_nx3).unwrap();
            for a in 0..mol.natoms {
                for alpha in 0..3 {
                    let mut expected = 0.0;
                    for b in 0..mol.natoms {
                        for beta in 0..3 {
                            expected += analytic[[a, b, alpha, beta]] * dir_nx3[[b, beta]];
                        }
                    }
                    assert!((single[[a, alpha]] - expected).abs() < 1.0e-13);
                    assert!((block[[r, 3 * a + alpha]] - expected).abs() < 1.0e-13);
                }
            }
        }
    }

    #[test]
    fn periodic_bulk_hessian_and_bloch_matrix_match_fd_and_2x2x1_supercell_folding() {
        // Skewed heteronuclear 3D periodic cell (LiF-like distorted dimer) so EEQ charges,
        // 3D Ewald direct + reciprocal K = G + k_q terms, periodic CN, pair, and ATM are all active!
        let cell = Matrix3::new(5.6, 0.4, 0.2, 0.1, 5.8, -0.3, 0.0, 0.2, 6.1);
        let prim = Structure::new(
            vec![Element::Lithium, Element::Fluorine],
            vec![Point3::new(0.2, 0.3, 0.4), Point3::new(2.9, 2.7, 3.1)],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);

        let damping = pbe_damping(true);
        let cutoff = RealspaceCutoff {
            disp2: 14.0,
            disp3: 9.5,
            cn: 11.0,
        };
        let widths = [1.5, 1.5];
        let eval = D4AnalyticalHessian::new(&prim, damping, cutoff, widths).unwrap();
        let h_prim = eval.hessian().unwrap();
        let fd_prim = fd_hessian_from_analytical_gradient(&prim, damping, cutoff, widths, 1.0e-5);
        for ((idx, &val), &ref_val) in h_prim.indexed_iter().zip(fd_prim.iter()) {
            assert!(
                (val - ref_val).abs() < 1.0e-8,
                "periodic Bulk Hessian mismatch at {idx:?}: analytic={val} fd={ref_val}"
            );
        }

        // 1. q = [0, 0, 0] matches get_hessian identically.
        let phi_gamma = eval.force_matrix_at_q([0.0, 0.0, 0.0]).unwrap();
        for a in 0..prim.natoms {
            for b in 0..prim.natoms {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let z = phi_gamma[[3 * a + alpha, 3 * b + beta]];
                        assert!(z.im.abs() < 1.0e-14);
                        assert!((z.re - h_prim[[a, b, alpha, beta]]).abs() < 1.0e-13);
                    }
                }
            }
        }

        // 2. General complex q = [0.5, 0.25, 0.0] is strictly Hermitian and satisfies Phi(-q) = conj(Phi(q)).
        let q_gen = [0.5, 0.25, 0.0];
        let phi_q = eval.force_matrix_at_q(q_gen).unwrap();
        let phi_minus_q = eval
            .force_matrix_at_q([-q_gen[0], -q_gen[1], -q_gen[2]])
            .unwrap();
        let dof = 3 * prim.natoms;
        for r in 0..dof {
            for c in 0..dof {
                let herm_err = (phi_q[[r, c]] - phi_q[[c, r]].conj()).norm();
                assert!(
                    herm_err < 1.0e-13,
                    "Hermiticity error at ({r},{c}): {herm_err:e}"
                );
                let tr_err = (phi_minus_q[[r, c]] - phi_q[[r, c]].conj()).norm();
                assert!(
                    tr_err < 1.0e-13,
                    "time-reversal Phi(-q)=conj(Phi(q)) error at ({r},{c}): {tr_err:e}"
                );
            }
        }

        // 3. Build 2x2x1 supercell and verify exact Bloch folding at q = [0.5, 0.0, 0.0]
        // (and [0.0, 0.5, 0.0], [0.5, 0.5, 0.0])!
        let a_vec = cell.column(0).into_owned();
        let b_vec = cell.column(1).into_owned();
        let c_vec = cell.column(2).into_owned();
        let sc_cell = Matrix3::from_columns(&[a_vec * 2.0, b_vec * 2.0, c_vec]);
        let mut sc_elements = Vec::new();
        let mut sc_positions = Vec::new();
        let cells = [[0, 0], [1, 0], [0, 1], [1, 1]];
        for &[ix, iy] in &cells {
            let shift = a_vec * f64::from(ix) + b_vec * f64::from(iy);
            for i in 0..prim.natoms {
                sc_elements.push(prim.elements[i]);
                sc_positions.push(prim.positions[i] + shift);
            }
        }
        let supercell = Structure::new(sc_elements, sc_positions)
            .unwrap()
            .with_lattice(Lattice::new(sc_cell), PeriodicBoundary::Bulk);
        let h_sc = D4AnalyticalHessian::new(&supercell, damping, standard_cutoff(), [0.0, 0.0])
            .unwrap()
            .hessian()
            .unwrap();
        let eval_std =
            D4AnalyticalHessian::new(&prim, damping, standard_cutoff(), [0.0, 0.0]).unwrap();

        for q_test in [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ] {
            let phi = eval_std.force_matrix_at_q(q_test).unwrap();
            let mut folded = Array2::<Complex<f64>>::zeros((dof, dof));
            for (cell_idx, &[ix, iy]) in cells.iter().enumerate() {
                let phase = Complex::<f64>::phase(
                    -TAU * (q_test[0] * f64::from(ix) + q_test[1] * f64::from(iy)),
                );
                for a in 0..prim.natoms {
                    for b in 0..prim.natoms {
                        let sc_b = cell_idx * prim.natoms + b;
                        for alpha in 0..3 {
                            for beta in 0..3 {
                                folded[[3 * a + alpha, 3 * b + beta]] +=
                                    phase * h_sc[[a, sc_b, alpha, beta]];
                            }
                        }
                    }
                }
            }
            let mut max_fold_err = 0.0_f64;
            for r in 0..dof {
                for c in 0..dof {
                    let err = (phi[[r, c]] - folded[[r, c]]).norm();
                    max_fold_err = max_fold_err.max(err);
                    assert!(
                        err < 1.0e-10,
                        "supercell Bloch folding mismatch at q={q_test:?} ({r},{c}): phi={} folded={} err={err:e}",
                        phi[[r, c]],
                        folded[[r, c]]
                    );
                }
            }
            assert!(max_fold_err < 1.0e-10);
        }
    }
}
