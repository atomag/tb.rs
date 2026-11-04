// SPDX-License-Identifier: MPL-2.0
//! Semilocal omegaB97M-V, Libxc 531 (Mardirossian and Head-Gordon, 2016).
//!
//! Adapted from `qc.rs/crates/xc.rs/src/mgga/wb97mv.rs` and
//! `qc.rs/crates/xc.rs/src/gga/wb97xv.rs`.
//! The B97M expansion uses PW92-MOD and `tau = 0.5 * sum_i |grad phi_i|^2`
//! (summed with occupation weights so closed-shell `tau = sum_{i in occ} |grad psi_i|^2`).
//! Full/erf exact exchange and VV10 are separate contributions.

use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// Range-separation parameter $\omega = 0.3\text{ Bohr}^{-1}$ for $\omega$B97M-V.
pub const WB97M_V_OMEGA: f64 = 0.3;
/// Short-range exact exchange fraction $c_{x,\text{SR}} = 0.15$ for $\omega$B97M-V.
pub const WB97M_V_HF_SHORT_RANGE: f64 = 0.15;
/// Long-range exact exchange fraction $c_{x,\text{LR}} = 1.0$ for $\omega$B97M-V.
pub const WB97M_V_HF_LONG_RANGE: f64 = 1.0;

const THRESHOLD: f64 = 1e-13;
const RS_FACTOR: f64 = 0.620_350_490_899_400_1;
const LDA_X_FACTOR: f64 = -0.930_525_736_349_1;
const TWO_POW_M4_3: f64 = 0.396_850_262_992_049_84;
const K_SPIN: f64 = 4.557_799_872_345_596;

/// Two-word shader constants in the order used by `revgxtb_wb97mv.wgsl`.
pub fn shader_constants() -> [f64; 47] {
    [
        THRESHOLD, THRESHOLD.powf(8.0 / 3.0) * 18446744073709551616.0, 1e-20, RS_FACTOR, K_SPIN,
        LDA_X_FACTOR * TWO_POW_M4_3 * RS_FACTOR,
        (4.0 / (9.0 * PI)).cbrt() * WB97M_V_OMEGA / 2.0,
        PI.sqrt(), 2.0 / PI.sqrt(),
        1.0 / 36.0, -1.0 / 960.0, 1.0 / 26880.0, -1.0 / 829440.0,
        1.0 / 28385280.0, -1.0 / 1073479680.0, 1.0 / 44590694400.0, -1.0 / 2021444812800.0,
        2.0 * 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294,
        2.0 * 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517,
        1.35, 8.0 / 3.0, 0.004, 0.85, 1.007, 0.259, 0.2,
        0.443, 1.437, 4.535, 3.39, 4.278, 0.006, 1.358, 2.924, 8.812, 1.39, 9.142,
    ]
}

/// Forward-mode first-order dual number with `D` partial derivatives.
#[derive(Clone, Copy, Debug)]
struct Dual<const D: usize> {
    re: f64,
    eps: [f64; D],
}

impl<const D: usize> Dual<D> {
    #[inline]
    fn constant(re: f64) -> Self {
        Self { re, eps: [0.0; D] }
    }

    #[inline]
    fn variable(re: f64, idx: usize) -> Self {
        let mut eps = [0.0; D];
        eps[idx] = 1.0;
        Self { re, eps }
    }

    #[inline]
    fn re(self) -> f64 {
        self.re
    }

    #[inline]
    fn chain(self, val: f64, dval: f64) -> Self {
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = self.eps[i] * dval;
        }
        Self { re: val, eps }
    }

    #[inline]
    fn recip(self) -> Self {
        let inv = 1.0 / self.re;
        self.chain(inv, -inv * inv)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        self.chain(s, 0.5 / s)
    }

    #[inline]
    fn cbrt(self) -> Self {
        let c = self.re.cbrt();
        self.chain(c, 1.0 / (3.0 * c * c))
    }

    #[inline]
    fn powi(self, n: i32) -> Self {
        let val = self.re.powi(n);
        let dval = f64::from(n) * self.re.powi(n - 1);
        self.chain(val, dval)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        let val = self.re.exp_m1();
        self.chain(val, val + 1.0)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        let val = self.re.ln_1p();
        self.chain(val, 1.0 / (1.0 + self.re))
    }
}

impl<const D: usize> From<f64> for Dual<D> {
    #[inline]
    fn from(re: f64) -> Self {
        Self::constant(re)
    }
}

impl<const D: usize> Neg for Dual<D> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = -self.eps[i];
        }
        Self {
            re: -self.re,
            eps,
        }
    }
}

impl<const D: usize> Add for Dual<D> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = self.eps[i] + rhs.eps[i];
        }
        Self {
            re: self.re + rhs.re,
            eps,
        }
    }
}

impl<const D: usize> AddAssign for Dual<D> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        for i in 0..D {
            self.eps[i] += rhs.eps[i];
        }
    }
}

impl<const D: usize> Sub for Dual<D> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = self.eps[i] - rhs.eps[i];
        }
        Self {
            re: self.re - rhs.re,
            eps,
        }
    }
}

impl<const D: usize> Mul for Dual<D> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = self.eps[i] * rhs.re + self.re * rhs.eps[i];
        }
        Self {
            re: self.re * rhs.re,
            eps,
        }
    }
}

impl<const D: usize> Div for Dual<D> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        let inv = 1.0 / rhs.re;
        let inv2 = inv * inv;
        let mut eps = [0.0; D];
        for i in 0..D {
            eps[i] = (self.eps[i] * rhs.re - self.re * rhs.eps[i]) * inv2;
        }
        Self {
            re: self.re * inv,
            eps,
        }
    }
}

#[inline]
fn erf_dual<const D: usize>(x: Dual<D>) -> Dual<D> {
    let r = x.re();
    let first = 2.0 / PI.sqrt() * (-r * r).exp();
    x.chain(libm::erf(r), first)
}

#[inline]
fn attenuation<const D: usize>(a: Dual<D>) -> Dual<D> {
    if a.re() >= 1.35 {
        let inv2 = a.recip().powi(2);
        let coefficients = [
            1.0 / 36.0,
            -1.0 / 960.0,
            1.0 / 26880.0,
            -1.0 / 829440.0,
            1.0 / 28385280.0,
            -1.0 / 1073479680.0,
            1.0 / 44590694400.0,
            -1.0 / 2021444812800.0,
        ];
        return inv2
            * coefficients
                .iter()
                .rev()
                .fold(Dual::from(0.0), |p, &c| p * inv2 + Dual::from(c));
    }
    let aux2 = (-Dual::from(0.25) / (a * a)).exp_m1();
    let aux3 = Dual::from(2.0) * a * a * aux2 + Dual::from(0.5);
    Dual::from(1.0)
        - Dual::from(8.0 / 3.0)
            * a
            * (Dual::from(PI.sqrt()) * erf_dual(Dual::from(0.5) / a)
                + Dual::from(2.0) * a * (aux2 - aux3))
}

#[inline]
fn pw92<const D: usize>(r: Dual<D>, i: usize, modified: bool) -> Dual<D> {
    let a_values = if modified {
        [0.0310907, 0.01554535, 0.0168869]
    } else {
        [0.031091, 0.015545, 0.016887]
    };
    const A1: [f64; 3] = [0.21370, 0.20548, 0.11125];
    const B1: [f64; 3] = [7.5957, 14.1189, 10.357];
    const B2: [f64; 3] = [3.5876, 6.1977, 3.6231];
    const B3: [f64; 3] = [1.6382, 3.3662, 0.88026];
    const B4: [f64; 3] = [0.49294, 0.62517, 0.49671];
    let sr = r.sqrt();
    let q = Dual::from(B1[i]) * sr
        + Dual::from(B2[i]) * r
        + Dual::from(B3[i]) * r * sr
        + Dual::from(B4[i]) * r * r;
    let a = Dual::from(2.0 * a_values[i]);
    -a * (Dual::from(1.0) + Dual::from(A1[i]) * r) * (a * q).recip().ln_1p()
}

#[inline]
fn u<const D: usize>(gamma: f64, x2: Dual<D>) -> Dual<D> {
    let q = Dual::from(gamma) * x2;
    q / (Dual::from(1.0) + q)
}

#[inline]
fn energy_unpolarized<const D: usize>(n: Dual<D>, sigma: Dual<D>, tau: Dual<D>) -> Dual<D> {
    let half = Dual::from(0.5);
    let na = n * half;
    let saa = sigma * Dual::from(0.25);
    let ta = tau * half;

    let n_cbrt = n.cbrt();
    let rs = Dual::from(RS_FACTOR) / n_cbrt;
    let na_cbrt = na.cbrt();
    let na_2_3 = na_cbrt * na_cbrt;
    let na_5_3 = na * na_2_3;
    let na_8_3 = na * na_5_3;

    let x2 = saa / na_8_3;
    let t = ta / na_5_3;
    let k = Dual::from(K_SPIN);
    let prefactor = Dual::from(LDA_X_FACTOR * TWO_POW_M4_3 * RS_FACTOR) / rs;
    let a_const = (4.0 / (9.0 * PI)).cbrt() * WB97M_V_OMEGA / 2.0;

    let w = (k - t) / (k + t);
    let w2 = w * w;
    let w4 = w2 * w2;
    let w6 = w4 * w2;

    let (ex, parallel, stoll_sum) = if na.re() > THRESHOLD {
        let a = Dual::from(a_const) * rs;
        let ux = u(0.004, x2);
        let ex_spin = prefactor
            * attenuation(a)
            * (Dual::from(0.85) + Dual::from(1.007) * ux + Dual::from(0.259) * w);
        let us = u(0.2, x2);
        let us3 = us * us * us;
        let us4 = us3 * us;
        let stoll_spin = half * pw92(Dual::from(RS_FACTOR) / na_cbrt, 1, true);
        let par_spin = stoll_spin
            * (Dual::from(0.443)
                - Dual::from(1.437) * us4
                - Dual::from(4.535) * w
                - Dual::from(3.39) * w2
                + Dual::from(4.278) * w4 * us3);
        let two = Dual::from(2.0);
        (two * ex_spin, two * par_spin, two * stoll_spin)
    } else {
        (Dual::from(0.0), Dual::from(0.0), Dual::from(0.0))
    };

    let opposite = pw92(rs, 0, true) - stoll_sum;
    let uo = u(0.006, x2);
    let os = Dual::from(1.0) + Dual::from(1.358) * w + Dual::from(2.924) * w2
        - Dual::from(8.812) * w2 * uo
        - Dual::from(1.39) * w6
        + Dual::from(9.142) * w6 * uo;
    n * (ex + parallel + opposite * os)
}

#[inline]
fn floor<const D: usize>(value: Dual<D>, minimum: f64) -> Dual<D> {
    if value.re() < minimum {
        Dual::from(minimum)
    } else {
        value
    }
}

/// Semilocal $\omega$B97M-V grid evaluation output for unpolarized (closed-shell) densities.
#[derive(Clone, Debug, PartialEq)]
pub struct Wb97mvUnpolarizedOutput {
    /// Exchange-correlation energy per particle $\epsilon_{\text{xc}}(\mathbf{r}_g)$ on each grid point.
    pub exc: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial n$ on each grid point.
    pub vrho: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \sigma$ on each grid point.
    pub vsigma: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \tau$ on each grid point.
    pub vtau: Vec<f64>,
}

/// Evaluate the unpolarized (closed-shell) semilocal $\omega$B97M-V MGGA functional
/// (Libxc 531) and its first derivatives on a molecular quadrature grid.
pub fn evaluate_wb97mv_unpolarized(
    rho: &[f64],
    sigma: &[f64],
    tau: &[f64],
) -> Result<Wb97mvUnpolarizedOutput, String> {
    #[cfg(any(test, feature = "test-instrumentation"))]
    super::execution_audit::record(0);
    let ngrids = rho.len();
    if sigma.len() != ngrids || tau.len() != ngrids {
        return Err("omegaB97M-V requires matching rho, sigma, and tau lengths".into());
    }
    if rho
        .iter()
        .chain(sigma)
        .chain(tau)
        .any(|x| !x.is_finite())
    {
        return Err("omegaB97M-V requires finite density, sigma, and tau".into());
    }
    let mut exc = vec![0.0; ngrids];
    let mut vrho = vec![0.0; ngrids];
    let mut vsigma = vec![0.0; ngrids];
    let mut vtau = vec![0.0; ngrids];
    let sigma_min = THRESHOLD.powf(8.0 / 3.0);
    for g in 0..ngrids {
        let total = rho[g];
        if total < THRESHOLD {
            continue;
        }
        let n = floor(Dual::<3>::variable(total, 0), THRESHOLD);
        let s = floor(Dual::<3>::variable(sigma[g], 1), sigma_min);
        let t = floor(Dual::<3>::variable(tau[g], 2), 1e-20);
        let val = energy_unpolarized(n, s, t);
        exc[g] = val.re / total;
        vrho[g] = val.eps[0];
        vsigma[g] = val.eps[1];
        vtau[g] = val.eps[2];
    }
    Ok(Wb97mvUnpolarizedOutput {
        exc,
        vrho,
        vsigma,
        vtau,
    })
}
