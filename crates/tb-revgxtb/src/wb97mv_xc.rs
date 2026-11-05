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

const TWO_POW_4_3: f64 = 2.519_842_099_789_746_4;
const DENOM_F_ZETA: f64 = 0.519_842_099_789_746_4; // 2 * (2^(1/3) - 1)
const FZZ_INV: f64 = 0.584_822_362_263_464_7; // 9 * (2^(1/3) - 1) / 4

#[inline]
fn lift1_to_3(d: Dual<1>) -> Dual<3> {
    Dual {
        re: d.re,
        eps: [d.eps[0], 0.0, 0.0],
    }
}

#[inline]
fn lift_n_to_2(d: Dual<1>) -> Dual<2> {
    Dual {
        re: d.re,
        eps: [d.eps[0], d.eps[0]],
    }
}

#[inline]
fn spin_channel_x_and_ss(
    n_sig: f64,
    s_sig: f64,
    t_sig: f64,
    sigma_min: f64,
    a_spin_const: f64,
) -> (Dual<3>, Dual<3>, Dual<1>, Dual<1>, Dual<3>, Dual<3>) {
    let n1 = Dual::<1>::variable(n_sig, 0);
    let n_cbrt1 = n1.cbrt();
    let n_2_3_1 = n_cbrt1 * n_cbrt1;
    let n_5_3_1 = n1 * n_2_3_1;
    let n_8_3_1 = n1 * n_5_3_1;
    let rs_sig1 = Dual::from(RS_FACTOR) / n_cbrt1;

    let a1 = Dual::from(a_spin_const) * rs_sig1;
    let fx_lda_att1 = n1 * (Dual::from(LDA_X_FACTOR * RS_FACTOR) / rs_sig1) * attenuation(a1);
    let stoll1 = n1 * pw92(rs_sig1, 1, true);

    let s3 = floor(Dual::<3>::variable(s_sig, 1), sigma_min);
    let t3 = floor(Dual::<3>::variable(t_sig, 2), 1e-20);
    let x2_sig = s3 / lift1_to_3(n_8_3_1);
    let t_kin = t3 / lift1_to_3(n_5_3_1);

    let w1 = {
        let tk1 = Dual::<1>::variable(t_kin.re, 0);
        let k = Dual::from(K_SPIN);
        (k - tk1) / (k + tk1)
    };
    let w = t_kin.chain(w1.re, w1.eps[0]);
    let w2 = w * w;
    let w4 = w2 * w2;

    let ux1 = u(0.004, Dual::<1>::variable(x2_sig.re, 0));
    let ux = x2_sig.chain(ux1.re, ux1.eps[0]);
    let ex_density =
        lift1_to_3(fx_lda_att1) * (Dual::from(0.85) + Dual::from(1.007) * ux + Dual::from(0.259) * w);

    let us1 = u(0.2, Dual::<1>::variable(x2_sig.re, 0));
    let us = x2_sig.chain(us1.re, us1.eps[0]);
    let us3 = us * us * us;
    let us4 = us3 * us;
    let par_density = lift1_to_3(stoll1)
        * (Dual::from(0.443)
            - Dual::from(1.437) * us4
            - Dual::from(4.535) * w
            - Dual::from(3.39) * w2
            + Dual::from(4.278) * w4 * us3);

    (ex_density, par_density, stoll1, n_cbrt1, x2_sig, t_kin)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn energy_polarized(
    na_re: f64,
    nb_re: f64,
    saa_re: f64,
    sbb_re: f64,
    ta_re: f64,
    tb_re: f64,
    sigma_min: f64,
    a_spin_const: f64,
    has_a: bool,
    has_b: bool,
) -> (f64, [f64; 6]) {
    let (ex_a, par_a, stoll_a, na_cbrt1, x2_a, t_a) = if has_a {
        spin_channel_x_and_ss(na_re, saa_re, ta_re, sigma_min, a_spin_const)
    } else {
        (
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
        )
    };
    let (ex_b, par_b, stoll_b, nb_cbrt1, x2_b, t_b) = if has_b {
        spin_channel_x_and_ss(nb_re, sbb_re, tb_re, sigma_min, a_spin_const)
    } else {
        (
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
            Dual::from(0.0),
        )
    };

    let mut re = ex_a.re + ex_b.re + par_a.re + par_b.re;
    let mut eps = [
        ex_a.eps[0] + par_a.eps[0],
        ex_b.eps[0] + par_b.eps[0],
        ex_a.eps[1] + par_a.eps[1],
        ex_b.eps[1] + par_b.eps[1],
        ex_a.eps[2] + par_a.eps[2],
        ex_b.eps[2] + par_b.eps[2],
    ];

    if has_a && has_b {
        let na2 = Dual::<2>::variable(na_re, 0);
        let nb2 = Dual::<2>::variable(nb_re, 1);
        let n2 = na2 + nb2;
        let n1 = Dual::<1>::variable(na_re + nb_re, 0);
        let n_cbrt1 = n1.cbrt();
        let rs1 = Dual::from(RS_FACTOR) / n_cbrt1;
        let ec0 = lift_n_to_2(pw92(rs1, 0, true));
        let ec1 = lift_n_to_2(pw92(rs1, 1, true));
        let alpha_c = -lift_n_to_2(pw92(rs1, 2, true));

        let zeta = (na2 - nb2) / n2;
        let zeta2 = zeta * zeta;
        let zeta4 = zeta2 * zeta2;
        let na_4_3 = Dual {
            re: na_re * na_cbrt1.re,
            eps: [na_cbrt1.re + na_re * na_cbrt1.eps[0], 0.0],
        };
        let nb_4_3 = Dual {
            re: nb_re * nb_cbrt1.re,
            eps: [0.0, nb_cbrt1.re + nb_re * nb_cbrt1.eps[0]],
        };
        let n_4_3 = lift_n_to_2(n1 * n_cbrt1);
        let f_zeta =
            (Dual::from(TWO_POW_4_3) * (na_4_3 + nb_4_3) / n_4_3 - Dual::from(2.0))
                / Dual::from(DENOM_F_ZETA);
        let ec_pw92 = ec0
            + alpha_c * f_zeta * Dual::from(FZZ_INV) * (Dual::from(1.0) - zeta4)
            + (ec1 - ec0) * f_zeta * zeta4;
        let stoll_sum = Dual {
            re: stoll_a.re + stoll_b.re,
            eps: [stoll_a.eps[0], stoll_b.eps[0]],
        };
        let opposite_lda = n2 * ec_pw92 - stoll_sum;

        let x2_ab_re = 0.5 * (x2_a.re + x2_b.re);
        let t_ab_re = 0.5 * (t_a.re + t_b.re);
        let uo1 = u(0.006, Dual::<1>::variable(x2_ab_re, 0));
        let w1 = {
            let t1 = Dual::<1>::variable(t_ab_re, 0);
            let k = Dual::from(K_SPIN);
            (k - t1) / (k + t1)
        };
        let w2 = w1 * w1;
        let w6 = w2 * w2 * w2;
        let poly_no_uo =
            Dual::from(1.0) + Dual::from(1.358) * w1 + Dual::from(2.924) * w2 - Dual::from(1.39) * w6;
        let poly_uo = Dual::from(-8.812) * w2 + Dual::from(9.142) * w6;

        let os_enh_re = poly_no_uo.re + poly_uo.re * uo1.re;
        let d_enh_dx2ab = poly_uo.re * uo1.eps[0];
        let d_enh_dtab = poly_no_uo.eps[0] + poly_uo.eps[0] * uo1.re;

        let d_enh_da = 0.5 * (d_enh_dx2ab * x2_a.eps[0] + d_enh_dtab * t_a.eps[0]);
        let d_enh_db = 0.5 * (d_enh_dx2ab * x2_b.eps[0] + d_enh_dtab * t_b.eps[0]);
        let d_enh_dsaa = 0.5 * d_enh_dx2ab * x2_a.eps[1];
        let d_enh_dsbb = 0.5 * d_enh_dx2ab * x2_b.eps[1];
        let d_enh_dta = 0.5 * d_enh_dtab * t_a.eps[2];
        let d_enh_dtb = 0.5 * d_enh_dtab * t_b.eps[2];

        re += opposite_lda.re * os_enh_re;
        eps[0] += opposite_lda.eps[0] * os_enh_re + opposite_lda.re * d_enh_da;
        eps[1] += opposite_lda.eps[1] * os_enh_re + opposite_lda.re * d_enh_db;
        eps[2] += opposite_lda.re * d_enh_dsaa;
        eps[3] += opposite_lda.re * d_enh_dsbb;
        eps[4] += opposite_lda.re * d_enh_dta;
        eps[5] += opposite_lda.re * d_enh_dtb;
    }

    (re, eps)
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

/// Semilocal $\omega$B97M-V grid evaluation output for spin-polarized (open-shell / UKS) densities.
#[derive(Clone, Debug, PartialEq)]
pub struct Wb97mvPolarizedOutput {
    /// Exchange-correlation energy per particle $\epsilon_{\text{xc}}(\mathbf{r}_g)$ on each grid point.
    pub exc: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial n_\alpha$ on each grid point.
    pub vrho_a: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial n_\beta$ on each grid point.
    pub vrho_b: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \sigma_{\alpha\alpha}$ on each grid point.
    pub vsigma_aa: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \sigma_{\alpha\beta}$ on each grid point.
    pub vsigma_ab: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \sigma_{\beta\beta}$ on each grid point.
    pub vsigma_bb: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \tau_\alpha$ on each grid point.
    pub vtau_a: Vec<f64>,
    /// Derivative $\partial (n \epsilon_{\text{xc}}) / \partial \tau_\beta$ on each grid point.
    pub vtau_b: Vec<f64>,
}

/// Evaluate the spin-polarized (open-shell / UKS) semilocal $\omega$B97M-V MGGA functional
/// (Libxc 531) and its first derivatives on a molecular quadrature grid.
pub fn evaluate_wb97mv_polarized(
    rho_a: &[f64],
    rho_b: &[f64],
    sigma_aa: &[f64],
    sigma_ab: &[f64],
    sigma_bb: &[f64],
    tau_a: &[f64],
    tau_b: &[f64],
) -> Result<Wb97mvPolarizedOutput, String> {
    #[cfg(any(test, feature = "test-instrumentation"))]
    super::execution_audit::record(0);
    let ngrids = rho_a.len();
    if rho_b.len() != ngrids
        || sigma_aa.len() != ngrids
        || sigma_ab.len() != ngrids
        || sigma_bb.len() != ngrids
        || tau_a.len() != ngrids
        || tau_b.len() != ngrids
    {
        return Err(
            "omegaB97M-V polarized requires matching rho_a/b, sigma_aa/ab/bb, and tau_a/b lengths"
                .into(),
        );
    }
    if rho_a
        .iter()
        .chain(rho_b)
        .chain(sigma_aa)
        .chain(sigma_ab)
        .chain(sigma_bb)
        .chain(tau_a)
        .chain(tau_b)
        .any(|x| !x.is_finite())
    {
        return Err("omegaB97M-V polarized requires finite grid invariants".into());
    }
    let mut exc = vec![0.0; ngrids];
    let mut vrho_a = vec![0.0; ngrids];
    let mut vrho_b = vec![0.0; ngrids];
    let mut vsigma_aa = vec![0.0; ngrids];
    let vsigma_ab = vec![0.0; ngrids];
    let mut vsigma_bb = vec![0.0; ngrids];
    let mut vtau_a = vec![0.0; ngrids];
    let mut vtau_b = vec![0.0; ngrids];
    let spin_thresh = 0.5 * THRESHOLD;
    let sigma_min = spin_thresh.powf(8.0 / 3.0);
    let a_spin_const = (2.0 / (9.0 * PI)).cbrt() * WB97M_V_OMEGA / 2.0;
    for g in 0..ngrids {
        let ra = rho_a[g].max(0.0);
        let rb = rho_b[g].max(0.0);
        let total = ra + rb;
        if total < THRESHOLD {
            continue;
        }
        let has_a = ra > spin_thresh;
        let has_b = rb > spin_thresh;
        let (val_re, val_eps) = energy_polarized(
            ra.max(spin_thresh),
            rb.max(spin_thresh),
            sigma_aa[g],
            sigma_bb[g],
            tau_a[g],
            tau_b[g],
            sigma_min,
            a_spin_const,
            has_a,
            has_b,
        );
        exc[g] = val_re / total;
        if has_a {
            vrho_a[g] = val_eps[0];
            vsigma_aa[g] = val_eps[2];
            vtau_a[g] = val_eps[4];
        }
        if has_b {
            vrho_b[g] = val_eps[1];
            vsigma_bb[g] = val_eps[3];
            vtau_b[g] = val_eps[5];
        }
    }
    Ok(Wb97mvPolarizedOutput {
        exc,
        vrho_a,
        vrho_b,
        vsigma_aa,
        vsigma_ab,
        vsigma_bb,
        vtau_a,
        vtau_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wb97mv_polarized_matches_unpolarized_limit_and_finite_differences() {
        let rho = vec![0.24, 0.06, 0.012];
        let sigma = vec![0.036, 0.005, 0.0004];
        let tau = vec![0.14, 0.028, 0.0032];
        let unpol = evaluate_wb97mv_unpolarized(&rho, &sigma, &tau).unwrap();

        let rho_a: Vec<f64> = rho.iter().map(|&r| 0.5 * r).collect();
        let rho_b = rho_a.clone();
        let sig_aa: Vec<f64> = sigma.iter().map(|&s| 0.25 * s).collect();
        let sig_ab = sig_aa.clone();
        let sig_bb = sig_aa.clone();
        let tau_a: Vec<f64> = tau.iter().map(|&t| 0.5 * t).collect();
        let tau_b = tau_a.clone();
        let pol = evaluate_wb97mv_polarized(
            &rho_a, &rho_b, &sig_aa, &sig_ab, &sig_bb, &tau_a, &tau_b,
        )
        .unwrap();

        for i in 0..rho.len() {
            assert!((pol.exc[i] - unpol.exc[i]).abs() < 1e-14);
            assert!((pol.vrho_a[i] - unpol.vrho[i]).abs() < 1e-13);
            assert!((pol.vrho_b[i] - unpol.vrho[i]).abs() < 1e-13);
            assert!((0.25 * (pol.vsigma_aa[i] + pol.vsigma_bb[i]) - unpol.vsigma[i]).abs() < 1e-13);
            assert!((pol.vtau_a[i] - unpol.vtau[i]).abs() < 1e-13);
            assert!((pol.vtau_b[i] - unpol.vtau[i]).abs() < 1e-13);
        }

        // Open-shell spin-polarized finite-difference check
        let ra = vec![0.19, 0.05, 0.011];
        let rb = vec![0.08, 0.02, 0.000];
        let saa = vec![0.021, 0.003, 0.0005];
        let sab = vec![0.009, 0.001, 0.0000];
        let sbb = vec![0.006, 0.0008, 0.0000];
        let ta = vec![0.095, 0.018, 0.0022];
        let tb = vec![0.031, 0.006, 0.0000];
        let out = evaluate_wb97mv_polarized(&ra, &rb, &saa, &sab, &sbb, &ta, &tb).unwrap();

        // Spin-swap symmetry check on point 0 and 1
        let swapped = evaluate_wb97mv_polarized(&rb, &ra, &sbb, &sab, &saa, &tb, &ta).unwrap();
        for i in 0..2 {
            assert!((out.exc[i] - swapped.exc[i]).abs() < 1e-14);
            assert!((out.vrho_a[i] - swapped.vrho_b[i]).abs() < 1e-14);
            assert!((out.vsigma_aa[i] - swapped.vsigma_bb[i]).abs() < 1e-14);
            assert!((out.vtau_a[i] - swapped.vtau_b[i]).abs() < 1e-14);
        }

        for i in 0..2 {
            let h = 1e-7;
            let mut ra_p = ra.clone();
            let mut ra_m = ra.clone();
            ra_p[i] += h;
            ra_m[i] -= h;
            let ep = evaluate_wb97mv_polarized(&ra_p, &rb, &saa, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra_p[i] + rb[i]);
            let em = evaluate_wb97mv_polarized(&ra_m, &rb, &saa, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra_m[i] + rb[i]);
            assert!(((ep - em) / (2.0 * h) - out.vrho_a[i]).abs() < 1e-8);

            let mut rb_p = rb.clone();
            let mut rb_m = rb.clone();
            rb_p[i] += h;
            rb_m[i] -= h;
            let ep = evaluate_wb97mv_polarized(&ra, &rb_p, &saa, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb_p[i]);
            let em = evaluate_wb97mv_polarized(&ra, &rb_m, &saa, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb_m[i]);
            assert!(((ep - em) / (2.0 * h) - out.vrho_b[i]).abs() < 1e-8);

            let hs = 1e-7 * saa[i].max(1e-3);
            let mut saa_p = saa.clone();
            let mut saa_m = saa.clone();
            saa_p[i] += hs;
            saa_m[i] -= hs;
            let ep = evaluate_wb97mv_polarized(&ra, &rb, &saa_p, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb[i]);
            let em = evaluate_wb97mv_polarized(&ra, &rb, &saa_m, &sab, &sbb, &ta, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb[i]);
            assert!(((ep - em) / (2.0 * hs) - out.vsigma_aa[i]).abs() < 1e-7);

            let ht = 1e-7;
            let mut ta_p = ta.clone();
            let mut ta_m = ta.clone();
            ta_p[i] += ht;
            ta_m[i] -= ht;
            let ep = evaluate_wb97mv_polarized(&ra, &rb, &saa, &sab, &sbb, &ta_p, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb[i]);
            let em = evaluate_wb97mv_polarized(&ra, &rb, &saa, &sab, &sbb, &ta_m, &tb)
                .unwrap()
                .exc[i]
                * (ra[i] + rb[i]);
            assert!(((ep - em) / (2.0 * ht) - out.vtau_a[i]).abs() < 1e-8);
        }
    }
}
