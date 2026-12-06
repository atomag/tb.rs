//! Gaussian-regularized Coulomb kernels and their analytic derivatives.
//!
//! The radial factors follow the switching/Gaussian PCM discretization of
//! Lange and Herbert, J. Chem. Phys. 133, 244111 (2010),
//! <https://doi.org/10.1063/1.3511297>.
//! Both factors have finite limits at coincident sites.
use super::dual::Jet;
use std::f64::consts::PI;

const COULOMB_SERIES: [f64; 18] = [
    1.00000000000000000e+0,
    -3.33333333333333315e-1,
    1.00000000000000006e-1,
    -2.38095238095238082e-2,
    4.62962962962962937e-3,
    -7.57575757575757575e-4,
    1.06837606837606838e-4,
    -1.32275132275132281e-5,
    1.45891690009337058e-6,
    -1.45038522231504685e-7,
    1.31225329638028058e-8,
    -1.08922210371485731e-9,
    8.35070279514723971e-11,
    -5.94779401363763541e-12,
    3.95542951645852569e-13,
    -2.46682701026445706e-14,
    1.44832646435981379e-15,
    -8.03273501241577328e-17,
];

const NORMAL_SERIES: [f64; 18] = [
    6.66666666666666630e-1,
    -4.00000000000000022e-1,
    1.42857142857142849e-1,
    -3.70370370370370350e-2,
    7.57575757575757597e-3,
    -1.28205128205128205e-3,
    1.85185185185185176e-4,
    -2.33426704014939293e-5,
    2.61069340016708449e-6,
    -2.62450659276056117e-7,
    2.39628862817268617e-8,
    -2.00416867083533763e-9,
    1.54642644354578514e-10,
    -1.10752026460838719e-11,
    7.40048103079337124e-13,
    -4.63464468595140413e-14,
    2.73112990422136301e-15,
    -1.51970662397055167e-16,
];

#[inline]
fn polynomial(x: Jet, coefficients: &[f64; 18]) -> Jet {
    let mut value = Jet::constant(coefficients[17]);
    for coefficient in coefficients[..17].iter().rev() {
        value = value * x + *coefficient;
    }
    value
}

/// `erf(alpha * r) / r`, using `r²` as the independent variable.
#[inline]
pub(crate) fn gaussian_coulomb(r2: Jet, alpha: f64) -> Jet {
    let x = r2 * (alpha * alpha);
    if x.v < 0.5 {
        return polynomial(x, &COULOMB_SERIES) * (2.0 * alpha / PI.sqrt());
    }
    let r = r2.sqrt();
    (r * alpha).erf() / r
}

/// `[erf(alpha*r)/r - 2*alpha/sqrt(pi)*exp(-alpha^2*r^2)] / r^2`.
///
/// Multiply this factor by `(r_i - r_j) . n_j` to obtain the off-diagonal
/// double-layer matrix entry. A power series also preserves its first
/// and second derivatives near coincident sites.
#[inline]
pub(crate) fn gaussian_normal(r2: Jet, alpha: f64) -> Jet {
    gaussian_layers(r2, alpha).1
}

/// The radial normal derivative uses the same Coulomb value as the single layer.
#[inline]
pub(crate) fn gaussian_layers(r2: Jet, alpha: f64) -> (f64, Jet) {
    let x = r2 * (alpha * alpha);
    let prefactor = 2.0 * alpha / PI.sqrt();
    if x.v < 0.5 {
        return (
            gaussian_coulomb_scalar(r2.v, alpha),
            polynomial(x, &NORMAL_SERIES) * (prefactor * alpha * alpha),
        );
    }
    let coulomb = gaussian_coulomb(r2, alpha);
    (coulomb.v, (coulomb - (-x).exp() * prefactor) / r2)
}

/// Scalar `erf(alpha * r) / r` with its exact coincident limit `2 * alpha / sqrt(pi)`.
#[inline]
pub fn gaussian_coulomb_scalar(r2: f64, alpha: f64) -> f64 {
    gaussian_coulomb(Jet::from(r2), alpha).v
}

/// Scalar `[erf(alpha*r)/r - 2*alpha/sqrt(pi)*exp(-alpha^2*r^2)] / r^2`.
#[inline]
pub fn gaussian_normal_scalar(r2: f64, alpha: f64) -> f64 {
    gaussian_normal(Jet::from(r2), alpha).v
}

/// Evaluate directional derivatives `(a, b, ab)` of `erf(alpha * |s - R|) / |s - R|`
/// where `s` moves with `dir_s` and `R` moves with `dir_r`.
#[inline]
pub fn gaussian_coulomb_directional(
    s: [f64; 3],
    dir_s_a: [f64; 3],
    dir_s_b: [f64; 3],
    r: [f64; 3],
    dir_r_a: [f64; 3],
    dir_r_b: [f64; 3],
    alpha: f64,
) -> (f64, f64, f64, f64) {
    let mut r2 = Jet::constant(0.0);
    for axis in 0..3 {
        let delta = Jet {
            v: s[axis] - r[axis],
            a: dir_s_a[axis] - dir_r_a[axis],
            b: dir_s_b[axis] - dir_r_b[axis],
            ab: 0.0,
        };
        r2 += delta * delta;
    }
    let val = gaussian_coulomb(r2, alpha);
    (val.v, val.a, val.b, val.ab)
}
