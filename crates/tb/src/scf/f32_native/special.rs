//! Target-portable native-f32 special functions shared with canonical Slang.

const ERF_P: f32 = 0.3275911;
const ERF_A1: f32 = 0.254829592;
const ERF_A2: f32 = -0.284496736;
const ERF_A3: f32 = 1.421413741;
const ERF_A4: f32 = -1.453152027;
const ERF_A5: f32 = 1.061405429;

/// Error-function approximation used identically by Rust and Slang/WebGPU.
///
/// This is the five-coefficient Abramowitz-Stegun form evaluated entirely in
/// native `f32`. Keeping this approximation in both paths avoids depending on
/// backend-specific transcendental support and keeps TB1/AES/CN derivatives
/// internally variational.
#[inline]
pub(crate) fn portable_erf_f32(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * (-magnitude * magnitude).exp();
    if value < 0.0 {
        -result
    } else {
        result
    }
}

/// Exact derivative of [`portable_erf_f32`] with respect to its argument.
#[inline]
pub(crate) fn portable_erf_derivative_f32(value: f32) -> f32 {
    let magnitude = value.abs();
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let t2 = t * t;
    let polynomial = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let derivative_polynomial =
        ERF_A1 + t * (2.0 * ERF_A2 + t * (3.0 * ERF_A3 + t * (4.0 * ERF_A4 + t * 5.0 * ERF_A5)));
    (-magnitude * magnitude).exp()
        * (2.0 * magnitude * polynomial + ERF_P * t2 * derivative_polynomial)
}
