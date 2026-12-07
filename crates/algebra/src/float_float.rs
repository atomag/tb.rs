//! Shared compensated `FloatFloat` (two-word `f32` / double-single) algebra
//! for host preparation, GPU buffer packing, parity oracles, and WGSL shaders.

use crate::{Error, Result};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Canonical WGSL source for compensated `FloatFloat` arithmetic and elementary functions.
pub const FLOAT_FLOAT_WGSLINC: &str = include_str!("../shaders/float_float.wgslinc");

/// Canonical WGSL source for compensated `FloatFloat` arithmetic with explicit `rounding_mask()` barriers.
pub const FLOAT_FLOAT_ROUNDED_WGSLINC: &str =
    include_str!("../shaders/float_float_rounded.wgslinc");

/// Two-word `f32` array representation (`[hi, lo]`) matching `vec2<f32>` in WGSL storage buffers.
pub type Ds = [f32; 2];

/// Unevaluated two-word `f32` sum `hi + lo` representing ~48 bits of significand precision.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatFloat {
    pub hi: f32,
    pub lo: f32,
}

impl FloatFloat {
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    #[inline]
    pub const fn new(hi: f32, lo: f32) -> Self {
        Self { hi, lo }
    }

    #[inline]
    pub const fn from_f32(value: f32) -> Self {
        Self { hi: value, lo: 0.0 }
    }

    /// Split a binary64 value into a high binary32 word and its residual binary32 word.
    #[inline]
    pub fn from_f64(value: f64) -> Self {
        let hi = value as f32;
        let lo = (value - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    /// Fallible conversion from `f64` rejecting values whose high or low `f32` word is non-finite.
    #[inline]
    pub fn try_from_f64(value: f64) -> Result<Self> {
        let ff = Self::from_f64(value);
        if !ff.is_finite() {
            return Err(Error::InvalidInput(
                "input exceeds finite double-single range".to_owned(),
            ));
        }
        Ok(ff)
    }

    #[inline]
    pub const fn from_words(words: Ds) -> Self {
        Self {
            hi: words[0],
            lo: words[1],
        }
    }

    #[inline]
    pub const fn to_words(self) -> Ds {
        [self.hi, self.lo]
    }

    #[inline]
    pub const fn to_tuple(self) -> (f32, f32) {
        (self.hi, self.lo)
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        f64::from(self.hi) + f64::from(self.lo)
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        self.hi + self.lo
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }
}

/// Knuth error-free transformation of `a + b` into `hi + lo`.
#[inline]
pub fn two_sum(a: f32, b: f32) -> FloatFloat {
    let hi = a + b;
    let v = hi - a;
    let lo = (a - (hi - v)) + (b - v);
    FloatFloat { hi, lo }
}

/// Dekker fast error-free sum when `|a| >= |b|`.
#[inline]
pub fn quick_two_sum(a: f32, b: f32) -> FloatFloat {
    let hi = a + b;
    FloatFloat {
        hi,
        lo: b - (hi - a),
    }
}

/// Compensated addition matching WGSL `add_ff` (ends with `quick_two_sum`).
#[inline]
pub fn add_ff(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    let h = two_sum(a.hi, b.hi);
    let l = two_sum(a.lo, b.lo);
    let m = two_sum(h.lo, l.hi);
    let q = two_sum(h.hi, m.hi);
    quick_two_sum(q.hi, q.lo + m.lo + l.lo)
}

/// Compensated addition matching WGSL `add_ff_two_sum` (ends with `two_sum`
/// rather than `quick_two_sum` for bit-exact parity with Fourier/force kernels).
#[inline]
pub fn add_ff_two_sum(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    let h = two_sum(a.hi, b.hi);
    let l = two_sum(a.lo, b.lo);
    let m = two_sum(h.lo, l.hi);
    let q = two_sum(h.hi, m.hi);
    two_sum(q.hi, q.lo + m.lo + l.lo)
}

#[inline]
pub const fn negate_ff(a: FloatFloat) -> FloatFloat {
    FloatFloat {
        hi: -a.hi,
        lo: -a.lo,
    }
}

#[inline]
pub fn sub_ff(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    add_ff(a, negate_ff(b))
}

#[inline]
pub fn add_scalar_ff(a: FloatFloat, b: f32) -> FloatFloat {
    let s = two_sum(a.hi, b);
    quick_two_sum(s.hi, a.lo + s.lo)
}

/// Multiply a `FloatFloat` by a single-word `f32` scalar matching WGSL `scale_ff`.
#[inline]
pub fn scale_ff(a: FloatFloat, b: f32) -> FloatFloat {
    let h = a.hi * b;
    quick_two_sum(h, a.hi.mul_add(b, -h) + a.lo * b)
}

/// Square a `FloatFloat` matching WGSL `square_ff`.
#[inline]
pub fn square_ff(a: FloatFloat) -> FloatFloat {
    let h = a.hi * a.hi;
    quick_two_sum(h, a.hi.mul_add(a.hi, -h) + 2.0 * a.hi * a.lo + a.lo * a.lo)
}

/// Compensated multiplication matching WGSL `multiply_ff` (ends with `quick_two_sum`).
#[inline]
pub fn multiply_ff(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    let h = a.hi * b.hi;
    let e = a.hi.mul_add(b.hi, -h);
    let cross = a.hi.mul_add(b.lo, a.lo * b.hi);
    quick_two_sum(h, e + (cross + a.lo * b.lo))
}

/// Compensated multiplication matching WGSL `mul_ff_two_sum` (ends with `two_sum`
/// and left-associative cross sum for bit-exact parity with Fourier/force kernels).
#[inline]
pub fn mul_ff_two_sum(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    let h = a.hi * b.hi;
    two_sum(
        h,
        a.hi.mul_add(b.hi, -h) + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo,
    )
}

/// Compensated division matching WGSL `divide_ff`.
#[inline]
pub fn divide_ff(a: FloatFloat, b: FloatFloat) -> FloatFloat {
    let q = a.hi / b.hi;
    let remainder = sub_ff(a, multiply_ff(FloatFloat::from_f32(q), b));
    let second = remainder.hi / b.hi;
    let residual = sub_ff(remainder, multiply_ff(FloatFloat::from_f32(second), b));
    add_ff(
        FloatFloat::from_f32(q),
        add_ff(
            FloatFloat::from_f32(second),
            FloatFloat::from_f32((residual.hi + residual.lo) / b.hi),
        ),
    )
}

/// Compensated square root matching WGSL `sqrt_ff`.
#[inline]
pub fn sqrt_ff(x: FloatFloat) -> FloatFloat {
    if x.hi <= 0.0 {
        return FloatFloat::ZERO;
    }
    let mut y = FloatFloat::from_f32(x.hi.sqrt());
    for _ in 0..2 {
        y = scale_ff(add_ff(y, divide_ff(x, y)), 0.5);
    }
    y
}

/// Compensated cube root matching WGSL `cbrt_ff`.
#[inline]
pub fn cbrt_ff(x: FloatFloat) -> FloatFloat {
    if x.hi == 0.0 {
        return FloatFloat::ZERO;
    }
    let mut y = FloatFloat::from_f32(x.hi.abs().powf(1.0 / 3.0));
    if x.hi < 0.0 {
        y = negate_ff(y);
    }
    let third = FloatFloat::new(3.333_333_4e-1, -9.934_108e-9);
    for _ in 0..3 {
        y = multiply_ff(third, add_ff(scale_ff(y, 2.0), divide_ff(x, square_ff(y))));
    }
    y
}

impl Add for FloatFloat {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        add_ff(self, rhs)
    }
}

impl Sub for FloatFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        sub_ff(self, rhs)
    }
}

impl Mul for FloatFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        multiply_ff(self, rhs)
    }
}

impl Div for FloatFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        divide_ff(self, rhs)
    }
}

impl Neg for FloatFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        negate_ff(self)
    }
}

/// Split one `f64` value into `[hi, lo]` words.
#[inline]
pub fn split_f64_words(value: f64) -> Ds {
    FloatFloat::from_f64(value).to_words()
}

/// Split one `f64` value into a `(hi, lo)` tuple.
#[inline]
pub fn split_f64_tuple(value: f64) -> (f32, f32) {
    FloatFloat::from_f64(value).to_tuple()
}

/// Split one `f64` value into raw IEEE-754 `[hi_bits, lo_bits]` words for uniform blocks.
#[inline]
pub fn split_f64_bits(value: f64) -> [u32; 2] {
    let [hi, lo] = split_f64_words(value);
    [hi.to_bits(), lo.to_bits()]
}

/// Append one finite `f64` value as `[hi, lo]` words onto `words`.
#[inline]
pub fn try_push_f64_words(words: &mut Vec<f32>, value: f64) -> Result<()> {
    words.extend(FloatFloat::try_from_f64(value)?.to_words());
    Ok(())
}

/// Split binary64 values into interleaved `[hi_0, lo_0, hi_1, lo_1, ...]` words.
pub fn split_f64_interleaved(values: &[f64]) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * values.len());
    for &value in values {
        let [hi, lo] = split_f64_words(value);
        out.push(hi);
        out.push(lo);
    }
    out
}

/// Split binary64 values into separate `(high, low)` planes.
pub fn split_f64_planes(values: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let mut high = Vec::with_capacity(values.len());
    let mut low = Vec::with_capacity(values.len());
    for &value in values {
        let (hi, lo) = split_f64_tuple(value);
        high.push(hi);
        low.push(lo);
    }
    (high, low)
}

/// Split binary64 values into stacked `[hi_0..hi_n, lo_0..lo_n]` planes in one buffer.
pub fn split_f64_stacked(values: &[f64]) -> Vec<f32> {
    let n = values.len();
    let mut out = vec![0.0_f32; 2 * n];
    for (i, &value) in values.iter().enumerate() {
        let (hi, lo) = split_f64_tuple(value);
        out[i] = hi;
        out[n + i] = lo;
    }
    out
}

/// Recombine high and residual binary32 planes in binary64.
pub fn recombine_planes(high: &[f32], low: &[f32]) -> Vec<f64> {
    assert_eq!(high.len(), low.len(), "plane length mismatch");
    high.iter()
        .zip(low)
        .map(|(&hi, &lo)| FloatFloat::new(hi, lo).to_f64())
        .collect()
}

/// Recombine stacked `[hi_0..hi_n, lo_0..lo_n]` planes into binary64.
pub fn recombine_stacked(planes: &[f32]) -> Vec<f64> {
    assert!(
        planes.len().is_multiple_of(2),
        "stacked plane length must be even"
    );
    let half = planes.len() / 2;
    recombine_planes(&planes[..half], &planes[half..])
}

/// Recombine interleaved `[hi_0, lo_0, hi_1, lo_1, ...]` words into binary64.
pub fn recombine_interleaved(words: &[f32]) -> Vec<f64> {
    assert!(
        words.len().is_multiple_of(2),
        "interleaved word length must be even"
    );
    words
        .chunks_exact(2)
        .map(|pair| FloatFloat::new(pair[0], pair[1]).to_f64())
        .collect()
}

/// Convert `f64` values into `[hi, lo]` double-single pairs, rejecting non-finite words.
pub fn try_pack_f64_words(values: &[f64]) -> Result<Vec<Ds>> {
    let mut out = Vec::with_capacity(values.len());
    try_pack_f64_words_into(values, &mut out)?;
    Ok(out)
}

/// Convert `f64` values into an existing `Vec<[f32; 2]>` buffer, rejecting non-finite words.
pub fn try_pack_f64_words_into(values: &[f64], out: &mut Vec<Ds>) -> Result<()> {
    out.clear();
    out.reserve(values.len());
    for &value in values {
        out.push(FloatFloat::try_from_f64(value)?.to_words());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every f64 to double-single packing layout round-trips to double-single
    /// precision, and the fallible packers reject values f32 cannot hold.
    #[test]
    fn packing_layouts_roundtrip_and_reject_non_finite_values() {
        let inputs = [
            std::f64::consts::PI,
            -std::f64::consts::E,
            1.0e-7 + 1.0,
            12345.678901234567,
        ];
        let (hi, lo) = split_f64_planes(&inputs);
        let recombined = recombine_planes(&hi, &lo);
        let stacked = split_f64_stacked(&inputs);
        let interleaved = split_f64_interleaved(&inputs);
        assert_eq!(recombine_stacked(&stacked), recombined);
        assert_eq!(recombine_interleaved(&interleaved), recombined);
        for (&want, &got) in inputs.iter().zip(&recombined) {
            let rel_err = (want - got).abs() / want.abs();
            assert!(
                rel_err < 1.0e-14,
                "want={want}, got={got}, rel_err={rel_err:e}"
            );
        }

        let mut words = Vec::new();
        try_push_f64_words(&mut words, std::f64::consts::PI).unwrap();
        let bits = split_f64_bits(std::f64::consts::PI);
        assert_eq!(words, [f32::from_bits(bits[0]), f32::from_bits(bits[1])]);
        assert!(try_push_f64_words(&mut words, f64::INFINITY).is_err());

        assert!(try_pack_f64_words(&[1.0, f64::NAN]).is_err());
        assert!(try_pack_f64_words(&[1.0e300]).is_err());
        assert!(try_pack_f64_words(&[1.0, -2.5]).is_ok());
    }

    #[test]
    fn compensated_operations_match_f64_to_double_single_accuracy() {
        let a = FloatFloat::from_f64(std::f64::consts::PI);
        let b = FloatFloat::from_f64(std::f64::consts::SQRT_2);
        assert!(
            ((a + b).to_f64() - (std::f64::consts::PI + std::f64::consts::SQRT_2)).abs() < 1e-13
        );
        assert!(
            ((a - b).to_f64() - (std::f64::consts::PI - std::f64::consts::SQRT_2)).abs() < 1e-13
        );
        assert!(
            ((a * b).to_f64() - (std::f64::consts::PI * std::f64::consts::SQRT_2)).abs() < 1e-13
        );
        assert!(
            ((a / b).to_f64() - (std::f64::consts::PI / std::f64::consts::SQRT_2)).abs() < 1e-13
        );
        assert!((sqrt_ff(a).to_f64() - std::f64::consts::PI.sqrt()).abs() < 1e-13);
        assert!((cbrt_ff(a).to_f64() - std::f64::consts::PI.cbrt()).abs() < 1e-13);
        assert!(
            (add_ff_two_sum(a, b).to_f64() - (std::f64::consts::PI + std::f64::consts::SQRT_2))
                .abs()
                < 1e-13
        );
        assert!(
            (mul_ff_two_sum(a, b).to_f64() - (std::f64::consts::PI * std::f64::consts::SQRT_2))
                .abs()
                < 1e-13
        );
    }
}
