//! DLASSQ: Update a scaled sum of squares.
//!
//! Translated from LAPACK's `dlassq.f90`.

use crate::Real;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

/// Updates `scale` and `sumsq` so that
/// `scale^2 * sumsq = x(1)^2 + ... + x(n)^2 + scale_in^2 * sumsq_in`.
///
/// # Arguments
/// * `n` - Number of elements to include
/// * `x` - Input vector storage
/// * `incx` - Stride between consecutive elements
/// * `scale` - On entry, input scale; on exit, updated scale
/// * `sumsq` - On entry, input scaled sum-of-squares; on exit, updated value
#[allow(clippy::many_single_char_names)]
pub(crate) fn dlassq(n: usize, x: &[Real], incx: isize, scale: &mut Real, sumsq: &mut Real) {
    // Scaling constants from LAPACK LA_CONSTANTS.
    let tsml = (Real::RADIX as Real).powf(((Real::MIN_EXP as Real - 1.0) * 0.5).ceil());
    let tbig = (Real::RADIX as Real)
        .powf(((Real::MAX_EXP as Real - Real::MANTISSA_DIGITS as Real + 1.0) * 0.5).floor());
    let ssml = (Real::RADIX as Real)
        .powf(-((Real::MIN_EXP as Real - Real::MANTISSA_DIGITS as Real) * 0.5).floor());
    let sbig = (Real::RADIX as Real)
        .powf(-((Real::MAX_EXP as Real + Real::MANTISSA_DIGITS as Real - 1.0) * 0.5).ceil());

    // Quick return if possible.
    if scale.is_nan() || sumsq.is_nan() {
        return;
    }
    if *sumsq == ZERO {
        *scale = ONE;
    }
    if *scale == ZERO {
        *scale = ONE;
        *sumsq = ZERO;
    }
    if n == 0 {
        return;
    }

    // Compute the sum of squares in 3 accumulators:
    // abig -- sums of squares scaled down to avoid overflow
    // asml -- sums of squares scaled up to avoid underflow
    // amed -- sums of squares that do not require scaling
    let mut notbig = true;
    let mut asml = ZERO;
    let mut amed = ZERO;
    let mut abig = ZERO;
    let mut ix: isize = 0;
    if incx < 0 {
        ix = (n as isize - 1) * -incx;
    }

    for _ in 0..n {
        let ax = x[ix as usize].abs();
        if ax > tbig {
            abig = abig + (ax * sbig) * (ax * sbig);
            notbig = false;
        } else if ax < tsml {
            if notbig {
                asml = asml + (ax * ssml) * (ax * ssml);
            }
        } else {
            amed = amed + ax * ax;
        }
        ix += incx;
    }

    // Put the existing sum of squares into one of the accumulators.
    if *sumsq > ZERO {
        let ax = *scale * (*sumsq).sqrt();
        if ax > tbig {
            if *scale > ONE {
                *scale = *scale * sbig;
                abig = abig + *scale * (*scale * *sumsq);
            } else {
                // sumsq > tbig^2 => (sbig * (sbig * sumsq)) is representable.
                abig = abig + *scale * (*scale * (sbig * (sbig * *sumsq)));
            }
        } else if ax < tsml {
            if notbig {
                if *scale < ONE {
                    *scale = *scale * ssml;
                    asml = asml + *scale * (*scale * *sumsq);
                } else {
                    // sumsq < tsml^2 => (ssml * (ssml * sumsq)) is representable.
                    asml = asml + *scale * (*scale * (ssml * (ssml * *sumsq)));
                }
            }
        } else {
            amed = amed + *scale * (*scale * *sumsq);
        }
    }

    // Combine abig and amed or amed and asml if more than one
    // accumulator was used.
    if abig > ZERO {
        // Combine abig and amed if abig > 0.
        if amed > ZERO || amed.is_nan() {
            abig = abig + (amed * sbig) * sbig;
        }
        *scale = ONE / sbig;
        *sumsq = abig;
    } else if asml > ZERO {
        // Combine amed and asml if asml > 0.
        if amed > ZERO || amed.is_nan() {
            amed = amed.sqrt();
            asml = asml.sqrt() / ssml;
            let (ymin, ymax) = if asml > amed {
                (amed, asml)
            } else {
                (asml, amed)
            };
            *scale = ONE;
            *sumsq = ymax * ymax * (ONE + (ymin / ymax) * (ymin / ymax));
        } else {
            *scale = ONE / ssml;
            *sumsq = asml;
        }
    } else {
        // Otherwise all values are mid-range or zero.
        *scale = ONE;
        *sumsq = amed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlassq_zero_length() {
        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [1.0, 2.0];
        dlassq(0, &x, 1, &mut scale, &mut sumsq);
        assert_eq!(scale, 1.0);
        assert_eq!(sumsq, 0.0);

        let mut scale = 3.0;
        let mut sumsq = 7.0;
        dlassq(0, &x, 1, &mut scale, &mut sumsq);
        assert_eq!(scale, 3.0);
        assert_eq!(sumsq, 7.0);
    }

    #[test]
    fn test_dlassq_strided_and_negative_incx() {
        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [1.0, 100.0, 2.0, 200.0, 3.0];
        dlassq(3, &x, 2, &mut scale, &mut sumsq);
        let expected = (14.0f64).sqrt();
        assert!((scale * sumsq.sqrt() - expected).abs() < 1e-14);

        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [2.0, 1.0, 3.0];
        dlassq(3, &x, -1, &mut scale, &mut sumsq);
        // x(1)=3, x(2)=1, x(3)=2 (for incx<0)
        let expected = (14.0f64).sqrt();
        assert!((scale * sumsq.sqrt() - expected).abs() < 1e-14);
    }

    #[test]
    fn test_dlassq_incx_zero_counts_first_element() {
        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [5.0, 99.0, -7.0];
        dlassq(4, &x, 0, &mut scale, &mut sumsq);
        assert!((scale * sumsq.sqrt() - 10.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlassq_accumulates_existing_sum() {
        let mut scale = 2.0;
        let mut sumsq = 1.0; // existing norm contribution = 4.0
        let x = [3.0, 4.0];
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        let expected = (29.0f64).sqrt();
        assert!((scale * sumsq.sqrt() - expected).abs() < 1e-14);
    }

    #[test]
    fn test_dlassq_large_values_no_overflow() {
        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [1.0e200, 1.0e200];
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        let expected = (2.0f64).sqrt() * 1.0e200;
        let value = scale * sumsq.sqrt();
        assert!((value / expected - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_dlassq_small_values_no_underflow() {
        let mut scale = 0.0;
        let mut sumsq = 0.0;
        let x = [1.0e-320, 1.0e-320];
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        let expected = (2.0f64).sqrt() * 1.0e-320;
        let value = scale * sumsq.sqrt();
        assert!((value / expected - 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_dlassq_nanf_propagation_on_inputs() {
        let mut scale = Real::NAN;
        let mut sumsq = 1.0;
        let x = [1.0, 2.0];
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        assert!(scale.is_nan());
        assert_eq!(sumsq, 1.0);

        let mut scale = 1.0;
        let mut sumsq = Real::NAN;
        dlassq(2, &x, 1, &mut scale, &mut sumsq);
        assert_eq!(scale, 1.0);
        assert!(sumsq.is_nan());
    }
}
