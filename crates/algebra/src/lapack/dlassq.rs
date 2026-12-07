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
            abig += (ax * sbig) * (ax * sbig);
            notbig = false;
        } else if ax < tsml {
            if notbig {
                asml += (ax * ssml) * (ax * ssml);
            }
        } else {
            amed += ax * ax;
        }
        ix += incx;
    }

    // Put the existing sum of squares into one of the accumulators.
    if *sumsq > ZERO {
        let ax = *scale * (*sumsq).sqrt();
        if ax > tbig {
            if *scale > ONE {
                *scale *= sbig;
                abig += *scale * (*scale * *sumsq);
            } else {
                // sumsq > tbig^2 => (sbig * (sbig * sumsq)) is representable.
                abig += *scale * (*scale * (sbig * (sbig * *sumsq)));
            }
        } else if ax < tsml {
            if notbig {
                if *scale < ONE {
                    *scale *= ssml;
                    asml += *scale * (*scale * *sumsq);
                } else {
                    // sumsq < tsml^2 => (ssml * (ssml * sumsq)) is representable.
                    asml += *scale * (*scale * (ssml * (ssml * *sumsq)));
                }
            }
        } else {
            amed += *scale * (*scale * *sumsq);
        }
    }

    // Combine abig and amed or amed and asml if more than one
    // accumulator was used.
    if abig > ZERO {
        // Combine abig and amed if abig > 0.
        if amed > ZERO || amed.is_nan() {
            abig += (amed * sbig) * sbig;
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
