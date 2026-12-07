//! DNRM2: Euclidean norm of a vector.
//!
//! Translated from LAPACK's `dnrm2.f90`.
//!
//! DNRM2 returns
//! \[
//! \text{DNRM2} = \sqrt{x^T x}
//! \]

use crate::Real;

/// Computes the Euclidean norm of a vector.
///
/// # Arguments
/// * `n` - Number of elements in vector
/// * `x` - Input vector storage
/// * `incx` - Stride between consecutive elements.
///
/// Mirrors BLAS `dnrm2` behavior, including `incx == 0` counting `x[0]` `n` times.
pub(crate) fn dnrm2(n: usize, x: &[Real], incx: isize) -> Real {
    const ZERO: Real = 0.0;
    const ONE: Real = 1.0;

    // -- Blue's scaling constants --
    let tsml = (Real::RADIX as Real).powf(((Real::MIN_EXP as Real - 1.0) * 0.5).ceil());
    let tbig = (Real::RADIX as Real)
        .powf(((Real::MAX_EXP as Real - Real::MANTISSA_DIGITS as Real + 1.0) * 0.5).floor());
    let ssml = (Real::RADIX as Real)
        .powf(-((Real::MIN_EXP as Real - Real::MANTISSA_DIGITS as Real) * 0.5).floor());
    let sbig = (Real::RADIX as Real)
        .powf(-((Real::MAX_EXP as Real + Real::MANTISSA_DIGITS as Real - 1.0) * 0.5).ceil());
    let max_n = Real::MAX;

    // Quick return if possible
    if n == 0 {
        return ZERO;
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
        ix = -((n as isize - 1) * incx);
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

    let (scl, sumsq) = if abig > ZERO {
        // Combine abig and amed if abig > 0.
        // Fortran: AMED.NE.AMED.
        if (amed > ZERO) || (amed > max_n) || amed.is_nan() {
            abig += (amed * sbig) * sbig;
        }
        (ONE / sbig, abig)
    } else if asml > ZERO {
        // Combine amed and asml if asml > 0.
        // Fortran: AMED.NE.AMED.
        if (amed > ZERO) || (amed > max_n) || amed.is_nan() {
            amed = amed.sqrt();
            asml = asml.sqrt() / ssml;

            let (ymin, ymax) = if asml > amed {
                (amed, asml)
            } else {
                (asml, amed)
            };
            (ONE, ymax * ymax * (ONE + (ymin / ymax) * (ymin / ymax)))
        } else {
            (ONE / ssml, asml)
        }
    } else {
        // Otherwise all values are mid-range
        (ONE, amed)
    };

    scl * sumsq.sqrt()
}
