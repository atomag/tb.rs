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

    let (scl, sumsq) = if abig > ZERO {
        // Combine abig and amed if abig > 0.
        // Fortran: AMED.NE.AMED.
        if (amed > ZERO) || (amed > max_n) || amed.is_nan() {
            abig = abig + (amed * sbig) * sbig;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dnrm2_normal_vector() {
        let x = [3.0, 4.0, 12.0];
        let result = dnrm2(3, &x, 1);
        assert!((result - 13.0).abs() < 1e-14);
    }

    #[test]
    fn test_dnrm2_strided_positive_incx() {
        let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let result = dnrm2(3, &x, 2);
        assert!((result - 14f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn test_dnrm2_negative_incx() {
        let x = [3.0, 100.0, 1.0, 100.0, 2.0];
        let result = dnrm2(3, &x, -2);
        assert!((result - 14f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn test_dnrm2_incx_zero() {
        let x = [2.0, 7.0, 11.0];
        let result = dnrm2(4, &x, 0);
        assert!((result - 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_dnrm2_n_zero() {
        let x = [];
        let result = dnrm2(0, &x, 1);
        assert_eq!(result, 0.0);
    }

    #[test]
    fn test_dnrm2_large_values_no_overflow() {
        let x = [1.0e200, 1.0e200];
        let expected = (2.0f64).sqrt() * 1.0e200;
        let result = dnrm2(2, &x, 1);
        assert!((result / expected - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_dnrm2_small_values_no_underflow() {
        let x = [1.0e-320, 1.0e-320];
        let expected = (2.0f64).sqrt() * 1.0e-320;
        let result = dnrm2(2, &x, 1);
        assert!((result / expected - 1.0).abs() < 1e-8);
    }
}
