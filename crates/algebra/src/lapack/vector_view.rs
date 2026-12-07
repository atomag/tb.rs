//! Small BLAS-style helpers over strided ndarray vector views.

use crate::Real;
use ndarray::{ArrayView1, ArrayViewMut1};

use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlapy2::dlapy2;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[inline]
fn sign(a: Real, b: Real) -> Real {
    if b >= ZERO {
        a.abs()
    } else {
        -a.abs()
    }
}

pub(crate) fn ddot_view(x: ArrayView1<'_, Real>, y: ArrayView1<'_, Real>) -> Real {
    debug_assert_eq!(x.len(), y.len());
    let mut sum = ZERO;
    for i in 0..x.len() {
        sum += x[i] * y[i];
    }
    sum
}

pub(crate) fn dnrm2_view(x: ArrayView1<'_, Real>) -> Real {
    let tsml = (Real::RADIX as Real).powf(((Real::MIN_EXP as Real - 1.0) * 0.5).ceil());
    let tbig = (Real::RADIX as Real)
        .powf(((Real::MAX_EXP as Real - Real::MANTISSA_DIGITS as Real + 1.0) * 0.5).floor());
    let ssml = (Real::RADIX as Real)
        .powf(-((Real::MIN_EXP as Real - Real::MANTISSA_DIGITS as Real) * 0.5).floor());
    let sbig = (Real::RADIX as Real)
        .powf(-((Real::MAX_EXP as Real + Real::MANTISSA_DIGITS as Real - 1.0) * 0.5).ceil());

    if x.is_empty() {
        return ZERO;
    }

    let mut notbig = true;
    let mut asml = ZERO;
    let mut amed = ZERO;
    let mut abig = ZERO;
    for value in x.iter().copied() {
        let ax = value.abs();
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
    }

    let (scl, sumsq) = if abig > ZERO {
        // Fortran: AMED.NE.AMED.
        if (amed > ZERO) || (amed > Real::MAX) || amed.is_nan() {
            abig += (amed * sbig) * sbig;
        }
        (ONE / sbig, abig)
    } else if asml > ZERO {
        // Fortran: AMED.NE.AMED.
        if (amed > ZERO) || (amed > Real::MAX) || amed.is_nan() {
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
        (ONE, amed)
    };

    scl * sumsq.sqrt()
}

pub(crate) fn dscal_view(da: Real, mut x: ArrayViewMut1<'_, Real>) {
    if da == ONE {
        return;
    }
    for value in x.iter_mut() {
        *value *= da;
    }
}

#[allow(dead_code)]
pub(crate) fn daxpy_view(da: Real, x: ArrayView1<'_, Real>, mut y: ArrayViewMut1<'_, Real>) {
    debug_assert_eq!(x.len(), y.len());
    if da == ZERO {
        return;
    }
    for i in 0..x.len() {
        y[i] += da * x[i];
    }
}

pub(crate) fn dlarfg_view(n: usize, alpha: &mut Real, mut x: ArrayViewMut1<'_, Real>) -> Real {
    if n <= 1 {
        return ZERO;
    }

    let mut xnorm = dnrm2_view(x.view());
    if xnorm == ZERO {
        return ZERO;
    }

    let mut beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    let safmin = dlamch_sfmin() / dlamch_eps();
    let mut knt = 0usize;

    if beta.abs() < safmin {
        let rsafmn = ONE / safmin;
        loop {
            knt += 1;
            dscal_view(rsafmn, x.view_mut());
            beta *= rsafmn;
            *alpha *= rsafmn;

            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }

        xnorm = dnrm2_view(x.view());
        beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    }

    let tau = (beta - *alpha) / beta;
    dscal_view(ONE / (*alpha - beta), x.view_mut());

    if knt > 0 {
        for _ in 0..knt {
            beta *= safmin;
        }
    }
    *alpha = beta;

    tau
}
