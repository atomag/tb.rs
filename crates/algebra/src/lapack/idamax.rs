//! IDAMAX: find index of max absolute value element.
//!
//! Translated from LAPACK's `idamax.f`.
//!
//! Fortran-style behavior:
//! - `n <= 0` or `incx <= 0` returns `0`.
//! - otherwise returns the 1-based index of the first element with the largest
//!   absolute value.
//!
//! This Rust version returns a 0-based index in `Some(_)`:
//! `Some(i)` corresponds to Fortran index `i + 1`.
//! `None` corresponds to Fortran index `0` (invalid or empty input).
use crate::Real;

/// Returns the index of the first element with maximum absolute value.
#[allow(clippy::many_single_char_names)]
pub(crate) fn idamax(n: usize, dx: &[Real], incx: isize) -> Option<usize> {
    // IF (N.LT.1 .OR. INCX.LE.0) RETURN
    if n == 0 || incx <= 0 {
        return None;
    }

    // IF (INCX.EQ.1) THEN
    let mut idamax: usize = 0;
    if n == 1 {
        return Some(idamax);
    }

    let mut dmax = dx[0].abs();
    if incx == 1 {
        // code for increment equal to 1
        // DO I = 2,N
        for i in 1..n {
            let d = dx[i].abs();
            if d > dmax {
                idamax = i;
                dmax = d;
            }
        }
        return Some(idamax);
    }

    // code for increment not equal to 1
    let mut ix = incx as usize;
    let inc = incx as usize;
    for i in 1..n {
        let d = dx[ix].abs();
        if d > dmax {
            idamax = i;
            dmax = d;
        }
        ix += inc;
    }

    Some(idamax)
}
