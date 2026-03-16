use crate::{Error, Real, Result};

pub(crate) fn lsame(ca: char, cb: char) -> bool {
    ca.eq_ignore_ascii_case(&cb)
}

fn dlamch_key(cmach: &str) -> Option<char> {
    cmach
        .chars()
        .find(|ch| !ch.is_ascii_whitespace())
        .map(|ch| ch.to_ascii_uppercase())
}

pub(crate) fn dlamch(cmach: &str) -> Real {
    let one = 1.0_f64;
    let rnd = one;
    let eps = if one == rnd {
        f64::EPSILON * 0.5
    } else {
        f64::EPSILON
    };

    match dlamch_key(cmach) {
        Some('E') => eps,
        Some('S') => dlamch_safe_min(),
        Some('B') => 2.0,
        Some('P') => eps * 2.0,
        Some('N') => f64::MANTISSA_DIGITS as Real,
        Some('R') => 1.0,
        Some('M') => f64::MIN_EXP as Real,
        Some('U') => f64::MIN_POSITIVE,
        Some('L') => f64::MAX_EXP as Real,
        Some('O') => f64::MAX,
        _ => 0.0,
    }
}

pub(crate) fn dlamch_safe_min() -> Real {
    let one = 1.0_f64;
    let rnd = one;
    let eps = if one != rnd {
        f64::EPSILON
    } else {
        f64::EPSILON * 0.5
    };
    let tinyz = f64::MIN_POSITIVE;
    let small = one / f64::MAX;
    if small >= tinyz {
        small * (one + eps)
    } else {
        tinyz
    }
}

pub(crate) fn ilaenv(
    ispec: i32,
    name: &str,
    _opts: &str,
    _n1: i32,
    _n2: i32,
    _n3: i32,
    _n4: i32,
) -> i32 {
    match ispec {
        10 => 1,
        11 => 1,
        1 if name.eq_ignore_ascii_case("DSTEBZ") => 1,
        _ => -1,
    }
}

pub(crate) fn disnan(din: Real) -> bool {
    din.is_nan()
}

pub(crate) fn xerbla(srname: &str, info: i32) -> Error {
    Error::InvalidInput(format!(
        " ** On entry to {} parameter number {:2} had an illegal value",
        srname.trim(),
        info
    ))
}

fn checked_start(n: usize, inc: isize) -> usize {
    if inc >= 0 {
        0
    } else {
        ((n.saturating_sub(1)) as isize * (-inc)) as usize
    }
}

fn advance(index: usize, inc: isize, routine: &str) -> Result<usize> {
    let next = index as isize + inc;
    if next < 0 {
        Err(Error::InvalidInput(format!(
            "{}: vector increment moved before start of buffer",
            routine
        )))
    } else {
        Ok(next as usize)
    }
}

fn checked_index(len: usize, index: usize, routine: &str) -> Result<()> {
    if index < len {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "{}: vector increment accesses out of bounds",
            routine
        )))
    }
}

pub(crate) fn dcopy(
    n: usize,
    dx: &[Real],
    incx: isize,
    dy: &mut [Real],
    incy: isize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let mut ix = checked_start(n, incx);
    let mut iy = checked_start(n, incy);
    checked_index(dx.len(), ix, "DCOPY")?;
    checked_index(dy.len(), iy, "DCOPY")?;
    for iter in 0..n {
        checked_index(dx.len(), ix, "DCOPY")?;
        checked_index(dy.len(), iy, "DCOPY")?;
        dy[iy] = dx[ix];
        if iter + 1 < n {
            ix = advance(ix, incx, "DCOPY")?;
            iy = advance(iy, incy, "DCOPY")?;
        }
    }
    Ok(())
}

pub(crate) fn dscal(n: usize, da: Real, dx: &mut [Real], incx: isize) -> Result<()> {
    if n == 0 || incx <= 0 || da == 1.0 {
        return Ok(());
    }
    let mut ix = checked_start(n, incx);
    checked_index(dx.len(), ix, "DSCAL")?;
    for iter in 0..n {
        checked_index(dx.len(), ix, "DSCAL")?;
        dx[ix] *= da;
        if iter + 1 < n {
            ix = advance(ix, incx, "DSCAL")?;
        }
    }
    Ok(())
}

pub(crate) fn dswap(
    n: usize,
    dx: &mut [Real],
    incx: isize,
    dy: &mut [Real],
    incy: isize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let mut ix = checked_start(n, incx);
    let mut iy = checked_start(n, incy);
    checked_index(dx.len(), ix, "DSWAP")?;
    checked_index(dy.len(), iy, "DSWAP")?;
    for iter in 0..n {
        checked_index(dx.len(), ix, "DSWAP")?;
        checked_index(dy.len(), iy, "DSWAP")?;
        let tmp = dx[ix];
        dx[ix] = dy[iy];
        dy[iy] = tmp;
        if iter + 1 < n {
            ix = advance(ix, incx, "DSWAP")?;
            iy = advance(iy, incy, "DSWAP")?;
        }
    }
    Ok(())
}

pub(crate) fn dlassq(
    n: usize,
    x: &[Real],
    incx: isize,
    scale: &mut Real,
    sumsq: &mut Real,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let mut ix = checked_start(n, incx);
    checked_index(x.len(), ix, "DLASSQ")?;
    for iter in 0..n {
        checked_index(x.len(), ix, "DLASSQ")?;
        let absxi = x[ix].abs();
        if absxi > 0.0 || disnan(absxi) {
            if *scale < absxi {
                *sumsq = 1.0 + *sumsq * (*scale / absxi) * (*scale / absxi);
                *scale = absxi;
            } else {
                *sumsq += (absxi / *scale) * (absxi / *scale);
            }
        }
        if iter + 1 < n {
            ix = advance(ix, incx, "DLASSQ")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsame_matches_ascii_case_fold() {
        assert!(lsame('d', 'D'));
        assert!(lsame('N', 'n'));
        assert!(!lsame('D', 'I'));
    }

    #[test]
    fn test_dlamch_supported_cases() {
        assert!(dlamch("Safe minimum") > 0.0);
        assert!(dlamch("Precision") > 0.0);
        assert_eq!(dlamch("B"), 2.0);
        assert_eq!(dlamch("R"), 1.0);
        assert_eq!(dlamch("N"), 53.0);
    }

    #[test]
    fn test_ilaenv_needed_cases() {
        assert_eq!(ilaenv(10, "DLASQ2", "N", 1, 2, 3, 4), 1);
        assert_eq!(ilaenv(11, "DSTEMR", "N", 1, 2, 3, 4), 1);
        assert_eq!(ilaenv(1, "DSTEBZ", " ", 8, -1, -1, -1), 1);
        assert_eq!(ilaenv(3, "DSTEMR", "N", 1, 2, 3, 4), -1);
    }

    #[test]
    fn test_dcopy_handles_negative_increments() {
        let dx = [1.0, 2.0, 3.0, 4.0];
        let mut dy = [0.0, 0.0, 0.0, 0.0];
        dcopy(4, &dx, 1, &mut dy, -1).unwrap();
        assert_eq!(dy, [4.0, 3.0, 2.0, 1.0]);
    }

    #[test]
    fn test_dscal_and_dswap_match_blas_level1_shape() {
        let mut dx = [1.0, 2.0, 3.0, 4.0];
        dscal(2, 10.0, &mut dx, 2).unwrap();
        assert_eq!(dx, [10.0, 2.0, 30.0, 4.0]);

        let mut negative = [1.0, 2.0, 3.0];
        dscal(3, 5.0, &mut negative, -1).unwrap();
        assert_eq!(negative, [1.0, 2.0, 3.0]);

        let mut lhs = [1.0, 2.0, 3.0];
        let mut rhs = [4.0, 5.0, 6.0];
        dswap(3, &mut lhs, 1, &mut rhs, 1).unwrap();
        assert_eq!(lhs, [4.0, 5.0, 6.0]);
        assert_eq!(rhs, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_xerbla_formats_argument_number() {
        let err = xerbla("DLASRT", 2);
        let text = format!("{err}");
        assert_eq!(
            text,
            "Invalid input:  ** On entry to DLASRT parameter number  2 had an illegal value"
        );
    }

    #[test]
    fn test_dlassq_accumulates_scaled_sum_of_squares() {
        let mut scale = 0.0;
        let mut sumsq = 1.0;
        dlassq(3, &[3.0, 4.0, 12.0], 1, &mut scale, &mut sumsq).unwrap();
        let norm = scale * sumsq.sqrt();
        assert!((norm - 13.0).abs() < 1e-12);
    }
}
