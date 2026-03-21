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
        1 if name.eq_ignore_ascii_case("DSYTRD") => 32,
        2 if name.eq_ignore_ascii_case("DSYTRD") => 2,
        3 if name.eq_ignore_ascii_case("DSYTRD") => 32,
        1 if name.eq_ignore_ascii_case("DORMQR") => 32,
        2 if name.eq_ignore_ascii_case("DORMQR") => 2,
        1 if name.eq_ignore_ascii_case("DORMTR") => 32,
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

pub(crate) fn ddot(n: usize, dx: &[Real], incx: isize, dy: &[Real], incy: isize) -> Result<Real> {
    if n == 0 {
        return Ok(0.0);
    }
    if incx == 0 || incy == 0 {
        return Err(Error::InvalidInput(
            "DDOT: increments must be non-zero".to_string(),
        ));
    }

    let mut ix = checked_start(n, incx);
    let mut iy = checked_start(n, incy);
    checked_index(dx.len(), ix, "DDOT")?;
    checked_index(dy.len(), iy, "DDOT")?;

    let mut dot = 0.0;
    for iter in 0..n {
        checked_index(dx.len(), ix, "DDOT")?;
        checked_index(dy.len(), iy, "DDOT")?;
        dot += dx[ix] * dy[iy];
        if iter + 1 < n {
            ix = advance(ix, incx, "DDOT")?;
            iy = advance(iy, incy, "DDOT")?;
        }
    }

    Ok(dot)
}

fn dnrm2(n: usize, x: &[Real], incx: isize) -> Result<Real> {
    Ok(ddot(n, x, incx, x, incx)?.abs().sqrt())
}

fn dscal_local(n: usize, da: Real, x: &mut [Real], incx: isize) -> Result<()> {
    if n == 0 || incx == 0 || da == 1.0 {
        return Ok(());
    }

    let mut ix = checked_start(n, incx);
    checked_index(x.len(), ix, "DSCAL")?;
    for iter in 0..n {
        checked_index(x.len(), ix, "DSCAL")?;
        x[ix] *= da;
        if iter + 1 < n {
            ix = advance(ix, incx, "DSCAL")?;
        }
    }
    Ok(())
}

pub(crate) fn daxpy(
    n: usize,
    da: Real,
    dx: &[Real],
    incx: isize,
    dy: &mut [Real],
    incy: isize,
) -> Result<()> {
    if n == 0 || da == 0.0 {
        return Ok(());
    }
    if incx == 0 || incy == 0 {
        return Err(Error::InvalidInput(
            "DAXPY: increments must be non-zero".to_string(),
        ));
    }

    let mut ix = checked_start(n, incx);
    let mut iy = checked_start(n, incy);
    checked_index(dx.len(), ix, "DAXPY")?;
    checked_index(dy.len(), iy, "DAXPY")?;
    for iter in 0..n {
        checked_index(dx.len(), ix, "DAXPY")?;
        checked_index(dy.len(), iy, "DAXPY")?;
        dy[iy] += da * dx[ix];
        if iter + 1 < n {
            ix = advance(ix, incx, "DAXPY")?;
            iy = advance(iy, incy, "DAXPY")?;
        }
    }
    Ok(())
}

pub(crate) fn dgemv(
    trans: char,
    m: usize,
    n: usize,
    alpha: Real,
    a: &[Real],
    lda: usize,
    x: &[Real],
    incx: isize,
    beta: Real,
    y: &mut [Real],
    incy: isize,
) -> Result<()> {
    if !lsame(trans, 'N') && !lsame(trans, 'T') && !lsame(trans, 'C') {
        return Err(xerbla("DGEMV", 1));
    }
    if lda < m.max(1) {
        return Err(xerbla("DGEMV", 6));
    }
    if incx == 0 {
        return Err(xerbla("DGEMV", 8));
    }
    if incy == 0 {
        return Err(xerbla("DGEMV", 11));
    }
    if m == 0 || n == 0 || ((alpha == 0.0) && (beta == 1.0)) {
        return Ok(());
    }

    let (lenx, leny) = if lsame(trans, 'N') { (n, m) } else { (m, n) };
    let kx = checked_start(lenx, incx);
    let ky = checked_start(leny, incy);
    checked_index(x.len(), kx, "DGEMV")?;
    checked_index(y.len(), ky, "DGEMV")?;

    if beta != 1.0 {
        if incy == 1 {
            for i in 0..leny {
                checked_index(y.len(), i, "DGEMV")?;
                y[i] = if beta == 0.0 { 0.0 } else { beta * y[i] };
            }
        } else {
            let mut iy = ky;
            for _ in 0..leny {
                checked_index(y.len(), iy, "DGEMV")?;
                y[iy] = if beta == 0.0 { 0.0 } else { beta * y[iy] };
                iy = advance(iy, incy, "DGEMV")?;
            }
        }
    }
    if alpha == 0.0 {
        return Ok(());
    }

    if lsame(trans, 'N') {
        let mut jx = checked_start(n, incx);
        if incy == 1 {
            for j in 0..n {
                checked_index(x.len(), jx, "DGEMV")?;
                let temp = alpha * x[jx];
                let col = j * lda;
                for i in 0..m {
                    checked_index(a.len(), col + i, "DGEMV")?;
                    checked_index(y.len(), i, "DGEMV")?;
                    y[i] += temp * a[col + i];
                }
                if j + 1 < n {
                    jx = advance(jx, incx, "DGEMV")?;
                }
            }
        } else {
            let mut jy = checked_start(m, incy);
            let mut jx = checked_start(n, incx);
            for j in 0..n {
                checked_index(x.len(), jx, "DGEMV")?;
                let temp = alpha * x[jx];
                let col = j * lda;
                let mut iy = jy;
                for i in 0..m {
                    checked_index(a.len(), col + i, "DGEMV")?;
                    checked_index(y.len(), iy, "DGEMV")?;
                    y[iy] += temp * a[col + i];
                    if i + 1 < m {
                        iy = advance(iy, incy, "DGEMV")?;
                    }
                }
                if j + 1 < n {
                    jx = advance(jx, incx, "DGEMV")?;
                    jy = advance(jy, incy, "DGEMV")?;
                }
            }
        }
    } else {
        let mut jy = checked_start(n, incy);
        if incx == 1 {
            for j in 0..n {
                let col = j * lda;
                let mut temp = 0.0;
                for i in 0..m {
                    checked_index(a.len(), col + i, "DGEMV")?;
                    checked_index(x.len(), i, "DGEMV")?;
                    temp += a[col + i] * x[i];
                }
                checked_index(y.len(), jy, "DGEMV")?;
                y[jy] += alpha * temp;
                if j + 1 < n {
                    jy = advance(jy, incy, "DGEMV")?;
                }
            }
        } else {
            for j in 0..n {
                let col = j * lda;
                let mut temp = 0.0;
                let mut ix = checked_start(m, incx);
                for i in 0..m {
                    checked_index(a.len(), col + i, "DGEMV")?;
                    checked_index(x.len(), ix, "DGEMV")?;
                    temp += a[col + i] * x[ix];
                    if i + 1 < m {
                        ix = advance(ix, incx, "DGEMV")?;
                    }
                }
                checked_index(y.len(), jy, "DGEMV")?;
                y[jy] += alpha * temp;
                if j + 1 < n {
                    jy = advance(jy, incy, "DGEMV")?;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn dsymv(
    uplo: char,
    n: usize,
    alpha: Real,
    a: &[Real],
    lda: usize,
    x: &[Real],
    incx: isize,
    beta: Real,
    y: &mut [Real],
    incy: isize,
) -> Result<()> {
    if !lsame(uplo, 'U') && !lsame(uplo, 'L') {
        return Err(xerbla("DSYMV", 1));
    }
    if lda < n.max(1) {
        return Err(xerbla("DSYMV", 5));
    }
    if incx == 0 {
        return Err(xerbla("DSYMV", 7));
    }
    if incy == 0 {
        return Err(xerbla("DSYMV", 10));
    }
    if n == 0 || ((alpha == 0.0) && (beta == 1.0)) {
        return Ok(());
    }

    let kx = checked_start(n, incx);
    let ky = checked_start(n, incy);
    checked_index(x.len(), kx, "DSYMV")?;
    checked_index(y.len(), ky, "DSYMV")?;

    if beta != 1.0 {
        if incy == 1 {
            for i in 0..n {
                y[i] = if beta == 0.0 { 0.0 } else { beta * y[i] };
            }
        } else {
            let mut iy = ky;
            for _ in 0..n {
                checked_index(y.len(), iy, "DSYMV")?;
                y[iy] = if beta == 0.0 { 0.0 } else { beta * y[iy] };
                iy = advance(iy, incy, "DSYMV")?;
            }
        }
    }
    if alpha == 0.0 {
        return Ok(());
    }

    if lsame(uplo, 'L') {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                let temp1 = alpha * x[j];
                let mut temp2 = 0.0;
                checked_index(a.len(), j + j * lda, "DSYMV")?;
                y[j] += temp1 * a[j + j * lda];
                for i in (j + 1)..n {
                    checked_index(a.len(), i + j * lda, "DSYMV")?;
                    y[i] += temp1 * a[i + j * lda];
                    temp2 += a[i + j * lda] * x[i];
                }
                y[j] += alpha * temp2;
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                checked_index(x.len(), jx, "DSYMV")?;
                checked_index(y.len(), jy, "DSYMV")?;
                let temp1 = alpha * x[jx];
                let mut temp2 = 0.0;
                y[jy] += temp1 * a[j + j * lda];
                let mut ix = jx;
                let mut iy = jy;
                for i in (j + 1)..n {
                    ix = advance(ix, incx, "DSYMV")?;
                    iy = advance(iy, incy, "DSYMV")?;
                    checked_index(a.len(), i + j * lda, "DSYMV")?;
                    checked_index(x.len(), ix, "DSYMV")?;
                    checked_index(y.len(), iy, "DSYMV")?;
                    y[iy] += temp1 * a[i + j * lda];
                    temp2 += a[i + j * lda] * x[ix];
                }
                y[jy] += alpha * temp2;
                if j + 1 < n {
                    jx = advance(jx, incx, "DSYMV")?;
                    jy = advance(jy, incy, "DSYMV")?;
                }
            }
        }
    } else {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                let temp1 = alpha * x[j];
                let mut temp2 = 0.0;
                for i in 0..j {
                    checked_index(a.len(), i + j * lda, "DSYMV")?;
                    y[i] += temp1 * a[i + j * lda];
                    temp2 += a[i + j * lda] * x[i];
                }
                y[j] += temp1 * a[j + j * lda] + alpha * temp2;
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                checked_index(x.len(), jx, "DSYMV")?;
                checked_index(y.len(), jy, "DSYMV")?;
                let temp1 = alpha * x[jx];
                let mut temp2 = 0.0;
                let mut ix = kx;
                let mut iy = ky;
                for i in 0..j {
                    checked_index(a.len(), i + j * lda, "DSYMV")?;
                    checked_index(x.len(), ix, "DSYMV")?;
                    checked_index(y.len(), iy, "DSYMV")?;
                    y[iy] += temp1 * a[i + j * lda];
                    temp2 += a[i + j * lda] * x[ix];
                    ix = advance(ix, incx, "DSYMV")?;
                    iy = advance(iy, incy, "DSYMV")?;
                }
                y[jy] += temp1 * a[j + j * lda] + alpha * temp2;
                if j + 1 < n {
                    jx = advance(jx, incx, "DSYMV")?;
                    jy = advance(jy, incy, "DSYMV")?;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn dsyr2(
    uplo: char,
    n: usize,
    alpha: Real,
    x: &[Real],
    incx: isize,
    y: &[Real],
    incy: isize,
    a: &mut [Real],
    lda: usize,
) -> Result<()> {
    if !lsame(uplo, 'U') && !lsame(uplo, 'L') {
        return Err(xerbla("DSYR2", 1));
    }
    if n == 0 || alpha == 0.0 {
        return Ok(());
    }
    if lda < n.max(1) {
        return Err(xerbla("DSYR2", 9));
    }
    if incx == 0 {
        return Err(xerbla("DSYR2", 5));
    }
    if incy == 0 {
        return Err(xerbla("DSYR2", 7));
    }

    let kx = checked_start(n, incx);
    let ky = checked_start(n, incy);
    checked_index(x.len(), kx, "DSYR2")?;
    checked_index(y.len(), ky, "DSYR2")?;

    if lsame(uplo, 'L') {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                if (x[j] != 0.0) || (y[j] != 0.0) {
                    let temp1 = alpha * y[j];
                    let temp2 = alpha * x[j];
                    for i in j..n {
                        checked_index(a.len(), i + j * lda, "DSYR2")?;
                        a[i + j * lda] += x[i] * temp1 + y[i] * temp2;
                    }
                }
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                checked_index(x.len(), jx, "DSYR2")?;
                checked_index(y.len(), jy, "DSYR2")?;
                if (x[jx] != 0.0) || (y[jy] != 0.0) {
                    let temp1 = alpha * y[jy];
                    let temp2 = alpha * x[jx];
                    let mut ix = jx;
                    let mut iy = jy;
                    for i in j..n {
                        checked_index(a.len(), i + j * lda, "DSYR2")?;
                        checked_index(x.len(), ix, "DSYR2")?;
                        checked_index(y.len(), iy, "DSYR2")?;
                        a[i + j * lda] += x[ix] * temp1 + y[iy] * temp2;
                        if i + 1 < n {
                            ix = advance(ix, incx, "DSYR2")?;
                            iy = advance(iy, incy, "DSYR2")?;
                        }
                    }
                }
                if j + 1 < n {
                    jx = advance(jx, incx, "DSYR2")?;
                    jy = advance(jy, incy, "DSYR2")?;
                }
            }
        }
    } else {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                if (x[j] != 0.0) || (y[j] != 0.0) {
                    let temp1 = alpha * y[j];
                    let temp2 = alpha * x[j];
                    for i in 0..=j {
                        checked_index(a.len(), i + j * lda, "DSYR2")?;
                        a[i + j * lda] += x[i] * temp1 + y[i] * temp2;
                    }
                }
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                checked_index(x.len(), jx, "DSYR2")?;
                checked_index(y.len(), jy, "DSYR2")?;
                if (x[jx] != 0.0) || (y[jy] != 0.0) {
                    let temp1 = alpha * y[jy];
                    let temp2 = alpha * x[jx];
                    let mut ix = kx;
                    let mut iy = ky;
                    for i in 0..=j {
                        checked_index(a.len(), i + j * lda, "DSYR2")?;
                        checked_index(x.len(), ix, "DSYR2")?;
                        checked_index(y.len(), iy, "DSYR2")?;
                        a[i + j * lda] += x[ix] * temp1 + y[iy] * temp2;
                        if i + 1 <= j {
                            ix = advance(ix, incx, "DSYR2")?;
                            iy = advance(iy, incy, "DSYR2")?;
                        }
                    }
                }
                if j + 1 < n {
                    jx = advance(jx, incx, "DSYR2")?;
                    jy = advance(jy, incy, "DSYR2")?;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn dsyr2k(
    uplo: char,
    trans: char,
    n: usize,
    k: usize,
    alpha: Real,
    a: &[Real],
    lda: usize,
    b: &[Real],
    ldb: usize,
    beta: Real,
    c: &mut [Real],
    ldc: usize,
) -> Result<()> {
    if !lsame(uplo, 'L') {
        return Err(xerbla("DSYR2K", 1));
    }
    if !lsame(trans, 'N') {
        return Err(xerbla("DSYR2K", 2));
    }
    if lda < n.max(1) {
        return Err(xerbla("DSYR2K", 7));
    }
    if ldb < n.max(1) {
        return Err(xerbla("DSYR2K", 9));
    }
    if ldc < n.max(1) {
        return Err(xerbla("DSYR2K", 12));
    }
    if n == 0 || (((alpha == 0.0) || (k == 0)) && (beta == 1.0)) {
        return Ok(());
    }

    let c_elems = n.saturating_mul(n.max(1));
    if c.len() < c_elems {
        return Err(Error::InvalidInput(
            "DSYR2K: matrix buffer is too small for ldc * n".to_string(),
        ));
    }
    if k > 0 {
        if a.len() < lda.saturating_mul(k) {
            return Err(Error::InvalidInput(
                "DSYR2K: matrix buffer is too small for lda * k".to_string(),
            ));
        }
        if b.len() < ldb.saturating_mul(k) {
            return Err(Error::InvalidInput(
                "DSYR2K: matrix buffer is too small for ldb * k".to_string(),
            ));
        }
    }

    if alpha == 0.0 {
        for j in 0..n {
            for i in j..n {
                let idx = i + j * ldc;
                checked_index(c.len(), idx, "DSYR2K")?;
                c[idx] = if beta == 0.0 {
                    0.0
                } else if beta != 1.0 {
                    beta * c[idx]
                } else {
                    c[idx]
                };
            }
        }
        return Ok(());
    }

    for j in 0..n {
        for i in j..n {
            let idx = i + j * ldc;
            checked_index(c.len(), idx, "DSYR2K")?;
            if beta == 0.0 {
                c[idx] = 0.0;
            } else if beta != 1.0 {
                c[idx] *= beta;
            }
        }
        for l in 0..k {
            let a_jl = j + l * lda;
            let b_jl = j + l * ldb;
            checked_index(a.len(), a_jl, "DSYR2K")?;
            checked_index(b.len(), b_jl, "DSYR2K")?;
            if (a[a_jl] != 0.0) || (b[b_jl] != 0.0) {
                let temp1 = alpha * b[b_jl];
                let temp2 = alpha * a[a_jl];
                for i in j..n {
                    let c_idx = i + j * ldc;
                    let a_idx = i + l * lda;
                    let b_idx = i + l * ldb;
                    checked_index(a.len(), a_idx, "DSYR2K")?;
                    checked_index(b.len(), b_idx, "DSYR2K")?;
                    checked_index(c.len(), c_idx, "DSYR2K")?;
                    c[c_idx] += a[a_idx] * temp1 + b[b_idx] * temp2;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn dlarfg(
    n: usize,
    mut alpha: Real,
    x: &mut [Real],
    incx: isize,
) -> Result<(Real, Real)> {
    if incx == 0 {
        return Err(xerbla("DLARFG", 1));
    }
    if n <= 1 {
        return Ok((0.0, alpha));
    }

    let xlen = n - 1;
    let xnorm = dnrm2(xlen, x, incx)?;
    if xnorm == 0.0 {
        return Ok((0.0, alpha));
    }

    let mut beta = -(alpha.hypot(xnorm)).copysign(alpha);
    let safmin = dlamch("S") / dlamch("E");
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            dscal_local(xlen, rsafmn, x, incx)?;
            beta *= rsafmn;
            alpha *= rsafmn;
            knt += 1;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        let xnorm = dnrm2(xlen, x, incx)?;
        beta = -(alpha.hypot(xnorm)).copysign(alpha);
    }

    let tau = (beta - alpha) / beta;
    dscal_local(xlen, 1.0 / (alpha - beta), x, incx)?;

    for _ in 0..knt {
        beta *= safmin;
    }

    Ok((tau, beta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Real;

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

    #[test]
    fn test_ddot_matches_inner_product() {
        let result = ddot(3, &[1.0, 2.0, 3.0], 1, &[4.0, 5.0, 6.0], 1).unwrap();
        assert_eq!(result, 32.0);
    }

    #[test]
    fn test_daxpy_updates_vector() {
        let mut y = [1.0, 1.0, 1.0];
        daxpy(3, 2.0, &[1.0, 2.0, 3.0], 1, &mut y, 1).unwrap();
        assert_eq!(y, [3.0, 5.0, 7.0]);
    }

    #[test]
    fn test_dgemv_matches_manual_gemv() {
        let a = [1.0, 3.0, 2.0, 4.0];
        let x = [1.0, 2.0];
        let mut y = [0.0, 0.0];
        dgemv('N', 2, 2, 2.0, &a, 2, &x, 1, 0.0, &mut y, 1).unwrap();
        assert!((y[0] - 10.0).abs() < 1e-12);
        assert!((y[1] - 22.0).abs() < 1e-12);

        let mut y_t = [0.0, 0.0];
        dgemv('T', 2, 2, 1.0, &a, 2, &x, 1, 0.0, &mut y_t, 1).unwrap();
        assert!((y_t[0] - 7.0).abs() < 1e-12);
        assert!((y_t[1] - 10.0).abs() < 1e-12);
    }

    #[test]
    fn test_dsymv_lower_matches_manual() {
        let a = [1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0];
        let x = [1.0, 2.0, 3.0];
        let mut y = [0.0, 0.0, 0.0];
        dsymv('L', 3, 1.0, &a, 3, &x, 1, 0.0, &mut y, 1).unwrap();

        assert!((y[0] - 14.0).abs() < 1e-12);
        assert!((y[1] - 25.0).abs() < 1e-12);
        assert!((y[2] - 31.0).abs() < 1e-12);
    }

    #[test]
    fn test_dsyr2_lower_matches_rank2_update() {
        let mut a = [0.0, 0.0, 0.0, 0.0];
        dsyr2('L', 2, 0.5, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut a, 2).unwrap();
        assert!((a[0] - 3.0).abs() < 1e-12);
        assert!((a[1] - 5.0).abs() < 1e-12);
        assert!((a[2] - 0.0).abs() < 1e-12);
        assert!((a[3] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn test_dsyr2k_lower_n_trans_no_trans() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let mut c = [0.0, 0.0, 0.0, 0.0];
        dsyr2k('L', 'N', 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2).unwrap();

        assert!((c[0] - 52.0).abs() < 1e-12);
        assert!((c[1] - 68.0).abs() < 1e-12);
        assert!((c[2] - 0.0).abs() < 1e-12);
        assert!((c[3] - 88.0).abs() < 1e-12);
    }

    #[test]
    fn test_dlarfg_singleton_sets_tau_zero() {
        let mut x = [7.0, 8.0];
        let (tau, beta) = dlarfg(1, 4.0, &mut x, 1).unwrap();

        assert_eq!(tau, 0.0);
        assert_eq!(beta, 4.0);
        assert_eq!(x, [7.0, 8.0]);
    }

    #[test]
    fn test_dlarfg_handles_subnormal_input() {
        let alpha = f64::MIN_POSITIVE * 0.25;
        let mut x = vec![f64::MIN_POSITIVE * 0.125, -f64::MIN_POSITIVE * 0.0625];
        let original = {
            let mut values = vec![alpha];
            values.extend_from_slice(&x);
            values
        };

        let (tau, beta) = dlarfg(3, alpha, &mut x, 1).unwrap();

        assert!(tau.is_finite());
        assert!(beta.is_finite());

        let mut v = vec![1.0];
        v.extend_from_slice(&x);
        let mut h_times_original = vec![0.0; 3];
        let dot = original
            .iter()
            .zip(v.iter())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum::<Real>();
        for row in 0..3 {
            let source = original[row];
            h_times_original[row] = source - tau * v[row] * dot;
        }

        assert!((h_times_original[0] - beta).abs() <= 1e-12 * beta.abs().max(1.0));
        assert!(h_times_original[1].abs() <= 1e-12);
        assert!(h_times_original[2].abs() <= 1e-12);
    }
}
