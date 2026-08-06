use crate::{Error, Real, Result};
use ndarray::Array2;

#[link(name = "openblas")]
unsafe extern "C" {
    fn dsyevd_(
        jobz: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut Real,
        lda: *const i32,
        w: *mut Real,
        work: *mut Real,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
}

pub(super) fn dsyevd(jobz: char, uplo: char, a: &mut Array2<Real>, w: &mut [Real]) -> Result<()> {
    let n = i32::try_from(a.nrows())
        .map_err(|_| Error::InvalidInput("OpenBLAS DSYEVD matrix is too large".to_string()))?;
    let lda = n.max(1);
    let jobz = jobz as u8;
    // ndarray is row-major. A symmetric upper triangle is the lower triangle
    // when the same storage is viewed by column-major LAPACK.
    let uplo = if uplo.eq_ignore_ascii_case(&'U') {
        b'L'
    } else {
        b'U'
    };
    let mut info = 0i32;
    let mut work_query = 0.0;
    let mut iwork_query = 0i32;
    let query = -1i32;
    unsafe {
        dsyevd_(
            &jobz,
            &uplo,
            &n,
            a.as_mut_ptr(),
            &lda,
            w.as_mut_ptr(),
            &mut work_query,
            &query,
            &mut iwork_query,
            &query,
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "OpenBLAS DSYEVD workspace query failed with INFO={info}"
        )));
    }

    let lwork = (work_query.ceil() as i64).clamp(1, i32::MAX as i64) as i32;
    let liwork = iwork_query.max(1);
    let mut work = vec![0.0; lwork as usize];
    let mut iwork = vec![0i32; liwork as usize];
    unsafe {
        dsyevd_(
            &jobz,
            &uplo,
            &n,
            a.as_mut_ptr(),
            &lda,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &liwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "OpenBLAS DSYEVD failed with INFO={info}"
        )));
    }

    if jobz.eq_ignore_ascii_case(&b'V') {
        for row in 0..a.nrows() {
            for col in (row + 1)..a.ncols() {
                a.swap((row, col), (col, row));
            }
        }
    }
    Ok(())
}
