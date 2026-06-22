use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};
use std::os::raw::c_char;

type BlasInt = i32;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn dsyevd_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const BlasInt,
        a: *mut Real,
        lda: *const BlasInt,
        w: *mut Real,
        work: *mut Real,
        lwork: *const BlasInt,
        iwork: *mut BlasInt,
        liwork: *const BlasInt,
        info: *mut BlasInt,
    );

}

pub(crate) fn symmetric_eigenpairs_upper_accelerate(
    matrix: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symmetric_eigenpairs_upper_accelerate: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }

    let mut col_major = upper_to_full_column_major(matrix);
    let mut eigenvalues = vec![0.0; n];

    let n_i32 = n as BlasInt;
    let lda = n_i32;
    let mut info = 0;
    let jobz = b"V".as_ptr() as *const c_char;
    let uplo = b"U".as_ptr() as *const c_char;

    let mut work_query = [0.0];
    let mut iwork_query = [0];
    let lwork_query: BlasInt = -1;
    let liwork_query: BlasInt = -1;

    unsafe {
        dsyevd_(
            jobz,
            uplo,
            &n_i32,
            col_major.as_mut_ptr(),
            &lda,
            eigenvalues.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &lwork_query,
            iwork_query.as_mut_ptr(),
            &liwork_query,
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "dsyevd workspace query failed with info={info}"
        )));
    }

    let lwork = work_query[0].max(1.0) as usize;
    let liwork = iwork_query[0].max(1) as usize;
    let mut work = vec![0.0; lwork];
    let mut iwork = vec![0; liwork];

    unsafe {
        dsyevd_(
            jobz,
            uplo,
            &n_i32,
            col_major.as_mut_ptr(),
            &lda,
            eigenvalues.as_mut_ptr(),
            work.as_mut_ptr(),
            &(lwork as BlasInt),
            iwork.as_mut_ptr(),
            &(liwork as BlasInt),
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "dsyevd solve failed with info={info}"
        )));
    }

    Ok((
        Array1::from_vec(eigenvalues),
        column_major_to_row_major(&col_major, n),
    ))
}

fn upper_to_full_column_major(matrix: &Array2<Real>) -> Vec<Real> {
    let n = matrix.nrows();
    let mut out = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..=col {
            let value = matrix[[row, col]];
            out[col * n + row] = value;
            out[row * n + col] = value;
        }
    }
    out
}

fn column_major_to_row_major(values: &[Real], n: usize) -> Array2<Real> {
    Array2::from_shape_fn((n, n), |(row, col)| values[col * n + row])
}
