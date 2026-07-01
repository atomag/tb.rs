use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};
use num_complex::Complex64;

#[cfg(not(target_os = "macos"))]
use nalgebra::DMatrix;
#[cfg(target_os = "macos")]
use std::os::raw::c_char;

pub(crate) fn complex_hermitian_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Real>, Array2<Complex64>)> {
    validate_complex_hermitian_matrix(matrix)?;

    #[cfg(target_os = "macos")]
    {
        return zheevd_hermitian_eigh(matrix);
    }

    #[cfg(not(target_os = "macos"))]
    schur_hermitian_eigh(matrix)
}

fn validate_complex_hermitian_matrix(matrix: &Array2<Complex64>) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "complex_hermitian_eigenvalues_eigenvectors: matrix must be square, got {n}x{}",
            matrix.ncols()
        )));
    }
    for row in 0..n {
        for col in 0..row {
            let lhs = matrix[[row, col]];
            let rhs = matrix[[col, row]].conj();
            if (lhs - rhs).norm() > 1.0e-8 {
                return Err(Error::InvalidInput(format!(
                    "complex_hermitian_eigenvalues_eigenvectors: matrix is not Hermitian at ({row},{col})"
                )));
            }
        }
        if matrix[[row, row]].im.abs() > 1.0e-8 {
            return Err(Error::InvalidInput(format!(
                "complex_hermitian_eigenvalues_eigenvectors: diagonal entry {row} has imaginary part {}",
                matrix[[row, row]].im
            )));
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn zheevd_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut Complex64,
        lda: *const i32,
        w: *mut Real,
        work: *mut Complex64,
        lwork: *const i32,
        rwork: *mut Real,
        lrwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
}

#[cfg(target_os = "macos")]
fn zheevd_hermitian_eigh(matrix: &Array2<Complex64>) -> Result<(Array1<Real>, Array2<Complex64>)> {
    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::<Real>::zeros(0), Array2::<Complex64>::zeros((0, 0))));
    }
    let n_i32 = i32::try_from(n).map_err(|_| {
        Error::InvalidInput(format!(
            "complex_hermitian_eigenvalues_eigenvectors: matrix dimension {n} exceeds LAPACK i32"
        ))
    })?;
    let jobz = b"V";
    let uplo = b"U";
    let mut a = vec![Complex64::new(0.0, 0.0); n * n];
    for row in 0..n {
        for col in 0..n {
            a[col * n + row] = matrix[[row, col]];
        }
    }
    let mut w = vec![0.0; n];
    let mut work_query = [Complex64::new(0.0, 0.0)];
    let mut rwork_query = [0.0];
    let mut iwork_query = [0];
    let lwork_query = -1;
    let mut info = 0;
    unsafe {
        zheevd_(
            jobz.as_ptr().cast::<c_char>(),
            uplo.as_ptr().cast::<c_char>(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &lwork_query,
            rwork_query.as_mut_ptr(),
            &lwork_query,
            iwork_query.as_mut_ptr(),
            &lwork_query,
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "complex_hermitian_eigenvalues_eigenvectors: zheevd workspace query failed with info={info}"
        )));
    }
    let lwork = (work_query[0].re.ceil() as i32).max(1);
    let lrwork = (rwork_query[0].ceil() as i32).max(1);
    let liwork = iwork_query[0].max(1);
    let mut work = vec![Complex64::new(0.0, 0.0); lwork as usize];
    let mut rwork = vec![0.0; lrwork as usize];
    let mut iwork = vec![0; liwork as usize];
    unsafe {
        zheevd_(
            jobz.as_ptr().cast::<c_char>(),
            uplo.as_ptr().cast::<c_char>(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            rwork.as_mut_ptr(),
            &lrwork,
            iwork.as_mut_ptr(),
            &liwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "complex_hermitian_eigenvalues_eigenvectors: zheevd failed with info={info}"
        )));
    }
    let eigenvalues = Array1::from_vec(w);
    let mut eigenvectors = Array2::<Complex64>::zeros((n, n));
    for row in 0..n {
        for col in 0..n {
            eigenvectors[[row, col]] = a[col * n + row];
        }
    }
    Ok((eigenvalues, eigenvectors))
}

#[cfg(not(target_os = "macos"))]
fn schur_hermitian_eigh(matrix: &Array2<Complex64>) -> Result<(Array1<Real>, Array2<Complex64>)> {
    let n = matrix.nrows();
    let data = matrix.iter().copied().collect::<Vec<_>>();
    let mat = DMatrix::from_row_slice(n, n, &data);
    let schur =
        nalgebra::linalg::Schur::try_new(mat, Real::EPSILON.sqrt(), 0).ok_or_else(|| {
            Error::Numerical(
                "complex_hermitian_eigenvalues_eigenvectors: complex Schur fallback failed"
                    .to_string(),
            )
        })?;
    let (q, t) = schur.unpack();
    let mut order = (0..n)
        .map(|idx| (idx, t[(idx, idx)].re))
        .collect::<Vec<_>>();
    order.sort_by(|lhs, rhs| lhs.1.total_cmp(&rhs.1));

    let mut eigenvalues = Array1::<Real>::zeros(n);
    let mut eigenvectors = Array2::<Complex64>::zeros((n, n));
    for (out_col, (src_col, eigenvalue)) in order.into_iter().enumerate() {
        eigenvalues[out_col] = eigenvalue;
        for row in 0..n {
            eigenvectors[[row, out_col]] = q[(row, src_col)];
        }
    }
    Ok((eigenvalues, eigenvectors))
}
