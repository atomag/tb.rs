use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};
use num_complex::Complex64;

#[cfg(all(not(target_os = "macos"), not(feature = "system-openblas")))]
use nalgebra::DMatrix;
#[cfg(any(target_os = "macos", feature = "system-openblas"))]
use std::os::raw::c_char;

pub(crate) fn complex_general_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Complex64>, Array2<Complex64>)> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "complex_general_eigenvalues_eigenvectors: matrix must be square, got {n}x{}",
            matrix.ncols()
        )));
    }

    #[cfg(any(target_os = "macos", feature = "system-openblas"))]
    {
        return zgeev_right_eigenvectors(matrix);
    }

    #[cfg(all(not(target_os = "macos"), not(feature = "system-openblas")))]
    schur_right_eigenvectors(matrix)
}

#[cfg(any(target_os = "macos", feature = "system-openblas"))]
#[cfg_attr(
    all(target_os = "macos", not(feature = "system-openblas")),
    link(name = "Accelerate", kind = "framework")
)]
unsafe extern "C" {
    fn zgeev_(
        jobvl: *const c_char,
        jobvr: *const c_char,
        n: *const i32,
        a: *mut Complex64,
        lda: *const i32,
        w: *mut Complex64,
        vl: *mut Complex64,
        ldvl: *const i32,
        vr: *mut Complex64,
        ldvr: *const i32,
        work: *mut Complex64,
        lwork: *const i32,
        rwork: *mut Real,
        info: *mut i32,
    );
}

#[cfg(any(target_os = "macos", feature = "system-openblas"))]
fn zgeev_right_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Complex64>, Array2<Complex64>)> {
    let n = matrix.nrows();
    if n == 0 {
        return Ok((
            Array1::<Complex64>::zeros(0),
            Array2::<Complex64>::zeros((0, 0)),
        ));
    }
    let n_i32 = i32::try_from(n).map_err(|_| {
        Error::InvalidInput(format!(
            "complex_general_eigenvalues_eigenvectors: matrix dimension {n} exceeds LAPACK i32"
        ))
    })?;
    let jobvl = b"N";
    let jobvr = b"V";
    let mut a = vec![Complex64::new(0.0, 0.0); n * n];
    for row in 0..n {
        for col in 0..n {
            a[col * n + row] = matrix[[row, col]];
        }
    }
    let mut w = vec![Complex64::new(0.0, 0.0); n];
    let mut vl = [Complex64::new(0.0, 0.0)];
    let mut vr = vec![Complex64::new(0.0, 0.0); n * n];
    let ldvl = 1;
    let mut work_query = [Complex64::new(0.0, 0.0)];
    let lwork_query = -1;
    let mut rwork = vec![0.0; 2 * n];
    let mut info = 0;
    #[cfg(feature = "system-openblas")]
    let _openblas_guard = crate::system_openblas::call_guard();
    unsafe {
        zgeev_(
            jobvl.as_ptr().cast::<c_char>(),
            jobvr.as_ptr().cast::<c_char>(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            vl.as_mut_ptr(),
            &ldvl,
            vr.as_mut_ptr(),
            &n_i32,
            work_query.as_mut_ptr(),
            &lwork_query,
            rwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "complex_general_eigenvalues_eigenvectors: zgeev workspace query failed with info={info}"
        )));
    }
    let lwork = (work_query[0].re.ceil() as i32).max(1);
    let mut work = vec![Complex64::new(0.0, 0.0); lwork as usize];
    unsafe {
        zgeev_(
            jobvl.as_ptr().cast::<c_char>(),
            jobvr.as_ptr().cast::<c_char>(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            vl.as_mut_ptr(),
            &ldvl,
            vr.as_mut_ptr(),
            &n_i32,
            work.as_mut_ptr(),
            &lwork,
            rwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(Error::Numerical(format!(
            "complex_general_eigenvalues_eigenvectors: zgeev failed with info={info}"
        )));
    }
    let mut eigenvectors = Array2::<Complex64>::zeros((n, n));
    for row in 0..n {
        for col in 0..n {
            eigenvectors[[row, col]] = vr[col * n + row];
        }
    }
    Ok((Array1::from_vec(w), eigenvectors))
}

#[cfg(all(not(target_os = "macos"), not(feature = "system-openblas")))]
fn schur_right_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Complex64>, Array2<Complex64>)> {
    let n = matrix.nrows();
    let data = matrix.iter().copied().collect::<Vec<_>>();
    let mat = DMatrix::from_row_slice(n, n, &data);
    let schur =
        nalgebra::linalg::Schur::try_new(mat, Real::EPSILON.sqrt(), 0).ok_or_else(|| {
            Error::Numerical(
                "complex_general_eigenvalues_eigenvectors: complex Schur fallback failed"
                    .to_string(),
            )
        })?;
    let (q, t) = schur.unpack();
    let mut eigenvalues = Array1::<Complex64>::zeros(n);
    let mut eigenvectors = Array2::<Complex64>::zeros((n, n));
    for eig_index in 0..n {
        let eigenvalue = t[(eig_index, eig_index)];
        eigenvalues[eig_index] = eigenvalue;
        let mut y = vec![Complex64::new(0.0, 0.0); n];
        y[eig_index] = Complex64::new(1.0, 0.0);
        for row in (0..eig_index).rev() {
            let numerator = ((row + 1)..=eig_index)
                .map(|col| t[(row, col)] * y[col])
                .sum::<Complex64>();
            let denominator = t[(row, row)] - eigenvalue;
            if denominator.norm() <= Real::EPSILON.sqrt() * (1.0 + eigenvalue.norm()) {
                return Err(Error::Numerical(
                    "complex_general_eigenvalues_eigenvectors: repeated Schur eigenvalue prevents right-eigenvector back substitution"
                        .to_string(),
                ));
            }
            y[row] = -numerator / denominator;
        }
        let mut norm = 0.0;
        for row in 0..n {
            let value = (0..n).map(|col| q[(row, col)] * y[col]).sum::<Complex64>();
            eigenvectors[[row, eig_index]] = value;
            norm += value.norm_sqr();
        }
        let norm = norm.sqrt();
        for row in 0..n {
            eigenvectors[[row, eig_index]] /= norm;
        }
    }
    Ok((eigenvalues, eigenvectors))
}
