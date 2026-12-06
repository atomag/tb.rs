use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};
use num_complex::Complex64;

#[cfg(any(
    test,
    all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "force-portable-math")
    )
))]
use faer::{Mat, Side};
#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "system-openblas"),
        any(test, not(feature = "force-portable-math"))
    )
))]
use std::os::raw::c_char;

// Exactly one Hermitian eigensolver is selected at compile time: explicit
// `system-openblas` uses host LAPACK, default macOS keeps Accelerate, and every
// other target uses faer's self-adjoint decomposition. `force-portable-math`
// selects faer on macOS so the offline default can be tested locally. There is
// no runtime fallback to a general nonsymmetric eigensolver.
#[cfg(feature = "system-openblas")]
pub(crate) const ACTIVE_HERMITIAN_EIGENSOLVER: &str = "openblas";
#[cfg(all(
    target_os = "macos",
    not(feature = "force-portable-math"),
    not(feature = "system-openblas")
))]
pub(crate) const ACTIVE_HERMITIAN_EIGENSOLVER: &str = "accelerate";
#[cfg(all(
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "force-portable-math")
))]
pub(crate) const ACTIVE_HERMITIAN_EIGENSOLVER: &str = "faer";

pub(crate) fn complex_hermitian_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Real>, Array2<Complex64>)> {
    validate_complex_hermitian_matrix(matrix)?;

    #[cfg(any(
        feature = "system-openblas",
        all(target_os = "macos", not(feature = "force-portable-math"))
    ))]
    {
        return zheevd_hermitian_eigh(matrix);
    }

    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "force-portable-math")
    ))]
    faer_hermitian_eigh(matrix)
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

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "system-openblas"),
        any(test, not(feature = "force-portable-math"))
    )
))]
#[cfg_attr(
    all(
        target_os = "macos",
        not(feature = "system-openblas"),
        any(test, not(feature = "force-portable-math"))
    ),
    link(name = "Accelerate", kind = "framework")
)]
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

#[cfg(any(
    feature = "system-openblas",
    all(
        target_os = "macos",
        not(feature = "system-openblas"),
        any(test, not(feature = "force-portable-math"))
    )
))]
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
    #[cfg(feature = "system-openblas")]
    let _openblas_guard = crate::system_openblas::call_guard();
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

#[cfg(any(
    test,
    all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "force-portable-math")
    )
))]
fn faer_hermitian_eigh(matrix: &Array2<Complex64>) -> Result<(Array1<Real>, Array2<Complex64>)> {
    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::<Real>::zeros(0), Array2::<Complex64>::zeros((0, 0))));
    }

    let input = Mat::<Complex64>::from_fn(n, n, |row, col| matrix[[row, col]]);
    let decomposition = input.self_adjoint_eigen(Side::Upper).map_err(|error| {
        Error::Numerical(format!(
            "complex_hermitian_eigenvalues_eigenvectors: faer self-adjoint decomposition failed: {error:?}"
        ))
    })?;
    let diagonal = decomposition.S().column_vector();
    let eigenvalues = Array1::from_shape_fn(n, |index| diagonal[index].re);
    let vectors = decomposition.U();
    let eigenvectors = Array2::from_shape_fn((n, n), |(row, col)| vectors[(row, col)]);
    Ok((eigenvalues, eigenvectors))
}

#[cfg(all(test, target_os = "macos", not(feature = "system-openblas")))]
mod tests {
    use super::*;

    #[test]
    fn faer_matches_accelerate_eigenvectors_up_to_complex_phase() {
        let n = 16;
        let matrix = Array2::from_shape_fn((n, n), |(row, col)| {
            if row == col {
                Complex64::new(2.0 + row as Real * 0.75, 0.0)
            } else {
                let (lower, upper, sign) = if row < col {
                    (row, col, 1.0)
                } else {
                    (col, row, -1.0)
                };
                let real = ((lower * 17 + upper * 13 + 3) % 101) as Real * 2.0e-4;
                let imag = ((lower * 11 + upper * 19 + 5) % 97) as Real * 1.0e-4;
                Complex64::new(real, sign * imag)
            }
        });

        let (accelerate_values, accelerate_vectors) = zheevd_hermitian_eigh(&matrix).unwrap();
        let (faer_values, faer_vectors) = faer_hermitian_eigh(&matrix).unwrap();

        for eigen_index in 0..n {
            assert!(
                (faer_values[eigen_index] - accelerate_values[eigen_index]).abs() <= 2.0e-12,
                "eigenvalue {eigen_index} differs: faer {}, Accelerate {}",
                faer_values[eigen_index],
                accelerate_values[eigen_index],
            );

            let overlap = accelerate_vectors
                .column(eigen_index)
                .iter()
                .zip(faer_vectors.column(eigen_index))
                .map(|(&accelerate, &faer)| accelerate.conj() * faer)
                .sum::<Complex64>();
            assert!(
                overlap.norm() >= 1.0 - 2.0e-12,
                "eigenvector {eigen_index} overlap {} differs beyond phase",
                overlap.norm(),
            );

            let align_phase = overlap.conj() / overlap.norm();
            let max_aligned_error = accelerate_vectors
                .column(eigen_index)
                .iter()
                .zip(faer_vectors.column(eigen_index))
                .map(|(&accelerate, &faer)| (accelerate - faer * align_phase).norm())
                .fold(0.0_f64, Real::max);
            assert!(
                max_aligned_error <= 2.0e-11,
                "eigenvector {eigen_index} max phase-aligned error {max_aligned_error:e}"
            );
        }
    }
}
