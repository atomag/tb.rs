//! LAPACK-oriented matrix operations.

#[cfg(test)]
mod allocator_integration_tests;
mod daxpy;
mod dcopy;
mod ddot;
mod dgemm;
#[cfg(test)]
mod dgemv;
#[cfg(test)]
mod dger;
#[cfg(test)]
mod dlacpy;
mod dlae2;
mod dlaed0;
mod dlaed1;
mod dlaed2;
mod dlaed3;
mod dlaed4;
mod dlaed5;
mod dlaed6;
mod dlaed7;
mod dlaed8;
mod dlaed9;
mod dlaeda;
mod dlaev2;
mod dlamch;
mod dlamrg;
mod dlanst;
mod dlansy;
mod dlapy2;
mod dlar1v;
mod dlarf1f;
mod dlarf1l;
mod dlarfb;
mod dlarfg;
mod dlarft;
mod dlarft_lvl2;
#[cfg(test)]
mod dlarrc;
mod dlartg;
mod dlascl;
#[cfg(test)]
mod dlaset;
#[cfg(test)]
mod dlasr;
mod dlasrt;
mod dlassq;
#[cfg(test)]
mod dlasv2;
mod dlatrd;
mod dnrm2;
mod dorm2l;
mod dorm2r;
mod dormql;
mod dormqr;
mod dormtr;
#[cfg(test)]
mod drot;
mod dscal;
mod dstedc;
mod dstemr;
mod dsteqr;
mod dsterf;
#[cfg(test)]
mod dswap;
mod dsyevd;
mod dsyevr;
mod dsygst;
mod dsymv;
mod dsyr2;
#[cfg(test)]
mod dsyr2k;
mod dsytd2;
mod dsytrd;
mod dtrmm;
#[cfg(test)]
mod dtrmv;
mod idamax;
mod iladlc;
mod iladlr;
mod ilaenv;
mod partial_eigen;
mod scratch;
mod support;
mod sygvd;
mod sygvr;
mod trsm_blocked;
mod vector_view;
mod zgeev;
mod zheevd;

use crate::{Error, Real, Result};
use dsygst::{
    dsygst_itype1_upper_in_place, dsygst_itype1_upper_in_place_with_scratch, DsygstScratch,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayViewMut2, Data};
use num_complex::Complex64;
use std::cell::RefCell;

/// Factor a symmetric positive definite matrix in its lower triangle.
pub fn factor_lower(mut a: ArrayViewMut2<'_, Real>) -> Result<()> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::cholesky::llt::factor;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "Cholesky requires a square matrix".into(),
        ));
    }
    let par = faer::get_global_parallelism();
    let params = Default::default();
    let mut scratch = MemBuffer::new(factor::cholesky_in_place_scratch::<Real>(n, par, params));
    let (rs, cs) = (a.strides()[0], a.strides()[1]);
    // The ndarray view owns the mutable borrow and supplies its valid strides.
    let a = unsafe { faer::MatMut::from_raw_parts_mut(a.as_mut_ptr(), n, n, rs, cs) };
    factor::cholesky_in_place(
        a,
        Default::default(),
        par,
        MemStack::new(&mut scratch),
        params,
    )
    .map_err(|e| Error::Numerical(format!("Cholesky failed: {e:?}")))?;
    Ok(())
}

/// Solve L X = B in the supplied right-hand side view.
pub fn solve_lower_view(
    lower: ndarray::ArrayView2<'_, Real>,
    mut rhs: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (n, m) = rhs.dim();
    if lower.dim() != (n, n) {
        return Err(Error::InvalidInput(
            "triangular solve dimensions differ".into(),
        ));
    }
    // Both ndarray views supply their lifetimes, extents, and element strides.
    let (l, b) = unsafe {
        (
            faer::MatRef::from_raw_parts(
                lower.as_ptr(),
                n,
                n,
                lower.strides()[0],
                lower.strides()[1],
            ),
            faer::MatMut::from_raw_parts_mut(
                rhs.as_mut_ptr(),
                n,
                m,
                rhs.strides()[0],
                rhs.strides()[1],
            ),
        )
    };
    faer::linalg::triangular_solve::solve_lower_triangular_in_place::<Real, _, _, _>(
        l,
        b,
        faer::get_global_parallelism(),
    );
    Ok(())
}

/// Internal generalized-eigen solver variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeneralizedEigenAlgorithm {
    /// tblite/xTB parity path: Cholesky reduction followed by all-eigenpair solve.
    Sygvr,
    /// Divide-and-conquer generalized path.
    Sygvd,
}

/// Reusable generalized-eigen solver workspace.
pub struct GeneralizedEigenSolver {
    algorithm: GeneralizedEigenAlgorithm,
    backend: GeneralizedEigenBackend,
}

/// Mutable storage for prepared generalized-eigen solves.
///
/// Keeping this separate lets several immutable prepared pencils share one
/// workspace when they are solved sequentially.
pub struct GeneralizedEigenExecutionWorkspace {
    algorithm: GeneralizedEigenAlgorithm,
    backend: GeneralizedEigenExecutionBackend,
}

enum GeneralizedEigenBackend {
    Sygvr(sygvr::SygvrSolver),
    Sygvd(sygvd::SygvdSolver),
}

enum GeneralizedEigenExecutionBackend {
    Sygvd(sygvd::SygvdExecutionWorkspace),
}

#[derive(Clone)]
struct SygvrDebugState {
    reduced_matrix: Array2<Real>,
    reduced_eigenvalues: Array1<Real>,
    reduced_vectors: Array2<Real>,
}

thread_local! {
    static LAST_SYGVR_DEBUG: RefCell<Option<SygvrDebugState>> = const { RefCell::new(None) };
}

pub(crate) fn store_last_sygvr_reduced_solution(
    reduced_matrix: &Array2<Real>,
    reduced_eigenvalues: &Array1<Real>,
    reduced_vectors: &Array2<Real>,
) {
    LAST_SYGVR_DEBUG.with(|slot| {
        *slot.borrow_mut() = Some(SygvrDebugState {
            reduced_matrix: reduced_matrix.to_owned(),
            reduced_eigenvalues: reduced_eigenvalues.to_owned(),
            reduced_vectors: reduced_vectors.to_owned(),
        });
    });
}

pub fn take_last_sygvr_reduced_solution() -> Option<(Array2<Real>, Array1<Real>, Array2<Real>)> {
    LAST_SYGVR_DEBUG.with(|slot| {
        slot.borrow_mut().take().map(|state| {
            (
                state.reduced_matrix,
                state.reduced_eigenvalues,
                state.reduced_vectors,
            )
        })
    })
}

pub(crate) fn to_matrix<S: Data<Elem = Real>>(
    values: &ndarray::ArrayBase<S, ndarray::Ix2>,
) -> DMatrix<Real> {
    let flat = values.iter().copied().collect::<Vec<_>>();
    DMatrix::from_row_slice(values.nrows(), values.ncols(), &flat)
}

fn to_vector<S: Data<Elem = Real>>(values: &ndarray::ArrayBase<S, ndarray::Ix1>) -> DVector<Real> {
    DVector::from_iterator(values.len(), values.iter().copied())
}

pub(crate) fn to_array2(values: DMatrix<Real>) -> Array2<Real> {
    Array2::from_shape_fn(values.shape(), |(i, j)| values[(i, j)])
}

fn symmetric_upper_to_dense_array(matrix: &Array2<Real>) -> Array2<Real> {
    let mut dense = Array2::zeros(matrix.dim());
    copy_symmetric_from_upper_into(matrix, &mut dense);
    dense
}

fn to_array1(values: DVector<Real>) -> Array1<Real> {
    Array1::from_iter(values.iter().copied())
}

/// LU factorization following checked-in `ref/lapack/SRC/dgetrf.f`.
///
/// Returns the factorized matrix in-place layout and 1-indexed pivot indices.
pub fn getrf(matrix: &Array2<Real>) -> Result<(Array2<Real>, Vec<usize>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getrf: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    let mut factors = matrix.to_owned();
    let mut ipiv: Vec<usize> = (1..=n).collect();
    if n == 0 {
        return Ok((factors, ipiv));
    }

    let nb = ilaenv::ilaenv(1, "DGETRF", " ", n as i32, n as i32, -1, -1).max(1) as usize;
    let mut info = 0;
    if nb <= 1 || nb >= n {
        info = getrf2_recursive(&mut factors, 0, 0, n, n, &mut ipiv);
    } else {
        for panel in (0..n).step_by(nb) {
            let jb = (n - panel).min(nb);
            let panel_info = getrf2_recursive(
                &mut factors,
                panel,
                panel,
                n - panel,
                jb,
                &mut ipiv[panel..panel + jb],
            );
            if info == 0 && panel_info > 0 {
                info = panel_info + panel;
            }

            for pivot in &mut ipiv[panel..panel + jb] {
                *pivot += panel;
            }

            dlaswp_columns(&mut factors, 0, panel, panel, panel + jb, &ipiv);

            if panel + jb < n {
                dlaswp_columns(&mut factors, panel + jb, n, panel, panel + jb, &ipiv);
                dtrsm_left_lower_unit_no_trans(
                    &mut factors,
                    panel,
                    panel,
                    jb,
                    panel + jb,
                    n - panel - jb,
                );
                dgemm_trailing_update(
                    &mut factors,
                    panel,
                    panel,
                    jb,
                    n - panel - jb,
                    n - panel - jb,
                );
            }
        }
    }

    if info == 0 {
        Ok((factors, ipiv))
    } else {
        Err(Error::Numerical(
            "getrf: matrix is singular and cannot be factorized".to_string(),
        ))
    }
}

/// Recursive translation of checked-in `ref/lapack/SRC/dgetrf2.f`.
///
/// The return value is LAPACK's nonnegative `INFO`: zero on success or the
/// 1-based index of the first exactly-zero diagonal. As in the source routine,
/// a singular block does not stop factorization of the remaining blocks.
fn getrf2_recursive(
    factors: &mut Array2<Real>,
    row_start: usize,
    col_start: usize,
    m: usize,
    n: usize,
    ipiv: &mut [usize],
) -> usize {
    debug_assert!(row_start + m <= factors.nrows());
    debug_assert!(col_start + n <= factors.ncols());
    debug_assert!(ipiv.len() >= m.min(n));

    if m == 0 || n == 0 {
        return 0;
    }

    if m == 1 {
        ipiv[0] = 1;
        return usize::from(factors[[row_start, col_start]] == 0.0);
    }

    if n == 1 {
        // IDAMAX returns the first maximum, so equal magnitudes do not replace
        // the current pivot (`ref/lapack/BLAS/SRC/idamax.f`).
        let mut pivot = 0;
        let mut max_abs = factors[[row_start, col_start]].abs();
        for row in 1..m {
            let value = factors[[row_start + row, col_start]].abs();
            if value > max_abs {
                max_abs = value;
                pivot = row;
            }
        }
        ipiv[0] = pivot + 1;

        if factors[[row_start + pivot, col_start]] == 0.0 {
            return 1;
        }

        if pivot != 0 {
            factors.swap((row_start, col_start), (row_start + pivot, col_start));
        }

        let diagonal = factors[[row_start, col_start]];
        if diagonal.abs() >= dlamch::dlamch_sfmin() {
            // DSCAL computes each entry as (1/A(1,1))*entry.
            let scale = 1.0 / diagonal;
            for row in 1..m {
                factors[[row_start + row, col_start]] *= scale;
            }
        } else {
            for row in 1..m {
                factors[[row_start + row, col_start]] /= diagonal;
            }
        }
        return 0;
    }

    let mn = m.min(n);
    let n1 = mn / 2;
    let n2 = n - n1;

    // Factor [ A11; A21 ].
    let mut info = getrf2_recursive(factors, row_start, col_start, m, n1, &mut ipiv[..n1]);

    // Apply its pivots to [ A12; A22 ], then form A12 and A22 using the
    // exact checked-in DTRSM('L','L','N','U') and DGEMM('N','N') loop order.
    dlaswp_scoped_columns(
        factors,
        col_start + n1,
        col_start + n,
        row_start,
        0,
        n1,
        ipiv,
    );
    dtrsm_left_lower_unit_no_trans(factors, row_start, col_start, n1, col_start + n1, n2);
    dgemm_trailing_update(factors, row_start, col_start, n1, m - n1, n2);

    // Factor A22, retain the first singular index, and lift the second set of
    // pivots into the coordinate system of this recursive invocation.
    let trailing_info = getrf2_recursive(
        factors,
        row_start + n1,
        col_start + n1,
        m - n1,
        n2,
        &mut ipiv[n1..mn],
    );
    if info == 0 && trailing_info > 0 {
        info = trailing_info + n1;
    }
    for pivot in &mut ipiv[n1..mn] {
        *pivot += n1;
    }

    // Apply the A22 pivots to A21.
    dlaswp_scoped_columns(factors, col_start, col_start + n1, row_start, n1, mn, ipiv);

    info
}

#[cfg(test)]
fn getrf2_panel(
    factors: &mut Array2<Real>,
    row_start: usize,
    col_start: usize,
    m: usize,
    n: usize,
    ipiv: &mut [usize],
) -> Result<()> {
    if getrf2_recursive(factors, row_start, col_start, m, n, ipiv) == 0 {
        Ok(())
    } else {
        Err(Error::Numerical(
            "getrf: matrix is singular and cannot be factorized".to_string(),
        ))
    }
}

fn dlaswp_scoped_columns(
    factors: &mut Array2<Real>,
    col_start: usize,
    col_end: usize,
    row_base: usize,
    pivot_start: usize,
    pivot_end: usize,
    ipiv: &[usize],
) {
    let n = col_end - col_start;
    if n == 0 {
        return;
    }

    // Exact INCX=1 branch of checked-in `ref/lapack/SRC/dlaswp.f`.
    let n32 = (n / 32) * 32;
    if n32 != 0 {
        let mut block = 0;
        while block < n32 {
            for pivot_index in pivot_start..pivot_end {
                let row = row_base + pivot_index;
                let pivot = row_base + ipiv[pivot_index] - 1;
                if pivot != row {
                    for offset in block..block + 32 {
                        factors.swap((row, col_start + offset), (pivot, col_start + offset));
                    }
                }
            }
            block += 32;
        }
    }

    if n32 != n {
        for pivot_index in pivot_start..pivot_end {
            let row = row_base + pivot_index;
            let pivot = row_base + ipiv[pivot_index] - 1;
            if pivot != row {
                for offset in n32..n {
                    factors.swap((row, col_start + offset), (pivot, col_start + offset));
                }
            }
        }
    }
}

fn dlaswp_columns(
    factors: &mut Array2<Real>,
    col_start: usize,
    col_end: usize,
    row_start: usize,
    row_end: usize,
    ipiv: &[usize],
) {
    dlaswp_scoped_columns(factors, col_start, col_end, 0, row_start, row_end, ipiv);
}

fn dtrsm_left_lower_unit_no_trans(
    factors: &mut Array2<Real>,
    row_start: usize,
    col_start: usize,
    block_len: usize,
    rhs_col_start: usize,
    rhs_cols: usize,
) {
    for rhs_col in 0..rhs_cols {
        let col = rhs_col_start + rhs_col;
        for k in 0..block_len {
            let value = factors[[row_start + k, col]];
            if value != 0.0 {
                for i in (k + 1)..block_len {
                    factors[[row_start + i, col]] -=
                        value * factors[[row_start + i, col_start + k]];
                }
            }
        }
    }
}

fn dgemm_trailing_update(
    factors: &mut Array2<Real>,
    row_start: usize,
    col_start: usize,
    panel_len: usize,
    trailing_rows: usize,
    trailing_cols: usize,
) {
    // Exact DGEMM('N','N', ..., -1, ..., 1, ...) branch from checked-in
    // `ref/lapack/BLAS/SRC/dgemm.f`: columns, then depth, then rows.
    for col_offset in 0..trailing_cols {
        let col = col_start + panel_len + col_offset;
        for k in 0..panel_len {
            let temp = -factors[[row_start + k, col]];
            for row_offset in 0..trailing_rows {
                let row = row_start + panel_len + row_offset;
                factors[[row, col]] += temp * factors[[row, col_start + k]];
            }
        }
    }
}

/// Compute matrix inverse from LU factorization.
pub fn getri(matrix: &Array2<Real>, pivot: &Array1<usize>) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getri: matrix must be square".to_string(),
        ));
    }
    if pivot.len() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getri: pivot vector length does not match matrix size".to_string(),
        ));
    }
    for (index, &row) in pivot.iter().enumerate() {
        if row == 0 || row > matrix.nrows() {
            return Err(Error::InvalidInput(format!(
                "getri: invalid pivot index at {}: {}",
                index, row
            )));
        }
    }

    let identity = Array2::<Real>::eye(matrix.nrows());
    getrs(matrix, &identity, pivot, "N")
}

/// Solve `A * X = B` using a factorized matrix and pivot data.
pub fn getrs(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    pivot: &Array1<usize>,
    trans: &str,
) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getrs: matrix must be square".to_string(),
        ));
    }
    if rhs.nrows() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getrs: rhs row count does not match matrix size".to_string(),
        ));
    }
    if pivot.len() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getrs: pivot vector length does not match matrix size".to_string(),
        ));
    }
    for (index, &row) in pivot.iter().enumerate() {
        if row == 0 || row > matrix.nrows() {
            return Err(Error::InvalidInput(format!(
                "getrs: invalid pivot index at {}: {}",
                index, row
            )));
        }
    }

    let n = matrix.nrows();
    let nrhs = rhs.ncols();
    let mut solution = rhs.to_owned();

    let trans = trans.trim().to_ascii_lowercase();
    if !matches!(trans.as_str(), "n" | "t" | "c") {
        return Err(Error::InvalidInput(
            "getrs: trans must be 'N', 'T', or 'C'".to_string(),
        ));
    }
    if (0..n).any(|row| matrix[[row, row]] == 0.0) {
        return Err(Error::Numerical("getrs: singular U factor".to_string()));
    }

    // Keep the operation order of the checked-in LAPACK reference exactly:
    // ref/lapack/SRC/dgetrs.f delegates permutation to DLASWP and each
    // triangular solve to ref/lapack/BLAS/SRC/dtrsm.f.  In particular, the
    // no-transpose upper solve is a right-to-left sequence of rank-1 updates,
    // not a row-wise dot-product substitution; that distinction is observable
    // for the ill-conditioned small systems used by DIIS.
    let apply_dlaswp = |solution: &mut Array2<Real>, reverse: bool| {
        let full_columns = (nrhs / 32) * 32;
        let mut swap_columns = |column_start: usize, column_end: usize| {
            if reverse {
                for row in (0..n).rev() {
                    let pivot_row = pivot[row] - 1;
                    if pivot_row != row {
                        for column in column_start..column_end {
                            solution.swap((row, column), (pivot_row, column));
                        }
                    }
                }
            } else {
                for row in 0..n {
                    let pivot_row = pivot[row] - 1;
                    if pivot_row != row {
                        for column in column_start..column_end {
                            solution.swap((row, column), (pivot_row, column));
                        }
                    }
                }
            }
        };

        for column_start in (0..full_columns).step_by(32) {
            swap_columns(column_start, column_start + 32);
        }
        if full_columns != nrhs {
            swap_columns(full_columns, nrhs);
        }
    };

    match trans.as_str() {
        "n" => {
            apply_dlaswp(&mut solution, false);

            // DTRSM('Left', 'Lower', 'No transpose', 'Unit', ...).
            for column in 0..nrhs {
                for k in 0..n {
                    let value = solution[[k, column]];
                    if value != 0.0 {
                        for row in (k + 1)..n {
                            solution[[row, column]] -= value * matrix[[row, k]];
                        }
                    }
                }
            }

            // DTRSM('Left', 'Upper', 'No transpose', 'Non-unit', ...).
            for column in 0..nrhs {
                for k in (0..n).rev() {
                    if solution[[k, column]] != 0.0 {
                        solution[[k, column]] /= matrix[[k, k]];
                        let value = solution[[k, column]];
                        for row in 0..k {
                            solution[[row, column]] -= value * matrix[[row, k]];
                        }
                    }
                }
            }
        }
        "t" | "c" => {
            // DTRSM('Left', 'Upper', 'Transpose', 'Non-unit', ...).
            for column in 0..nrhs {
                for row in 0..n {
                    let mut value = solution[[row, column]];
                    for k in 0..row {
                        value -= matrix[[k, row]] * solution[[k, column]];
                    }
                    solution[[row, column]] = value / matrix[[row, row]];
                }
            }

            // DTRSM('Left', 'Lower', 'Transpose', 'Unit', ...).
            for column in 0..nrhs {
                for row in (0..n).rev() {
                    let mut value = solution[[row, column]];
                    for k in (row + 1)..n {
                        value -= matrix[[k, row]] * solution[[k, column]];
                    }
                    solution[[row, column]] = value;
                }
            }

            apply_dlaswp(&mut solution, true);
        }
        _ => unreachable!(),
    }

    Ok(solution)
}

/// Solve `A x = b` for `x`.
pub fn solve_linear<S1, S2>(
    a: &ndarray::ArrayBase<S1, ndarray::Ix2>,
    b: &ndarray::ArrayBase<S2, ndarray::Ix1>,
) -> Result<Array1<Real>>
where
    S1: Data<Elem = Real>,
    S2: Data<Elem = Real>,
{
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "solve_linear: coefficient matrix must be square".to_string(),
        ));
    }
    if a.nrows() != b.len() {
        return Err(Error::InvalidInput(
            "solve_linear: coefficient matrix and rhs dimensions mismatch".to_string(),
        ));
    }

    let matrix = to_matrix(a);
    let rhs = to_vector(b);
    let lu = matrix.lu();
    let solution = lu
        .solve(&rhs)
        .ok_or_else(|| Error::Numerical("solve_linear: LU decomposition failed".to_string()))?;
    Ok(to_array1(solution))
}

/// Solve `A x = b` for `x` using LU decomposition (2D rhs variant).
pub fn solve_linear_matrix(a: &Array2<Real>, b: &Array2<Real>) -> Result<Array2<Real>> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "solve_linear_matrix: coefficient matrix must be square".to_string(),
        ));
    }
    if a.nrows() != b.nrows() {
        return Err(Error::InvalidInput(
            "solve_linear_matrix: coefficient matrix and rhs dimensions mismatch".to_string(),
        ));
    }

    let matrix = to_matrix(a);
    let rhs = to_matrix(b);
    let solution = matrix.lu().solve(&rhs).ok_or_else(|| {
        Error::Numerical("solve_linear_matrix: LU decomposition failed".to_string())
    })?;
    Ok(to_array2(solution))
}

/// Compute symmetric eigenvalues of a square matrix.
pub fn eigenvalues(matrix: &Array2<Real>) -> Result<Array1<Real>> {
    let (eigenvalues, _) = eigenvalues_eigenvectors(matrix)?;
    Ok(eigenvalues)
}

/// Compute symmetric eigenvalues and eigenvectors of a square matrix.
///
/// Returns (eigenvalues, eigenvectors) where eigenvectors are stored as columns.
pub fn eigenvalues_eigenvectors(matrix: &Array2<Real>) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "eigenvalues_eigenvectors: matrix must be square".to_string(),
        ));
    }

    symmetric_eigenpairs_upper(matrix)
}

/// Return the active complex Hermitian eigensolver backend name.
pub const fn hermitian_eigensolver_name() -> &'static str {
    zheevd::ACTIVE_HERMITIAN_EIGENSOLVER
}

/// Compute general eigenvalues and right eigenvectors of a complex square matrix.
///
/// Returns `(eigenvalues, eigenvectors)` with right eigenvectors stored as
/// columns and normalized to unit Euclidean norm.
pub fn complex_general_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Complex64>, Array2<Complex64>)> {
    zgeev::complex_general_eigenvalues_eigenvectors(matrix)
}

/// Compute symmetric eigenvalues and eigenvectors in place using `faer` via the
/// upper triangle of `matrix`, overwriting `matrix` with column eigenvectors.
pub fn faer_eigenvalues_eigenvectors_in_place(
    matrix: &mut Array2<Real>,
    eigenvalues: &mut Array1<Real>,
) -> Result<()> {
    if matrix.nrows() != matrix.ncols() || eigenvalues.len() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "faer_eigenvalues_eigenvectors_in_place: workspace shape mismatch".to_string(),
        ));
    }
    sygvd::faer_self_adjoint_eigen_into(
        matrix,
        eigenvalues.as_slice_mut().ok_or_else(|| {
            Error::InvalidInput(
                "faer_eigenvalues_eigenvectors_in_place: eigenvalues must be contiguous"
                    .to_string(),
            )
        })?,
    )?;
    Ok(())
}

/// Compute symmetric eigenvalues and eigenvectors using `faer` from the upper
/// triangle of `matrix`.
pub fn faer_eigenvalues_eigenvectors(
    matrix: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "faer_eigenvalues_eigenvectors: matrix must be square".to_string(),
        ));
    }
    let mut vectors = matrix.clone();
    let mut eigenvalues = Array1::zeros(matrix.nrows());
    faer_eigenvalues_eigenvectors_in_place(&mut vectors, &mut eigenvalues)?;
    Ok((eigenvalues, vectors))
}

/// Compute Hermitian eigenvalues and eigenvectors of a complex square matrix.
///
/// Returns `(eigenvalues, eigenvectors)` with eigenvectors stored as columns,
/// matching LAPACK `zheevd` and PySCF/SciPy Hermitian eigensolver convention.
pub fn complex_hermitian_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Real>, Array2<Complex64>)> {
    zheevd::complex_hermitian_eigenvalues_eigenvectors(matrix)
}

/// Compute matrix inverse.
pub fn invert(matrix: &Array2<Real>) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "invert: matrix must be square".to_string(),
        ));
    }

    let matrix = to_matrix(matrix);
    let inverse = matrix.try_inverse().ok_or_else(|| {
        Error::Numerical("invert: matrix is singular or ill-conditioned".to_string())
    })?;
    Ok(to_array2(inverse))
}

#[allow(dead_code)]
pub(crate) fn symmetric_from_upper(matrix: &Array2<Real>) -> Array2<Real> {
    let n = matrix.nrows();
    let mut out = matrix.to_owned();
    for j in 0..n {
        for i in (j + 1)..n {
            out[[i, j]] = out[[j, i]];
        }
    }
    out
}

pub(crate) fn symmetric_eigenpairs_upper_pure_rust(
    matrix: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symmetric_eigenpairs_upper: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }

    // EISPACK/JAMA-style symmetric eigensolver:
    // 1) Householder reduction to tridiagonal form
    // 2) Implicit QL iteration on the tridiagonal system
    let mut eigenvectors = symmetric_upper_to_dense_array(matrix);
    let mut eigenvalues = vec![0.0; n];
    let mut offdiag = vec![0.0; n];
    tridiagonalize_symmetric_in_place(&mut eigenvectors, &mut eigenvalues, &mut offdiag)?;
    tridiagonal_ql_in_place(&mut eigenvectors, &mut eigenvalues, &mut offdiag)?;

    let eigenvalues = Array1::from_vec(eigenvalues);
    for value in eigenvalues.iter() {
        if !value.is_finite() {
            return Err(Error::Numerical(
                "symmetric_eigenpairs_upper: non-finite eigenvalue encountered".to_string(),
            ));
        }
    }
    for value in eigenvectors.iter() {
        if !value.is_finite() {
            return Err(Error::Numerical(
                "symmetric_eigenpairs_upper: non-finite eigenvector encountered".to_string(),
            ));
        }
    }

    Ok((eigenvalues, eigenvectors))
}

fn tridiagonalize_symmetric_in_place(
    vectors: &mut Array2<Real>,
    diag: &mut [Real],
    offdiag: &mut [Real],
) -> Result<()> {
    let n = vectors.nrows();
    if vectors.ncols() != n || diag.len() != n || offdiag.len() != n {
        return Err(Error::InvalidInput(
            "tridiagonalize_symmetric_in_place: dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    for j in 0..n {
        diag[j] = vectors[[n - 1, j]];
    }

    // Householder reduction to tridiagonal form.
    for ii in 1..n {
        let i = n - ii;
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += diag[k].abs();
        }
        if scale == 0.0 {
            offdiag[i] = diag[i - 1];
            for j in 0..i {
                diag[j] = vectors[[i - 1, j]];
                vectors[[i, j]] = 0.0;
                vectors[[j, i]] = 0.0;
            }
        } else {
            for value in diag.iter_mut().take(i) {
                *value /= scale;
                h += *value * *value;
            }
            let mut f = diag[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            offdiag[i] = scale * g;
            h -= f * g;
            diag[i - 1] = f - g;
            offdiag.iter_mut().take(i).for_each(|x| *x = 0.0);

            for j in 0..i {
                f = diag[j];
                vectors[[j, i]] = f;
                g = offdiag[j] + vectors[[j, j]] * f;
                for k in (j + 1)..i {
                    g += vectors[[k, j]] * diag[k];
                    offdiag[k] += vectors[[k, j]] * f;
                }
                offdiag[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                offdiag[j] /= h;
                f += offdiag[j] * diag[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                offdiag[j] -= hh * diag[j];
            }
            for j in 0..i {
                f = diag[j];
                g = offdiag[j];
                for k in j..i {
                    vectors[[k, j]] -= f * offdiag[k] + g * diag[k];
                }
                diag[j] = vectors[[i - 1, j]];
                vectors[[i, j]] = 0.0;
            }
        }
        diag[i] = h;
    }

    // Accumulate Householder transformations.
    for i in 0..(n - 1) {
        vectors[[n - 1, i]] = vectors[[i, i]];
        vectors[[i, i]] = 1.0;
        let h = diag[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                diag[k] = vectors[[k, i + 1]] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += vectors[[k, i + 1]] * vectors[[k, j]];
                }
                for k in 0..=i {
                    vectors[[k, j]] -= g * diag[k];
                }
            }
        }
        for k in 0..=i {
            vectors[[k, i + 1]] = 0.0;
        }
    }
    for j in 0..n {
        diag[j] = vectors[[n - 1, j]];
        vectors[[n - 1, j]] = 0.0;
    }
    vectors[[n - 1, n - 1]] = 1.0;
    offdiag[0] = 0.0;

    Ok(())
}

fn tridiagonal_ql_in_place(
    vectors: &mut Array2<Real>,
    diag: &mut [Real],
    offdiag: &mut [Real],
) -> Result<()> {
    let n = vectors.nrows();
    if vectors.ncols() != n || diag.len() != n || offdiag.len() != n {
        return Err(Error::InvalidInput(
            "tridiagonal_ql_in_place: dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    for i in 1..n {
        offdiag[i - 1] = offdiag[i];
    }
    offdiag[n - 1] = 0.0;

    let mut f = 0.0;
    let mut tst1: Real = 0.0;
    let eps = Real::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(diag[l].abs() + offdiag[l].abs());
        let mut m = l;
        while m < n && offdiag[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0usize;
            loop {
                iter += 1;
                if iter > 512 {
                    return Err(Error::Numerical(
                        "tridiagonal_ql_in_place: iteration did not converge".to_string(),
                    ));
                }
                let g = diag[l];
                let mut p = (diag[l + 1] - g) / (2.0 * offdiag[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                diag[l] = offdiag[l] / (p + r);
                diag[l + 1] = offdiag[l] * (p + r);
                let dl1 = diag[l + 1];
                let h = g - diag[l];
                for value in diag.iter_mut().take(n).skip(l + 2) {
                    *value -= h;
                }
                f += h;

                p = diag[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = offdiag[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..=m - 1).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * offdiag[i];
                    let h = c * p;
                    r = p.hypot(offdiag[i]);
                    offdiag[i + 1] = s * r;
                    s = offdiag[i] / r;
                    c = p / r;
                    p = c * diag[i] - s * g;
                    diag[i + 1] = h + s * (c * g + s * diag[i]);
                    for k in 0..n {
                        let h = vectors[[k, i + 1]];
                        vectors[[k, i + 1]] = s * vectors[[k, i]] + c * h;
                        vectors[[k, i]] = c * vectors[[k, i]] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * offdiag[l] / dl1;
                offdiag[l] = s * p;
                diag[l] = c * p;
                if offdiag[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        diag[l] += f;
        offdiag[l] = 0.0;
    }

    // Sort eigenvalues and corresponding eigenvectors in ascending order.
    for i in 0..(n - 1) {
        let mut k = i;
        let mut p = diag[i];
        for (j, value) in diag.iter().enumerate().take(n).skip(i + 1) {
            if *value < p {
                k = j;
                p = *value;
            }
        }
        if k != i {
            diag[k] = diag[i];
            diag[i] = p;
            for row in 0..n {
                let tmp = vectors[[row, i]];
                vectors[[row, i]] = vectors[[row, k]];
                vectors[[row, k]] = tmp;
            }
        }
    }
    Ok(())
}

pub(crate) fn symmetric_eigenpairs_upper(
    matrix: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    symmetric_eigenpairs_upper_pure_rust(matrix)
}

/// Compute the lowest `k` eigenpairs of a symmetric matrix.
///
/// This uses tridiagonal reduction + bisection + inverse iteration,
/// which is numerically stable for computing a subset of eigenpairs.
///
/// # Arguments
/// * `matrix` - Symmetric matrix (only upper triangle is used)
/// * `k` - Number of lowest eigenpairs to compute
///
/// # Returns
/// * `eigenvalues` - Lowest k eigenvalues in ascending order
/// * `eigenvectors` - Corresponding eigenvectors as columns
pub fn symmetric_eigenpairs_upper_partial(
    matrix: &Array2<Real>,
    k: usize,
) -> Result<(Array1<Real>, Array2<Real>)> {
    partial_eigen::symmetric_partial_eigenpairs_upper(matrix, k)
}

/// Compute eigenpairs of a symmetric matrix with eigenvalues in `(vl, vu]`.
pub fn symmetric_eigenpairs_upper_in_value_range(
    matrix: &Array2<Real>,
    vl: Real,
    vu: Real,
) -> Result<(Array1<Real>, Array2<Real>)> {
    partial_eigen::symmetric_eigenpairs_upper_in_value_range(matrix, vl, vu)
}

/// Compute at most `k` lowest eigenpairs in `(vl, vu]`, using the upper triangle.
/// Unrequested eigenvectors are neither constructed nor back-transformed.
pub fn symmetric_partial_eigenpairs_upper_in_value_range(
    matrix: &Array2<Real>,
    k: usize,
    vl: Real,
    vu: Real,
) -> Result<(Array1<Real>, Array2<Real>)> {
    partial_eigen::symmetric_partial_eigenpairs_upper_in_value_range(matrix, k, vl, vu)
}

pub(crate) fn copy_symmetric_from_upper_into(source: &Array2<Real>, target: &mut Array2<Real>) {
    debug_assert_eq!(source.dim(), target.dim());
    let n = source.nrows();
    for j in 0..n {
        for i in 0..=j {
            let value = source[[i, j]];
            target[[i, j]] = value;
            target[[j, i]] = value;
        }
    }
}

pub(crate) fn cholesky_upper_in_place(matrix: &mut Array2<Real>) -> Result<()> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "potrf: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    for j in 0..n {
        let mut diag = matrix[[j, j]];
        for k in 0..j {
            let ukj = matrix[[k, j]];
            diag -= ukj * ukj;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(Error::Numerical(format!(
                "potrf: overlap matrix is not SPD at column {}",
                j
            )));
        }
        let diag = diag.sqrt();
        matrix[[j, j]] = diag;

        for col in (j + 1)..n {
            let mut value = matrix[[j, col]];
            for k in 0..j {
                value -= matrix[[k, j]] * matrix[[k, col]];
            }
            matrix[[j, col]] = value / diag;
        }
        for row in (j + 1)..n {
            matrix[[row, j]] = 0.0;
        }
    }

    Ok(())
}

pub(crate) fn cholesky_lower_in_place(matrix: &mut Array2<Real>) -> Result<()> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "potrf: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    for j in 0..n {
        let mut diag = matrix[[j, j]];
        for k in 0..j {
            let ljk = matrix[[j, k]];
            diag -= ljk * ljk;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(Error::Numerical(format!(
                "potrf: overlap matrix is not SPD at column {}",
                j
            )));
        }
        let diag = diag.sqrt();
        matrix[[j, j]] = diag;

        for row in (j + 1)..n {
            let mut value = matrix[[row, j]];
            for k in 0..j {
                value -= matrix[[row, k]] * matrix[[j, k]];
            }
            matrix[[row, j]] = value / diag;
        }
        for col in (j + 1)..n {
            matrix[[j, col]] = 0.0;
        }
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn solve_left_triangular(
    triangular: &Array2<Real>,
    rhs: &Array2<Real>,
    upper: bool,
    transposed: bool,
) -> Result<Array2<Real>> {
    if triangular.nrows() != triangular.ncols() {
        return Err(Error::InvalidInput(
            "trsm: triangular matrix must be square".to_string(),
        ));
    }
    if rhs.nrows() != triangular.nrows() {
        return Err(Error::InvalidInput(
            "trsm: rhs row count does not match matrix size".to_string(),
        ));
    }

    let n = triangular.nrows();
    let nrhs = rhs.ncols();
    let mut out = rhs.to_owned();

    if upper {
        if transposed {
            for row in 0..n {
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = out[[row, col]];
                    for k in 0..row {
                        value -= triangular[[k, row]] * out[[k, col]];
                    }
                    out[[row, col]] = value / diag;
                }
            }
        } else {
            for row_rev in 0..n {
                let row = n - 1 - row_rev;
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = out[[row, col]];
                    for k in (row + 1)..n {
                        value -= triangular[[row, k]] * out[[k, col]];
                    }
                    out[[row, col]] = value / diag;
                }
            }
        }
    } else {
        if transposed {
            for row_rev in 0..n {
                let row = n - 1 - row_rev;
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = out[[row, col]];
                    for k in (row + 1)..n {
                        value -= triangular[[k, row]] * out[[k, col]];
                    }
                    out[[row, col]] = value / diag;
                }
            }
        } else {
            for row in 0..n {
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = out[[row, col]];
                    for k in 0..row {
                        value -= triangular[[row, k]] * out[[k, col]];
                    }
                    out[[row, col]] = value / diag;
                }
            }
        }
    }

    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn solve_left_triangular_in_place(
    triangular: &Array2<Real>,
    mut rhs: ArrayViewMut2<'_, Real>,
    upper: bool,
    transposed: bool,
) -> Result<()> {
    if triangular.nrows() != triangular.ncols() {
        return Err(Error::InvalidInput(
            "trsm: triangular matrix must be square".to_string(),
        ));
    }
    if rhs.nrows() != triangular.nrows() {
        return Err(Error::InvalidInput(
            "trsm: rhs row count does not match matrix size".to_string(),
        ));
    }

    let n = triangular.nrows();
    let nrhs = rhs.ncols();

    if upper {
        if transposed {
            for row in 0..n {
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = rhs[[row, col]];
                    for k in 0..row {
                        value -= triangular[[k, row]] * rhs[[k, col]];
                    }
                    rhs[[row, col]] = value / diag;
                }
            }
        } else {
            for row_rev in 0..n {
                let row = n - 1 - row_rev;
                let diag = triangular[[row, row]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                for col in 0..nrhs {
                    let mut value = rhs[[row, col]];
                    for k in (row + 1)..n {
                        value -= triangular[[row, k]] * rhs[[k, col]];
                    }
                    rhs[[row, col]] = value / diag;
                }
            }
        }
    } else if transposed {
        for row_rev in 0..n {
            let row = n - 1 - row_rev;
            let diag = triangular[[row, row]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            for col in 0..nrhs {
                let mut value = rhs[[row, col]];
                for k in (row + 1)..n {
                    value -= triangular[[k, row]] * rhs[[k, col]];
                }
                rhs[[row, col]] = value / diag;
            }
        }
    } else {
        for row in 0..n {
            let diag = triangular[[row, row]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            for col in 0..nrhs {
                let mut value = rhs[[row, col]];
                for k in 0..row {
                    value -= triangular[[row, k]] * rhs[[k, col]];
                }
                rhs[[row, col]] = value / diag;
            }
        }
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn solve_left_upper_triangular(
    upper: &Array2<Real>,
    rhs: &Array2<Real>,
    transposed: bool,
) -> Result<Array2<Real>> {
    solve_left_triangular(upper, rhs, true, transposed)
}

#[allow(dead_code)]
pub(crate) fn solve_right_upper_triangular_in_place(
    mut rhs: ArrayViewMut2<'_, Real>,
    upper: &Array2<Real>,
    transposed: bool,
) -> Result<()> {
    if upper.nrows() != upper.ncols() {
        return Err(Error::InvalidInput(
            "trsm: triangular matrix must be square".to_string(),
        ));
    }
    if rhs.ncols() != upper.nrows() {
        return Err(Error::InvalidInput(
            "trsm: rhs column count does not match matrix size".to_string(),
        ));
    }

    let n = upper.nrows();
    let nrows = rhs.nrows();
    if transposed {
        for row in 0..nrows {
            for col_rev in 0..n {
                let col = n - 1 - col_rev;
                let diag = upper[[col, col]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                let mut value = rhs[[row, col]];
                for k in (col + 1)..n {
                    value -= rhs[[row, k]] * upper[[col, k]];
                }
                rhs[[row, col]] = value / diag;
            }
        }
    } else {
        for row in 0..nrows {
            for col in 0..n {
                let diag = upper[[col, col]];
                if diag == 0.0 {
                    return Err(Error::Numerical(
                        "trsm: singular triangular matrix".to_string(),
                    ));
                }
                let mut value = rhs[[row, col]];
                for k in 0..col {
                    value -= rhs[[row, k]] * upper[[k, col]];
                }
                rhs[[row, col]] = value / diag;
            }
        }
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn reduce_generalized_to_standard(
    hamiltonian: &Array2<Real>,
    overlap_cholesky_upper: &Array2<Real>,
) -> Result<Array2<Real>> {
    let left_solved = solve_left_upper_triangular(overlap_cholesky_upper, hamiltonian, true)?;
    let reduced_t =
        solve_left_upper_triangular(overlap_cholesky_upper, &left_solved.t().to_owned(), true)?;
    let mut reduced = reduced_t.t().to_owned();
    for j in 0..reduced.ncols() {
        for i in (j + 1)..reduced.nrows() {
            reduced[[i, j]] = reduced[[j, i]];
        }
    }
    Ok(reduced)
}

pub(crate) fn reduce_generalized_to_standard_in_place(
    hamiltonian: &mut Array2<Real>,
    overlap_cholesky_upper: &Array2<Real>,
) -> Result<()> {
    dsygst_itype1_upper_in_place(hamiltonian, overlap_cholesky_upper)?;
    Ok(())
}

/// Scratch-reusing form of the `dsygst` reduction.
///
/// The `sygvd` solver now reduces with a cached congruence transform instead,
/// so this survives as the reference that transform is checked against.
#[allow(dead_code)]
pub(crate) fn reduce_generalized_to_standard_in_place_with_scratch(
    hamiltonian: &mut Array2<Real>,
    overlap_cholesky_upper: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    dsygst_itype1_upper_in_place_with_scratch(hamiltonian, overlap_cholesky_upper, scratch)?;
    Ok(())
}

/// Solve generalized symmetric eigenvalue problem `H C = S C E`.
pub fn solve_generalized_eigenvalue(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    solve_generalized_eigenvalue_with_algorithm(
        hamiltonian,
        overlap,
        GeneralizedEigenAlgorithm::Sygvr,
    )
}

/// Solve generalized symmetric eigenvalue problem with an explicit backend.
pub fn solve_generalized_eigenvalue_with_algorithm(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
    algorithm: GeneralizedEigenAlgorithm,
) -> Result<(Array1<Real>, Array2<Real>)> {
    let mut solver = GeneralizedEigenSolver::new(hamiltonian.nrows(), algorithm)?;
    solver.solve(hamiltonian, overlap)
}

/// Explicit `sygvr`-style generalized solver.
pub fn solve_generalized_eigenvalue_sygvr(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    solve_generalized_eigenvalue_with_algorithm(
        hamiltonian,
        overlap,
        GeneralizedEigenAlgorithm::Sygvr,
    )
}

/// Explicit `sygvd`-style generalized solver.
pub fn solve_generalized_eigenvalue_sygvd(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    solve_generalized_eigenvalue_with_algorithm(
        hamiltonian,
        overlap,
        GeneralizedEigenAlgorithm::Sygvd,
    )
}

impl GeneralizedEigenSolver {
    /// Create a reusable generalized-eigen solver workspace.
    pub fn new(n: usize, algorithm: GeneralizedEigenAlgorithm) -> Result<Self> {
        let backend = match algorithm {
            GeneralizedEigenAlgorithm::Sygvr => {
                GeneralizedEigenBackend::Sygvr(sygvr::SygvrSolver::new(n)?)
            }
            GeneralizedEigenAlgorithm::Sygvd => {
                GeneralizedEigenBackend::Sygvd(sygvd::SygvdSolver::new(n)?)
            }
        };
        Ok(Self { algorithm, backend })
    }

    /// Create an independent solver sharing immutable prepared SYGVD transforms.
    /// Mutable factorization/execution scratch belongs exclusively to each solver.
    /// Re-preparing either solver leaves the other solver's geometry unchanged.
    pub fn fork_prepared(&self) -> Result<Self> {
        match (&self.algorithm, &self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                Ok(Self {
                    algorithm: self.algorithm,
                    backend: GeneralizedEigenBackend::Sygvd(solver.fork_prepared()?),
                })
            }
            _ => Err(Error::InvalidInput(
                "sharing prepared overlap requires SYGVD".into(),
            )),
        }
    }

    /// Use `faer`'s self-adjoint eigensolver for the standard-space solve inside
    /// a prepared `SYGVD` generalized eigenproblem.
    pub fn use_faer_standard_eigensolver(&mut self) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.use_faer_standard_eigensolver();
                Ok(())
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: faer standard stage requires SYGVD".to_string(),
            )),
        }
    }

    /// Release setup-only storage after overlap preparation.
    ///
    /// The retained prepared transform remains valid. This operation is
    /// currently available for SYGVD, whose cached `X`/`X^T` matrices contain
    /// everything later prepared solves read.
    pub fn release_preparation_storage(&mut self) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.release_preparation_storage()
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: releasing preparation storage requires SYGVD".to_string(),
            )),
        }
    }

    /// Solve `H C = S C E` using the configured workspace.
    pub fn solve(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
    ) -> Result<(Array1<Real>, Array2<Real>)> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.solve(hamiltonian, overlap)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve(hamiltonian, overlap)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Solve `H C = S C E` and write the solution into caller-owned buffers.
    pub fn solve_into(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        eigenvectors: &mut Array2<Real>,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.solve_into(hamiltonian, overlap, eigenvalues, eigenvectors)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_into(hamiltonian, overlap, eigenvalues, eigenvectors)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Prepare overlap-factor data for repeated generalized solves.
    ///
    /// This enables `solve_into_prepared_in_place` to reuse overlap work and
    /// avoid copying the Hamiltonian into solver-owned scratch.
    pub fn prepare_overlap(&mut self, overlap: &Array2<Real>) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.prepare_overlap(overlap)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.prepare_overlap(overlap)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Return the cached `X = U^{-1}` congruence matrix for a prepared
    /// SYGVD overlap factorization.
    pub fn prepared_congruence_matrix(&self) -> Result<&Array2<Real>> {
        match (&self.algorithm, &self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.prepared_congruence_matrix()
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: prepared congruence matrix requires SYGVD".to_string(),
            )),
        }
    }

    /// Solve using pre-prepared overlap data and a mutable Hamiltonian buffer.
    ///
    /// The input `hamiltonian` is overwritten during the solve. This avoids
    /// copying the Hamiltonian into solver scratch on the hot path.
    pub fn solve_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        eigenvectors: &mut Array2<Real>,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.solve_into_prepared_in_place(hamiltonian, eigenvalues, eigenvectors)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_into_prepared_in_place(hamiltonian, eigenvalues, eigenvectors)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Solve using pre-prepared overlap data in-place and overwrite `hamiltonian`
    /// with the eigenvector matrix.
    pub fn solve_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.solve_values_into_prepared_in_place(hamiltonian, eigenvalues)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_values_into_prepared_in_place(hamiltonian, eigenvalues)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Solve using pre-prepared overlap data and overwrite `hamiltonian`
    /// with eigenvectors for columns `1..=iu` when the configured solver
    /// supports an index range.
    pub fn solve_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvr, GeneralizedEigenBackend::Sygvr(solver)) => {
                solver.solve_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)
            }
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)
            }
            _ => Err(Error::Numerical(
                "generalized_eigenvalue: solver/backend mismatch".to_string(),
            )),
        }
    }

    /// Solve a prepared pencil with caller-owned reusable execution storage.
    pub fn solve_values_up_to_prepared_in_place_with_workspace(
        &self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        workspace: &mut GeneralizedEigenExecutionWorkspace,
    ) -> Result<()> {
        match (
            &self.algorithm,
            &self.backend,
            &workspace.algorithm,
            &mut workspace.backend,
        ) {
            (
                GeneralizedEigenAlgorithm::Sygvd,
                GeneralizedEigenBackend::Sygvd(solver),
                GeneralizedEigenAlgorithm::Sygvd,
                GeneralizedEigenExecutionBackend::Sygvd(workspace),
            ) => solver.solve_values_up_to_prepared_in_place_with_workspace(
                hamiltonian,
                eigenvalues,
                iu,
                workspace,
            ),
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: solver/execution-workspace mismatch".to_string(),
            )),
        }
    }

    /// Solve using prepared overlap and choose the final selected-vector count
    /// after all eigenvalues are available but before eigenvectors are reconstructed.
    pub fn solve_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => solver
                .solve_values_up_to_selected_prepared_in_place(
                    hamiltonian,
                    eigenvalues,
                    iu,
                    vector_selector,
                ),
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: selected post-eigenvalue vector growth requires SYGVD"
                    .to_string(),
            )),
        }
    }

    /// Apply the prepared-overlap generalized-to-standard transformation to
    /// a symmetric matrix in-place.
    pub fn reduce_prepared_symmetric_in_place(&mut self, matrix: &mut Array2<Real>) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.reduce_prepared_symmetric_in_place(matrix)
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: prepared standard-space reduction requires SYGVD"
                    .to_string(),
            )),
        }
    }

    /// Solve an already reduced standard symmetric eigenproblem, then
    /// backtransform vectors with the prepared overlap factor.
    pub fn solve_standard_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_standard_values_into_prepared_in_place(hamiltonian, eigenvalues)
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: prepared standard-space solve requires SYGVD".to_string(),
            )),
        }
    }

    /// Solve an already reduced standard symmetric eigenproblem and choose the
    /// final selected-vector count after eigenvalues are known but before
    /// eigenvectors are reconstructed.
    pub fn solve_standard_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => solver
                .solve_standard_values_up_to_selected_prepared_in_place(
                    hamiltonian,
                    eigenvalues,
                    iu,
                    vector_selector,
                ),
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: prepared standard-space solve requires SYGVD".to_string(),
            )),
        }
    }

    /// Solve an already reduced standard symmetric eigenproblem and keep
    /// vectors for columns `1..=iu`, then backtransform those vectors with the
    /// prepared overlap factor.
    pub fn solve_standard_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        match (&self.algorithm, &mut self.backend) {
            (GeneralizedEigenAlgorithm::Sygvd, GeneralizedEigenBackend::Sygvd(solver)) => {
                solver.solve_standard_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)
            }
            _ => Err(Error::InvalidInput(
                "generalized_eigenvalue: prepared standard-space solve requires SYGVD".to_string(),
            )),
        }
    }
}

impl GeneralizedEigenExecutionWorkspace {
    /// Allocate reusable execution storage for the requested solver and order.
    pub fn new(n: usize, algorithm: GeneralizedEigenAlgorithm) -> Result<Self> {
        let backend = match algorithm {
            GeneralizedEigenAlgorithm::Sygvd => {
                GeneralizedEigenExecutionBackend::Sygvd(sygvd::SygvdExecutionWorkspace::new(n))
            }
            GeneralizedEigenAlgorithm::Sygvr => {
                return Err(Error::InvalidInput(
                    "generalized_eigenvalue: external execution workspace requires SYGVD"
                        .to_string(),
                ));
            }
        };
        Ok(Self { algorithm, backend })
    }
}

/// Wrapper for generalized symmetric eigenvalues only.
pub fn generalized_eigenvalues(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<Array1<Real>> {
    let (values, _) = solve_generalized_eigenvalue(hamiltonian, overlap)?;
    Ok(values)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::lapack::dsygst::{
        dsygs2_itype1_upper_in_place, dsygst_itype1_upper_in_place, DSYGST_BLOCK_SIZE,
    };
    use ndarray::array;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct CountingAllocator;

    thread_local! {
        static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
        static TRACK_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    }

    #[global_allocator]
    static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                TRACK_ALLOCATIONS.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                TRACK_ALLOCATIONS.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
            if !new_ptr.is_null() && new_ptr != ptr {
                TRACK_ALLOCATIONS.with(|enabled| {
                    if enabled.get() {
                        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
                    }
                });
            }
            new_ptr
        }
    }

    pub(crate) fn count_allocations<F, R>(f: F) -> (usize, R)
    where
        F: FnOnce() -> R,
    {
        ALLOCATION_COUNT.with(|count| count.set(0));
        TRACK_ALLOCATIONS.with(|enabled| enabled.set(true));
        let result = f();
        TRACK_ALLOCATIONS.with(|enabled| enabled.set(false));
        let allocations = ALLOCATION_COUNT.with(|count| {
            let value = count.get();
            count.set(0);
            value
        });
        (allocations, result)
    }

    #[test]
    fn test_eigenvalues_eigenvectors() {
        // Test with a simple symmetric matrix
        let matrix = array![[2.0, 0.0], [0.0, 5.0]];
        let (vals, vecs) = eigenvalues_eigenvectors(&matrix).unwrap();

        assert!((vals[0] - 2.0).abs() < 1e-12);
        assert!((vals[1] - 5.0).abs() < 1e-12);

        // Check eigenvectors form orthogonal matrix
        let identity = vecs.t().dot(&vecs);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-12);
        assert!(identity[[0, 1]].abs() < 1e-12);
        assert!(identity[[1, 0]].abs() < 1e-12);
    }

    #[test]
    fn test_eigenvalues_eigenvectors_uses_upper_triangle() {
        let dirty = array![[3.0, 0.25], [999.0, 4.0]];
        let clean = array![[3.0, 0.25], [0.25, 4.0]];

        let (vals_dirty, vecs_dirty) = eigenvalues_eigenvectors(&dirty).unwrap();
        let (vals_clean, vecs_clean) = eigenvalues_eigenvectors(&clean).unwrap();

        for i in 0..vals_dirty.len() {
            assert!((vals_dirty[i] - vals_clean[i]).abs() < 1e-12);
        }
        for i in 0..vecs_dirty.nrows() {
            for j in 0..vecs_dirty.ncols() {
                assert!((vecs_dirty[[i, j]] - vecs_clean[[i, j]]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_gemm_wrapper() {
        let a = array![[2.0, 0.0], [0.0, 2.0]];
        let b = array![[1.0], [1.0]];
        let result = crate::blas::gemm(&a, &b).unwrap();
        assert_eq!(result[[0, 0]], 2.0);
        assert_eq!(result[[1, 0]], 2.0);
    }

    #[test]
    fn test_getrf_getrs_getri() {
        let a = array![[4.0, 3.0], [6.0, 3.0]];
        let (factors, pivots) = getrf(&a).unwrap();
        assert_eq!(factors.dim().0, 2);
        assert_eq!(pivots, vec![2, 2]);

        let b = array![[10.0], [12.0]];
        let x = getrs(&factors, &b, &Array1::from(pivots.clone()), "N").unwrap();
        assert!((x[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 2.0).abs() < 1e-12);

        let bt = array![[16.0], [9.0]];
        let xt = getrs(&factors, &bt, &Array1::from(pivots.clone()), "T").unwrap();
        assert!((xt[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((xt[[1, 0]] - 2.0).abs() < 1e-12);

        let xc = getrs(&factors, &bt, &Array1::from(pivots.clone()), "C").unwrap();
        assert_eq!(xc, xt);

        let inv = getri(&factors, &Array1::from(pivots)).unwrap();
        let identity = a.dot(&inv);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-9);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_getri_inverts_supplied_lu_factors_with_pivots() {
        let a = array![[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]];
        let (factors, pivots) = getrf(&a).unwrap();
        let pivot_array = Array1::from(pivots);
        let inv = getri(&factors, &pivot_array).unwrap();
        let identity = a.dot(&inv);

        for row in 0..a.nrows() {
            for col in 0..a.ncols() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!(
                    (identity[[row, col]] - expected).abs() < 1.0e-12,
                    "A * getri(LU(A)) mismatch at ({row}, {col}): got {}, expected {expected}",
                    identity[[row, col]]
                );
            }
        }
    }

    #[test]
    fn dgetrf2_completes_factorization_after_exact_zero_pivot() {
        // `ref/lapack/SRC/dgetrf2.f` records the first zero diagonal in INFO,
        // but still recursively factors the remaining blocks. The expected
        // pivots and selected factors below come directly from that checked-in
        // routine with its checked-in DLASWP/DTRSM/DGEMM dependencies.
        let mut factors = array![
            [0.0, 2.0, 1.0, 0.0],
            [0.0, 4.0, 3.0, 1.0],
            [0.0, 6.0, 8.0, 2.0],
            [0.0, 8.0, 2.0, 9.0],
        ];
        let mut pivots = vec![1, 2, 3, 4];

        let result = getrf2_panel(&mut factors, 0, 0, 4, 4, &mut pivots);

        assert!(result.is_err());
        assert_eq!(pivots, vec![1, 4, 3, 4]);
        assert_eq!(factors[[1, 1]], 8.0);
        assert_eq!(factors[[2, 1]], 0.75);
        assert_eq!(factors[[2, 2]], 6.5);
        assert_eq!(factors[[3, 2]], 4.0 / 13.0);
        assert_eq!(factors[[3, 3]], -53.0 / 26.0);
    }

    #[test]
    fn test_getrs_matches_reference_dtrsm_update_order_for_ill_conditioned_factor() {
        // Reference DTRSM solves an upper-triangular system by visiting columns
        // from right to left and immediately updating every preceding row.  For
        // row zero that evaluates (1e16 - 1.0) - 1e16, which rounds to zero.
        // A row-wise dot-product substitution reverses those two subtractions
        // and incorrectly produces -1e16 after the tiny diagonal division.
        let factors = array![[1.0e-16, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let rhs = array![[1.0e16], [1.0e16], [1.0]];
        let pivot = Array1::from(vec![1, 2, 3]);

        let solution = getrs(&factors, &rhs, &pivot, "N").unwrap();

        assert_eq!(solution[[0, 0]].to_bits(), 0.0_f64.to_bits());
        assert_eq!(solution[[1, 0]], 1.0e16);
        assert_eq!(solution[[2, 0]], 1.0);
    }

    #[test]
    fn test_solve_linear_matrix() {
        let a = array![[2.0, 0.0], [0.0, 2.0]];
        let b = array![[2.0, 4.0], [6.0, 8.0]];
        let x = solve_linear_matrix(&a, &b).unwrap();
        assert!((x[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[0, 1]] - 2.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 3.0).abs() < 1e-12);
        assert!((x[[1, 1]] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_generalized_eigenvalue() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];
        let (_vals, vecs) = solve_generalized_eigenvalue(&h, &s).unwrap();
        assert_eq!(vecs.nrows(), 2);
        assert_eq!(vecs.ncols(), 2);
    }

    #[test]
    fn test_cholesky_upper_in_place() {
        let mut s = array![[4.0, 2.0], [2.0, 5.0]];
        cholesky_upper_in_place(&mut s).unwrap();

        assert!((s[[0, 0]] - 2.0).abs() < 1e-12);
        assert!((s[[0, 1]] - 1.0).abs() < 1e-12);
        assert!((s[[1, 1]] - 2.0).abs() < 1e-12);
        assert_eq!(s[[1, 0]], 0.0);
    }

    #[test]
    fn test_solve_left_upper_triangular() {
        let upper = array![[2.0, 1.0], [0.0, 3.0]];
        let rhs = array![[5.0], [6.0]];
        let solved = solve_left_upper_triangular(&upper, &rhs, false).unwrap();

        assert!((solved[[0, 0]] - 1.5).abs() < 1e-12);
        assert!((solved[[1, 0]] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_solve_left_lower_triangular_transposed() {
        let lower = array![[2.0, 0.0], [1.0, 3.0]];
        let rhs = array![[5.0], [6.0]];
        let solved = solve_left_triangular(&lower, &rhs, false, true).unwrap();

        assert!((solved[[0, 0]] - 1.5).abs() < 1e-12);
        assert!((solved[[1, 0]] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_solve_left_upper_triangular_in_place_matches_allocating_path() {
        let upper = array![[2.0, 1.0], [0.0, 3.0]];
        let rhs = array![[5.0], [6.0]];
        let expected = solve_left_upper_triangular(&upper, &rhs, false).unwrap();
        let mut inplace = rhs.clone();
        solve_left_triangular_in_place(&upper, inplace.view_mut(), true, false).unwrap();

        for i in 0..expected.nrows() {
            for j in 0..expected.ncols() {
                assert!((expected[[i, j]] - inplace[[i, j]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_solve_right_upper_triangular_in_place_matches_reference() {
        let upper = array![[2.0, 1.0], [0.0, 4.0]];
        let mut rhs = array![[5.0, 9.0], [6.0, 8.0]];
        solve_right_upper_triangular_in_place(rhs.view_mut(), &upper, false).unwrap();

        let u = to_matrix(&upper);
        let expected = to_matrix(&array![[5.0, 9.0], [6.0, 8.0]]) * u.try_inverse().unwrap();
        let expected = to_array2(expected);

        for i in 0..rhs.nrows() {
            for j in 0..rhs.ncols() {
                assert!((rhs[[i, j]] - expected[[i, j]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_reduce_generalized_to_standard_matches_reference_formula() {
        let h = array![[1.2, 0.3], [0.3, 2.1]];
        let mut s = array![[1.5, 0.2], [0.2, 1.1]];
        cholesky_upper_in_place(&mut s).unwrap();
        let reduced = reduce_generalized_to_standard(&h, &s).unwrap();

        let u = to_matrix(&s);
        let hmat = to_matrix(&h);
        let u_inv = u.try_inverse().unwrap();
        let reference = u_inv.transpose() * hmat * u_inv;
        let reference = to_array2(reference);

        for i in 0..reduced.nrows() {
            for j in 0..reduced.ncols() {
                assert!(
                    (reduced[[i, j]] - reference[[i, j]]).abs() < 1e-10,
                    "mismatch at ({i},{j}): {} vs {}",
                    reduced[[i, j]],
                    reference[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_reduce_generalized_to_standard_in_place_matches_allocating_path() {
        let mut h = array![[1.2, 0.3], [0.3, 2.1]];
        let mut s = array![[1.5, 0.2], [0.2, 1.1]];
        cholesky_upper_in_place(&mut s).unwrap();
        let expected = reduce_generalized_to_standard(&h, &s).unwrap();
        reduce_generalized_to_standard_in_place(&mut h, &s).unwrap();

        for col in 0..h.ncols() {
            for row in 0..=col {
                assert!((h[[row, col]] - expected[[row, col]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_reduce_generalized_to_standard_in_place_leaves_lower_triangle_unspecified() {
        let mut h = array![[1.2, 0.3, -0.2], [99.0, 2.1, 0.4], [77.0, 66.0, 1.8]];
        let mut s = array![[1.5, 0.2, -0.1], [-11.0, 1.1, 0.15], [-22.0, -33.0, 1.4]];
        cholesky_upper_in_place(&mut s).unwrap();
        let expected = reduce_generalized_to_standard(
            &array![[1.2, 0.3, -0.2], [0.3, 2.1, 0.4], [-0.2, 0.4, 1.8]],
            &s,
        )
        .unwrap();
        reduce_generalized_to_standard_in_place(&mut h, &s).unwrap();

        for col in 0..h.ncols() {
            for row in 0..=col {
                assert!(
                    (h[[row, col]] - expected[[row, col]]).abs() < 1e-12,
                    "upper-triangle mismatch at ({row},{col}): {} vs {}",
                    h[[row, col]],
                    expected[[row, col]]
                );
            }
        }
    }

    #[test]
    fn test_reduce_generalized_to_standard_in_place_does_not_allocate() {
        let mut h = array![[1.2, 0.3, -0.2], [0.3, 2.1, 0.4], [-0.2, 0.4, 1.8]];
        let mut s = array![[1.5, 0.2, -0.1], [0.2, 1.1, 0.15], [-0.1, 0.15, 1.4]];
        cholesky_upper_in_place(&mut s).unwrap();

        let (allocations, ()) = count_allocations(|| {
            reduce_generalized_to_standard_in_place(&mut h, &s).unwrap();
        });

        assert_eq!(
            allocations, 0,
            "reduce_generalized_to_standard_in_place should not allocate a dense temporary"
        );
    }

    #[test]
    fn test_dsygs2_itype1_upper_in_place_matches_reference_formula() {
        let n = 12usize;
        let mut h = Array2::zeros((n, n));
        let mut s = Array2::zeros((n, n));

        for i in 0..n {
            for j in i..n {
                let hval = if i == j {
                    4.0 + 0.17 * i as Real
                } else {
                    (((i + 2) * (j + 3)) as Real).sin() * 0.05
                        + (((i + j + 1) as Real) * 0.09).cos() * 0.03
                };
                let sval = if i == j {
                    1.4 + 0.06 * i as Real
                } else {
                    (((i + 4) * (j + 1)) as Real).cos() * 0.008
                };
                h[[i, j]] = hval;
                h[[j, i]] = hval;
                s[[i, j]] = sval;
                s[[j, i]] = sval;
            }
        }

        cholesky_upper_in_place(&mut s).unwrap();
        let expected = reduce_generalized_to_standard(&h, &s).unwrap();
        dsygs2_itype1_upper_in_place(&mut h, &s).unwrap();
        for col in 0..h.ncols() {
            for row in (col + 1)..h.nrows() {
                h[[row, col]] = h[[col, row]];
            }
        }

        for i in 0..n {
            for j in 0..n {
                assert!(
                    (h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10,
                    "dsygs2 mismatch at ({i},{j}): {} vs {}",
                    h[[i, j]],
                    expected[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_dsygst_itype1_upper_in_place_matches_reference_across_block_boundaries() {
        for &n in &[
            DSYGST_BLOCK_SIZE,
            DSYGST_BLOCK_SIZE + 1,
            2 * DSYGST_BLOCK_SIZE,
        ] {
            let mut h = Array2::zeros((n, n));
            let mut s = Array2::zeros((n, n));

            for i in 0..n {
                for j in i..n {
                    let hval = if i == j {
                        6.0 + 0.11 * i as Real
                    } else {
                        (((i + 1) * (j + 5)) as Real).sin() * 0.03
                            + (((i + j + 7) as Real) * 0.07).cos() * 0.02
                    };
                    let sval = if i == j {
                        1.2 + 0.03 * i as Real
                    } else {
                        (((i + 6) * (j + 2)) as Real).cos() * 0.005
                    };
                    h[[i, j]] = hval;
                    h[[j, i]] = hval;
                    s[[i, j]] = sval;
                    s[[j, i]] = sval;
                }
            }

            cholesky_upper_in_place(&mut s).unwrap();
            let expected = reduce_generalized_to_standard(&h, &s).unwrap();
            dsygst_itype1_upper_in_place(&mut h, &s).unwrap();
            for col in 0..h.ncols() {
                for row in (col + 1)..h.nrows() {
                    h[[row, col]] = h[[col, row]];
                }
            }

            for i in 0..n {
                for j in 0..n {
                    assert!(
                        (h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10,
                        "dsygst n={n} mismatch at ({i},{j}): {} vs {}",
                        h[[i, j]],
                        expected[[i, j]]
                    );
                }
            }
        }
    }

    #[test]
    fn test_explicit_generalized_algorithms_match() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let (vals_vr, vecs_vr) = solve_generalized_eigenvalue_sygvr(&h, &s).unwrap();
        let (vals_vd, vecs_vd) = solve_generalized_eigenvalue_sygvd(&h, &s).unwrap();

        assert_eq!(vals_vr.len(), vals_vd.len());
        for i in 0..vals_vr.len() {
            assert!((vals_vr[i] - vals_vd[i]).abs() < 1e-12);
        }
        for i in 0..vecs_vr.nrows() {
            for j in 0..vecs_vr.ncols() {
                assert!((vecs_vr[[i, j]].abs() - vecs_vd[[i, j]].abs()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_standard_eigensolver_has_small_residual_on_reduced_generalized_case() {
        let n = 12usize;
        let mut h = Array2::zeros((n, n));
        let mut s = Array2::zeros((n, n));

        for i in 0..n {
            for j in i..n {
                let hval = if i == j {
                    5.0 + 0.23 * i as Real
                } else {
                    (((i + 1) * (j + 2)) as Real).sin() * 0.07
                        + (((i + j + 4) as Real) * 0.13).cos() * 0.03
                };
                h[[i, j]] = hval;
                h[[j, i]] = hval;

                let sval = if i == j {
                    1.5 + 0.04 * i as Real
                } else {
                    (((i + 3) * (j + 1)) as Real).cos() * 0.01
                };
                s[[i, j]] = sval;
                s[[j, i]] = sval;
            }
        }

        let mut u = s.clone();
        cholesky_upper_in_place(&mut u).unwrap();
        let reduced = reduce_generalized_to_standard(&h, &u).unwrap();
        let (evals, vecs) = eigenvalues_eigenvectors(&reduced).unwrap();
        let lambda = Array2::from_diag(&evals);
        let residual = reduced.dot(&vecs) - vecs.dot(&lambda);
        let residual_norm = residual.iter().map(|v| v * v).sum::<Real>().sqrt();
        let reduced_norm = reduced.iter().map(|v| v * v).sum::<Real>().sqrt();
        let rel_residual = residual_norm / reduced_norm.max(1.0);

        assert!(
            rel_residual < 1.0e-8,
            "standard eigensolver residual too large: {rel_residual:.3e}"
        );
    }

    #[test]
    fn test_dsyevr_full_spectrum_vectors_matches_symmetric_reference() {
        let n = 6usize;
        let mut a = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    2.0 + 0.31 * i as Real
                } else {
                    (((i + 2) * (j + 5)) as Real).sin() * 0.12
                        + (((i + j + 3) as Real) * 0.19).cos() * 0.04
                };
                a[[i, j]] = value;
                a[[j, i]] = value;
            }
        }

        let (expected_values, expected_vectors) = symmetric_eigenpairs_upper_pure_rust(&a).unwrap();
        let mut work = a.clone();
        let (m, actual_values, actual_vectors) = dsyevr::dsyevr('V', 'A', 'U', &mut work).unwrap();

        assert_eq!(m, n);
        for i in 0..n {
            assert!(
                (actual_values[i] - expected_values[i]).abs() < 1.0e-10,
                "eigenvalue {i} mismatch: {} vs {}",
                actual_values[i],
                expected_values[i]
            );
        }

        let lambda = Array2::from_diag(&actual_values);
        let residual = a.dot(&actual_vectors) - actual_vectors.dot(&lambda);
        let residual_norm = residual.iter().map(|v| v * v).sum::<Real>().sqrt();
        let a_norm = a.iter().map(|v| v * v).sum::<Real>().sqrt();
        assert!(
            residual_norm / a_norm.max(1.0) < 1.0e-10,
            "DSYEVR residual too large"
        );

        let ortho = actual_vectors.t().dot(&actual_vectors) - Array2::<Real>::eye(n);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(ortho_max < 1.0e-10, "DSYEVR vectors not orthonormal");

        for j in 0..n {
            let dot = actual_vectors.column(j).dot(&expected_vectors.column(j));
            assert!(
                dot.abs() > 1.0 - 1.0e-8,
                "eigenvector {j} differs from reference beyond sign"
            );
        }
    }

    #[test]
    fn test_complex_hermitian_eigenvalues_eigenvectors_residual_and_orthonormality() {
        let a = array![
            [
                Complex64::new(2.0, 0.0),
                Complex64::new(0.12, -0.31),
                Complex64::new(-0.04, 0.08)
            ],
            [
                Complex64::new(0.12, 0.31),
                Complex64::new(1.7, 0.0),
                Complex64::new(0.22, -0.17)
            ],
            [
                Complex64::new(-0.04, -0.08),
                Complex64::new(0.22, 0.17),
                Complex64::new(2.4, 0.0)
            ],
        ];

        let (evals, vecs) = complex_hermitian_eigenvalues_eigenvectors(&a).unwrap();

        for i in 1..evals.len() {
            assert!(
                evals[i - 1] <= evals[i],
                "complex Hermitian eigenvalues should be sorted ascending"
            );
        }

        let lambda = Array2::from_diag(&evals.mapv(|value| Complex64::new(value, 0.0)));
        let residual = a.dot(&vecs) - vecs.dot(&lambda);
        let residual_norm = residual.iter().map(|z| z.norm_sqr()).sum::<Real>().sqrt();
        let a_norm = a.iter().map(|z| z.norm_sqr()).sum::<Real>().sqrt();
        assert!(
            residual_norm / a_norm.max(1.0) < 1.0e-10,
            "complex Hermitian residual too large"
        );

        let vecs_h = vecs.t().mapv(|z| z.conj());
        let ortho = vecs_h.dot(&vecs) - Array2::<Complex64>::eye(vecs.ncols());
        let ortho_max = ortho.iter().map(|z| z.norm()).fold(0.0_f64, Real::max);
        assert!(
            ortho_max < 1.0e-10,
            "complex Hermitian eigenvectors are not orthonormal"
        );
    }

    #[test]
    fn test_generalized_sygvr_residual_stays_small_on_dense_spd_case() {
        let n = 12usize;
        let mut h = Array2::zeros((n, n));
        let mut s = Array2::zeros((n, n));

        for i in 0..n {
            for j in i..n {
                let hval = if i == j {
                    5.0 + 0.23 * i as Real
                } else {
                    (((i + 1) * (j + 2)) as Real).sin() * 0.07
                        + (((i + j + 4) as Real) * 0.13).cos() * 0.03
                };
                h[[i, j]] = hval;
                h[[j, i]] = hval;

                let sval = if i == j {
                    1.5 + 0.04 * i as Real
                } else {
                    (((i + 3) * (j + 1)) as Real).cos() * 0.01
                };
                s[[i, j]] = sval;
                s[[j, i]] = sval;
            }
        }

        let (evals, vecs) = solve_generalized_eigenvalue_sygvr(&h, &s).unwrap();
        let lambda = Array2::from_diag(&evals);
        let residual = h.dot(&vecs) - s.dot(&vecs.dot(&lambda));
        let residual_norm = residual.iter().map(|v| v * v).sum::<Real>().sqrt();
        let h_norm = h.iter().map(|v| v * v).sum::<Real>().sqrt();
        let rel_residual = residual_norm / h_norm.max(1.0);

        assert!(
            rel_residual < 1.0e-8,
            "generalized sygvr residual too large: {rel_residual:.3e}"
        );
    }

    #[cfg(feature = "force-portable-math")]
    #[test]
    fn forced_portable_hermitian_eigensolver_is_faer() {
        assert_eq!(hermitian_eigensolver_name(), "faer");
    }

    #[test]
    fn test_faer_eigenvalues_eigenvectors_matches_symmetric_reference() {
        let mut matrix = Array2::<Real>::zeros((9, 9));
        for row in 0..matrix.nrows() {
            matrix[[row, row]] = 1.5 + 0.35 * row as Real;
            for col in (row + 1)..matrix.ncols() {
                matrix[[row, col]] = (((row + 1) * (col + 3)) as Real * 0.29).sin() * 0.12;
                matrix[[col, row]] = -999.0;
            }
        }
        let symmetric = symmetric_from_upper(&matrix);
        let (ref_values, _) = eigenvalues_eigenvectors(&matrix).unwrap();
        let (values, vectors) = faer_eigenvalues_eigenvectors(&matrix).unwrap();

        for i in 0..values.len() {
            assert!(
                (values[i] - ref_values[i]).abs() < 1.0e-12,
                "eigenvalue {i} differed: {} vs {}",
                values[i],
                ref_values[i]
            );
        }
        let lambda = Array2::from_diag(&values);
        let residual = symmetric.dot(&vectors) - vectors.dot(&lambda);
        let max_residual = residual.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(max_residual < 1.0e-12, "max residual {max_residual:.3e}");
    }
}
