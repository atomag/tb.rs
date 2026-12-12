//! LAPACK-oriented matrix operations.

mod daxpy;
mod dcopy;
mod ddot;
mod dense_factor;
mod dgemm;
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
mod dlartg;
mod dlascl;
mod dlasrt;
mod dlassq;
mod dlatrd;
mod dnrm2;
mod dorm2l;
mod dorm2r;
mod dormql;
mod dormqr;
mod dormtr;
mod dscal;
mod dstedc;
mod dstemr;
mod dsteqr;
mod dsterf;
mod dsyevr;
mod dsygst;
mod dsymv;
mod dsyr2;
mod dsytd2;
mod dsytrd;
mod dtrmm;
mod idamax;
mod iladlc;
mod iladlr;
mod ilaenv;
mod occupied_update;
mod partial_eigen;
mod scratch;
mod standard_eigen;
pub(crate) mod tridiag_lower;
mod support;
mod sygvd;
mod sygvr;
mod trsm_blocked;
mod vector_view;
mod zgeev;
mod zheevd;

pub use occupied_update::{
    OccupiedSubspace, OccupiedUpdateOptions, OccupiedUpdateRejection, OccupiedUpdateStats,
};

use crate::{Error, Real, Result};
use dsygst::{
    dsygst_itype1_upper_in_place, dsygst_itype1_upper_in_place_with_scratch, DsygstScratch,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayViewMut2, Data};
use num_complex::Complex64;
use std::cell::RefCell;

/// Work (flop-scale units) each additional `TB_THREADS` worker must receive
/// before a faer factorization or triangular solve takes it.
const FAER_MIN_WORK_PER_THREAD: usize = 16_000_000;

/// faer parallelism for one kernel: the `TB_THREADS` workers its work pays
/// for, serial inside a parallel region, never faer's global default.
pub(crate) fn faer_par(work_items: usize, total_work: usize) -> faer::Par {
    let threads =
        crate::parallel::thread_count(work_items, total_work, FAER_MIN_WORK_PER_THREAD);
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 {
        return faer::Par::rayon(threads);
    }
    let _ = threads;
    faer::Par::Seq
}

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
    let par = faer_par(n, n.saturating_mul(n).saturating_mul(n) / 3);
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
    let work = n.saturating_mul(n).saturating_mul(m);
    faer::linalg::triangular_solve::solve_lower_triangular_in_place::<Real, _, _, _>(
        l,
        b,
        faer_par(n, work),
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

pub(crate) use dense_factor::cholesky_upper_in_place;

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
    use ndarray::{array, s, ArrayView2};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct CountingAllocator;

    thread_local! {
        static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
        static TRACK_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
        pub(super) static LAST_SECULAR_MERGE: Cell<Option<(usize, usize, usize)>> = const { Cell::new(None) };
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

    /// Uniform entries in `[-0.5, 0.5)` from a xorshift stream.
    fn uniform(rows: usize, cols: usize, seed: u64) -> Array2<Real> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        Array2::from_shape_fn((rows, cols), |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Real / (1u64 << 53) as Real - 0.5
        })
    }

    /// Symmetric matrix with a spread diagonal, so its spectrum is not clustered.
    fn spread_symmetric(n: usize, seed: u64) -> Array2<Real> {
        let raw = uniform(n, n, seed);
        let mut a = &raw + &raw.t();
        for i in 0..n {
            a[[i, i]] += 2.0 * i as Real / n.max(1) as Real;
        }
        a
    }

    /// Banded, well-conditioned SPD overlap.
    fn spd_overlap(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0
            } else {
                0.35 * (-(0.45 * i.abs_diff(j) as Real)).exp()
            }
        })
    }

    /// Orthonormal DCT-II basis, columns as vectors.
    fn orthonormal_basis(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            let factor = if j == 0 {
                (1.0 / n as Real).sqrt()
            } else {
                (2.0 / n as Real).sqrt()
            };
            factor * (std::f64::consts::PI * (i as Real + 0.5) * j as Real / n as Real).cos()
        })
    }

    fn block_diagonal(block: &Array2<Real>, copies: usize) -> Array2<Real> {
        let m = block.nrows();
        let mut out = Array2::zeros((m * copies, m * copies));
        for c in 0..copies {
            out.slice_mut(s![c * m..(c + 1) * m, c * m..(c + 1) * m])
                .assign(block);
        }
        out
    }

    /// Copy of `a` whose strict lower triangle holds garbage the solvers must ignore.
    fn dirty_lower(a: &Array2<Real>) -> Array2<Real> {
        let mut out = a.clone();
        for i in 0..a.nrows() {
            for j in 0..i {
                out[[i, j]] = 1.0e4 + i as Real - 0.5 * j as Real;
            }
        }
        out
    }

    fn max_abs(a: ArrayView2<'_, Real>) -> Real {
        a.iter().fold(0.0, |m, v| m.max(v.abs()))
    }

    fn identity_error(a: &Array2<Real>) -> Real {
        max_abs((a - &Array2::<Real>::eye(a.nrows())).view())
    }

    /// Water g-xTB cycle-4 Fock/overlap. Its standard-form tridiagonal has a
    /// numerically deflated block whose fourth eigenvector is occupied.
    fn water_pencil() -> (Array2<Real>, Array2<Real>) {
        let h = array![
            [
                -1.02491710741178643e0,
                7.09269962363531198e-16,
                -5.11239005372017552e-2,
                -2.44267199219299599e-16,
                -5.95525981749701838e-1,
                -5.95525981749701394e-1
            ],
            [
                7.09269962363531198e-16,
                -4.18242335640915286e-1,
                -2.61106810377127084e-16,
                -3.23442246751307000e-15,
                -3.05964088613193574e-1,
                3.05964088613194019e-1
            ],
            [
                -5.11239005372017552e-2,
                -2.61106810377127084e-16,
                -4.21087278931590925e-1,
                4.11201245195291420e-15,
                -2.64891512532193341e-1,
                -2.64891512532193341e-1
            ],
            [
                -2.44267199219299599e-16,
                -3.23442246751307000e-15,
                4.11201245195291420e-15,
                -4.15084535132855148e-1,
                -2.91921440834590043e-16,
                2.40433336666369537e-15
            ],
            [
                -5.95525981749701838e-1,
                -3.05964088613193574e-1,
                -2.64891512532193341e-1,
                -2.91921440834590043e-16,
                -4.79837230036898266e-1,
                -2.61883439802687024e-1
            ],
            [
                -5.95525981749701394e-1,
                3.05964088613194019e-1,
                -2.64891512532193341e-1,
                2.40433336666369537e-15,
                -2.61883439802687024e-1,
                -4.79837230036899154e-1
            ],
        ];
        let s = array![
            [
                1.00000000000000022e0,
                0.0,
                0.0,
                0.0,
                4.78657946399821732e-1,
                4.78657946399821732e-1
            ],
            [
                0.0,
                9.99999999999999889e-1,
                0.0,
                0.0,
                3.64989066019446418e-1,
                -3.64989066019446418e-1
            ],
            [
                0.0,
                0.0,
                9.99999999999999889e-1,
                0.0,
                2.82606701152412543e-1,
                2.82606701152412543e-1
            ],
            [0.0, 0.0, 0.0, 9.99999999999999889e-1, 0.0, 0.0],
            [
                4.78657946399821732e-1,
                3.64989066019446418e-1,
                2.82606701152412543e-1,
                0.0,
                9.99999999999999889e-1,
                2.07113370728639806e-1
            ],
            [
                4.78657946399821732e-1,
                -3.64989066019446418e-1,
                2.82606701152412543e-1,
                0.0,
                2.07113370728639806e-1,
                9.99999999999999889e-1
            ],
        ];
        (h, s)
    }

    struct Pencil {
        label: &'static str,
        h: Array2<Real>,
        s: Array2<Real>,
        /// Bound on the normalized residual, on `|CᵀSC - I|`, and on the
        /// relative SYGVR/SYGVD eigenvalue disagreement.
        tolerance: Real,
    }

    /// Pencils covering n = 1, clustered and fully degenerate spectra, split
    /// (block-diagonal) problems, an ill-conditioned overlap, and orders that
    /// cross the DSYGST/DSYTRD/DSTEDC blocking, the congruence panel (128),
    /// and the parallel kernel thresholds.
    fn generalized_pencils() -> Vec<Pencil> {
        let mut pencils = vec![
            Pencil {
                label: "n=1",
                h: array![[-0.3]],
                s: array![[2.0]],
                tolerance: 1.0e-12,
            },
            Pencil {
                label: "2x2",
                h: array![[1.0, 0.5], [0.5, 2.0]],
                s: array![[1.0, 0.2], [0.2, 1.0]],
                tolerance: 1.0e-12,
            },
            Pencil {
                label: "clustered 3x3",
                h: array![
                    [1.0000000000, 1.0e-6, 0.0],
                    [1.0e-6, 1.0000000001, 0.0],
                    [0.0, 0.0, 2.0],
                ],
                s: array![[1.0, 1.0e-8, 0.0], [1.0e-8, 1.0, 0.0], [0.0, 0.0, 1.0]],
                tolerance: 1.0e-12,
            },
            Pencil {
                label: "water",
                h: water_pencil().0,
                s: water_pencil().1,
                tolerance: 1.0e-12,
            },
            Pencil {
                label: "degenerate n=30",
                h: 0.7 * &spd_overlap(30),
                s: spd_overlap(30),
                tolerance: 1.0e-12,
            },
            Pencil {
                label: "split n=60",
                h: block_diagonal(&spread_symmetric(30, 3), 2),
                s: block_diagonal(&spd_overlap(30), 2),
                tolerance: 1.0e-12,
            },
        ];
        {
            let n = 60;
            let q = orthonormal_basis(n);
            let decay = Array1::from_shape_fn(n, |j| 10f64.powf(-8.0 * j as Real / (n - 1) as Real));
            let s = q.dot(&Array2::from_diag(&decay)).dot(&q.t());
            let s = (&s + &s.t()) * 0.5;
            pencils.push(Pencil {
                label: "overlap condition 1e8",
                h: spread_symmetric(n, 9),
                s,
                tolerance: 1.0e-8,
            });
        }
        for n in [40, 128, 169, 400] {
            pencils.push(Pencil {
                label: "dense",
                h: spread_symmetric(n, n as u64),
                s: spd_overlap(n),
                tolerance: 1.0e-12,
            });
        }
        pencils
    }

    /// `max|HC - SCΛ| / (max(|H|, |S| |Λ|) |C|)` and `max|CᵀSC - I|`.
    fn generalized_errors(
        h: &Array2<Real>,
        s: &Array2<Real>,
        values: &Array1<Real>,
        vectors: ArrayView2<'_, Real>,
    ) -> (Real, Real) {
        let m = vectors.ncols();
        let lambda = Array2::from_diag(&values.slice(s![..m]).to_owned());
        let residual = h.dot(&vectors) - s.dot(&vectors).dot(&lambda);
        let lambda_max = values.slice(s![..m]).iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let scale = max_abs(h.view()).max(max_abs(s.view()) * lambda_max) * max_abs(vectors).max(1.0);
        let metric = vectors.t().dot(&s.dot(&vectors));
        (max_abs(residual.view()) / scale.max(Real::MIN_POSITIVE), identity_error(&metric))
    }

    fn projector(vectors: ArrayView2<'_, Real>) -> Array2<Real> {
        vectors.dot(&vectors.t())
    }

    #[test]
    fn lu_factor_solve_and_inverse_match_dense_algebra() {
        // A 2x2 with known pivots, a 3x3 with a zero leading pivot, the empty
        // matrix, and an order past the DGETRF block size (64).
        let large = {
            let n = 150;
            let mut a = uniform(n, n, 11);
            for i in 0..n {
                a[[i, i]] += 4.0;
            }
            a
        };
        let cases = [
            (array![[4.0, 3.0], [6.0, 3.0]], 1.0e-12),
            (
                array![[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]],
                1.0e-12,
            ),
            (Array2::zeros((0, 0)), 1.0e-12),
            (large, 1.0e-10),
        ];
        for (a, tolerance) in &cases {
            let n = a.nrows();
            let (factors, pivots) = getrf(a).unwrap();
            assert_eq!(factors.dim(), (n, n));
            if n == 2 {
                assert_eq!(pivots, vec![2, 2]);
            }
            let pivots = Array1::from(pivots);
            let expected = Array2::from_shape_fn((n, 3), |(i, j)| 1.0 + 0.5 * i as Real - j as Real);
            for (trans, op) in [("N", a.to_owned()), ("T", a.t().to_owned()), ("C", a.t().to_owned())] {
                let solved = getrs(&factors, &op.dot(&expected), &pivots, trans).unwrap();
                let error = max_abs((&solved - &expected).view());
                assert!(error < *tolerance, "n={n} trans={trans}: |X - X*| = {error:e}");
            }
            let inverse = getri(&factors, &pivots).unwrap();
            let error = identity_error(&a.dot(&inverse));
            assert!(error < *tolerance, "n={n}: |A getri(LU(A)) - I| = {error:e}");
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
    fn dense_linear_solves_and_inverse() {
        let diagonal = array![[2.0, 0.0], [0.0, 2.0]];
        let x = solve_linear_matrix(&diagonal, &array![[2.0, 4.0], [6.0, 8.0]]).unwrap();
        assert!(max_abs((&x - &array![[1.0, 2.0], [3.0, 4.0]]).view()) < 1e-12);

        let n = 40;
        let mut a = uniform(n, n, 21);
        for i in 0..n {
            a[[i, i]] += 4.0;
        }
        let expected = Array2::from_shape_fn((n, 2), |(i, j)| (i as Real * 0.3 - 1.0) * (j + 1) as Real);
        let x = solve_linear_matrix(&a, &a.dot(&expected)).unwrap();
        assert!(max_abs((&x - &expected).view()) < 1e-11);
        let column = expected.column(0).to_owned();
        let x = solve_linear(&a, &a.dot(&column)).unwrap();
        assert!((&x - &column).iter().all(|v| v.abs() < 1e-11));
        assert!(identity_error(&a.dot(&invert(&a).unwrap())) < 1e-11);

        let singular = Array2::<Real>::zeros((3, 3));
        assert!(invert(&singular).is_err());
        assert!(solve_linear(&singular, &Array1::ones(3)).is_err());
        assert!(solve_linear_matrix(&Array2::zeros((2, 3)), &Array2::zeros((2, 1))).is_err());
    }

    #[test]
    fn symmetric_eigensolver_uses_upper_triangle_and_diagonalizes() {
        // Distinct, repeated (degenerate) and empty spectra, small and larger orders.
        let q = orthonormal_basis(6);
        let degenerate = q
            .dot(&Array2::from_diag(&array![1.0, 1.0, 1.0, 2.0, 2.0, 3.0]))
            .dot(&q.t());
        let degenerate = (&degenerate + &degenerate.t()) * 0.5;
        let cases = [
            Array2::zeros((0, 0)),
            array![[-0.7]],
            array![[2.0, 0.0], [0.0, 5.0]],
            array![[3.0, 0.25], [0.25, 4.0]],
            degenerate,
            spread_symmetric(12, 5),
            spread_symmetric(70, 6),
        ];
        for clean in &cases {
            let n = clean.nrows();
            let (values, vectors) = eigenvalues_eigenvectors(clean).unwrap();
            let (dirty_values, dirty_vectors) = eigenvalues_eigenvectors(&dirty_lower(clean)).unwrap();
            assert_eq!((values.len(), vectors.dim()), (n, (n, n)));
            for i in 0..n {
                assert!((dirty_values[i] - values[i]).abs() < 1e-12);
            }
            assert!(max_abs((&dirty_vectors - &vectors).view()) < 1e-10);
            assert!((&eigenvalues(clean).unwrap() - &values).iter().all(|v| v.abs() < 1e-12));
            assert!(values.iter().zip(values.iter().skip(1)).all(|(a, b)| a <= b));

            let residual = clean.dot(&vectors) - vectors.dot(&Array2::from_diag(&values));
            let error = max_abs(residual.view()) / max_abs(clean.view()).max(1.0);
            assert!(error < 1e-12, "n={n}: residual {error:e}");
            let error = identity_error(&vectors.t().dot(&vectors));
            assert!(error < 1e-12, "n={n}: orthonormality {error:e}");
        }
        let expected = [2.0, 5.0];
        let (values, _) = eigenvalues_eigenvectors(&cases[2]).unwrap();
        assert!((0..2).all(|i| (values[i] - expected[i]).abs() < 1e-12));
        assert!(eigenvalues_eigenvectors(&Array2::zeros((2, 3))).is_err());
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

    /// Both generalized algorithms, through every allocating entry point, on
    /// inputs whose strict lower triangles are garbage.
    #[test]
    fn generalized_eigensolvers_satisfy_the_pencil_for_every_algorithm() {
        use GeneralizedEigenAlgorithm::{Sygvd, Sygvr};
        for pencil in generalized_pencils() {
            let (h, s) = (&pencil.h, &pencil.s);
            let n = h.nrows();
            let (h_dirty, s_dirty) = (dirty_lower(h), dirty_lower(s));
            let mut solutions = Vec::new();
            for algorithm in [Sygvr, Sygvd] {
                let (values, vectors) =
                    solve_generalized_eigenvalue_with_algorithm(&h_dirty, &s_dirty, algorithm).unwrap();
                assert_eq!((values.len(), vectors.dim()), (n, (n, n)));
                assert!(values.iter().zip(values.iter().skip(1)).all(|(a, b)| a <= b));
                let (residual, metric) = generalized_errors(h, s, &values, vectors.view());
                assert!(
                    residual < pencil.tolerance && metric < pencil.tolerance,
                    "{} n={n} {algorithm:?}: residual {residual:e}, |CᵀSC - I| {metric:e}",
                    pencil.label
                );

                let mut solver = GeneralizedEigenSolver::new(n, algorithm).unwrap();
                let mut into_values = Array1::zeros(n);
                let mut into_vectors = Array2::zeros((n, n));
                solver
                    .solve_into(&h_dirty, &s_dirty, &mut into_values, &mut into_vectors)
                    .unwrap();
                assert!((&into_values - &values).iter().all(|v| v.abs() < 1e-12));
                assert!(max_abs((&into_vectors - &vectors).view()) < 1e-10);
                solutions.push(values);
            }
            let scale = solutions[0].iter().fold(1.0_f64, |a, v| a.max(v.abs()));
            let agreement = (&solutions[0] - &solutions[1]).iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            assert!(
                agreement < pencil.tolerance * scale,
                "{} n={n}: SYGVR and SYGVD eigenvalues differ by {agreement:e}",
                pencil.label
            );
        }

        let (h, s) = (array![[1.0, 0.5], [0.5, 2.0]], array![[1.0, 0.2], [0.2, 1.0]]);
        let (reference, _) = solve_generalized_eigenvalue_sygvr(&h, &s).unwrap();
        for values in [
            solve_generalized_eigenvalue(&h, &s).unwrap().0,
            solve_generalized_eigenvalue_sygvd(&h, &s).unwrap().0,
            generalized_eigenvalues(&h, &s).unwrap(),
        ] {
            assert!((&values - &reference).iter().all(|v| v.abs() < 1e-12));
        }
        let indefinite = array![[1.0, 0.0], [0.0, -1.0]];
        for algorithm in [Sygvr, Sygvd] {
            assert!(solve_generalized_eigenvalue_with_algorithm(&h, &indefinite, algorithm).is_err());
        }
    }

    /// The central bond adds a rank-one update to two identical tridiagonal
    /// blocks. One eigenvalue of each repeated pair deflates at the merge.
    #[test]
    fn sygvd_prefix_merges_deflated_and_active_roots() {
        let m = 16;
        let n = 2 * m;
        let overlap = Array2::<Real>::eye(n);
        let mut h = Array2::<Real>::zeros((n, n));
        h.diag_mut().fill(3.5);
        for i in 1..n {
            let bond = if i == m { -0.5 } else { -1.0 };
            h[[i - 1, i]] = bond;
            h[[i, i - 1]] = bond;
        }
        h[[m - 1, m - 1]] += 0.5;
        h[[m, m]] += 0.5;

        // Reflection splits the spectrum into the original block and
        // the block with 1 added to its last diagonal entry. Their angles
        // alternate as j*pi/(m+1) and 2*j*pi/(2*m+1), starting at j=1.
        let mut solver = GeneralizedEigenSolver::new(n, GeneralizedEigenAlgorithm::Sygvd).unwrap();
        solver.prepare_overlap(&overlap).unwrap();
        let mut values = Array1::zeros(n);
        for (p, active) in [(1, 0), (5, 2), (n, m)] {
            let mut vectors = h.clone();
            LAST_SECULAR_MERGE.set(None);
            if p == n {
                solver.solve_values_into_prepared_in_place(&mut vectors, &mut values).unwrap();
            } else {
                solver.solve_values_up_to_prepared_in_place(&mut vectors, &mut values, p).unwrap();
            }
            assert_eq!(LAST_SECULAR_MERGE.take(), Some((n, m, active)), "prefix {p}");
            for (i, &actual) in values.iter().enumerate() {
                let j = i / 2 + 1;
                let angle = if i % 2 == 0 {
                    (j as Real) * std::f64::consts::PI / (m + 1) as Real
                } else {
                    (2 * j) as Real * std::f64::consts::PI / (2 * m + 1) as Real
                };
                let expected = 3.5 - 2.0 * angle.cos();
                assert!((actual - expected).abs() < 1e-12,
                    "prefix {p}, eigenvalue {i}, actual={actual:e} expected={expected:e}");
            }
            let (residual, metric) = generalized_errors(&h, &overlap, &values, vectors.slice(s![.., ..p]));
            assert!(residual < 1e-12 && metric < 1e-12,
                "prefix {p}, residual={residual:e} orthogonality error={metric:e}");
            assert!(vectors.slice(s![.., p..]).iter().all(|&x| x == 0.0), "prefix {p}");
        }
    }

    /// The prepared-overlap entry points agree with the allocating solve:
    /// all values, the occupied projector of the leading vectors, zeroed
    /// unrequested columns, and the SYGVD-only selected/workspace/standard
    /// variants. Cases include a split pencil whose index range crosses the
    /// block boundary and the water pencil with a deflated occupied block.
    #[test]
    fn prepared_generalized_solves_match_the_allocating_solve() {
        use GeneralizedEigenAlgorithm::{Sygvd, Sygvr};
        let (water_h, water_s) = water_pencil();
        let small_h = array![
            [1.0, 0.5, 0.1, -0.2],
            [0.5, 2.0, 0.2, 0.1],
            [0.1, 0.2, 3.0, 0.3],
            [-0.2, 0.1, 0.3, 4.0],
        ];
        let small_s = array![
            [1.0, 0.2, 0.0, 0.0],
            [0.2, 1.0, 0.1, 0.0],
            [0.0, 0.1, 1.0, 0.1],
            [0.0, 0.0, 0.1, 1.0],
        ];
        // The repeated block gives a split tridiagonal whose eigenvalues are tied
        // across blocks, so DSYEVR's index range must assign each tie to its own block.
        let cases = [
            (small_h, small_s, 2),
            (water_h, water_s, 4),
            (
                block_diagonal(&spread_symmetric(30, 3), 2),
                block_diagonal(&spd_overlap(30), 2),
                20,
            ),
            (spread_symmetric(169, 4), spd_overlap(169), 84),
        ];
        for (h, s, iu) in &cases {
            let (n, iu) = (h.nrows(), *iu);
            let h_dirty = dirty_lower(h);
            for algorithm in [Sygvr, Sygvd] {
                let label = format!("n={n} iu={iu} {algorithm:?}");
                let mut solver = GeneralizedEigenSolver::new(n, algorithm).unwrap();
                let (values, vectors) = solver.solve(h, s).unwrap();
                let occupied = projector(vectors.slice(s![.., ..iu]));
                let vector_tail_tolerance = if algorithm == Sygvd { 1e-14 } else { 0.0 };
                let check = |what: &str, got_values: &Array1<Real>, got: ArrayView2<'_, Real>, count: usize| {
                    let value_error = (0..count)
                        .map(|i| (got_values[i] - values[i]).abs())
                        .fold(0.0_f64, Real::max);
                    assert!(value_error < 1e-12, "{label} {what}: eigenvalue error {value_error:e}");
                    let error = max_abs((&projector(got.slice(s![.., ..iu])) - &occupied).view());
                    assert!(error < 1e-10, "{label} {what}: occupied projector error {error:e}");
                };

                let mut fresh = GeneralizedEigenSolver::new(n, algorithm).unwrap();
                let (mut w, mut c) = (Array1::zeros(n), Array2::zeros((n, n)));
                assert!(fresh.solve_into_prepared_in_place(&mut h.clone(), &mut w, &mut c).is_err());

                solver.prepare_overlap(&dirty_lower(s)).unwrap();
                let mut work = h_dirty.clone();
                solver.solve_into_prepared_in_place(&mut work, &mut w, &mut c).unwrap();
                check("solve_into_prepared_in_place", &w, c.view(), n);

                let mut work = h_dirty.clone();
                solver.solve_values_into_prepared_in_place(&mut work, &mut w).unwrap();
                check("solve_values_into_prepared_in_place", &w, work.view(), n);

                let mut work = h_dirty.clone();
                w.fill(0.0);
                solver.solve_values_up_to_prepared_in_place(&mut work, &mut w, iu).unwrap();
                match algorithm {
                    Sygvd => check("solve_values_up_to_prepared_in_place", &w, work.view(), n),
                    Sygvr => {
                        check("solve_values_up_to_prepared_in_place", &w, work.view(), iu);
                        assert!(w.slice(s![iu..]).iter().all(|v| v.is_infinite()));
                    }
                }
                assert!(
                    work.slice(s![.., iu..]).iter().all(|v| v.abs() <= vector_tail_tolerance),
                    "{label}: unrequested vectors must be zero"
                );

                if algorithm == Sygvr {
                    assert!(solver.release_preparation_storage().is_err());
                    assert!(GeneralizedEigenExecutionWorkspace::new(n, Sygvr).is_err());
                    continue;
                }

                let x = solver.prepared_congruence_matrix().unwrap().clone();
                assert!(identity_error(&x.t().dot(&s.dot(&x))) < 1e-10, "{label}: XᵀSX != I");

                let grown = (iu + 1).min(n);
                let mut calls = 0usize;
                let mut selector = |seen: &[Real], initial: usize| {
                    calls += 1;
                    assert_eq!((seen.len(), initial), (n, iu));
                    assert!(seen.windows(2).all(|w| w[0] <= w[1]));
                    grown
                };
                let mut work = h_dirty.clone();
                let accepted = solver
                    .solve_values_up_to_selected_prepared_in_place(&mut work, &mut w, iu, &mut selector)
                    .unwrap();
                assert_eq!((calls, accepted), (1, grown));
                check("selected", &w, work.view(), n);
                assert!(work.slice(s![.., grown..]).iter().all(|v| v.abs() < 1e-14));

                let mut work = h_dirty.clone();
                solver.reduce_prepared_symmetric_in_place(&mut work).unwrap();
                solver.solve_standard_values_into_prepared_in_place(&mut work, &mut w).unwrap();
                check("standard", &w, work.view(), n);

                let mut work = h_dirty.clone();
                solver.reduce_prepared_symmetric_in_place(&mut work).unwrap();
                solver.solve_standard_values_up_to_prepared_in_place(&mut work, &mut w, iu).unwrap();
                check("standard up to", &w, work.view(), n);

                let mut detached = GeneralizedEigenSolver::new(n, Sygvd).unwrap();
                detached.prepare_overlap(s).unwrap();
                detached.release_preparation_storage().unwrap();
                let mut workspace = GeneralizedEigenExecutionWorkspace::new(n, Sygvd).unwrap();
                let mut work = h_dirty.clone();
                detached
                    .solve_values_up_to_prepared_in_place_with_workspace(&mut work, &mut w, iu, &mut workspace)
                    .unwrap();
                check("released storage + external workspace", &w, work.view(), n);
            }
        }
    }
}
