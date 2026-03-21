//! LAPACK-oriented matrix operations.

#[cfg(all(target_os = "macos", feature = "accelerate-eigensolver"))]
pub(crate) mod accelerate;
#[path = "lapack_cubecl.rs"]
mod cubecl_backend;
mod dlae2;
mod dlaebz;
mod dlaev2;
mod dlaneg;
mod dlanst;
mod dlar1v;
mod dlarfb;
mod dlarft;
mod dlarnv;
mod dlarra;
mod dlarrb;
mod dlarrc;
mod dlarrd;
mod dlarre;
mod dlarrf;
mod dlarrj;
mod dlarrk;
mod dlarrr;
mod dlarrv;
mod dlaruv;
mod dlaset;
mod dlasq2;
mod dlasq3;
mod dlasq4;
mod dlasq5;
mod dlasq6;
mod dlasrt;
mod dlatrd;
mod dorm2r;
mod dormqr;
mod dormtr;
mod dstemr;
mod dsytd2;
mod dsytrd;
mod fortran;
mod support;
mod syevr;
mod sygvd;
mod sygvr;

use crate::{Error, Real, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayViewMut2, Data};
use std::cell::RefCell;
use std::cmp::Ordering;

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

enum GeneralizedEigenBackend {
    Sygvr(sygvr::SygvrSolver),
    Sygvd(sygvd::SygvdSolver),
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

fn symmetric_upper_to_matrix(matrix: &Array2<Real>) -> DMatrix<Real> {
    let n = matrix.nrows();
    let mut dense = DMatrix::zeros(n, n);
    for col in 0..n {
        for row in 0..=col {
            let value = matrix[[row, col]];
            dense[(row, col)] = value;
            dense[(col, row)] = value;
        }
    }
    dense
}

fn to_array1(values: DVector<Real>) -> Array1<Real> {
    Array1::from_iter(values.iter().copied())
}

/// LU factorization using a simple Doolittle variant.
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

    for k in 0..n {
        // Partial pivoting.
        let mut pivot = k;
        let mut max_abs = factors[[k, k]].abs();
        for i in (k + 1)..n {
            let value = factors[[i, k]].abs();
            if value > max_abs {
                max_abs = value;
                pivot = i;
            }
        }
        if max_abs == 0.0 {
            return Err(Error::Numerical(
                "getrf: matrix is singular and cannot be factorized".to_string(),
            ));
        }

        if pivot != k {
            for j in 0..n {
                factors.swap((k, j), (pivot, j));
            }
            ipiv[k] = pivot + 1;
        }

        for i in (k + 1)..n {
            factors[[i, k]] /= factors[[k, k]];
            let lik = factors[[i, k]];
            for j in (k + 1)..n {
                factors[[i, j]] -= lik * factors[[k, j]];
            }
        }
    }

    Ok((factors, ipiv))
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

    let matrix = to_matrix(matrix);
    let inverse = matrix.try_inverse().ok_or_else(|| {
        Error::Numerical("getri: matrix is singular or ill-conditioned".to_string())
    })?;
    Ok(to_array2(inverse))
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

    let matrix = match trans.trim().to_ascii_lowercase().as_str() {
        "n" => to_matrix(matrix),
        "t" => to_matrix(matrix).transpose(),
        _ => {
            return Err(Error::InvalidInput(
                "getrs: trans must be 'N' or 'T'".to_string(),
            ))
        }
    };

    let rhs = to_matrix(rhs);
    let solution = matrix
        .lu()
        .solve(&rhs)
        .ok_or_else(|| Error::Numerical("getrs: solve failed".to_string()))?;

    Ok(to_array2(solution))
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

    let dense = symmetric_upper_to_matrix(matrix);
    let solved = nalgebra::SymmetricEigen::new(dense);
    let n = matrix.nrows();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&lhs, &rhs| {
        solved.eigenvalues[lhs]
            .partial_cmp(&solved.eigenvalues[rhs])
            .unwrap_or(Ordering::Equal)
    });

    let mut eigenvalues = Array1::zeros(n);
    let mut eigenvectors = Array2::zeros((n, n));
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues[new_col] = solved.eigenvalues[old_col];
        for row in 0..n {
            eigenvectors[[row, new_col]] = solved.eigenvectors[(row, old_col)];
        }
    }

    Ok((eigenvalues, eigenvectors))
}

pub(crate) fn symmetric_eigenpairs_upper(
    matrix: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    #[cfg(all(target_os = "macos", feature = "accelerate-eigensolver"))]
    {
        return accelerate::symmetric_eigenpairs_upper_accelerate(matrix);
    }

    #[allow(unreachable_code)]
    symmetric_eigenpairs_upper_pure_rust(matrix)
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
    solve_right_upper_triangular_in_place(hamiltonian.view_mut(), overlap_cholesky_upper, false)?;
    solve_left_triangular_in_place(overlap_cholesky_upper, hamiltonian.view_mut(), true, true)?;
    for col in 0..hamiltonian.ncols() {
        for row in (col + 1)..hamiltonian.nrows() {
            hamiltonian[[row, col]] = hamiltonian[[col, row]];
        }
    }
    Ok(())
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
mod tests {
    use super::*;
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

    fn count_allocations<F, R>(f: F) -> (usize, R)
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
        let x = getrs(&a, &b, &Array1::from(pivots.clone()), "N").unwrap();
        assert!((x[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 2.0).abs() < 1e-12);

        let inv = getri(&a, &Array1::from(pivots)).unwrap();
        let identity = a.dot(&inv);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-9);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-9);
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

        for i in 0..h.nrows() {
            for j in 0..h.ncols() {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1e-12);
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
}
