//! Lightweight BLAS-style operations.
//!
//! Reference: tblite/src/tblite/blas.f90 (BLAS entry points)

use crate::error::Result;
use algebra::blas as algebra_blas;
use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Compute matrix-vector product `y = A x`.
pub fn gemv(matrix: &Array2<Real>, vector: &Array1<Real>) -> Result<Array1<Real>> {
    algebra_blas::gemv(matrix, vector).map_err(map_error)
}

/// Compute matrix-matrix product `C = A B`.
pub fn gemm(a: &Array2<Real>, b: &Array2<Real>) -> Result<Array2<Real>> {
    algebra_blas::gemm(a, b).map_err(map_error)
}

/// Compute dot product of two vectors.
pub fn dot(a: &Array1<Real>, b: &Array1<Real>) -> Result<Real> {
    algebra_blas::dot(a, b).map_err(map_error)
}

/// Symmetric matrix-vector multiply `y = alpha * A * x + beta * y`.
pub fn symv(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &Array1<Real>,
    uplo: &str,
    alpha: Option<Real>,
    beta: Option<Real>,
) -> Result<Array1<Real>> {
    algebra_blas::symv(matrix, x, y, uplo, alpha, beta).map_err(map_error)
}

/// Solve triangular system using dense fallback.
pub fn trsm(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    side: &str,
    uplo: &str,
    transa: &str,
    diag: &str,
    alpha: Real,
) -> Result<Array2<Real>> {
    algebra_blas::trsm(matrix, rhs, side, uplo, transa, diag, alpha).map_err(map_error)
}

fn map_error(error: algebra::Error) -> crate::error::Error {
    crate::error::Error::Numerical(error.to_string())
}
