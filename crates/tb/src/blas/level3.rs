//! Reference: tblite/src/tblite/blas/level3.f90
//!
//! This module provides Level 3 BLAS operations (matrix-matrix operations).
//! These are thin wrappers around matrix-matrix operations using ndarray.

use mctc::env::Real;
use ndarray::Array2;

/// Matrix-matrix multiply: C = A * B
pub fn gemm(a: &Array2<Real>, b: &Array2<Real>) -> Array2<Real> {
    algebra::blas::gemm(a, b).expect("gemm failed")
}

/// Matrix-matrix multiply with alpha/beta: C = alpha * op(A) * op(B) + beta * C
pub fn gemm2(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    alpha: Real,
    beta: Real,
    transa: &str,
    transb: &str,
) {
    algebra::blas::gemm2(a, b, c, alpha, beta, transa, transb).expect("gemm2 failed")
}

/// Hermitian matrix-matrix multiply: C = alpha * A * B + beta * C (when side = 'L')
/// or C = alpha * B * A + beta * C (when side = 'R')
pub fn hemm(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    side: &str,
    uplo: &str,
    alpha: Real,
    beta: Real,
) {
    symm(a, b, c, side, uplo, alpha, beta);
}

/// Hermitian rank-k update: C = alpha * A * A^T + beta * C (when trans = 'N')
/// or C = alpha * A^T * A + beta * C (when trans = 'T')
pub fn herk(
    a: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) {
    algebra::blas::syrk(a, c, uplo, trans, alpha, beta).expect("herk failed")
}

/// Hermitian rank-2k update: C = alpha * A * B^T + alpha * B * A^T + beta * C
pub fn her2k(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) {
    algebra::blas::syr2k(a, b, c, uplo, trans, alpha, beta).expect("her2k failed")
}

/// Symmetric matrix-matrix multiply: C = alpha * A * B + beta * C (when side = 'L')
/// or C = alpha * B * A + beta * C (when side = 'R')
pub fn symm(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    side: &str,
    uplo: &str,
    alpha: Real,
    beta: Real,
) {
    let side = side.to_ascii_lowercase();
    let uplo = uplo.to_ascii_lowercase();
    let is_left = side == "l";
    let upper = uplo == "u" || uplo == "upper";

    if is_left {
        // C = alpha * A * B + beta * C
        let m = a.nrows();
        let n = b.ncols();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..m {
                    sum += symmetric_entry(a, i, k, upper) * b[[k, j]];
                }
                c[[i, j]] = alpha * sum + beta * c[[i, j]];
            }
        }
    } else {
        // C = alpha * B * A + beta * C
        let m = b.nrows();
        let n = a.nrows();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += b[[i, k]] * symmetric_entry(a, k, j, upper);
                }
                c[[i, j]] = alpha * sum + beta * c[[i, j]];
            }
        }
    }
}

fn symmetric_entry(matrix: &Array2<Real>, row: usize, col: usize, upper: bool) -> Real {
    if (upper && row <= col) || (!upper && row >= col) {
        matrix[[row, col]]
    } else {
        matrix[[col, row]]
    }
}

/// Symmetric rank-k update: C = alpha * A * A^T + beta * C (when trans = 'N')
/// or C = alpha * A^T * A + beta * C (when trans = 'T')
pub fn syrk(
    a: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) {
    algebra::blas::syrk(a, c, uplo, trans, alpha, beta).expect("syrk failed")
}

/// Symmetric rank-2k update: C = alpha * A * B^T + alpha * B * A^T + beta * C
pub fn syr2k(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) {
    algebra::blas::syr2k(a, b, c, uplo, trans, alpha, beta).expect("syr2k failed")
}

/// Triangular matrix-matrix multiply: B = alpha * op(A) * B (when side = 'L')
/// or B = alpha * B * op(A) (when side = 'R')
pub fn trmm(
    a: &Array2<Real>,
    b: &Array2<Real>,
    side: &str,
    uplo: &str,
    transa: &str,
    diag: &str,
    alpha: Real,
) -> Array2<Real> {
    algebra::blas::trmm(a, b, side, uplo, transa, diag, alpha).expect("trmm failed")
}

/// Solve triangular systems with multiple right-hand sides: op(A) * X = alpha * B
/// or X * op(A) = alpha * B
pub fn trsm(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    side: &str,
    uplo: &str,
    transa: &str,
    diag: &str,
    alpha: Real,
) -> Array2<Real> {
    algebra::blas::trsm(matrix, rhs, side, uplo, transa, diag, alpha).expect("trsm failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_symm() {
        let a = array![[1.0, 2.0], [2.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[0.0, 0.0], [0.0, 0.0]];
        symm(&a, &b, &mut c, "l", "u", 1.0, 0.0);
        // C = A * B = [[1*1+2*3, 1*2+2*4], [2*1+4*3, 2*2+4*4]] = [[7, 10], [14, 20]]
        assert_eq!(c[[0, 0]], 7.0);
        assert_eq!(c[[0, 1]], 10.0);
        assert_eq!(c[[1, 0]], 14.0);
        assert_eq!(c[[1, 1]], 20.0);
    }

    #[test]
    fn test_hemm_matches_symm() {
        let a = array![[1.0, 2.0], [2.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c_hemm = array![[0.5, -1.0], [2.0, 0.25]];
        let mut c_symm = c_hemm.clone();

        hemm(&a, &b, &mut c_hemm, "r", "l", 0.75, -0.5);
        symm(&a, &b, &mut c_symm, "r", "l", 0.75, -0.5);

        assert_eq!(c_hemm, c_symm);
    }

    #[test]
    fn test_syrk() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 0.0], [0.0, 1.0]];
        syrk(&a, &mut c, "u", "n", 1.0, 1.0);
        // C = alpha * A * A^T + beta * C, with alpha=1, beta=1
        // A*A^T = [[1+4, 1*3+2*4], [3*1+4*2, 9+16]] = [[5, 11], [11, 25]]
        // C_final = A*A^T + C_initial = [[5+1, 11+0], [11+0, 25+1]] = [[6, 11], [11, 26]]
        assert_eq!(c[[0, 0]], 6.0);
        assert_eq!(c[[0, 1]], 11.0);
        assert_eq!(c[[1, 1]], 26.0);
    }

    #[test]
    fn test_trmm() {
        let a = array![[1.0, 2.0], [0.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let c = trmm(&a, &b, "l", "u", "n", "n", 1.0);
        // B = A * B = [[1*1+2*3, 1*2+2*4], [0*1+4*3, 0*2+4*4]] = [[7, 10], [12, 16]]
        assert_eq!(c[[0, 0]], 7.0);
        assert_eq!(c[[0, 1]], 10.0);
        assert_eq!(c[[1, 0]], 12.0);
        assert_eq!(c[[1, 1]], 16.0);
    }

    #[test]
    fn test_trsm() {
        let a = array![[2.0, 0.0], [0.0, 3.0]];
        let b = array![[4.0, 6.0], [3.0, 15.0]];
        let x = trsm(&a, &b, "L", "U", "N", "N", 1.0);
        assert!((x[[0, 0]] - 2.0).abs() < 1e-12);
        assert!((x[[0, 1]] - 3.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[1, 1]] - 5.0).abs() < 1e-12);
    }
}
