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
    let transa = transa.to_ascii_lowercase();
    let transb = transb.to_ascii_lowercase();

    let (m, ka, _kb, n) = if transa == "n" || transa == "c" {
        if transb == "n" || transb == "c" {
            (a.nrows(), a.ncols(), b.nrows(), b.ncols())
        } else {
            (a.nrows(), a.ncols(), b.ncols(), b.nrows())
        }
    } else {
        if transb == "n" || transb == "c" {
            (a.ncols(), a.nrows(), b.nrows(), b.ncols())
        } else {
            (a.ncols(), a.nrows(), b.ncols(), b.nrows())
        }
    };

    // A is m x ka, B is kb x n, C is m x n
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..ka {
                let aik = if transa == "n" || transa == "c" {
                    a[[i, k]]
                } else {
                    a[[k, i]]
                };
                let bkj = if transb == "n" || transb == "c" {
                    b[[k, j]]
                } else {
                    b[[j, k]]
                };
                sum += aik * bkj;
            }
            c[[i, j]] = alpha * sum + beta * c[[i, j]];
        }
    }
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
    let side = side.to_ascii_lowercase();
    let uplo = uplo.to_ascii_lowercase();
    let is_left = side == "l";

    if is_left {
        // C = alpha * A * B + beta * C
        // A is m x m, B is m x n, C is m x n
        let m = a.nrows();
        let n = b.ncols();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..m {
                    let aik = if uplo == "u" || uplo == "upper" {
                        if k <= i {
                            a[[k, i]]
                        } else {
                            a[[i, k]]
                        }
                    } else {
                        if k >= i {
                            a[[i, k]]
                        } else {
                            a[[k, i]]
                        }
                    };
                    sum += aik * b[[k, j]];
                }
                c[[i, j]] = alpha * sum + beta * c[[i, j]];
            }
        }
    } else {
        // C = alpha * B * A + beta * C
        // A is n x n, B is m x n, C is m x n
        let m = b.nrows();
        let n = a.nrows();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    let akj = if uplo == "u" || uplo == "upper" {
                        if k <= j {
                            a[[k, j]]
                        } else {
                            a[[j, k]]
                        }
                    } else {
                        if k >= j {
                            a[[j, k]]
                        } else {
                            a[[k, j]]
                        }
                    };
                    sum += b[[i, k]] * akj;
                }
                c[[i, j]] = alpha * sum + beta * c[[i, j]];
            }
        }
    }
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
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let is_trans = trans == "t";

    if is_trans {
        // C = alpha * A^T * A + beta * C
        // A is n x k, C is n x n
        let n = c.nrows();
        let k = a.nrows();

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[l, i]] * a[[l, j]];
                }
                if upper {
                    if i == j {
                        sum *= alpha;
                        c[[i, i]] = sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                } else {
                    if i == j {
                        c[[i, i]] = alpha * sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                }
            }
            if upper {
                for j in (i + 1)..n {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[l, i]] * a[[l, j]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    } else {
        // C = alpha * A * A^T + beta * C
        // A is m x k, C is m x m
        let m = c.nrows();
        let k = a.ncols();

        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[i, l]] * a[[j, l]];
                }
                if upper {
                    if i == j {
                        sum *= alpha;
                        c[[i, i]] = sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                } else {
                    if i == j {
                        c[[i, i]] = alpha * sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                }
            }
            if upper {
                for j in (i + 1)..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[i, l]] * a[[j, l]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    }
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
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let is_trans = trans == "t";

    if is_trans {
        // C = alpha * A^T * B + alpha * B^T * A + beta * C
        let n = c.nrows();
        let k = a.nrows();

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[l, i]] * b[[l, j]] + b[[l, i]] * a[[l, j]];
                }
                if upper {
                    if i == j {
                        sum *= alpha;
                        c[[i, i]] = sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                } else {
                    if i == j {
                        c[[i, i]] = alpha * sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                }
            }
            if upper {
                for j in (i + 1)..n {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[l, i]] * b[[l, j]] + b[[l, i]] * a[[l, j]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    } else {
        // C = alpha * A * B^T + alpha * B * A^T + beta * C
        let m = c.nrows();
        let k = a.ncols();

        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[i, l]] * b[[j, l]] + b[[i, l]] * a[[j, l]];
                }
                if upper {
                    if i == j {
                        sum *= alpha;
                        c[[i, i]] = sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                } else {
                    if i == j {
                        c[[i, i]] = alpha * sum + beta * c[[i, i]];
                    } else {
                        c[[i, j]] = alpha * sum + beta * c[[i, j]];
                    }
                }
            }
            if upper {
                for j in (i + 1)..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[i, l]] * b[[j, l]] + b[[i, l]] * a[[j, l]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    }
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

    if is_left {
        // C = alpha * A * B + beta * C
        let m = a.nrows();
        let n = b.ncols();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..m {
                    let aik = if uplo == "u" || uplo == "upper" {
                        if k <= i {
                            a[[k, i]]
                        } else {
                            a[[i, k]]
                        }
                    } else {
                        if k >= i {
                            a[[i, k]]
                        } else {
                            a[[k, i]]
                        }
                    };
                    sum += aik * b[[k, j]];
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
                    let akj = if uplo == "u" || uplo == "upper" {
                        if k <= j {
                            a[[k, j]]
                        } else {
                            a[[j, k]]
                        }
                    } else {
                        if k >= j {
                            a[[j, k]]
                        } else {
                            a[[k, j]]
                        }
                    };
                    sum += b[[i, k]] * akj;
                }
                c[[i, j]] = alpha * sum + beta * c[[i, j]];
            }
        }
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
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let is_trans = trans == "t";

    if is_trans {
        // C = alpha * A^T * A + beta * C
        let n = c.nrows();
        let k = a.nrows();

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[j, l]] * a[[i, l]];
                }
                if upper {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                } else {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
            if upper {
                for j in (i + 1)..n {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[j, l]] * a[[i, l]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    } else {
        // C = alpha * A * A^T + beta * C
        let m = c.nrows();
        let k = a.ncols();

        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[i, l]] * a[[j, l]];
                }
                if upper {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                } else {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
            if upper {
                for j in (i + 1)..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[i, l]] * a[[j, l]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    }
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
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let is_trans = trans == "t";

    if is_trans {
        // C = alpha * A^T * B + alpha * B^T * A + beta * C
        let n = c.nrows();
        let k = a.nrows();

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[l, i]] * b[[l, j]] + b[[l, i]] * a[[l, j]];
                }
                if upper {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                } else {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
            if upper {
                for j in (i + 1)..n {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[l, i]] * b[[l, j]] + b[[l, i]] * a[[l, j]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    } else {
        // C = alpha * A * B^T + alpha * B * A^T + beta * C
        let m = c.nrows();
        let k = a.ncols();

        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[[i, l]] * b[[j, l]] + b[[i, l]] * a[[j, l]];
                }
                if upper {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                } else {
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
            if upper {
                for j in (i + 1)..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        sum += a[[i, l]] * b[[j, l]] + b[[i, l]] * a[[j, l]];
                    }
                    c[[i, j]] = alpha * sum + beta * c[[i, j]];
                }
            }
        }
    }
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
    let side = side.to_ascii_lowercase();
    let uplo = uplo.to_ascii_lowercase();
    let transa = transa.to_ascii_lowercase();
    let diag = diag.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let unit = diag == "u";
    let is_left = side == "l";
    let is_trans = transa == "t";

    let mut result = b.to_owned();

    if is_left {
        // B = alpha * op(A) * B
        let m = a.nrows();
        let n = b.ncols();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                if is_trans {
                    // op(A) = A^T
                    if upper {
                        for k in i..m {
                            let akj = if unit && k == i { 1.0 } else { a[[k, i]] };
                            sum += akj * b[[k, j]];
                        }
                    } else {
                        for k in 0..=i {
                            let akj = if unit && k == i { 1.0 } else { a[[i, k]] };
                            sum += akj * b[[k, j]];
                        }
                    }
                } else {
                    // op(A) = A
                    if upper {
                        for k in 0..m {
                            let aik = if unit && k == i { 1.0 } else { a[[i, k]] };
                            sum += aik * b[[k, j]];
                        }
                    } else {
                        for k in i..m {
                            let aik = if unit && k == i { 1.0 } else { a[[i, k]] };
                            sum += aik * b[[k, j]];
                        }
                    }
                }
                result[[i, j]] = alpha * sum;
            }
        }
    } else {
        // B = alpha * B * op(A)
        let m = b.nrows();
        let n = a.nrows();

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                if is_trans {
                    // op(A) = A^T
                    if upper {
                        for k in 0..=j {
                            let ajk = if unit && k == j { 1.0 } else { a[[k, j]] };
                            sum += b[[i, k]] * ajk;
                        }
                    } else {
                        for k in j..n {
                            let ajk = if unit && k == j { 1.0 } else { a[[j, k]] };
                            sum += b[[i, k]] * ajk;
                        }
                    }
                } else {
                    // op(A) = A
                    if upper {
                        for k in j..n {
                            let akj = if unit && k == j { 1.0 } else { a[[j, k]] };
                            sum += b[[i, k]] * akj;
                        }
                    } else {
                        for k in 0..=j {
                            let akj = if unit && k == j { 1.0 } else { a[[k, j]] };
                            sum += b[[i, k]] * akj;
                        }
                    }
                }
                result[[i, j]] = alpha * sum;
            }
        }
    }

    result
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
