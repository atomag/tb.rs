//! Reference: tblite/src/tblite/blas/level2.f90
//!
//! This module provides Level 2 BLAS operations (matrix-vector operations).
//! These are thin wrappers around matrix-vector operations using ndarray.

use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Matrix-vector product: y = A * x
pub fn gemv(matrix: &Array2<Real>, x: &Array1<Real>) -> Array1<Real> {
    algebra::blas::gemv(matrix, x).expect("gemv failed")
}

/// Matrix-vector product with alpha/beta: y = alpha * A * x + beta * y
pub fn gemv2(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &mut Array1<Real>,
    alpha: Real,
    beta: Real,
    trans: &str,
) {
    let trans = trans.to_ascii_lowercase();
    let is_trans = trans == "t" || trans == "c";

    if is_trans {
        // y = alpha * A^T * x + beta * y
        for i in 0..matrix.ncols() {
            let mut sum = 0.0;
            for j in 0..matrix.nrows() {
                sum += matrix[[j, i]] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    } else {
        // y = alpha * A * x + beta * y
        for i in 0..matrix.nrows() {
            let mut sum = 0.0;
            for j in 0..matrix.ncols() {
                sum += matrix[[i, j]] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    }
}

/// General banded matrix-vector multiply: y = alpha * A * x + beta * y
pub fn gbmv(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &mut Array1<Real>,
    ku: usize,
    kl: usize,
    alpha: Real,
    beta: Real,
    trans: &str,
) {
    let trans = trans.to_ascii_lowercase();
    let is_trans = trans == "t" || trans == "c";

    if is_trans {
        // y = alpha * A^T * x + beta * y (not typically used in tblite)
        for i in 0..y.len() {
            let mut sum = 0.0;
            let start = if kl > i { 0 } else { i - kl };
            let end = std::cmp::min(matrix.nrows(), i + ku + 1);
            for j in start..end {
                sum += matrix[[j, i]] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    } else {
        // y = alpha * A * x + beta * y
        for i in 0..y.len() {
            let mut sum = 0.0;
            let start = if ku < i { i - ku } else { 0 };
            let end = std::cmp::min(matrix.ncols(), i + kl + 1);
            for j in start..end {
                sum += matrix[[i, j]] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    }
}

/// Symmetric matrix-vector multiply: y = alpha * A * x + beta * y
pub fn symv(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &Array1<Real>,
    uplo: &str,
    alpha: Option<Real>,
    beta: Option<Real>,
) -> Array1<Real> {
    algebra::blas::symv(matrix, x, y, uplo, alpha, beta).expect("symv failed")
}

/// Symmetric banded matrix-vector multiply: y = alpha * A * x + beta * y
pub fn sbmv(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &mut Array1<Real>,
    uplo: &str,
    k: usize,
    alpha: Real,
    beta: Real,
) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";

    for i in 0..y.len() {
        let mut sum = 0.0;
        if upper {
            let jmin = if i > k { i - k } else { 0 };
            for j in jmin..=i {
                sum += matrix[[j, i]] * x[j];
            }
        } else {
            let jmax = std::cmp::min(matrix.nrows() - 1, i + k);
            for j in i..=jmax {
                sum += matrix[[i, j]] * x[j];
            }
        }
        y[i] = alpha * sum + beta * y[i];
    }
}

/// Symmetric packed matrix-vector multiply: y = alpha * A * x + beta * y
pub fn spmv(
    ap: &Array1<Real>,
    x: &Array1<Real>,
    y: &mut Array1<Real>,
    uplo: &str,
    alpha: Real,
    beta: Real,
) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let n = x.len();

    for i in 0..n {
        let mut sum = 0.0;
        if upper {
            // Upper triangular packed storage
            for j in i..n {
                let packed_idx = j * (j + 1) / 2 + i;
                if packed_idx < ap.len() {
                    sum += ap[packed_idx] * x[j];
                }
            }
        } else {
            // Lower triangular packed storage
            for j in 0..=i {
                let packed_idx = i * (i + 1) / 2 + j;
                if packed_idx < ap.len() {
                    sum += ap[packed_idx] * x[j];
                }
            }
        }
        y[i] = alpha * sum + beta * y[i];
    }
}

/// Symmetric packed rank-1 update: A = alpha * x * x^T + A
pub fn spr(uplo: &str, alpha: Real, x: &Array1<Real>, ap: &mut Array1<Real>) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let n = x.len();

    for i in 0..n {
        if upper {
            for j in i..n {
                let packed_idx = i * (i + 1) / 2 + j;
                if packed_idx < ap.len() {
                    ap[packed_idx] += alpha * x[i] * x[j];
                }
            }
        } else {
            for j in 0..=i {
                let packed_idx = i * (i + 1) / 2 + j;
                if packed_idx < ap.len() {
                    ap[packed_idx] += alpha * x[i] * x[j];
                }
            }
        }
    }
}

/// Symmetric packed rank-2 update: A = alpha * x * y^T + alpha * y * x^T + A
pub fn spr2(uplo: &str, alpha: Real, x: &Array1<Real>, y: &Array1<Real>, ap: &mut Array1<Real>) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let n = x.len();

    for i in 0..n {
        if upper {
            for j in i..n {
                let packed_idx = i * (i + 1) / 2 + j;
                if packed_idx < ap.len() {
                    ap[packed_idx] += alpha * (x[i] * y[j] + y[i] * x[j]);
                }
            }
        } else {
            for j in 0..=i {
                let packed_idx = i * (i + 1) / 2 + j;
                if packed_idx < ap.len() {
                    ap[packed_idx] += alpha * (x[i] * y[j] + y[i] * x[j]);
                }
            }
        }
    }
}

/// Rank-1 update: A = alpha * x * y^T + A
pub fn ger(alpha: Real, x: &Array1<Real>, y: &Array1<Real>, a: &mut Array2<Real>) {
    for i in 0..x.len() {
        for j in 0..y.len() {
            a[[i, j]] += alpha * x[i] * y[j];
        }
    }
}

/// Rank-1 update (unconjugated): A = alpha * x * y^T + A
pub fn geru(alpha: Real, x: &Array1<Real>, y: &Array1<Real>, a: &mut Array2<Real>) {
    ger(alpha, x, y, a);
}

/// Rank-1 update (conjugated): A = alpha * x * y^T + A
pub fn gerc(alpha: Real, x: &Array1<Real>, y: &Array1<Real>, a: &mut Array2<Real>) {
    ger(alpha, x, y, a);
}

/// Symmetric rank-1 update: A = alpha * x * x^T + A
pub fn syr(uplo: &str, alpha: Real, x: &Array1<Real>, a: &mut Array2<Real>) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";

    for i in 0..x.len() {
        if upper {
            for j in i..a.ncols() {
                a[[i, j]] += alpha * x[i] * x[j];
            }
        } else {
            for j in 0..=i {
                a[[i, j]] += alpha * x[i] * x[j];
            }
        }
    }
}

/// Symmetric rank-2 update: A = alpha * x * y^T + alpha * y * x^T + A
pub fn syr2(uplo: &str, alpha: Real, x: &Array1<Real>, y: &Array1<Real>, a: &mut Array2<Real>) {
    let uplo = uplo.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";

    for i in 0..x.len() {
        if upper {
            for j in i..a.ncols() {
                a[[i, j]] += alpha * (x[i] * y[j] + y[i] * x[j]);
            }
        } else {
            for j in 0..=i {
                a[[i, j]] += alpha * (x[i] * y[j] + y[i] * x[j]);
            }
        }
    }
}

/// Triangular banded matrix-vector multiply: x = A * x or x = A^T * x
pub fn tbmv(
    matrix: &Array2<Real>,
    x: &mut Array1<Real>,
    uplo: &str,
    trans: &str,
    diag: &str,
    k: usize,
) {
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let diag = diag.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let unit = diag == "u";
    let is_trans = trans == "t" || trans == "c";

    let n = x.len();
    let x_copy = x.to_owned();

    for i in 0..n {
        let mut sum = 0.0;
        if upper {
            if is_trans {
                // Upper triangular banded, transposed: use column i
                let jmax = std::cmp::min(n - 1, i + k);
                for j in i..=jmax {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            } else {
                // Upper triangular banded: use row i
                let jmin = if k < i { i - k } else { 0 };
                for j in jmin..=i {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            }
        } else {
            if is_trans {
                // Lower triangular banded, transposed: use column i
                let jmin = if k < i { i - k } else { 0 };
                for j in jmin..=i {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            } else {
                // Lower triangular banded: use row i
                let jmax = std::cmp::min(n - 1, i + k);
                for j in i..=jmax {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            }
        }
        x[i] = sum;
    }
}

/// Triangular banded solve: A * x = b or A^T * x = b
pub fn tbsv(
    matrix: &Array2<Real>,
    x: &mut Array1<Real>,
    uplo: &str,
    trans: &str,
    diag: &str,
    k: usize,
) {
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let diag = diag.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let unit = diag == "u";
    let is_trans = trans == "t" || trans == "c";

    let n = x.len();

    if upper {
        if is_trans {
            // Solve A^T * x = b for upper triangular banded
            for i in (0..n).rev() {
                let jmin = if k < i { i - k } else { 0 };
                let mut sum = x[i];
                for j in (jmin..i).rev() {
                    sum -= matrix[[j, i]] * x[j];
                }
                if !unit {
                    sum /= matrix[[i, i]];
                }
                x[i] = sum;
            }
        } else {
            // Solve A * x = b for upper triangular banded
            for i in (0..n).rev() {
                if !unit {
                    x[i] /= matrix[[i, i]];
                }
                let jmax = std::cmp::min(n - 1, i + k);
                for j in (i + 1..=jmax).rev() {
                    x[j] -= matrix[[i, j]] * x[i];
                }
            }
        }
    } else {
        if is_trans {
            // Solve A^T * x = b for lower triangular banded
            for i in 0..n {
                let jmax = std::cmp::min(n - 1, i + k);
                let mut sum = x[i];
                for j in i + 1..=jmax {
                    sum -= matrix[[i, j]] * x[j];
                }
                if !unit {
                    sum /= matrix[[i, i]];
                }
                x[i] = sum;
            }
        } else {
            // Solve A * x = b for lower triangular banded
            for i in 0..n {
                if !unit {
                    x[i] /= matrix[[i, i]];
                }
                let jmax = std::cmp::min(n - 1, i + k);
                for j in i + 1..=jmax {
                    x[j] -= matrix[[i, j]] * x[i];
                }
            }
        }
    }
}

/// Triangular matrix-vector multiply: x = A * x or x = A^T * x
pub fn trmv(matrix: &Array2<Real>, x: &mut Array1<Real>, uplo: &str, trans: &str, diag: &str) {
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let diag = diag.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let unit = diag == "u";
    let is_trans = trans == "t" || trans == "c";

    let n = x.len();
    let x_copy = x.to_owned();

    for i in 0..n {
        let mut sum = 0.0;
        if upper {
            if is_trans {
                for j in i..n {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            } else {
                for j in i..n {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            }
        } else {
            if is_trans {
                for j in 0..=i {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            } else {
                for j in 0..=i {
                    let aij = if unit && i == j { 1.0 } else { matrix[[i, j]] };
                    sum += aij * x_copy[j];
                }
            }
        }
        x[i] = sum;
    }
}

/// Triangular solve: A * x = b or A^T * x = b
pub fn trsv(matrix: &Array2<Real>, x: &mut Array1<Real>, uplo: &str, trans: &str, diag: &str) {
    let uplo = uplo.to_ascii_lowercase();
    let trans = trans.to_ascii_lowercase();
    let diag = diag.to_ascii_lowercase();
    let upper = uplo == "u" || uplo == "upper";
    let unit = diag == "u";
    let is_trans = trans == "t" || trans == "c";

    let n = x.len();

    if upper {
        if is_trans {
            // Solve A^T * x = b
            for i in (0..n).rev() {
                let mut sum = x[i];
                for j in (i + 1)..n {
                    sum -= matrix[[i, j]] * x[j];
                }
                if !unit {
                    sum /= matrix[[i, i]];
                }
                x[i] = sum;
            }
        } else {
            // Solve A * x = b
            for i in (0..n).rev() {
                if !unit {
                    x[i] /= matrix[[i, i]];
                }
                for j in 0..i {
                    x[j] -= matrix[[j, i]] * x[i];
                }
            }
        }
    } else {
        if is_trans {
            // Solve A^T * x = b
            for i in 0..n {
                let mut sum = x[i];
                for j in 0..i {
                    sum -= matrix[[i, j]] * x[j];
                }
                if !unit {
                    sum /= matrix[[i, i]];
                }
                x[i] = sum;
            }
        } else {
            // Solve A * x = b
            for i in 0..n {
                if !unit {
                    x[i] /= matrix[[i, i]];
                }
                for j in (i + 1)..n {
                    x[j] -= matrix[[i, j]] * x[i];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_ger() {
        let mut a = array![[0.0, 0.0], [0.0, 0.0]];
        ger(1.0, &array![1.0, 2.0], &array![3.0, 4.0], &mut a);
        assert_eq!(a[[0, 0]], 3.0);
        assert_eq!(a[[0, 1]], 4.0);
        assert_eq!(a[[1, 0]], 6.0);
        assert_eq!(a[[1, 1]], 8.0);
    }

    #[test]
    fn test_syr() {
        let mut a = array![[0.0, 0.0], [0.0, 0.0]];
        syr("u", 1.0, &array![1.0, 2.0], &mut a);
        assert_eq!(a[[0, 0]], 1.0);
        assert_eq!(a[[0, 1]], 2.0);
        assert_eq!(a[[1, 0]], 0.0);
        assert_eq!(a[[1, 1]], 4.0);
    }

    #[test]
    fn test_syr2() {
        let mut a = array![[0.0, 0.0], [0.0, 0.0]];
        syr2("u", 1.0, &array![1.0, 2.0], &array![3.0, 4.0], &mut a);
        assert_eq!(a[[0, 0]], 2.0 * 1.0 * 3.0);
        assert_eq!(a[[0, 1]], 1.0 * 1.0 * 4.0 + 1.0 * 2.0 * 3.0);
        assert_eq!(a[[1, 0]], 0.0);
        assert_eq!(a[[1, 1]], 2.0 * 2.0 * 4.0);
    }

    #[test]
    fn test_trmv_upper() {
        let mut x = array![1.0, 2.0, 3.0];
        let a = array![[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
        trmv(&a, &mut x, "u", "n", "n");
        // x = A * x = [1*1 + 2*2 + 3*3, 4*2 + 5*3, 6*3] = [14, 23, 18]
        assert_eq!(x[0], 14.0);
        assert_eq!(x[1], 23.0);
        assert_eq!(x[2], 18.0);
    }

    #[test]
    fn test_trsv_upper() {
        let mut x = array![14.0, 23.0, 18.0];
        let a = array![[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
        trsv(&a, &mut x, "u", "n", "n");
        // A * x = b, should recover x = [1, 2, 3]
        assert_eq!(x[0], 1.0);
        assert_eq!(x[1], 2.0);
        assert_eq!(x[2], 3.0);
    }
}
