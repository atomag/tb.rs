//! DLANSY: Return norm of symmetric matrix
//!
//! Translated from LAPACK's dlansy.f

use crate::{Real, Result};
use ndarray::Array2;

use super::dlassq::dlassq;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) fn dlansy(
    norm: char,
    uplo: char,
    n: usize,
    a: &Array2<Real>,
    work: &mut [Real],
) -> Result<Real> {
    if n == 0 {
        return Ok(ZERO);
    }

    let (m, lda_n) = a.dim();
    if m < n || lda_n < n {
        return Err(xerbla("DLANSY", 4));
    }
    if !(lsame(uplo, 'U') || lsame(uplo, 'L')) {
        return Err(xerbla("DLANSY", 2));
    }

    let value = if lsame(norm, 'M') {
        let mut value = ZERO;

        if lsame(uplo, 'U') {
            for j in 0..n {
                for i in 0..=j {
                    let sum = a[[i, j]].abs();
                    if value < sum || sum.is_nan() {
                        value = sum;
                    }
                }
            }
        } else {
            for j in 0..n {
                for i in j..n {
                    let sum = a[[i, j]].abs();
                    if value < sum || sum.is_nan() {
                        value = sum;
                    }
                }
            }
        }

        value
    } else if lsame(norm, 'I') || lsame(norm, 'O') || norm == '1' {
        if work.len() < n {
            return Err(xerbla("DLANSY", 6));
        }

        let mut value = ZERO;

        if lsame(uplo, 'U') {
            for j in 0..n {
                let mut sum = ZERO;
                for i in 0..j {
                    let absa = a[[i, j]].abs();
                    sum += absa;
                    work[i] += absa;
                }
                work[j] = sum + a[[j, j]].abs();
            }
            for &sum in work.iter().take(n) {
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
        } else {
            for item in work.iter_mut().take(n) {
                *item = ZERO;
            }
            for j in 0..n {
                let mut sum = work[j] + a[[j, j]].abs();
                for i in (j + 1)..n {
                    let absa = a[[i, j]].abs();
                    sum += absa;
                    work[i] += absa;
                }
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
        }

        value
    } else if lsame(norm, 'F') || lsame(norm, 'E') {
        let mut scale = ZERO;
        let mut sum = ONE;

        if lsame(uplo, 'U') {
            for j in 1..n {
                let mut column = Vec::with_capacity(j);
                for i in 0..j {
                    column.push(a[[i, j]]);
                }
                dlassq(j, &column, 1, &mut scale, &mut sum);
            }
        } else {
            for j in 0..n.saturating_sub(1) {
                let len = n - j - 1;
                let mut column = Vec::with_capacity(len);
                for i in (j + 1)..n {
                    column.push(a[[i, j]]);
                }
                dlassq(len, &column, 1, &mut scale, &mut sum);
            }
        }

        sum *= 2.0;

        let mut diagonal = Vec::with_capacity(n);
        for i in 0..n {
            diagonal.push(a[[i, i]]);
        }
        dlassq(n, &diagonal, 1, &mut scale, &mut sum);
        scale * sum.sqrt()
    } else {
        return Err(xerbla("DLANSY", 1));
    };

    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn dlansy_zero_dimension_returns_zero() {
        let a = Array2::<Real>::zeros((0, 0));
        let mut work = Vec::new();

        assert_eq!(dlansy('M', 'U', 0, &a, &mut work).unwrap(), 0.0);
        assert_eq!(dlansy('1', 'L', 0, &a, &mut work).unwrap(), 0.0);
        assert_eq!(dlansy('F', 'U', 0, &a, &mut work).unwrap(), 0.0);
    }

    #[test]
    fn dlansy_max_upper_uses_only_upper_and_propagates_nan() {
        let a = array![
            [1.0, -2.0, Real::NAN],
            [1000.0, 4.0, -5.0],
            [2000.0, 3000.0, 6.0],
        ];
        let mut work = vec![0.0; 3];

        assert!(dlansy('M', 'U', 3, &a, &mut work).unwrap().is_nan());
    }

    #[test]
    fn dlansy_max_lower_uses_only_lower() {
        let a = array![
            [1.0, -2000.0, 3000.0],
            [2.0, -4.0, 5000.0],
            [-3.0, 5.0, 6.0],
        ];
        let mut work = vec![0.0; 3];

        assert_eq!(dlansy('M', 'L', 3, &a, &mut work).unwrap(), 6.0);
    }

    #[test]
    fn dlansy_one_upper_matches_symmetric_column_sum() {
        let a = array![[1.0, -2.0, 3.0], [999.0, 4.0, -5.0], [999.0, 999.0, 6.0],];
        let mut work = vec![0.0; 3];

        assert_eq!(dlansy('1', 'U', 3, &a, &mut work).unwrap(), 14.0);
    }

    #[test]
    fn dlansy_inf_lower_matches_symmetric_row_sum() {
        let a = array![[1.0, 999.0, 999.0], [-2.0, 4.0, 999.0], [3.0, -5.0, 6.0],];
        let mut work = vec![0.0; 3];

        assert_eq!(dlansy('I', 'L', 3, &a, &mut work).unwrap(), 14.0);
    }

    #[test]
    fn dlansy_frobenius_upper_counts_symmetric_storage() {
        let a = array![[1.0, -2.0, 3.0], [999.0, 4.0, -5.0], [999.0, 999.0, 6.0],];
        let mut work = Vec::new();
        let expected = (1.0_f64 + 16.0 + 36.0 + 2.0 * (4.0 + 9.0 + 25.0)).sqrt();

        assert!((dlansy('F', 'U', 3, &a, &mut work).unwrap() - expected).abs() < 1e-14);
    }

    #[test]
    fn dlansy_frobenius_lower_counts_symmetric_storage() {
        let a = array![[1.0, 999.0, 999.0], [-2.0, 4.0, 999.0], [3.0, -5.0, 6.0],];
        let mut work = Vec::new();
        let expected = (1.0_f64 + 16.0 + 36.0 + 2.0 * (4.0 + 9.0 + 25.0)).sqrt();

        assert!((dlansy('E', 'L', 3, &a, &mut work).unwrap() - expected).abs() < 1e-14);
    }
}
