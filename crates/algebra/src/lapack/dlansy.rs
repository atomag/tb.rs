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
