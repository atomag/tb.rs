use crate::{Error, Real, Result};

use super::support::lsame;

fn idx(i: usize, j: usize, lda: usize) -> usize {
    i + j * lda
}

#[allow(dead_code)]
pub(crate) fn dlaset(
    uplo: char,
    m: usize,
    n: usize,
    alpha: Real,
    beta: Real,
    a: &mut [Real],
    lda: usize,
) -> Result<()> {
    if lda < usize::max(1, m) {
        return Err(Error::InvalidInput(
            "DLASET: lda must be at least max(1, m)".to_string(),
        ));
    }
    if a.len() < lda.saturating_mul(n) {
        return Err(Error::InvalidInput(
            "DLASET: matrix buffer is too small for lda * n".to_string(),
        ));
    }

    if lsame(uplo, 'U') {
        for j in 1..n {
            for i in 0..usize::min(j, m) {
                a[idx(i, j, lda)] = alpha;
            }
        }
    } else if lsame(uplo, 'L') {
        for j in 0..usize::min(m, n) {
            for i in (j + 1)..m {
                a[idx(i, j, lda)] = alpha;
            }
        }
    } else {
        for j in 0..n {
            for i in 0..m {
                a[idx(i, j, lda)] = alpha;
            }
        }
    }

    for i in 0..usize::min(m, n) {
        a[idx(i, i, lda)] = beta;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlaset_full_matches_lapack_shape() {
        let mut a = vec![9.0; 9];
        dlaset('F', 3, 3, 2.0, 5.0, &mut a, 3).unwrap();
        assert_eq!(a, vec![5.0, 2.0, 2.0, 2.0, 5.0, 2.0, 2.0, 2.0, 5.0]);
    }

    #[test]
    fn test_dlaset_upper_leaves_lower_triangle_unchanged() {
        let mut a = vec![1.0, 7.0, 8.0, 9.0, 2.0, 6.0, 4.0, 5.0, 3.0];
        dlaset('U', 3, 3, 0.5, 4.0, &mut a, 3).unwrap();
        assert_eq!(a[1], 7.0);
        assert_eq!(a[2], 8.0);
        assert_eq!(a[5], 6.0);
        assert_eq!(a[0], 4.0);
        assert_eq!(a[3], 0.5);
        assert_eq!(a[6], 0.5);
    }
}
