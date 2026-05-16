//! DLARRC: Compute the number of eigenvalues of symmetric tridiagonal matrix
//!
//! Translated from LAPACK's dlarrc.f
//!
//! Computes Sturm count for eigenvalues in interval (VL, VU].

use crate::{Real, Result};

/// Matrix type for Sturm count
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LarrcJob {
    /// Compute Sturm count for tridiagonal matrix T
    Tridiagonal,
    /// Compute Sturm count for L D L^T factorization
    Ldlt,
}

/// Result of eigenvalue count
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LarrcResult {
    /// Number of eigenvalues in (VL, VU]
    pub eigcnt: usize,
    /// Left negcount (eigenvalues <= VL)
    pub lcnt: usize,
    /// Right negcount (eigenvalues <= VU)
    pub rcnt: usize,
}

/// Compute the number of eigenvalues in interval (VL, VU]
///
/// # Arguments
/// * `job` - Type of matrix ('T' for tridiagonal, 'L' for L D L^T)
/// * `d` - Diagonal elements (length N)
/// * `e` - Off-diagonal elements (length N-1)
/// * `vl` - Lower bound of interval
/// * `vu` - Upper bound of interval
/// * `pivmin` - Minimum pivot in Sturm sequence
pub fn dlarrc(
    job: LarrcJob,
    d: &[Real],
    e: &[Real],
    vl: Real,
    vu: Real,
    _pivmin: Real,
) -> Result<LarrcResult> {
    let n = d.len();
    if n == 0 {
        return Ok(LarrcResult {
            eigcnt: 0,
            lcnt: 0,
            rcnt: 0,
        });
    }

    let mut lcnt = 0usize;
    let mut rcnt = 0usize;

    match job {
        LarrcJob::Tridiagonal => {
            // Sturm sequence count on T
            let mut lpivot = d[0] - vl;
            let mut rpivot = d[0] - vu;
            if lpivot <= 0.0 {
                lcnt += 1;
            }
            if rpivot <= 0.0 {
                rcnt += 1;
            }

            for i in 0..n - 1 {
                let tmp = e[i] * e[i];
                lpivot = (d[i + 1] - vl) - tmp / lpivot;
                rpivot = (d[i + 1] - vu) - tmp / rpivot;
                if lpivot <= 0.0 {
                    lcnt += 1;
                }
                if rpivot <= 0.0 {
                    rcnt += 1;
                }
            }
        }
        LarrcJob::Ldlt => {
            // Sturm sequence count on L D L^T
            let mut sl = -vl;
            let mut su = -vu;

            for i in 0..n - 1 {
                let lpivot = d[i] + sl;
                let rpivot = d[i] + su;
                if lpivot <= 0.0 {
                    lcnt += 1;
                }
                if rpivot <= 0.0 {
                    rcnt += 1;
                }

                let tmp = e[i] * d[i] * e[i];

                let tmp2 = tmp / lpivot;
                if tmp2 == 0.0 {
                    sl = tmp - vl;
                } else {
                    sl = sl * tmp2 - vl;
                }

                let tmp2 = tmp / rpivot;
                if tmp2 == 0.0 {
                    su = tmp - vu;
                } else {
                    su = su * tmp2 - vu;
                }
            }

            let lpivot = d[n - 1] + sl;
            let rpivot = d[n - 1] + su;
            if lpivot <= 0.0 {
                lcnt += 1;
            }
            if rpivot <= 0.0 {
                rcnt += 1;
            }
        }
    }

    let eigcnt = rcnt.saturating_sub(lcnt);

    Ok(LarrcResult { eigcnt, lcnt, rcnt })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrc_diagonal() {
        // Diagonal matrix with entries 1, 2, 3
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![0.0, 0.0]; // Unused for this test

        // Count eigenvalues in (0.5, 2.5] -> should be 2 (eigenvalues 1 and 2)
        let result = dlarrc(LarrcJob::Tridiagonal, &d, &e, 0.5, 2.5, 0.0).unwrap();
        assert_eq!(result.eigcnt, 2);
    }

    #[test]
    fn test_dlarrc_all() {
        // Diagonal matrix with entries 1, 2, 3
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![0.0, 0.0];

        // Count eigenvalues in (0, 10] -> should be 3
        let result = dlarrc(LarrcJob::Tridiagonal, &d, &e, 0.0, 10.0, 0.0).unwrap();
        assert_eq!(result.eigcnt, 3);
    }

    #[test]
    fn test_dlarrc_none() {
        // Diagonal matrix with entries 1, 2, 3
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![0.0, 0.0];

        // Count eigenvalues in (5, 10] -> should be 0
        let result = dlarrc(LarrcJob::Tridiagonal, &d, &e, 5.0, 10.0, 0.0).unwrap();
        assert_eq!(result.eigcnt, 0);
    }

    #[test]
    fn test_dlarrc_empty() {
        let d: Vec<Real> = vec![];
        let e: Vec<Real> = vec![];

        let result = dlarrc(LarrcJob::Tridiagonal, &d, &e, 0.0, 1.0, 0.0).unwrap();
        assert_eq!(result.eigcnt, 0);
    }
}
