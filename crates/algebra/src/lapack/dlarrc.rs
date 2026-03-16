//! Literal translation of LAPACK `DLARRC`.

use crate::Real;

use super::fortran::{lsame, FortranSlice};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DlarrcResult {
    pub(crate) eigcnt: i32,
    pub(crate) lcnt: i32,
    pub(crate) rcnt: i32,
    pub(crate) info: i32,
}

pub(crate) fn dlarrc(
    jobt: char,
    n: usize,
    vl: Real,
    vu: Real,
    d: &[Real],
    e: &[Real],
    _pivmin: Real,
) -> DlarrcResult {
    const ZERO: Real = 0.0;

    let mut result = DlarrcResult::default();
    if n == 0 {
        return result;
    }

    let matt = lsame(jobt, 'T');
    let d = FortranSlice::new(d);
    let e = FortranSlice::new(e);

    if matt {
        // Sturm sequence count on T.
        let mut lpivot = *d.get1(1) - vl;
        let mut rpivot = *d.get1(1) - vu;
        if lpivot <= ZERO {
            result.lcnt += 1;
        }
        if rpivot <= ZERO {
            result.rcnt += 1;
        }
        for i in 1..n {
            let tmp = *e.get1(i) * *e.get1(i);
            lpivot = (*d.get1(i + 1) - vl) - tmp / lpivot;
            rpivot = (*d.get1(i + 1) - vu) - tmp / rpivot;
            if lpivot <= ZERO {
                result.lcnt += 1;
            }
            if rpivot <= ZERO {
                result.rcnt += 1;
            }
        }
    } else {
        // Sturm sequence count on L D L^T.
        let mut sl = -vl;
        let mut su = -vu;
        for i in 1..n {
            let lpivot = *d.get1(i) + sl;
            let rpivot = *d.get1(i) + su;
            if lpivot <= ZERO {
                result.lcnt += 1;
            }
            if rpivot <= ZERO {
                result.rcnt += 1;
            }
            let tmp = *e.get1(i) * *d.get1(i) * *e.get1(i);
            let tmp2 = tmp / lpivot;
            if tmp2 == ZERO {
                sl = tmp - vl;
            } else {
                sl = sl * tmp2 - vl;
            }
            let tmp2 = tmp / rpivot;
            if tmp2 == ZERO {
                su = tmp - vu;
            } else {
                su = su * tmp2 - vu;
            }
        }
        let lpivot = *d.get1(n) + sl;
        let rpivot = *d.get1(n) + su;
        if lpivot <= ZERO {
            result.lcnt += 1;
        }
        if rpivot <= ZERO {
            result.rcnt += 1;
        }
    }

    result.eigcnt = result.rcnt - result.lcnt;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrc_counts_tridiagonal_eigenvalues_in_interval() {
        let d = [1.0, 3.0, 2.0];
        let e = [0.0, 0.0, 0.0];
        let result = dlarrc('T', 3, 1.5, 3.5, &d, &e, 0.0);
        assert_eq!(result.eigcnt, 2);
        assert_eq!(result.lcnt, 1);
        assert_eq!(result.rcnt, 3);
        assert_eq!(result.info, 0);
    }

    #[test]
    fn test_dlarrc_counts_ldlt_eigenvalues_for_diagonal_case() {
        let d = [2.0, 4.0, 6.0];
        let e = [0.0, 0.0, 0.0];
        let result = dlarrc('L', 3, 1.0, 5.0, &d, &e, 0.0);
        assert_eq!(result.eigcnt, 2);
        assert_eq!(result.lcnt, 0);
        assert_eq!(result.rcnt, 2);
    }

    #[test]
    fn test_dlarrc_quick_return_for_empty_matrix() {
        let result = dlarrc('T', 0, -1.0, 1.0, &[], &[], 0.0);
        assert_eq!(result, DlarrcResult::default());
    }
}
