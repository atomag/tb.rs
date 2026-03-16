//! Literal translation of LAPACK `DLARRR`.

use crate::Real;

use super::fortran::{dlamch_precision, dlamch_safe_min, FortranSlice};

pub(crate) fn dlarrr(n: usize, d: &[Real], e: &[Real]) -> i32 {
    const ZERO: Real = 0.0;
    const RELCOND: Real = 0.999;

    if n == 0 {
        return 0;
    }

    // As a default, do NOT go for relative-accuracy preserving computations.
    let mut info = 1_i32;

    let safmin = dlamch_safe_min();
    let eps = dlamch_precision();
    let smlnum = safmin / eps;
    let rmin = smlnum.sqrt();

    let d = FortranSlice::new(d);
    let e = FortranSlice::new(e);

    // Tests for relative accuracy.
    let mut yesrel = true;
    let mut offdig = ZERO;
    let mut tmp = d.get1(1).abs().sqrt();
    if tmp < rmin {
        yesrel = false;
    }
    if yesrel {
        for i in 2..=n {
            let tmp2 = d.get1(i).abs().sqrt();
            if tmp2 < rmin {
                yesrel = false;
                break;
            }
            let offdig2 = e.get1(i - 1).abs() / (tmp * tmp2);
            if offdig + offdig2 >= RELCOND {
                yesrel = false;
                break;
            }
            tmp = tmp2;
            offdig = offdig2;
        }
    }

    if yesrel {
        info = 0;
    }

    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrr_accepts_scaled_diagonal_dominance() {
        let d = [4.0, 5.0, 6.0];
        let e = [0.1, 0.1, 0.0];
        assert_eq!(dlarrr(3, &d, &e), 0);
    }

    #[test]
    fn test_dlarrr_rejects_poor_relative_accuracy_case() {
        let d = [1.0, 1.0];
        let e = [1.5, 0.0];
        assert_eq!(dlarrr(2, &d, &e), 1);
    }

    #[test]
    fn test_dlarrr_quick_return_for_empty_matrix() {
        assert_eq!(dlarrr(0, &[], &[]), 0);
    }
}
