use crate::Real;

use super::support::dlamch;

pub(crate) fn dlarrk(
    n: usize,
    iw: usize,
    gl: Real,
    gu: Real,
    d: &[Real],
    e2: &[Real],
    pivmin: Real,
    reltol: Real,
) -> (Real, Real, i32) {
    const HALF: Real = 0.5;
    const TWO: Real = 2.0;
    const FUDGE: Real = TWO;
    const ZERO: Real = 0.0;

    if n == 0 {
        return (ZERO, ZERO, 0);
    }

    let eps = dlamch("P");
    let tnorm = gl.abs().max(gu.abs());
    let rtoli = reltol;
    let atoli = FUDGE * TWO * pivmin;
    let itmax = (((tnorm + pivmin).ln() - pivmin.ln()) / TWO.ln()) as i32 + 2;

    let mut info = -1_i32;
    let mut left = gl - FUDGE * tnorm * eps * n as Real - FUDGE * TWO * pivmin;
    let mut right = gu + FUDGE * tnorm * eps * n as Real + FUDGE * TWO * pivmin;
    let mut it = 0_i32;

    loop {
        let tmp1 = (right - left).abs();
        let tmp2 = right.abs().max(left.abs());
        if tmp1 < atoli.max(pivmin).max(rtoli * tmp2) {
            info = 0;
            break;
        }
        if it > itmax {
            break;
        }
        it += 1;
        let mid = HALF * (left + right);
        let mut negcnt = 0usize;
        let mut tmp1 = d[0] - mid;
        if tmp1.abs() < pivmin {
            tmp1 = -pivmin;
        }
        if tmp1 <= ZERO {
            negcnt += 1;
        }
        for i in 1..n {
            tmp1 = d[i] - e2[i - 1] / tmp1 - mid;
            if tmp1.abs() < pivmin {
                tmp1 = -pivmin;
            }
            if tmp1 <= ZERO {
                negcnt += 1;
            }
        }
        if negcnt >= iw {
            right = mid;
        } else {
            left = mid;
        }
    }

    let w = HALF * (left + right);
    let werr = HALF * (right - left).abs();
    (w, werr, info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrk_finds_diagonal_eigenvalue() {
        let d = [1.0, 3.0, 5.0];
        let e2 = [0.0, 0.0];
        let (w, werr, info) = dlarrk(3, 2, 0.5, 3.5, &d, &e2, 1e-12, 1e-12);
        assert_eq!(info, 0);
        assert!((w - 3.0).abs() < 1e-10);
        assert!(werr >= 0.0);
    }
}
