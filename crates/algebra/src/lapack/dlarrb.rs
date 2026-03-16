//! Literal translation of LAPACK `DLARRB`.

use crate::Real;

use super::dlaneg::dlaneg;

pub(crate) fn dlarrb(
    n: usize,
    d: &[Real],
    lld: &[Real],
    ifirst: usize,
    ilast: usize,
    rtol1: Real,
    rtol2: Real,
    offset: usize,
    w: &mut [Real],
    wgap: &mut [Real],
    werr: &mut [Real],
    work: &mut [Real],
    iwork: &mut [i32],
    pivmin: Real,
    spdiam: Real,
    twist: usize,
) -> i32 {
    const ZERO: Real = 0.0;
    const TWO: Real = 2.0;
    const HALF: Real = 0.5;

    let info = 0_i32;
    if n == 0 {
        return info;
    }

    let maxitr = (((spdiam + pivmin).ln() - pivmin.ln()) / TWO.ln()) as i32 + 2;
    let mnwdth = TWO * pivmin;

    let mut r = twist;
    if r < 1 || r > n {
        r = n;
    }

    let mut i1 = ifirst;
    let mut nint = 0_i32;
    let mut prev = 0usize;

    let mut rgap = wgap[i1 - offset - 1];
    for i in i1..=ilast {
        let k = 2 * i;
        let ii = i - offset;
        let ii0 = ii - 1;
        let mut left = w[ii0] - werr[ii0];
        let mut right = w[ii0] + werr[ii0];
        let lgap = rgap;
        rgap = wgap[ii0];
        let gap = lgap.min(rgap);

        let mut back = werr[ii0];
        loop {
            let negcnt = dlaneg(n, d, lld, left, pivmin, r);
            if negcnt <= i as i32 - 1 {
                break;
            }
            left -= back;
            back = TWO * back;
        }

        back = werr[ii0];
        let mut negcnt;
        loop {
            negcnt = dlaneg(n, d, lld, right, pivmin, r);
            if negcnt >= i as i32 {
                break;
            }
            right += back;
            back = TWO * back;
        }

        let width = HALF * (left - right).abs();
        let tmp = left.abs().max(right.abs());
        let cvrgd = (rtol1 * gap).max(rtol2 * tmp);
        if width <= cvrgd || width <= mnwdth {
            iwork[k - 2] = -1;
            if i == i1 && i < ilast {
                i1 = i + 1;
            }
            if prev >= i1 && i <= ilast {
                iwork[2 * prev - 2] = (i + 1) as i32;
            }
        } else {
            prev = i;
            nint += 1;
            iwork[k - 2] = (i + 1) as i32;
            iwork[k - 1] = negcnt;
        }
        work[k - 2] = left;
        work[k - 1] = right;
    }

    let mut iter = 0_i32;
    while nint > 0 && iter <= maxitr {
        prev = i1.saturating_sub(1);
        let mut i = i1;
        let olnint = nint;

        for _ in 0..(olnint as usize) {
            let k = 2 * i;
            let ii = i - offset;
            let ii0 = ii - 1;
            let rgap = wgap[ii0];
            let mut lgap = rgap;
            if ii > 1 {
                lgap = wgap[ii0 - 1];
            }
            let gap = lgap.min(rgap);
            let next = iwork[k - 2] as usize;
            let left = work[k - 2];
            let right = work[k - 1];
            let mid = HALF * (left + right);

            let width = right - mid;
            let tmp = left.abs().max(right.abs());
            let cvrgd = (rtol1 * gap).max(rtol2 * tmp);
            if width <= cvrgd || width <= mnwdth || iter == maxitr {
                nint -= 1;
                iwork[k - 2] = 0;
                if i1 == i {
                    i1 = next;
                } else if prev >= i1 {
                    iwork[2 * prev - 2] = next as i32;
                }
                i = next;
                continue;
            }
            prev = i;

            let negcnt = dlaneg(n, d, lld, mid, pivmin, r);
            if negcnt <= i as i32 - 1 {
                work[k - 2] = mid;
            } else {
                work[k - 1] = mid;
            }
            i = next;
        }
        iter += 1;
    }

    for i in ifirst..=ilast {
        let k = 2 * i;
        let ii = i - offset;
        let ii0 = ii - 1;
        if iwork[k - 2] == 0 {
            w[ii0] = HALF * (work[k - 2] + work[k - 1]);
            werr[ii0] = work[k - 1] - w[ii0];
        }
    }

    for i in (ifirst + 1)..=ilast {
        let ii = i - offset;
        let ii0 = ii - 1;
        wgap[ii0 - 1] = ZERO.max(w[ii0] - werr[ii0] - w[ii0 - 1] - werr[ii0 - 1]);
    }

    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrb_refines_intervals_for_diagonal_tridiagonal() {
        let d = [1.0, 3.0, 5.0];
        let lld = [0.0, 0.0];
        let mut w = [0.8, 2.9, 5.2];
        let mut wgap = [2.0, 2.0, 2.0];
        let mut werr = [0.4, 0.4, 0.4];
        let mut work = [0.0; 6];
        let mut iwork = [0; 6];
        let initial_werr = werr;

        let info = dlarrb(
            3, &d, &lld, 1, 3, 1e-14, 1e-14, 0, &mut w, &mut wgap, &mut werr, &mut work,
            &mut iwork, 1e-12, 4.0, 3,
        );

        assert_eq!(info, 0);
        assert!((w[0] - 1.0).abs() < 1e-10);
        assert!((w[1] - 3.0).abs() < 1e-10);
        assert!((w[2] - 5.0).abs() < 1e-10);
        assert!(werr[0] < initial_werr[0]);
        assert!(werr[1] < initial_werr[1]);
        assert!(werr[2] < initial_werr[2]);
        assert!(wgap[0] > 1.5);
        assert!(wgap[1] > 1.5);
    }

    #[test]
    fn test_dlarrb_refines_intervals_for_coupled_two_by_two() {
        // LDL^T factors for [[2, 1], [1, 2]] with eigenvalues 1 and 3.
        let d = [2.0, 1.5];
        let lld = [0.5];
        let mut w = [0.9, 3.1];
        let mut wgap = [2.0, 2.0];
        let mut werr = [0.3, 0.3];
        let mut work = [0.0; 4];
        let mut iwork = [0; 4];

        let info = dlarrb(
            2, &d, &lld, 1, 2, 1e-14, 1e-14, 0, &mut w, &mut wgap, &mut werr, &mut work,
            &mut iwork, 1e-12, 4.0, 2,
        );

        assert_eq!(info, 0);
        assert!(w[0] < w[1]);
        assert!((w[0] - 1.0).abs() < 1e-10);
        assert!((w[1] - 3.0).abs() < 1e-10);
        assert!(werr[0] < 1e-8);
        assert!(werr[1] < 1e-8);
        assert!(wgap[0] > 1.5);
    }
}
