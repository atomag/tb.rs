use crate::Real;

use super::support::disnan;

pub(crate) fn dlaneg(
    n: usize,
    d: &[Real],
    lld: &[Real],
    sigma: Real,
    _pivmin: Real,
    r: usize,
) -> i32 {
    const ZERO: Real = 0.0;
    const ONE: Real = 1.0;
    const BLKLEN: usize = 128;

    let mut negcnt = 0_i32;
    let mut t = -sigma;
    let upper_end = r.saturating_sub(1);
    let mut bj = 1usize;
    while bj <= upper_end {
        let mut neg1 = 0_i32;
        let bsav = t;
        let stop = (bj + BLKLEN - 1).min(upper_end);
        for j in bj..=stop {
            let dplus = d[j - 1] + t;
            if dplus < ZERO {
                neg1 += 1;
            }
            let tmp = t / dplus;
            t = tmp * lld[j - 1] - sigma;
        }
        if disnan(t) {
            neg1 = 0;
            t = bsav;
            for j in bj..=stop {
                let dplus = d[j - 1] + t;
                if dplus < ZERO {
                    neg1 += 1;
                }
                let mut tmp = t / dplus;
                if disnan(tmp) {
                    tmp = ONE;
                }
                t = tmp * lld[j - 1] - sigma;
            }
        }
        negcnt += neg1;
        bj += BLKLEN;
    }

    let mut p = d[n - 1] - sigma;
    if n > 1 && r <= n - 1 {
        let mut bj = n - 1;
        loop {
            if bj < r {
                break;
            }
            let mut neg2 = 0_i32;
            let bsav = p;
            let stop = r.max(bj.saturating_sub(BLKLEN - 1));
            for j in (stop..=bj).rev() {
                let dminus = lld[j - 1] + p;
                if dminus < ZERO {
                    neg2 += 1;
                }
                let tmp = p / dminus;
                p = tmp * d[j - 1] - sigma;
            }
            if disnan(p) {
                neg2 = 0;
                p = bsav;
                for j in (stop..=bj).rev() {
                    let dminus = lld[j - 1] + p;
                    if dminus < ZERO {
                        neg2 += 1;
                    }
                    let mut tmp = p / dminus;
                    if disnan(tmp) {
                        tmp = ONE;
                    }
                    p = tmp * d[j - 1] - sigma;
                }
            }
            negcnt += neg2;
            if bj < BLKLEN || stop == r {
                break;
            }
            bj -= BLKLEN;
        }
    }

    let gamma = (t + sigma) + p;
    if gamma < ZERO {
        negcnt += 1;
    }
    negcnt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlaneg_counts_diagonal_case() {
        let d = [1.0, 3.0, 5.0];
        let lld = [0.0, 0.0];
        assert_eq!(dlaneg(3, &d, &lld, 4.0, 0.0, 2), 2);
    }

    #[test]
    fn test_dlaneg_counts_none_below_shift() {
        let d = [2.0, 4.0];
        let lld = [0.0];
        assert_eq!(dlaneg(2, &d, &lld, 1.0, 0.0, 1), 0);
    }
}
