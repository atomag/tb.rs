use crate::Real;

pub(crate) fn dlarrj(
    n: usize,
    d: &[Real],
    e2: &[Real],
    ifirst: usize,
    ilast: usize,
    rtol: Real,
    offset: usize,
    w: &mut [Real],
    werr: &mut [Real],
    work: &mut [Real],
    iwork: &mut [i32],
    pivmin: Real,
    spdiam: Real,
) -> i32 {
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const HALF: Real = 0.5;

    let info = 0_i32;
    if n == 0 {
        return info;
    }

    let maxitr = (((spdiam + pivmin).ln() - pivmin.ln()) / TWO.ln()) as i32 + 2;
    let mut i1 = ifirst;
    let i2 = ilast;
    let mut nint = 0_i32;
    let mut prev = 0usize;

    for i in i1..=i2 {
        let k = 2 * i;
        let ii = i - offset - 1;
        let mut left = w[ii] - werr[ii];
        let mid = w[ii];
        let mut right = w[ii] + werr[ii];
        let width = right - mid;
        let tmp = left.abs().max(right.abs());

        if width < rtol * tmp {
            iwork[k - 2] = -1;
            if i == i1 && i < i2 {
                i1 = i + 1;
            }
            if prev >= i1 && i <= i2 {
                iwork[2 * prev - 2] = (i + 1) as i32;
            }
        } else {
            prev = i;
            let mut fac = ONE;
            loop {
                let cnt = sturm_count(n, d, e2, left);
                if cnt <= i - 1 {
                    break;
                }
                left -= werr[ii] * fac;
                fac = TWO * fac;
            }
            fac = ONE;
            loop {
                let cnt = sturm_count(n, d, e2, right);
                if cnt >= i {
                    iwork[k - 1] = cnt as i32;
                    break;
                }
                right += werr[ii] * fac;
                fac = TWO * fac;
            }
            nint += 1;
            iwork[k - 2] = (i + 1) as i32;
        }
        work[k - 2] = left;
        work[k - 1] = right;
    }

    let savi1 = i1;
    let mut iter = 0_i32;
    while nint > 0 && iter <= maxitr {
        prev = i1.saturating_sub(1);
        let mut i = i1;
        let olnint = nint;
        for _ in 0..olnint {
            let k = 2 * i;
            let next = iwork[k - 2].max(0) as usize;
            let left = work[k - 2];
            let right = work[k - 1];
            let mid = HALF * (left + right);
            let width = right - mid;
            let tmp = left.abs().max(right.abs());

            if width < rtol * tmp || iter == maxitr {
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
            let cnt = sturm_count(n, d, e2, mid);
            if cnt <= i - 1 {
                work[k - 2] = mid;
            } else {
                work[k - 1] = mid;
            }
            i = next;
        }
        iter += 1;
    }

    for i in savi1..=ilast {
        let k = 2 * i;
        let ii = i - offset - 1;
        if iwork[k - 2] == 0 {
            w[ii] = HALF * (work[k - 2] + work[k - 1]);
            werr[ii] = work[k - 1] - w[ii];
        }
    }

    info
}

fn sturm_count(n: usize, d: &[Real], e2: &[Real], shift: Real) -> usize {
    let mut cnt = 0usize;
    let mut dplus = d[0] - shift;
    if dplus < 0.0 {
        cnt += 1;
    }
    for j in 1..n {
        dplus = d[j] - shift - e2[j - 1] / dplus;
        if dplus < 0.0 {
            cnt += 1;
        }
    }
    cnt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrj_refines_diagonal_eigenvalues() {
        let d = [1.0, 5.0];
        let e2 = [0.0];
        let mut w = [0.9, 5.1];
        let mut werr = [0.2, 0.2];
        let mut work = [0.0; 4];
        let mut iwork = [0; 4];
        let info = dlarrj(
            2, &d, &e2, 1, 2, 1e-12, 0, &mut w, &mut werr, &mut work, &mut iwork, 1e-12, 4.0,
        );
        assert_eq!(info, 0);
        assert!((w[0] - 1.0).abs() < 1e-10);
        assert!((w[1] - 5.0).abs() < 1e-10);
    }
}
