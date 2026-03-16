//! Literal translation of LAPACK `DLAEBZ`.

use crate::Real;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DlaebzResult {
    pub(crate) mout: usize,
    pub(crate) info: i32,
}

#[inline]
fn idx2(ld: usize, row: usize, col: usize) -> usize {
    debug_assert!(row >= 1);
    debug_assert!(col >= 1 && col <= 2);
    (col - 1) * ld + (row - 1)
}

#[inline]
fn get_real2(values: &[Real], ld: usize, row: usize, col: usize) -> Real {
    values[idx2(ld, row, col)]
}

#[inline]
fn set_real2(values: &mut [Real], ld: usize, row: usize, col: usize, value: Real) {
    let slot = idx2(ld, row, col);
    values[slot] = value;
}

#[inline]
fn get_i322(values: &[i32], ld: usize, row: usize, col: usize) -> i32 {
    values[idx2(ld, row, col)]
}

#[inline]
fn set_i322(values: &mut [i32], ld: usize, row: usize, col: usize, value: i32) {
    let slot = idx2(ld, row, col);
    values[slot] = value;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaebz(
    ijob: i32,
    nitmax: i32,
    n: usize,
    mmax: usize,
    minp: usize,
    nbmin: usize,
    abstol: Real,
    reltol: Real,
    pivmin: Real,
    d: &[Real],
    _e: &[Real],
    e2: &[Real],
    nval: &mut [i32],
    ab: &mut [Real],
    c: &mut [Real],
    nab: &mut [i32],
    work: &mut [Real],
    iwork: &mut [i32],
) -> DlaebzResult {
    const ZERO: Real = 0.0;
    const TWO: Real = 2.0;
    const HALF: Real = 1.0 / TWO;

    debug_assert!(d.len() >= n);
    debug_assert!(e2.len() >= n.saturating_sub(1));
    debug_assert!(ab.len() >= 2 * mmax);
    debug_assert!(nab.len() >= 2 * mmax);
    debug_assert!(c.len() >= mmax);
    debug_assert!(work.len() >= mmax);
    debug_assert!(iwork.len() >= mmax);
    debug_assert!(nval.len() >= minp || ijob != 3);

    let mut info = 0_i32;
    if ijob < 1 || ijob > 3 {
        info = -1;
        return DlaebzResult { mout: 0, info };
    }
    if n == 0 {
        return DlaebzResult::default();
    }

    if ijob == 1 {
        let mut mout = 0usize;
        for ji in 1..=minp {
            for jp in 1..=2 {
                let mut tmp1 = d[0] - get_real2(ab, mmax, ji, jp);
                if tmp1.abs() < pivmin {
                    tmp1 = -pivmin;
                }
                set_i322(nab, mmax, ji, jp, 0);
                if tmp1 <= ZERO {
                    set_i322(nab, mmax, ji, jp, 1);
                }
                for j in 2..=n {
                    tmp1 = d[j - 1] - e2[j - 2] / tmp1 - get_real2(ab, mmax, ji, jp);
                    if tmp1.abs() < pivmin {
                        tmp1 = -pivmin;
                    }
                    if tmp1 <= ZERO {
                        let count = get_i322(nab, mmax, ji, jp) + 1;
                        set_i322(nab, mmax, ji, jp, count);
                    }
                }
            }
            let delta = get_i322(nab, mmax, ji, 2) - get_i322(nab, mmax, ji, 1);
            if delta > 0 {
                mout += delta as usize;
            }
        }
        return DlaebzResult { mout, info };
    }

    // Intervals 1..KF-1 converged, KF..KL still active.
    let mut kf = 1usize;
    let mut kl = minp;

    if ijob == 2 {
        for ji in 1..=minp {
            c[ji - 1] = HALF * (get_real2(ab, mmax, ji, 1) + get_real2(ab, mmax, ji, 2));
        }
    }

    let iters = nitmax.max(0) as usize;
    for _ in 0..iters {
        if kf > kl {
            break;
        }

        if kl - kf + 1 >= nbmin && nbmin > 0 {
            for ji in kf..=kl {
                work[ji - 1] = d[0] - c[ji - 1];
                iwork[ji - 1] = 0;
                if work[ji - 1] <= pivmin {
                    iwork[ji - 1] = 1;
                    work[ji - 1] = work[ji - 1].min(-pivmin);
                }
                for j in 2..=n {
                    work[ji - 1] = d[j - 1] - e2[j - 2] / work[ji - 1] - c[ji - 1];
                    if work[ji - 1] <= pivmin {
                        iwork[ji - 1] += 1;
                        work[ji - 1] = work[ji - 1].min(-pivmin);
                    }
                }
            }

            if ijob <= 2 {
                let mut klnew = kl;
                for ji in kf..=kl {
                    let nab1 = get_i322(nab, mmax, ji, 1);
                    let nab2 = get_i322(nab, mmax, ji, 2);
                    iwork[ji - 1] = nab2.min(nab1.max(iwork[ji - 1]));

                    if iwork[ji - 1] == nab2 {
                        set_real2(ab, mmax, ji, 2, c[ji - 1]);
                    } else if iwork[ji - 1] == nab1 {
                        set_real2(ab, mmax, ji, 1, c[ji - 1]);
                    } else {
                        klnew += 1;
                        if klnew <= mmax {
                            set_real2(ab, mmax, klnew, 2, get_real2(ab, mmax, ji, 2));
                            set_i322(nab, mmax, klnew, 2, get_i322(nab, mmax, ji, 2));
                            set_real2(ab, mmax, klnew, 1, c[ji - 1]);
                            set_i322(nab, mmax, klnew, 1, iwork[ji - 1]);
                            set_real2(ab, mmax, ji, 2, c[ji - 1]);
                            set_i322(nab, mmax, ji, 2, iwork[ji - 1]);
                        } else {
                            info = mmax as i32 + 1;
                        }
                    }
                }
                if info != 0 {
                    return DlaebzResult { mout: kl, info };
                }
                kl = klnew;
            } else {
                for ji in kf..=kl {
                    if iwork[ji - 1] <= nval[ji - 1] {
                        set_real2(ab, mmax, ji, 1, c[ji - 1]);
                        set_i322(nab, mmax, ji, 1, iwork[ji - 1]);
                    }
                    if iwork[ji - 1] >= nval[ji - 1] {
                        set_real2(ab, mmax, ji, 2, c[ji - 1]);
                        set_i322(nab, mmax, ji, 2, iwork[ji - 1]);
                    }
                }
            }
        } else {
            let mut klnew = kl;
            for ji in kf..=kl {
                let tmp1 = c[ji - 1];
                let mut tmp2 = d[0] - tmp1;
                let mut itmp1 = 0_i32;
                if tmp2 <= pivmin {
                    itmp1 = 1;
                    tmp2 = tmp2.min(-pivmin);
                }
                for j in 2..=n {
                    tmp2 = d[j - 1] - e2[j - 2] / tmp2 - tmp1;
                    if tmp2 <= pivmin {
                        itmp1 += 1;
                        tmp2 = tmp2.min(-pivmin);
                    }
                }

                if ijob <= 2 {
                    let nab1 = get_i322(nab, mmax, ji, 1);
                    let nab2 = get_i322(nab, mmax, ji, 2);
                    itmp1 = nab2.min(nab1.max(itmp1));

                    if itmp1 == nab2 {
                        set_real2(ab, mmax, ji, 2, tmp1);
                    } else if itmp1 == nab1 {
                        set_real2(ab, mmax, ji, 1, tmp1);
                    } else if klnew < mmax {
                        klnew += 1;
                        set_real2(ab, mmax, klnew, 2, get_real2(ab, mmax, ji, 2));
                        set_i322(nab, mmax, klnew, 2, nab2);
                        set_real2(ab, mmax, klnew, 1, tmp1);
                        set_i322(nab, mmax, klnew, 1, itmp1);
                        set_real2(ab, mmax, ji, 2, tmp1);
                        set_i322(nab, mmax, ji, 2, itmp1);
                    } else {
                        info = mmax as i32 + 1;
                        return DlaebzResult { mout: kl, info };
                    }
                } else {
                    if itmp1 <= nval[ji - 1] {
                        set_real2(ab, mmax, ji, 1, tmp1);
                        set_i322(nab, mmax, ji, 1, itmp1);
                    }
                    if itmp1 >= nval[ji - 1] {
                        set_real2(ab, mmax, ji, 2, tmp1);
                        set_i322(nab, mmax, ji, 2, itmp1);
                    }
                }
            }
            kl = klnew;
        }

        let mut kfnew = kf;
        for ji in kf..=kl {
            let mut tmp1 = (get_real2(ab, mmax, ji, 2) - get_real2(ab, mmax, ji, 1)).abs();
            let tmp2 = get_real2(ab, mmax, ji, 2)
                .abs()
                .max(get_real2(ab, mmax, ji, 1).abs());
            tmp1 = tmp1.max(0.0);
            if tmp1 < abstol.max(pivmin).max(reltol * tmp2)
                || get_i322(nab, mmax, ji, 1) >= get_i322(nab, mmax, ji, 2)
            {
                if ji > kfnew {
                    let ab1 = get_real2(ab, mmax, ji, 1);
                    let ab2 = get_real2(ab, mmax, ji, 2);
                    let nab1 = get_i322(nab, mmax, ji, 1);
                    let nab2 = get_i322(nab, mmax, ji, 2);
                    set_real2(ab, mmax, ji, 1, get_real2(ab, mmax, kfnew, 1));
                    set_real2(ab, mmax, ji, 2, get_real2(ab, mmax, kfnew, 2));
                    set_i322(nab, mmax, ji, 1, get_i322(nab, mmax, kfnew, 1));
                    set_i322(nab, mmax, ji, 2, get_i322(nab, mmax, kfnew, 2));
                    set_real2(ab, mmax, kfnew, 1, ab1);
                    set_real2(ab, mmax, kfnew, 2, ab2);
                    set_i322(nab, mmax, kfnew, 1, nab1);
                    set_i322(nab, mmax, kfnew, 2, nab2);
                    if ijob == 3 {
                        nval.swap(ji - 1, kfnew - 1);
                    }
                }
                kfnew += 1;
            }
        }
        kf = kfnew;

        if kf <= kl {
            for ji in kf..=kl {
                c[ji - 1] = HALF * (get_real2(ab, mmax, ji, 1) + get_real2(ab, mmax, ji, 2));
            }
        }

        if kf > kl {
            break;
        }
    }

    info = kl.saturating_add(1).saturating_sub(kf) as i32;
    DlaebzResult { mout: kl, info }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlaebz_ijob1_counts_diagonal_interval() {
        let d = [1.0, 3.0, 5.0];
        let e = [0.0, 0.0, 0.0];
        let e2 = [0.0, 0.0];
        let mut nval = [0];
        let mut ab = [1.5, 4.5];
        let mut c = [0.0];
        let mut nab = [0, 0];
        let mut work = [0.0];
        let mut iwork = [0];
        let result = dlaebz(
            1, 0, 3, 1, 1, 0, 0.0, 0.0, 1e-12, &d, &e, &e2, &mut nval, &mut ab, &mut c, &mut nab,
            &mut work, &mut iwork,
        );
        assert_eq!(result.info, 0);
        assert_eq!(result.mout, 1);
        assert_eq!(nab, [1, 2]);
    }

    #[test]
    fn test_dlaebz_ijob2_refines_to_single_eigenvalue_intervals() {
        let d = [1.0, 3.0, 5.0];
        let e = [0.0, 0.0, 0.0];
        let e2 = [0.0, 0.0];

        let mmax = 6usize;
        let mut nval = [0];
        let mut ab = vec![0.0; 2 * mmax];
        set_real2(&mut ab, mmax, 1, 1, 0.0);
        set_real2(&mut ab, mmax, 1, 2, 6.0);
        let mut c = vec![0.0; mmax];
        let mut nab = vec![0; 2 * mmax];
        let mut work = vec![0.0; mmax];
        let mut iwork = vec![0; mmax];

        let counts = dlaebz(
            1, 0, 3, mmax, 1, 0, 0.0, 0.0, 1e-12, &d, &e, &e2, &mut nval, &mut ab, &mut c,
            &mut nab, &mut work, &mut iwork,
        );
        assert_eq!(counts.info, 0);
        assert_eq!(counts.mout, 3);
        assert_eq!(get_i322(&nab, mmax, 1, 1), 0);
        assert_eq!(get_i322(&nab, mmax, 1, 2), 3);

        let refined = dlaebz(
            2, 64, 3, mmax, 1, 0, 1e-12, 1e-12, 1e-12, &d, &e, &e2, &mut nval, &mut ab, &mut c,
            &mut nab, &mut work, &mut iwork,
        );
        assert_eq!(refined.info, 0);
        assert_eq!(refined.mout, 3);

        let mut mids: Vec<Real> = Vec::new();
        for i in 1..=refined.mout {
            assert_eq!(get_i322(&nab, mmax, i, 2) - get_i322(&nab, mmax, i, 1), 1);
            mids.push(0.5 * (get_real2(&ab, mmax, i, 1) + get_real2(&ab, mmax, i, 2)));
        }
        mids.sort_by(|a, b| a.total_cmp(b));

        assert!((mids[0] - 1.0).abs() < 1e-10);
        assert!((mids[1] - 3.0).abs() < 1e-10);
        assert!((mids[2] - 5.0).abs() < 1e-10);
    }
}
