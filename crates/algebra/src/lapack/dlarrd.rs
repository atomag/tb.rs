//! Literal translation of LAPACK `DLARRD`.

use crate::Real;

use super::dlaebz::dlaebz;
use super::fortran::lsame;
use super::support::{dlamch, ilaenv};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const HALF: Real = ONE / TWO;
const FUDGE: Real = TWO;

const ALLRNG: i32 = 1;
const VALRNG: i32 = 2;
const INDRNG: i32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DlarrdResult {
    pub(crate) m: usize,
    pub(crate) wl: Real,
    pub(crate) wu: Real,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlarrd(
    range: char,
    order: char,
    n: usize,
    vl: Real,
    vu: Real,
    il: usize,
    iu: usize,
    gers: &[Real],
    reltol: Real,
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    pivmin: Real,
    nsplit: usize,
    isplit: &[i32],
    w: &mut [Real],
    werr: &mut [Real],
    iblock: &mut [i32],
    indexw: &mut [i32],
    work: &mut [Real],
    iwork: &mut [i32],
) -> DlarrdResult {
    debug_assert!(gers.len() >= 2 * n);
    debug_assert!(d.len() >= n);
    debug_assert!(e.len() + 1 >= n);
    debug_assert!(e2.len() + 1 >= n);
    debug_assert!(isplit.len() >= nsplit);
    debug_assert!(w.len() >= n);
    debug_assert!(werr.len() >= n);
    debug_assert!(iblock.len() >= n);
    debug_assert!(indexw.len() >= n);
    debug_assert!(work.len() >= 4 * n.max(1));
    debug_assert!(iwork.len() >= 3 * n.max(1));

    let mut result = DlarrdResult::default();
    if n == 0 {
        return result;
    }

    let mut irange = if lsame(range, 'A') {
        ALLRNG
    } else if lsame(range, 'V') {
        VALRNG
    } else if lsame(range, 'I') {
        INDRNG
    } else {
        0
    };

    let mut info = 0_i32;
    if irange <= 0 {
        info = -1;
    } else if !(lsame(order, 'B') || lsame(order, 'E')) {
        info = -2;
    } else if irange == VALRNG {
        if vl >= vu {
            info = -5;
        }
    } else if irange == INDRNG && (il < 1 || il > n.max(1)) {
        info = -6;
    } else if irange == INDRNG && (iu < n.min(il) || iu > n) {
        info = -7;
    }
    if info != 0 {
        result.info = info;
        return result;
    }

    let mut ncnvrg = false;
    let mut toofew = false;

    if irange == INDRNG && il == 1 && iu == n {
        irange = ALLRNG;
    }

    let eps = dlamch("P");
    let uflow = dlamch("U");

    if n == 1 {
        let selected = irange == ALLRNG
            || (irange == VALRNG && d[0] > vl && d[0] <= vu)
            || (irange == INDRNG && il == 1 && iu == 1);
        if selected {
            result.m = 1;
            w[0] = d[0];
            werr[0] = ZERO;
            iblock[0] = 1;
            indexw[0] = 1;
        }
        return result;
    }

    let mut nb = ilaenv(1, "DSTEBZ", " ", n as i32, -1, -1, -1).max(0) as usize;
    if nb <= 1 {
        nb = 0;
    }

    let mut gl = d[0];
    let mut gu = d[0];
    for i in 1..=n {
        gl = gl.min(gers[2 * i - 2]);
        gu = gu.max(gers[2 * i - 1]);
    }
    let tnorm = gl.abs().max(gu.abs());
    gl -= FUDGE * tnorm * eps * n as Real + FUDGE * TWO * pivmin;
    gu += FUDGE * tnorm * eps * n as Real + FUDGE * TWO * pivmin;

    let rtoli = reltol;
    let atoli = FUDGE * TWO * uflow + FUDGE * TWO * pivmin;

    let wl: Real;
    let wu: Real;
    let mut wlu = ZERO;
    let mut wul = ZERO;

    if irange == INDRNG {
        let itmax = (((tnorm + pivmin).ln() - pivmin.ln()) / TWO.ln()) as i32 + 2;

        work[n] = gl;
        work[n + 1] = gl;
        work[n + 2] = gu;
        work[n + 3] = gu;
        work[n + 4] = gl;
        work[n + 5] = gu;
        iwork[0] = -1;
        iwork[1] = -1;
        iwork[2] = n as i32 + 1;
        iwork[3] = n as i32 + 1;
        iwork[4] = il as i32 - 1;
        iwork[5] = iu as i32;

        let (work_head, work_tail) = work.split_at_mut(n);
        let (ab, c) = work_tail.split_at_mut(4);
        let c = &mut c[..2];
        let (nab, nval_tail) = iwork.split_at_mut(4);
        let nval = &mut nval_tail[..2];

        let dlaebz_result = dlaebz(
            3,
            itmax,
            n,
            2,
            2,
            nb,
            atoli,
            rtoli,
            pivmin,
            d,
            e,
            e2,
            nval,
            ab,
            c,
            nab,
            &mut w[..2],
            &mut iblock[..2],
        );
        if dlaebz_result.info != 0 {
            result.info = dlaebz_result.info;
            return result;
        }

        let (nwl_idx, nwu_idx) = if nval[1] == iu as i32 {
            wl = get_real2(ab, 2, 1, 1);
            wlu = get_real2(ab, 2, 1, 2);
            wu = get_real2(ab, 2, 2, 2);
            wul = get_real2(ab, 2, 2, 1);
            (get_i322(nab, 2, 1, 1), get_i322(nab, 2, 2, 2))
        } else {
            wl = get_real2(ab, 2, 2, 1);
            wlu = get_real2(ab, 2, 2, 2);
            wu = get_real2(ab, 2, 1, 2);
            wul = get_real2(ab, 2, 1, 1);
            (get_i322(nab, 2, 2, 1), get_i322(nab, 2, 1, 2))
        };
        let _ = work_head;

        if nwl_idx < 0 || nwl_idx >= n as i32 || nwu_idx < 1 || nwu_idx > n as i32 {
            result.info = 4;
            return result;
        }
    } else if irange == VALRNG {
        wl = vl;
        wu = vu;
    } else {
        wl = gl;
        wu = gu;
    }

    let mut m = 0usize;
    let mut iend = 0usize;
    let mut nwl = 0_i32;
    let mut nwu = 0_i32;

    for jblk in 1..=nsplit {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = isplit[jblk - 1] as usize;
        let in_block = iend - ioff;

        if in_block == 1 {
            let diag = d[ibegin - 1] - pivmin;
            if wl >= diag {
                nwl += 1;
            }
            if wu >= diag {
                nwu += 1;
            }
            if irange == ALLRNG || (wl < diag && wu >= diag) {
                m += 1;
                w[m - 1] = d[ibegin - 1];
                werr[m - 1] = ZERO;
                iblock[m - 1] = jblk as i32;
                indexw[m - 1] = 1;
            }
            continue;
        }

        gu = d[ibegin - 1];
        gl = d[ibegin - 1];
        for j in ibegin..=iend {
            gl = gl.min(gers[2 * j - 2]);
            gu = gu.max(gers[2 * j - 1]);
        }
        gl -= FUDGE * tnorm * eps * in_block as Real + FUDGE * pivmin;
        gu += FUDGE * tnorm * eps * in_block as Real + FUDGE * pivmin;

        if irange > ALLRNG {
            if gu < wl {
                nwl += in_block as i32;
                nwu += in_block as i32;
                continue;
            }
            gl = gl.max(wl);
            gu = gu.min(wu);
            if gl >= gu {
                continue;
            }
        }

        let (_, work_tail) = work.split_at_mut(n);
        let (ab, c_tail) = work_tail.split_at_mut(2 * in_block);
        let (c, _) = c_tail.split_at_mut(in_block);
        let (nab, _) = iwork.split_at_mut(2 * in_block);
        set_real2(ab, in_block, 1, 1, gl);
        set_real2(ab, in_block, 1, 2, gu);

        let mut idumma = [0_i32];
        let e_begin = ibegin - 1;
        let e_end = (e_begin + in_block).min(e.len());
        let e2_begin = ibegin - 1;
        let e2_end = e2_begin + in_block - 1;
        let d_block = &d[e_begin..iend];
        let e_block = &e[e_begin..e_end];
        let e2_block = &e2[e2_begin..e2_end];

        let first = dlaebz(
            1,
            0,
            in_block,
            in_block,
            1,
            nb,
            atoli,
            rtoli,
            pivmin,
            d_block,
            e_block,
            e2_block,
            &mut idumma,
            ab,
            c,
            nab,
            &mut w[m..],
            &mut iblock[m..],
        );
        if first.info != 0 {
            result.info = first.info;
            return result;
        }

        let im = first.mout as i32;
        nwl += get_i322(nab, in_block, 1, 1);
        nwu += get_i322(nab, in_block, 1, 2);
        let iwoff = m as i32 - get_i322(nab, in_block, 1, 1);

        let itmax = (((gu - gl + pivmin).ln() - pivmin.ln()) / TWO.ln()) as i32 + 2;
        let second = dlaebz(
            2,
            itmax,
            in_block,
            in_block,
            1,
            nb,
            atoli,
            rtoli,
            pivmin,
            d_block,
            e_block,
            e2_block,
            &mut idumma,
            ab,
            c,
            nab,
            &mut w[m..],
            &mut iblock[m..],
        );
        if second.info != 0 {
            result.info = second.info;
            return result;
        }

        let iout = second.mout;
        let iinfo = second.info;
        for j in 1..=iout {
            let tmp1 = HALF * (get_real2(ab, in_block, j, 1) + get_real2(ab, in_block, j, 2));
            let tmp2 = HALF * (get_real2(ab, in_block, j, 1) - get_real2(ab, in_block, j, 2)).abs();
            let ib = if j > iout.saturating_sub(iinfo as usize) {
                ncnvrg = true;
                -(jblk as i32)
            } else {
                jblk as i32
            };
            let je_start = get_i322(nab, in_block, j, 1) + 1 + iwoff;
            let je_end = get_i322(nab, in_block, j, 2) + iwoff;
            if je_start <= je_end {
                for je in je_start..=je_end {
                    let idx = (je - 1) as usize;
                    w[idx] = tmp1;
                    werr[idx] = tmp2;
                    indexw[idx] = je - iwoff;
                    iblock[idx] = ib;
                }
            }
        }

        m += im as usize;
    }

    if irange == INDRNG {
        let mut idiscl = il as i32 - 1 - nwl;
        let mut idiscu = nwu - iu as i32;

        if idiscl > 0 {
            let mut im = 0usize;
            for je in 1..=m {
                let idx = je - 1;
                if w[idx] <= wlu && idiscl > 0 {
                    idiscl -= 1;
                } else {
                    im += 1;
                    w[im - 1] = w[idx];
                    werr[im - 1] = werr[idx];
                    indexw[im - 1] = indexw[idx];
                    iblock[im - 1] = iblock[idx];
                }
            }
            m = im;
        }

        if idiscu > 0 {
            let mut im = m as i32 + 1;
            for je in (1..=m).rev() {
                let idx = je - 1;
                if w[idx] >= wul && idiscu > 0 {
                    idiscu -= 1;
                } else {
                    im -= 1;
                    let dst = (im - 1) as usize;
                    w[dst] = w[idx];
                    werr[dst] = werr[idx];
                    indexw[dst] = indexw[idx];
                    iblock[dst] = iblock[idx];
                }
            }
            let mut jee = 0usize;
            if im <= m as i32 {
                for je in im..=m as i32 {
                    let src = (je - 1) as usize;
                    jee += 1;
                    w[jee - 1] = w[src];
                    werr[jee - 1] = werr[src];
                    indexw[jee - 1] = indexw[src];
                    iblock[jee - 1] = iblock[src];
                }
            }
            m = (m as i32 - im + 1).max(0) as usize;
        }

        if idiscl > 0 || idiscu > 0 {
            if idiscl > 0 {
                let mut wkill = wu;
                for _ in 0..idiscl as usize {
                    let mut iw = 0usize;
                    for je in 1..=m {
                        let idx = je - 1;
                        if iblock[idx] != 0 && (w[idx] < wkill || iw == 0) {
                            iw = je;
                            wkill = w[idx];
                        }
                    }
                    if iw > 0 {
                        iblock[iw - 1] = 0;
                    }
                }
            }
            if idiscu > 0 {
                let mut wkill = wl;
                for _ in 0..idiscu as usize {
                    let mut iw = 0usize;
                    for je in 1..=m {
                        let idx = je - 1;
                        if iblock[idx] != 0 && (w[idx] >= wkill || iw == 0) {
                            iw = je;
                            wkill = w[idx];
                        }
                    }
                    if iw > 0 {
                        iblock[iw - 1] = 0;
                    }
                }
            }

            let mut im = 0usize;
            for je in 1..=m {
                let idx = je - 1;
                if iblock[idx] != 0 {
                    im += 1;
                    w[im - 1] = w[idx];
                    werr[im - 1] = werr[idx];
                    indexw[im - 1] = indexw[idx];
                    iblock[im - 1] = iblock[idx];
                }
            }
            m = im;
        }

        if idiscl < 0 || idiscu < 0 {
            toofew = true;
        }
    }

    if (irange == ALLRNG && m != n) || (irange == INDRNG && m != iu - il + 1) {
        toofew = true;
    }

    if lsame(order, 'E') && nsplit > 1 {
        for je in 1..m {
            let mut ie = 0usize;
            let mut tmp1 = w[je - 1];
            for j in (je + 1)..=m {
                if w[j - 1] < tmp1 {
                    ie = j;
                    tmp1 = w[j - 1];
                }
            }
            if ie != 0 {
                let tmp2 = werr[ie - 1];
                let itmp1 = iblock[ie - 1];
                let itmp2 = indexw[ie - 1];
                w[ie - 1] = w[je - 1];
                werr[ie - 1] = werr[je - 1];
                iblock[ie - 1] = iblock[je - 1];
                indexw[ie - 1] = indexw[je - 1];
                w[je - 1] = tmp1;
                werr[je - 1] = tmp2;
                iblock[je - 1] = itmp1;
                indexw[je - 1] = itmp2;
            }
        }
    }

    info = 0;
    if ncnvrg {
        info += 1;
    }
    if toofew {
        info += 2;
    }

    result.m = m;
    result.wl = wl;
    result.wu = wu;
    result.info = info;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlarrd_value_range_on_diagonal_blocks() {
        let n = 3usize;
        let d = [1.0, 3.0, 5.0];
        let e = [0.0, 0.0];
        let e2 = [0.0, 0.0];
        let gers = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0];
        let isplit = [1, 2, 3];

        let mut w = [0.0; 3];
        let mut werr = [0.0; 3];
        let mut iblock = [0; 3];
        let mut indexw = [0; 3];
        let mut work = [0.0; 12];
        let mut iwork = [0; 9];

        let result = dlarrd(
            'V',
            'E',
            n,
            1.5,
            5.0,
            1,
            3,
            &gers,
            1e-12,
            &d,
            &e,
            &e2,
            1e-12,
            3,
            &isplit,
            &mut w,
            &mut werr,
            &mut iblock,
            &mut indexw,
            &mut work,
            &mut iwork,
        );

        assert_eq!(result.info, 0);
        assert_eq!(result.m, 2);
        assert_eq!(result.wl, 1.5);
        assert_eq!(result.wu, 5.0);
        assert!((w[0] - 3.0).abs() < 1e-12);
        assert!((w[1] - 5.0).abs() < 1e-12);
        assert_eq!(iblock[0], 2);
        assert_eq!(iblock[1], 3);
    }

    #[test]
    fn test_dlarrd_index_range_finds_middle_eigenvalue() {
        let n = 3usize;
        let d = [1.0, 3.0, 5.0];
        let e = [0.0, 0.0];
        let e2 = [0.0, 0.0];
        let gers = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0];
        let isplit = [3, 0, 0];

        let mut w = [0.0; 3];
        let mut werr = [0.0; 3];
        let mut iblock = [0; 3];
        let mut indexw = [0; 3];
        let mut work = [0.0; 12];
        let mut iwork = [0; 9];

        let result = dlarrd(
            'I',
            'E',
            n,
            0.0,
            0.0,
            2,
            2,
            &gers,
            1e-12,
            &d,
            &e,
            &e2,
            1e-12,
            1,
            &isplit,
            &mut w,
            &mut werr,
            &mut iblock,
            &mut indexw,
            &mut work,
            &mut iwork,
        );

        assert_eq!(result.info, 0);
        assert_eq!(result.m, 1);
        assert!((w[0] - 3.0).abs() < 1e-10);
        assert_eq!(iblock[0], 1);
        assert_eq!(indexw[0], 2);
        assert!(result.wl <= 3.0);
        assert!(result.wu >= 3.0);
    }
}
