//! Literal translation of LAPACK `DLARRE`.

use crate::Real;

use super::dlarnv::dlarnv;
use super::dlarra::dlarra;
use super::dlarrb::dlarrb;
use super::dlarrc::dlarrc;
use super::dlarrd::dlarrd;
use super::dlarrk::dlarrk;
use super::dlasq2::dlasq2;
use super::support::dlamch;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const FOUR: Real = 4.0;
const HNDRD: Real = 100.0;
const PERT: Real = 8.0;
const HALF: Real = ONE / TWO;
const FOURTH: Real = ONE / FOUR;
const FAC: Real = HALF;
const MAXGROWTH: Real = 64.0;
const FUDGE: Real = 2.0;

const MAXTRY: usize = 6;
const ALLRNG: i32 = 1;
const INDRNG: i32 = 2;
const VALRNG: i32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DlarreResult {
    pub(crate) nsplit: usize,
    pub(crate) m: usize,
    pub(crate) pivmin: Real,
    pub(crate) info: i32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlarre(
    range: char,
    n: usize,
    vl: &mut Real,
    vu: &mut Real,
    il: usize,
    iu: usize,
    d: &mut [Real],
    e: &mut [Real],
    e2: &mut [Real],
    rtol1: Real,
    rtol2: Real,
    spltol: Real,
    nsplit: &mut usize,
    isplit: &mut [i32],
    m: &mut usize,
    w: &mut [Real],
    werr: &mut [Real],
    wgap: &mut [Real],
    iblock: &mut [i32],
    indexw: &mut [i32],
    gers: &mut [Real],
    work: &mut [Real],
    iwork: &mut [i32],
) -> DlarreResult {
    let mut info: i32 = 0;
    *nsplit = 0;
    *m = 0;
    let mut pivmin: Real = ZERO;

    if n == 0 {
        return DlarreResult {
            nsplit: *nsplit,
            m: *m,
            pivmin,
            info,
        };
    }

    let irange = if range == 'A' {
        ALLRNG
    } else if range == 'V' {
        VALRNG
    } else {
        // range == 'I'
        INDRNG
    };

    let safmin = dlamch("S");
    let eps = dlamch("P");
    let rtl = eps.sqrt();
    let bsrtol = eps.sqrt();

    // Handle n == 1 case
    if n == 1 {
        if (irange == ALLRNG)
            || ((irange == VALRNG) && (d[0] > *vl) && (d[0] <= *vu))
            || ((irange == INDRNG) && (il == 1) && (iu == 1))
        {
            *m = 1;
            w[0] = d[0];
            werr[0] = ZERO;
            wgap[0] = ZERO;
            iblock[0] = 1;
            indexw[0] = 1;
            gers[0] = d[0];
            gers[1] = d[0];
        }
        e[0] = ZERO;
        return DlarreResult {
            nsplit: *nsplit,
            m: *m,
            pivmin,
            info,
        };
    }

    // Compute Gerschgorin intervals and spectral diameter
    let mut gl = d[0];
    let mut gu = d[0];
    let mut eold: Real = ZERO;
    let mut emax: Real = ZERO;
    e[n - 1] = ZERO;

    for i in 1..=n {
        werr[i - 1] = ZERO;
        wgap[i - 1] = ZERO;
        let eabs = e[i - 1].abs();
        if eabs >= emax {
            emax = eabs;
        }
        let tmp1 = eabs + eold;
        gers[2 * (i - 1)] = d[i - 1] - tmp1;
        gl = gl.min(gers[2 * (i - 1)]);
        gers[2 * (i - 1) + 1] = d[i - 1] + tmp1;
        gu = gu.max(gers[2 * (i - 1) + 1]);
        eold = eabs;
    }

    pivmin = safmin * ONE.max(emax * emax);
    let mut spdiam = gu - gl;

    // Split the matrix
    let (nsplit_out, _iinfo) = dlarra(n, d, e, e2, spltol, spdiam, isplit);
    *nsplit = nsplit_out;

    let forceb = false;
    let mut usedqd = (irange == ALLRNG) && !forceb;

    let mut mm: usize = 0;

    if (irange == ALLRNG) && !forceb {
        *vl = gl;
        *vu = gu;
    } else {
        // Call DLARRD to find eigenvalues in the desired range
        let dlarrd_result = dlarrd(
            range, 'B', n, *vl, *vu, il, iu, gers, bsrtol, d, e, e2, pivmin, *nsplit, isplit, w,
            werr, iblock, indexw, work, iwork,
        );
        if dlarrd_result.info != 0 {
            info = -1;
            return DlarreResult {
                nsplit: *nsplit,
                m: *m,
                pivmin,
                info,
            };
        }
        mm = dlarrd_result.m;
        *vl = dlarrd_result.wl;
        *vu = dlarrd_result.wu;
        // Zero out entries beyond mm
        for i in mm..n {
            w[i] = ZERO;
            werr[i] = ZERO;
            iblock[i] = 0;
            indexw[i] = 0;
        }
    }

    // Main loop over unreduced blocks
    let mut ibegin: usize = 1; // 1-based
    let mut wbegin: usize = 1; // 1-based

    for jblk in 1..=*nsplit {
        let iend = isplit[jblk - 1] as usize; // 1-based
        let in_ = iend - ibegin + 1;

        // Handle single-element block
        if in_ == 1 {
            if (irange == ALLRNG)
                || ((irange == VALRNG) && (d[ibegin - 1] > *vl) && (d[ibegin - 1] <= *vu))
                || ((irange == INDRNG) && (iblock[wbegin - 1] == jblk as i32))
            {
                *m += 1;
                w[*m - 1] = d[ibegin - 1];
                werr[*m - 1] = ZERO;
                wgap[*m - 1] = ZERO;
                iblock[*m - 1] = jblk as i32;
                indexw[*m - 1] = 1;
                wbegin += 1;
            }
            e[iend - 1] = ZERO;
            ibegin = iend + 1;
            continue; // GO TO 170
        }

        e[iend - 1] = ZERO;

        // Compute local Gerschgorin interval
        gl = d[ibegin - 1];
        gu = d[ibegin - 1];
        for i in ibegin..=iend {
            gl = gl.min(gers[2 * (i - 1)]);
            gu = gu.max(gers[2 * (i - 1) + 1]);
        }
        spdiam = gu - gl;

        let mut mb: usize = 0;
        let mut wend: usize = wbegin;
        let mut indl: usize = 1;
        let mut indu: usize = in_;
        let mut sigma: Real = ZERO;

        if !((irange == ALLRNG) && !forceb) {
            mb = 0;
            let mut i = wbegin;
            while i <= mm {
                if iblock[i - 1] == jblk as i32 {
                    mb += 1;
                } else {
                    break;
                }
                i += 1;
            }

            if mb == 0 {
                e[iend - 1] = ZERO;
                ibegin = iend + 1;
                continue;
            } else {
                usedqd = (mb as Real > FAC * in_ as Real) && !forceb;
                wend = wbegin + mb - 1;
                sigma = ZERO;
                for i in wbegin..wend {
                    wgap[i - 1] = ZERO.max(w[i] - werr[i] - (w[i - 1] + werr[i - 1]));
                }
                wgap[wend - 1] = ZERO.max(*vu - sigma - (w[wend - 1] + werr[wend - 1]));
                indl = indexw[wbegin - 1] as usize;
                indu = indexw[wend - 1] as usize;
            }
        }

        // Compute ISLEFT and ISRGHT
        let isleft: Real;
        let isrght: Real;

        if ((irange == ALLRNG) && !forceb) || usedqd {
            let (tmp, tmp1, iinfo) = dlarrk(
                in_,
                1,
                gl,
                gu,
                &d[ibegin - 1..],
                &e2[ibegin - 1..],
                pivmin,
                rtl,
            );
            if iinfo != 0 {
                info = -1;
                return DlarreResult {
                    nsplit: *nsplit,
                    m: *m,
                    pivmin,
                    info,
                };
            }
            isleft = gl.max(tmp - tmp1 - HNDRD * eps * (tmp - tmp1).abs());

            let (tmp, tmp1, iinfo) = dlarrk(
                in_,
                in_,
                gl,
                gu,
                &d[ibegin - 1..],
                &e2[ibegin - 1..],
                pivmin,
                rtl,
            );
            if iinfo != 0 {
                info = -1;
                return DlarreResult {
                    nsplit: *nsplit,
                    m: *m,
                    pivmin,
                    info,
                };
            }
            isrght = gu.min(tmp + tmp1 + HNDRD * eps * (tmp + tmp1).abs());
            spdiam = isrght - isleft;
        } else {
            isleft = gl.max(
                w[wbegin - 1]
                    - werr[wbegin - 1]
                    - HNDRD * eps * (w[wbegin - 1] - werr[wbegin - 1]).abs(),
            );
            isrght = gu.min(
                w[wend - 1] + werr[wend - 1] + HNDRD * eps * (w[wend - 1] + werr[wend - 1]).abs(),
            );
        }

        // For ALLRNG, set USEDQD, INDL, INDU, MB, WEND
        let s1: Real;
        let s2: Real;

        if (irange == ALLRNG) && !forceb {
            usedqd = true;
            indl = 1;
            indu = in_;
            mb = in_;
            wend = wbegin + mb - 1;
            s1 = isleft + FOURTH * spdiam;
            s2 = isrght - FOURTH * spdiam;
        } else if usedqd {
            s1 = isleft + FOURTH * spdiam;
            s2 = isrght - FOURTH * spdiam;
        } else {
            let tmp = isrght.min(*vu) - isleft.max(*vl);
            s1 = isleft.max(*vl) + FOURTH * tmp;
            s2 = isrght.min(*vu) - FOURTH * tmp;
        }

        // Sturm count
        let mut cnt1: i32 = 0;
        let mut cnt2: i32 = 0;
        if mb > 1 {
            let rc = dlarrc('T', in_, s1, s2, &d[ibegin - 1..], &e[ibegin - 1..], pivmin);
            cnt1 = rc.lcnt;
            cnt2 = rc.rcnt;
        }

        // Choose shift SIGMA and SGNDEF
        let sgndef: Real;
        if mb == 1 {
            sigma = gl;
            sgndef = ONE;
        } else if cnt1 - indl as i32 >= indu as i32 - cnt2 {
            if (irange == ALLRNG) && !forceb {
                sigma = isleft.max(gl);
            } else if usedqd {
                sigma = isleft;
            } else {
                sigma = isleft.max(*vl);
            }
            sgndef = ONE;
        } else {
            if (irange == ALLRNG) && !forceb {
                sigma = isrght.min(gu);
            } else if usedqd {
                sigma = isrght;
            } else {
                sigma = isrght.min(*vu);
            }
            sgndef = -ONE;
        }

        // Compute TAU
        let mut tau: Real;
        if usedqd {
            tau = spdiam * eps * n as Real + TWO * pivmin;
            tau = tau.max(TWO * eps * sigma.abs());
        } else if mb > 1 {
            let clwdth = w[wend - 1] + werr[wend - 1] - w[wbegin - 1] + werr[wbegin - 1];
            let avgap = (clwdth / (wend - wbegin) as Real).abs();
            if sgndef == ONE {
                tau = HALF * wgap[wbegin - 1].max(avgap);
                tau = tau.max(werr[wbegin - 1]);
            } else {
                tau = HALF * wgap[wend - 2].max(avgap);
                tau = tau.max(werr[wend - 1]);
            }
        } else {
            tau = werr[wbegin - 1];
        }

        // LDL^T factorization loop (DO 80)
        let mut norep: bool;
        let mut factorization_ok = false;
        for idum in 1..=MAXTRY {
            let mut dpivot = d[ibegin - 1] - sigma;
            work[0] = dpivot;
            let mut dmax = work[0].abs();
            let mut j = ibegin; // 1-based
            for i in 1..in_ {
                work[2 * in_ + i - 1] = ONE / work[i - 1];
                let tmp = e[j - 1] * work[2 * in_ + i - 1];
                work[in_ + i - 1] = tmp;
                dpivot = (d[j] - sigma) - tmp * e[j - 1];
                work[i] = dpivot;
                dmax = dmax.max(dpivot.abs());
                j += 1;
            }

            if dmax > MAXGROWTH * spdiam {
                norep = true;
            } else {
                norep = false;
            }
            if usedqd && !norep {
                for i in 1..=in_ {
                    let tmp = sgndef * work[i - 1];
                    if tmp < ZERO {
                        norep = true;
                    }
                }
            }
            if norep {
                if idum == MAXTRY - 1 {
                    if sgndef == ONE {
                        sigma = gl - FUDGE * spdiam * eps * n as Real - FUDGE * TWO * pivmin;
                    } else {
                        sigma = gu + FUDGE * spdiam * eps * n as Real + FUDGE * TWO * pivmin;
                    }
                } else {
                    sigma -= sgndef * tau;
                    tau = TWO * tau;
                }
            } else {
                factorization_ok = true;
                break;
            }
        }

        if !factorization_ok {
            info = 2;
            return DlarreResult {
                nsplit: *nsplit,
                m: *m,
                pivmin,
                info,
            };
        }

        // Label 83: factorization succeeded
        e[iend - 1] = sigma;
        // DCOPY(IN, WORK, 1, D(IBEGIN), 1)
        d[ibegin - 1..ibegin - 1 + in_].copy_from_slice(&work[..in_]);
        // DCOPY(IN-1, WORK(IN+1), 1, E(IBEGIN), 1)
        e[ibegin - 1..ibegin - 1 + in_ - 1].copy_from_slice(&work[in_..2 * in_ - 1]);

        // Apply random perturbation if mb > 1
        if mb > 1 {
            let mut iseed: [i32; 4] = [1, 1, 1, 1];
            dlarnv(2, &mut iseed, 2 * in_ - 1, work);
            for i in 1..in_ {
                d[ibegin + i - 2] *= ONE + eps * PERT * work[i - 1];
                e[ibegin + i - 2] *= ONE + eps * PERT * work[in_ + i - 1];
            }
            d[iend - 1] *= ONE + eps * FOUR * work[in_ - 1];
        }

        // Compute eigenvalues of shifted block
        if !usedqd {
            // Bisection path
            for j in wbegin..=wend {
                w[j - 1] -= sigma;
                werr[j - 1] += w[j - 1].abs() * eps;
            }
            // Compute LLD: WORK(I) = D(I) * E(I)^2
            for i in ibegin..iend {
                work[i - 1] = d[i - 1] * e[i - 1] * e[i - 1];
            }
            // Split work to satisfy borrow checker: lld region and scratch region
            let (work_lld, work_scratch) = work.split_at_mut(2 * n);
            let iinfo = dlarrb(
                in_,
                &d[ibegin - 1..],
                &work_lld[ibegin - 1..],
                indl,
                indu,
                rtol1,
                rtol2,
                indl - 1,
                &mut w[wbegin - 1..],
                &mut wgap[wbegin - 1..],
                &mut werr[wbegin - 1..],
                work_scratch,
                iwork,
                pivmin,
                spdiam,
                in_,
            );
            if iinfo != 0 {
                info = -4;
                return DlarreResult {
                    nsplit: *nsplit,
                    m: *m,
                    pivmin,
                    info,
                };
            }
            wgap[wend - 1] = ZERO.max((*vu - sigma) - (w[wend - 1] + werr[wend - 1]));
            for i in indl..=indu {
                *m += 1;
                iblock[*m - 1] = jblk as i32;
                indexw[*m - 1] = i as i32;
            }
        } else {
            // dqds path
            let rtol = (in_ as Real).ln() * FOUR * eps;
            let mut j = ibegin; // 1-based
            for i in 1..in_ {
                work[2 * i - 2] = d[j - 1].abs();
                work[2 * i - 1] = e[j - 1] * e[j - 1] * work[2 * i - 2];
                j += 1;
            }
            work[2 * in_ - 2] = d[iend - 1].abs();
            work[2 * in_ - 1] = ZERO;

            let iinfo = dlasq2(in_, work);
            if iinfo != 0 {
                info = -5;
                return DlarreResult {
                    nsplit: *nsplit,
                    m: *m,
                    pivmin,
                    info,
                };
            } else {
                for i in 1..=in_ {
                    if work[i - 1] < ZERO {
                        info = -6;
                        return DlarreResult {
                            nsplit: *nsplit,
                            m: *m,
                            pivmin,
                            info,
                        };
                    }
                }
            }

            if sgndef > ZERO {
                for i in indl..=indu {
                    *m += 1;
                    w[*m - 1] = work[in_ - i];
                    iblock[*m - 1] = jblk as i32;
                    indexw[*m - 1] = i as i32;
                }
            } else {
                for i in indl..=indu {
                    *m += 1;
                    w[*m - 1] = -work[i - 1];
                    iblock[*m - 1] = jblk as i32;
                    indexw[*m - 1] = i as i32;
                }
            }

            for i in (*m + 1 - mb)..=*m {
                werr[i - 1] = rtol * w[i - 1].abs();
            }
            for i in (*m + 1 - mb)..*m {
                wgap[i - 1] = ZERO.max(w[i] - werr[i] - (w[i - 1] + werr[i - 1]));
            }
            wgap[*m - 1] = ZERO.max((*vu - sigma) - (w[*m - 1] + werr[*m - 1]));
        }

        ibegin = iend + 1;
        wbegin = wend + 1;
    }

    DlarreResult {
        nsplit: *nsplit,
        m: *m,
        pivmin,
        info,
    }
}
