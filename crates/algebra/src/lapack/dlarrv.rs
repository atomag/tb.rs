//! Literal translation of LAPACK `DLARRV`.

use crate::Real;

use super::dlar1v::dlar1v;
use super::dlarrb::dlarrb;
use super::dlarrf::dlarrf;
use super::dlaset::dlaset;
use super::support::{dlamch, dscal};

/// Computes the eigenvectors of the tridiagonal matrix
/// T = L D L^T given the eigenvalues found by DLARRE.
///
/// All 1-based index conventions from LAPACK are preserved in the comments.
/// Rust arrays are 0-based, so Fortran `X(I)` maps to `x[i-1]`.
/// `z` is a flat column-major array with leading dimension `ldz`.
///
/// Returns INFO (0 = success).
#[allow(clippy::needless_bool)]
#[allow(clippy::comparison_chain)]
#[allow(clippy::manual_range_contains)]
pub(crate) fn dlarrv(
    n: usize,
    vl: Real,
    _vu: Real,
    d: &mut [Real],
    l: &mut [Real],
    pivmin: Real,
    isplit: &[i32],
    m: usize,
    dol: usize,
    dou: usize,
    minrgp: Real,
    rtol1: Real,
    rtol2: Real,
    w: &mut [Real],
    werr: &mut [Real],
    wgap: &mut [Real],
    iblock: &[i32],
    indexw: &[i32],
    gers: &[Real],
    z: &mut [Real],
    ldz: usize,
    isuppz: &mut [i32],
    work: &mut [Real],
    iwork: &mut [i32],
) -> i32 {
    const MAXITR: i32 = 10;
    const ZERO: Real = 0.0;
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const THREE: Real = 3.0;
    const FOUR: Real = 4.0;
    const HALF: Real = 0.5;

    let mut info: i32 = 0;

    // Quick return if possible.
    if n == 0 || m == 0 {
        return info;
    }

    let (mut rtol1, mut rtol2) = (rtol1, rtol2);

    // Work array layout (1-based Fortran offsets):
    //   [0 .. n)      — eigenvalue copies (WORK(1..N))
    //   [n .. 2n)     — LD (INDLD = N+1)
    //   [2n .. 3n)    — LLD (INDLLD = 2*N+1)
    //   [3n .. 12n)   — scratch (INDWRK = 3*N+1)
    let indld = n + 1; // Fortran 1-based start of LD region
    let indlld = 2 * n + 1; // Fortran 1-based start of LLD region
    let minwsize = 12 * n;

    // Zero out work array.
    for i in 0..minwsize {
        work[i] = ZERO;
    }

    // Integer work array layout:
    //   IINDR  = 0
    //   IINDC1 = N
    //   IINDC2 = 2*N
    //   IINDWK = 3*N + 1  (Fortran 1-based)
    let iindr: usize = 0;
    let iindc1: usize = n;
    let iindc2: usize = 2 * n;
    let iindwk: usize = 3 * n + 1; // Fortran 1-based

    let miniwsize = 7 * n;
    for i in 0..miniwsize {
        iwork[i] = 0;
    }

    // Determine range of Z columns to initialize.
    let mut zusedl: usize = 1;
    if dol > 1 {
        zusedl = dol - 1;
    }
    let mut zusedu: usize = m;
    if dou < m {
        zusedu = dou + 1;
    }
    let zusedw: usize = zusedu - zusedl + 1;

    // Z(1, ZUSEDL) → z[(zusedl-1)*ldz ..]
    let _ = dlaset(
        'F',
        n,
        zusedw,
        ZERO,
        ZERO,
        &mut z[(zusedl - 1) * ldz..],
        ldz,
    );

    let eps = dlamch("Precision");
    let rqtol = TWO * eps;
    let tryrqc = true;

    if !((dol == 1) && (dou == m)) {
        rtol1 = FOUR * eps;
        rtol2 = FOUR * eps;
    }

    let mut done: usize = 0;
    let mut ibegin: usize = 1;
    let mut wbegin: usize = 1;

    // DO 170 JBLK = 1, IBLOCK(M)
    let jblk_end = iblock[m - 1] as usize;
    'jblk_loop: for _jblk in 1..=jblk_end {
        let iend = isplit[_jblk - 1] as usize;
        let mut sigma = l[iend - 1];

        // Find WEND: count eigenvalues in this block.
        let mut wend = wbegin - 1;
        // 15 CONTINUE
        loop {
            if wend < m {
                if iblock[wend] == _jblk as i32 {
                    wend += 1;
                    continue;
                }
            }
            break;
        }

        if wend < wbegin {
            ibegin = iend + 1;
            continue 'jblk_loop;
        } else if (wend < dol) || (wbegin > dou) {
            ibegin = iend + 1;
            wbegin = wend + 1;
            continue 'jblk_loop;
        }

        // Compute spectral diameter of block.
        let mut gl = gers[2 * ibegin - 2]; // GERS(2*IBEGIN-1)
        let mut gu = gers[2 * ibegin - 1]; // GERS(2*IBEGIN)
        for i in (ibegin + 1)..=iend {
            gl = gl.min(gers[2 * i - 2]);
            gu = gu.max(gers[2 * i - 1]);
        }
        let spdiam = gu - gl;

        let oldien = ibegin - 1;
        let in_ = iend - ibegin + 1;
        let im = wend - wbegin + 1;

        // Handle singleton block.
        if ibegin == iend {
            done += 1;
            // Z(IBEGIN, WBEGIN) = ONE
            z[(wbegin - 1) * ldz + (ibegin - 1)] = ONE;
            isuppz[2 * wbegin - 2] = ibegin as i32;
            isuppz[2 * wbegin - 1] = ibegin as i32;
            w[wbegin - 1] += sigma;
            work[wbegin - 1] = w[wbegin - 1];
            ibegin = iend + 1;
            wbegin += 1;
            continue 'jblk_loop;
        }

        // CALL DCOPY(IM, W(WBEGIN), 1, WORK(WBEGIN), 1)
        for i in 0..im {
            work[wbegin - 1 + i] = w[wbegin - 1 + i];
        }

        // Shift eigenvalues by SIGMA.
        for i in 0..im {
            w[wbegin - 1 + i] += sigma;
        }

        let mut ndepth: usize = 0;
        let mut parity: usize = 1;
        let mut nclus: usize = 1;
        iwork[iindc1] = 1;
        iwork[iindc1 + 1] = im as i32;

        let mut idone: usize = 0;

        // 40 CONTINUE — cluster refinement loop
        while idone < im {
            if ndepth > m {
                info = -2;
                return info;
            }
            let oldncl = nclus;
            nclus = 0;

            parity = 1 - parity;
            let (oldcls, newcls) = if parity == 0 {
                (iindc1, iindc2)
            } else {
                (iindc2, iindc1)
            };

            // DO 150 I = 1, OLDNCL
            for i in 1..=oldncl {
                let j_idx = oldcls + 2 * i; // Fortran: J = OLDCLS + 2*I
                let oldfst = iwork[j_idx - 2] as usize;
                let oldlst = iwork[j_idx - 1] as usize;

                if ndepth > 0 {
                    // Restore D, L, and SIGMA from Z columns.
                    let j_col = if (dol == 1) && (dou == m) {
                        wbegin + oldfst - 1
                    } else {
                        if wbegin + oldfst - 1 < dol {
                            dol - 1
                        } else if wbegin + oldfst - 1 > dou {
                            dou
                        } else {
                            wbegin + oldfst - 1
                        }
                    };

                    // DCOPY(IN, Z(IBEGIN, J), 1, D(IBEGIN), 1)
                    for k in 0..in_ {
                        d[ibegin - 1 + k] = z[(j_col - 1) * ldz + (ibegin - 1 + k)];
                    }
                    // DCOPY(IN-1, Z(IBEGIN, J+1), 1, L(IBEGIN), 1)
                    for k in 0..(in_ - 1) {
                        l[ibegin - 1 + k] = z[j_col * ldz + (ibegin - 1 + k)];
                    }
                    // SIGMA = Z(IEND, J+1)
                    sigma = z[j_col * ldz + (iend - 1)];

                    // DLASET('Full', IN, 2, ZERO, ZERO, Z(IBEGIN, J), LDZ)
                    let _ = dlaset(
                        'F',
                        in_,
                        2,
                        ZERO,
                        ZERO,
                        &mut z[(j_col - 1) * ldz + (ibegin - 1)..],
                        ldz,
                    );
                }

                // Compute LD and LLD.
                // DO 50 J = IBEGIN, IEND-1
                for jj in ibegin..iend {
                    let tmp = d[jj - 1] * l[jj - 1];
                    work[indld - 1 + jj - 1] = tmp; // WORK(INDLD-1+J)
                    work[indlld - 1 + jj - 1] = tmp * l[jj - 1]; // WORK(INDLLD-1+J)
                }

                if ndepth > 0 {
                    // Bisect to refine eigenvalues.
                    let p = indexw[wbegin - 1 + oldfst - 1] as usize;
                    let q = indexw[wbegin - 1 + oldlst - 1] as usize;
                    let offset = indexw[wbegin - 1] as usize - 1;

                    // Split work to satisfy borrow checker:
                    //   work_front = [0..3n)  contains w-copies [0..n), LD [n..2n), LLD [2n..3n)
                    //   work_scratch = [3n..)  scratch area
                    // Then split work_front:
                    //   work_w = [0..n)       eigenvalue copies (mutable)
                    //   work_ld_lld = [n..3n)  LD and LLD (immutable for dlarrb's lld arg)
                    let (work_front, work_scratch) = work.split_at_mut(3 * n);
                    let (work_w, work_ld_lld) = work_front.split_at_mut(n);

                    let iinfo = dlarrb(
                        in_,
                        &d[ibegin - 1..],
                        // LLD region: full work index (2n + ibegin - 1),
                        // in work_ld_lld offset by n → (n + ibegin - 1)
                        &work_ld_lld[n + ibegin - 1..],
                        p,
                        q,
                        rtol1,
                        rtol2,
                        offset,
                        &mut work_w[wbegin - 1..],
                        &mut wgap[wbegin - 1..],
                        &mut werr[wbegin - 1..],
                        work_scratch,
                        &mut iwork[iindwk - 1..],
                        pivmin,
                        spdiam,
                        in_,
                    );
                    if iinfo != 0 {
                        info = -1;
                        return info;
                    }

                    // Update WGAP around the old cluster boundaries.
                    if oldfst > 1 {
                        wgap[wbegin + oldfst - 3] = wgap[wbegin + oldfst - 3].max(
                            w[wbegin + oldfst - 2]
                                - werr[wbegin + oldfst - 2]
                                - w[wbegin + oldfst - 3]
                                - werr[wbegin + oldfst - 3],
                        );
                    }
                    if wbegin + oldlst - 1 < wend {
                        wgap[wbegin + oldlst - 2] = wgap[wbegin + oldlst - 2].max(
                            w[wbegin + oldlst - 1]
                                - werr[wbegin + oldlst - 1]
                                - w[wbegin + oldlst - 2]
                                - werr[wbegin + oldlst - 2],
                        );
                    }

                    // DO 53 J=OLDFST,OLDLST
                    for jj in oldfst..=oldlst {
                        w[wbegin + jj - 2] = work[wbegin + jj - 2] + sigma;
                    }
                }

                // Process eigenvalues in cluster.
                let mut newfst = oldfst;

                // DO 140 J = OLDFST, OLDLST
                let mut j_inner = oldfst;
                while j_inner <= oldlst {
                    let newlst;
                    if j_inner == oldlst {
                        newlst = j_inner;
                    } else if wgap[wbegin + j_inner - 2]
                        >= minrgp * work[wbegin + j_inner - 2].abs()
                    {
                        newlst = j_inner;
                    } else {
                        j_inner += 1;
                        continue;
                    }

                    let newsiz = newlst - newfst + 1;

                    let newftt = if (dol == 1) && (dou == m) {
                        wbegin + newfst - 1
                    } else {
                        if wbegin + newfst - 1 < dol {
                            dol - 1
                        } else if wbegin + newfst - 1 > dou {
                            dou
                        } else {
                            wbegin + newfst - 1
                        }
                    };

                    if newsiz > 1 {
                        // --- Cluster of size > 1 ---

                        let lgap = if newfst == 1 {
                            ZERO.max(w[wbegin - 1] - werr[wbegin - 1] - vl)
                        } else {
                            wgap[wbegin + newfst - 3]
                        };
                        let rgap = wgap[wbegin + newlst - 2];

                        // Refine boundary eigenvalues.
                        // DO 55 K=1,2
                        for kk in 1..=2_usize {
                            let p = if kk == 1 {
                                indexw[wbegin - 1 + newfst - 1] as usize
                            } else {
                                indexw[wbegin - 1 + newlst - 1] as usize
                            };
                            let offset = indexw[wbegin - 1] as usize - 1;

                            // Split work for borrow checker.
                            let (work_front, work_scratch) =
                                work.split_at_mut(3 * n);
                            let (work_w, work_ld_lld) =
                                work_front.split_at_mut(n);

                            let _iinfo = dlarrb(
                                in_,
                                &d[ibegin - 1..],
                                &work_ld_lld[n + ibegin - 1..],
                                p,
                                p,
                                rqtol,
                                rqtol,
                                offset,
                                &mut work_w[wbegin - 1..],
                                &mut wgap[wbegin - 1..],
                                &mut werr[wbegin - 1..],
                                work_scratch,
                                &mut iwork[iindwk - 1..],
                                pivmin,
                                spdiam,
                                in_,
                            );
                        }

                        // Skip if out of [DOL, DOU] range.
                        if (wbegin + newlst - 1 < dol)
                            || (wbegin + newfst - 1 > dou)
                        {
                            idone += newlst - newfst + 1;
                            // GOTO 139
                            newfst = j_inner + 1;
                            j_inner += 1;
                            continue;
                        }

                        // Call DLARRF to find new representation.
                        let mut tau = ZERO;

                        // Two non-overlapping mutable slices of z for
                        // Z(IBEGIN, NEWFTT) and Z(IBEGIN, NEWFTT+1).
                        let col1_start =
                            (newftt - 1) * ldz + (ibegin - 1);
                        let col2_start = newftt * ldz + (ibegin - 1);
                        let split_point = newftt * ldz;
                        let (z_left, z_right) =
                            z.split_at_mut(split_point);
                        let dplus = &mut z_left[col1_start..];
                        let lplus =
                            &mut z_right[(col2_start - split_point)..];

                        // Split work: dlarrf needs &work[ld..] and
                        // &work[w..] as immutable, &mut work[scratch..]
                        let (work_front, work_scratch) =
                            work.split_at_mut(3 * n);

                        let iinfo = dlarrf(
                            in_,
                            &d[ibegin - 1..],
                            &l[ibegin - 1..],
                            // LD region: full index (n + ibegin - 1),
                            // in work_front directly
                            &work_front[n + ibegin - 1..],
                            newfst,
                            newlst,
                            &work_front[wbegin - 1..],
                            &mut wgap[wbegin - 1..],
                            &werr[wbegin - 1..],
                            spdiam,
                            lgap,
                            rgap,
                            pivmin,
                            &mut tau,
                            dplus,
                            lplus,
                            work_scratch,
                        );

                        if iinfo == 0 {
                            let ssigma = sigma + tau;
                            // Z(IEND, NEWFTT+1) = SSIGMA
                            z[newftt * ldz + (iend - 1)] = ssigma;

                            // DO 116 K = NEWFST, NEWLST
                            for kk in newfst..=newlst {
                                let mut fudge = THREE
                                    * eps
                                    * work[wbegin + kk - 2].abs();
                                work[wbegin + kk - 2] -= tau;
                                fudge += FOUR
                                    * eps
                                    * work[wbegin + kk - 2].abs();
                                werr[wbegin + kk - 2] += fudge;
                            }

                            nclus += 1;
                            let k_idx = newcls + 2 * nclus;
                            iwork[k_idx - 2] = newfst as i32;
                            iwork[k_idx - 1] = newlst as i32;
                        } else {
                            info = -2;
                            return info;
                        }
                    } else {
                        // --- Singleton eigenvalue ---
                        let mut iter: i32 = 0;

                        let tol = FOUR * (in_ as Real).ln() * eps;

                        let k = newfst;
                        let windex = wbegin + k - 1;
                        let windmn =
                            if windex > 1 { windex - 1 } else { 1 };
                        let windpl =
                            if windex + 1 <= m { windex + 1 } else { m };
                        let mut lambda = work[windex - 1];
                        done += 1;

                        let eskip;
                        let savgap = wgap[windex - 1];

                        if (windex < dol) || (windex > dou) {
                            eskip = true;
                            // GOTO 125
                        } else {
                            eskip = false;

                            let mut left =
                                work[windex - 1] - werr[windex - 1];
                            let mut right =
                                work[windex - 1] + werr[windex - 1];
                            let indeig = indexw[windex - 1] as usize;

                            let lgap = if k == 1 {
                                eps * left.abs().max(right.abs())
                            } else {
                                wgap[windmn - 1]
                            };
                            let rgap = if k == im {
                                eps * left.abs().max(right.abs())
                            } else {
                                wgap[windex - 1]
                            };
                            let gap = lgap.min(rgap);
                            let gaptol = if (k == 1) || (k == im) {
                                ZERO
                            } else {
                                gap * eps
                            };

                            let mut isupmn = in_;
                            let mut isupmx: usize = 1;
                            wgap[windex - 1] = gap;

                            let mut usedbs = false;
                            let mut usedrq = false;
                            let mut needbs = !tryrqc;

                            let mut negcnt: i32 = 0;
                            let mut nrminv: Real = ZERO;
                            let mut resid: Real = ZERO;
                            let mut rqcorr: Real;
                            let mut bstres: Real = ZERO;
                            let mut bstw: Real = ZERO;
                            let mut sgndef: Real;

                            // 120 CONTINUE — convergence loop
                            'convergence: loop {
                                if needbs {
                                    usedbs = true;
                                    let itmp1 = iwork
                                        [iindr + windex - 1]
                                        as usize;
                                    let offset =
                                        indexw[wbegin - 1] as usize - 1;

                                    // Split work for borrow checker.
                                    let (work_front, work_scratch) =
                                        work.split_at_mut(3 * n);
                                    let (work_w, work_ld_lld) =
                                        work_front.split_at_mut(n);

                                    let iinfo = dlarrb(
                                        in_,
                                        &d[ibegin - 1..],
                                        &work_ld_lld
                                            [n + ibegin - 1..],
                                        indeig,
                                        indeig,
                                        ZERO,
                                        TWO * eps,
                                        offset,
                                        &mut work_w[wbegin - 1..],
                                        &mut wgap[wbegin - 1..],
                                        &mut werr[wbegin - 1..],
                                        work_scratch,
                                        &mut iwork[iindwk - 1..],
                                        pivmin,
                                        spdiam,
                                        itmp1,
                                    );
                                    if iinfo != 0 {
                                        info = -3;
                                        return info;
                                    }
                                    lambda = work[windex - 1];
                                    iwork[iindr + windex - 1] = 0;
                                }

                                // Call DLAR1V.
                                let r_in = iwork
                                    [iindr + windex - 1]
                                    as usize;

                                // Split work for borrow checker:
                                // dlar1v needs &work[ld..] and &work[lld..]
                                // immutable, &mut work[scratch..] mutable.
                                let (work_front, work_scratch) =
                                    work.split_at_mut(3 * n);

                                let z_slice = &mut z[(windex - 1)
                                    * ldz
                                    + (ibegin - 1)..];
                                let isuppz_slice =
                                    &mut isuppz[2 * windex - 2..];

                                let result = dlar1v(
                                    in_,
                                    1,
                                    in_,
                                    lambda,
                                    &d[ibegin - 1..],
                                    &l[ibegin - 1..],
                                    // LD: full index n + ibegin - 1
                                    &work_front[n + ibegin - 1..],
                                    // LLD: full index 2n + ibegin - 1
                                    &work_front
                                        [2 * n + ibegin - 1..],
                                    pivmin,
                                    gaptol,
                                    z_slice,
                                    !usedbs,
                                    r_in,
                                    isuppz_slice,
                                    work_scratch,
                                );

                                negcnt = result.negcnt;
                                nrminv = result.nrminv;
                                resid = result.resid;
                                rqcorr = result.rqcorr;
                                iwork[iindr + windex - 1] =
                                    result.r as i32;

                                if iter == 0 {
                                    bstres = resid;
                                    bstw = lambda;
                                } else if resid < bstres {
                                    bstres = resid;
                                    bstw = lambda;
                                }

                                isupmn = isupmn.min(
                                    isuppz[2 * windex - 2] as usize,
                                );
                                isupmx = isupmx.max(
                                    isuppz[2 * windex - 1] as usize,
                                );
                                iter += 1;

                                // Check convergence.
                                if resid > tol * gap
                                    && rqcorr.abs()
                                        > rqtol * lambda.abs()
                                    && !usedbs
                                {
                                    // Rayleigh quotient correction.
                                    if indeig as i32 <= negcnt {
                                        sgndef = -ONE;
                                    } else {
                                        sgndef = ONE;
                                    }

                                    if (rqcorr * sgndef >= ZERO)
                                        && (lambda + rqcorr <= right)
                                        && (lambda + rqcorr >= left)
                                    {
                                        usedrq = true;
                                        if sgndef == ONE {
                                            left = lambda;
                                        } else {
                                            right = lambda;
                                        }
                                        work[windex - 1] =
                                            HALF * (right + left);
                                        lambda += rqcorr;
                                        werr[windex - 1] =
                                            HALF * (right - left);
                                    } else {
                                        needbs = true;
                                    }

                                    if right - left
                                        < rqtol * lambda.abs()
                                    {
                                        usedbs = true;
                                        continue 'convergence;
                                    } else if iter < MAXITR {
                                        continue 'convergence;
                                    } else if iter == MAXITR {
                                        needbs = true;
                                        continue 'convergence;
                                    } else {
                                        info = 5;
                                        return info;
                                    }
                                } else {
                                    // Converged or fall-through.
                                    let mut stp2ii = false;
                                    if usedrq
                                        && usedbs
                                        && bstres <= resid
                                    {
                                        lambda = bstw;
                                        stp2ii = true;
                                    }
                                    if stp2ii {
                                        // Recompute with best lambda.
                                        let r_in2 = iwork
                                            [iindr + windex - 1]
                                            as usize;
                                        let z_slice2 = &mut z
                                            [(windex - 1) * ldz
                                                + (ibegin - 1)..];
                                        let isuppz_slice2 =
                                            &mut isuppz
                                                [2 * windex - 2..];

                                        let result2 = dlar1v(
                                            in_,
                                            1,
                                            in_,
                                            lambda,
                                            &d[ibegin - 1..],
                                            &l[ibegin - 1..],
                                            &work_front
                                                [n + ibegin - 1..],
                                            &work_front[2 * n
                                                + ibegin
                                                - 1..],
                                            pivmin,
                                            gaptol,
                                            z_slice2,
                                            !usedbs,
                                            r_in2,
                                            isuppz_slice2,
                                            work_scratch,
                                        );

                                        nrminv = result2.nrminv;
                                        iwork
                                            [iindr + windex - 1] =
                                            result2.r as i32;
                                    }
                                    work[windex - 1] = lambda;
                                }

                                break; // exit convergence loop
                            } // end 'convergence loop (120)

                            // Adjust ISUPPZ and zero out non-support.
                            isuppz[2 * windex - 2] +=
                                oldien as i32;
                            isuppz[2 * windex - 1] +=
                                oldien as i32;
                            let zfrom =
                                isuppz[2 * windex - 2] as usize;
                            let zto =
                                isuppz[2 * windex - 1] as usize;
                            isupmn += oldien;
                            isupmx += oldien;

                            if isupmn < zfrom {
                                for ii in isupmn..zfrom {
                                    z[(windex - 1) * ldz + (ii - 1)] =
                                        ZERO;
                                }
                            }
                            if isupmx > zto {
                                for ii in (zto + 1)..=isupmx {
                                    z[(windex - 1) * ldz + (ii - 1)] =
                                        ZERO;
                                }
                            }

                            // DSCAL
                            let _ = dscal(
                                zto - zfrom + 1,
                                nrminv,
                                &mut z[(windex - 1) * ldz
                                    + (zfrom - 1)..],
                                1,
                            );
                        } // end if !eskip

                        // 125 CONTINUE
                        w[windex - 1] = lambda + sigma;
                        if !eskip {
                            if k > 1 {
                                wgap[windmn - 1] =
                                    wgap[windmn - 1].max(
                                        w[windex - 1]
                                            - werr[windex - 1]
                                            - w[windmn - 1]
                                            - werr[windmn - 1],
                                    );
                            }
                            if windex < wend {
                                wgap[windex - 1] = savgap.max(
                                    w[windpl - 1]
                                        - werr[windpl - 1]
                                        - w[windex - 1]
                                        - werr[windex - 1],
                                );
                            }
                        }
                        idone += 1;
                    } // end if newsiz > 1 / else

                    // 139 CONTINUE
                    newfst = j_inner + 1;
                    j_inner += 1;
                } // end while j_inner (DO 140)
            } // end for i (DO 150)

            ndepth += 1;
            // GO TO 40 (while idone < im)
        } // end while idone < im

        ibegin = iend + 1;
        wbegin = wend + 1;
    } // end 'jblk_loop (DO 170)

    info
}
