//! Literal translation of LAPACK `DLARRF`.

use crate::Real;

/// DLARRF finds a new relatively robust representation L D L^T - sigma I = L+ D+ L+^T
/// such that the element growth of the factorization is bounded.
#[allow(clippy::needless_bool)]
#[allow(clippy::comparison_chain)]
pub(crate) fn dlarrf(
    n: usize,
    d: &[Real],
    l: &[Real],
    ld: &[Real],
    clstrt: usize,
    clend: usize,
    w: &[Real],
    wgap: &mut [Real],
    werr: &[Real],
    spdiam: Real,
    clgapl: Real,
    clgapr: Real,
    pivmin: Real,
    sigma: &mut Real,
    dplus: &mut [Real],
    lplus: &mut [Real],
    work: &mut [Real],
) -> i32 {
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const FOUR: Real = 4.0;
    const QUART: Real = 0.25;
    const MAXGROWTH1: Real = 8.0;
    const MAXGROWTH2: Real = 8.0;

    const KTRYMAX: i32 = 1;
    const SLEFT: i32 = 1;
    const SRIGHT: i32 = 2;

    let mut info: i32 = 0;

    if n == 0 {
        return info;
    }

    let fact = (2.0_f64).powi(KTRYMAX) as Real;
    let eps = super::support::dlamch("P");
    let mut shift: i32 = 0;
    let mut forcer = false;
    let nofail = false;

    let clwdth = (w[clend - 1] - w[clstrt - 1]).abs() + werr[clend - 1] + werr[clstrt - 1];
    let avgap = clwdth / (clend - clstrt) as Real;
    let mingap = clgapl.min(clgapr);
    let mut lsigma = w[clstrt - 1].min(w[clend - 1]) - werr[clstrt - 1];
    let mut rsigma = w[clstrt - 1].max(w[clend - 1]) + werr[clend - 1];
    lsigma -= lsigma.abs() * FOUR * eps;
    rsigma += rsigma.abs() * FOUR * eps;

    let ldmax = QUART * mingap + TWO * pivmin;
    let rdmax = QUART * mingap + TWO * pivmin;

    let mut ldelta = avgap.max(wgap[clstrt - 1]) / fact;
    let mut rdelta = avgap.max(wgap[clend - 2]) / fact;

    let s_safe = super::support::dlamch("S");
    let mut smlgrowth = ONE / s_safe;
    let fail = (n - 1) as Real * mingap / (spdiam * eps);
    let fail2 = (n - 1) as Real * mingap / (spdiam * eps.sqrt());
    let mut bestshift = lsigma;

    let mut ktry: i32 = 0;
    let growthbound = MAXGROWTH1 * spdiam;

    let mut sawnan1;
    let mut sawnan2;
    let mut max1;
    let mut max2;
    let mut indx: i32;
    let mut s: Real;

    // label 5
    loop {
        sawnan1 = false;
        sawnan2 = false;
        ldelta = ldelta.min(ldmax);
        rdelta = rdelta.min(rdmax);

        // Left end
        s = -lsigma;
        dplus[0] = d[0] + s;
        if dplus[0].abs() < pivmin {
            dplus[0] = -pivmin;
            sawnan1 = true;
        }
        max1 = dplus[0].abs();
        for i in 1..n {
            lplus[i - 1] = ld[i - 1] / dplus[i - 1];
            s = s * lplus[i - 1] * l[i - 1] - lsigma;
            dplus[i] = d[i] + s;
            if dplus[i].abs() < pivmin {
                dplus[i] = -pivmin;
                sawnan1 = true;
            }
            max1 = max1.max(dplus[i].abs());
        }
        sawnan1 = sawnan1 || max1.is_nan();

        if forcer || (max1 <= growthbound && !sawnan1) {
            *sigma = lsigma;
            shift = SLEFT;
            break; // goto 100
        }

        // Right end
        s = -rsigma;
        work[0] = d[0] + s;
        if work[0].abs() < pivmin {
            work[0] = -pivmin;
            sawnan2 = true;
        }
        max2 = work[0].abs();
        for i in 1..n {
            work[n + i - 1] = ld[i - 1] / work[i - 1];
            s = s * work[n + i - 1] * l[i - 1] - rsigma;
            work[i] = d[i] + s;
            if work[i].abs() < pivmin {
                work[i] = -pivmin;
                sawnan2 = true;
            }
            max2 = max2.max(work[i].abs());
        }
        sawnan2 = sawnan2 || max2.is_nan();

        if forcer || (max2 <= growthbound && !sawnan2) {
            *sigma = rsigma;
            shift = SRIGHT;
            break; // goto 100
        }

        if sawnan1 && sawnan2 {
            // goto 50
        } else {
            indx = 0;
            if !sawnan1 {
                indx = 1;
                if max1 <= smlgrowth {
                    smlgrowth = max1;
                    bestshift = lsigma;
                }
            }
            if !sawnan2 {
                if sawnan1 || max2 <= max1 {
                    indx = 2;
                }
                if max2 <= smlgrowth {
                    smlgrowth = max2;
                    bestshift = rsigma;
                }
            }

            let dorrr1 = (clwdth < mingap / 128.0)
                && (max1.min(max2) < fail2)
                && !sawnan1
                && !sawnan2;
            let tryrrr1 = true;

            if tryrrr1 && dorrr1 {
                if indx == 1 {
                    let mut tmp = dplus[n - 1].abs();
                    let mut znm2 = ONE;
                    let mut prod = ONE;
                    let mut oldp = ONE;
                    for i in (1..n).rev() {
                        if prod <= eps {
                            prod = ((dplus[i] * work[n + i])
                                / (dplus[i - 1] * work[n + i - 1]))
                                * oldp;
                        } else {
                            prod *= work[n + i - 1].abs();
                        }
                        oldp = prod;
                        znm2 += prod * prod;
                        tmp = tmp.max((dplus[i - 1] * prod).abs());
                    }
                    let rrr1 = tmp / (spdiam * znm2.sqrt());
                    if rrr1 <= MAXGROWTH2 {
                        *sigma = lsigma;
                        shift = SLEFT;
                        break; // goto 100
                    }
                } else if indx == 2 {
                    let mut tmp = work[n - 1].abs();
                    let mut znm2 = ONE;
                    let mut prod = ONE;
                    let mut oldp = ONE;
                    for i in (1..n).rev() {
                        if prod <= eps {
                            prod = ((work[i] * lplus[i]) / (work[i - 1] * lplus[i - 1])) * oldp;
                        } else {
                            prod *= lplus[i - 1].abs();
                        }
                        oldp = prod;
                        znm2 += prod * prod;
                        tmp = tmp.max((work[i - 1] * prod).abs());
                    }
                    let rrr2 = tmp / (spdiam * znm2.sqrt());
                    if rrr2 <= MAXGROWTH2 {
                        *sigma = rsigma;
                        shift = SRIGHT;
                        break; // goto 100
                    }
                }
            }
        }

        // label 50
        if ktry < KTRYMAX {
            lsigma = (lsigma - ldelta).max(lsigma - ldmax);
            rsigma = (rsigma + rdelta).min(rsigma + rdmax);
            ldelta = TWO * ldelta;
            rdelta = TWO * rdelta;
            ktry += 1;
            continue; // goto 5
        } else {
            if smlgrowth < fail || nofail {
                lsigma = bestshift;
                rsigma = bestshift;
                forcer = true;
                continue; // goto 5
            } else {
                info = 1;
                return info;
            }
        }
    }

    // label 100
    if shift == SLEFT {
        // dplus and lplus already contain the left factorization
    } else if shift == SRIGHT {
        dplus[..n].copy_from_slice(&work[..n]);
        lplus[..n - 1].copy_from_slice(&work[n..2 * n - 1]);
    }

    info
}
