//! Literal translation of LAPACK `DLAR1V`.

use crate::Real;

use super::support::dlamch;

/// Result of the `dlar1v` computation.
pub(crate) struct Dlar1vResult {
    /// Number of negative pivots (if `wantnc` was true), or -1.
    pub(crate) negcnt: i32,
    /// The square of the 2-norm of Z.
    pub(crate) ztz: Real,
    /// The reciprocal of the largest diagonal element of the inverse.
    pub(crate) mingma: Real,
    /// The twist index used to compute Z (1-based).
    pub(crate) r: usize,
    /// 1/sqrt(ZTZ).
    pub(crate) nrminv: Real,
    /// The residual of the FP vector.
    pub(crate) resid: Real,
    /// The Rayleigh Quotient correction to lambda.
    pub(crate) rqcorr: Real,
}

/// Computes the (scaled) r-th column of the inverse of the submatrix in rows
/// B1 through BN of the tridiagonal matrix L D L^T - sigma I. When sigma is
/// close to an eigenvalue, the computed vector is an accurate eigenvector.
///
/// All index parameters (`b1`, `bn`, `r_in`) are 1-based Fortran convention.
/// `r_in = 0` means the routine will find the best twist index.
///
/// `work` must have length >= `4 * n`.
/// `z` must be zeroed on input and have length >= `n`.
/// `isuppz` must have length >= 2.
pub(crate) fn dlar1v(
    n: usize,
    b1: usize,
    bn: usize,
    lambda: Real,
    d: &[Real],
    l: &[Real],
    ld: &[Real],
    lld: &[Real],
    pivmin: Real,
    gaptol: Real,
    z: &mut [Real],
    wantnc: bool,
    r_in: usize,
    isuppz: &mut [i32],
    work: &mut [Real],
) -> Dlar1vResult {
    const ZERO: Real = 0.0;
    const ONE: Real = 1.0;

    let eps = dlamch("Precision");

    // Determine search range based on input R.
    // When r_in == 0, search the full range [B1, BN] for the best pivot.
    // When r_in != 0, use the given pivot directly.
    let (r1, r2) = if r_in == 0 {
        (b1, bn)
    } else {
        (r_in, r_in)
    };

    // Work array layout (Fortran 1-based offsets):
    //   INDLPL = 0      → WORK(I)       → work[i - 1]          (LPLUS)
    //   INDUMN = N       → WORK(N + I)   → work[n + i - 1]      (UMINUS)
    //   INDS   = 2*N + 1 → WORK(INDS + k) → work[2*n + k]       (S values)
    //   INDP   = 3*N + 1 → WORK(INDP + k) → work[3*n + k]       (P values)
    // Total required: 4*N elements.

    // Initialize WORK(INDS + B1 - 1).
    if b1 == 1 {
        work[2 * n] = ZERO;
    } else {
        work[2 * n + b1 - 1] = lld[b1 - 2];
    }

    // ---------------------------------------------------------------
    // Compute the stationary transform (differential form) up to R2.
    // ---------------------------------------------------------------
    let mut neg1: i32 = 0;
    let mut s = work[2 * n + b1 - 1] - lambda;

    // Loop 50: I = B1 .. R1-1 (count negatives in this range)
    for i in b1..r1 {
        let dplus = d[i - 1] + s;
        work[i - 1] = ld[i - 1] / dplus;
        if dplus < ZERO {
            neg1 += 1;
        }
        work[2 * n + i] = s * work[i - 1] * l[i - 1];
        s = work[2 * n + i] - lambda;
    }
    let mut sawnan1 = s.is_nan();

    if !sawnan1 {
        // Loop 51: I = R1 .. R2-1 (extend transform, no neg counting)
        for i in r1..r2 {
            let dplus = d[i - 1] + s;
            work[i - 1] = ld[i - 1] / dplus;
            work[2 * n + i] = s * work[i - 1] * l[i - 1];
            s = work[2 * n + i] - lambda;
        }
        sawnan1 = s.is_nan();
    }

    // NaN-safe re-computation of the stationary transform.
    if sawnan1 {
        neg1 = 0;
        s = work[2 * n + b1 - 1] - lambda;
        // Loop 70: I = B1 .. R1-1
        for i in b1..r1 {
            let mut dplus = d[i - 1] + s;
            if dplus.abs() < pivmin {
                dplus = -pivmin;
            }
            work[i - 1] = ld[i - 1] / dplus;
            if dplus < ZERO {
                neg1 += 1;
            }
            work[2 * n + i] = s * work[i - 1] * l[i - 1];
            if work[i - 1] == ZERO {
                work[2 * n + i] = lld[i - 1];
            }
            s = work[2 * n + i] - lambda;
        }
        // Loop 71: I = R1 .. R2-1
        for i in r1..r2 {
            let mut dplus = d[i - 1] + s;
            if dplus.abs() < pivmin {
                dplus = -pivmin;
            }
            work[i - 1] = ld[i - 1] / dplus;
            work[2 * n + i] = s * work[i - 1] * l[i - 1];
            if work[i - 1] == ZERO {
                work[2 * n + i] = lld[i - 1];
            }
            s = work[2 * n + i] - lambda;
        }
    }

    // ---------------------------------------------------------------
    // Compute the progressive transform (differential form) from BN
    // down to R1.
    // ---------------------------------------------------------------
    let mut neg2: i32 = 0;

    // WORK(INDP + BN - 1) = D(BN) - LAMBDA
    work[3 * n + bn - 1] = d[bn - 1] - lambda;

    // Loop 80: I = BN-1 .. R1 (backwards)
    for i in (r1..bn).rev() {
        let dminus = lld[i - 1] + work[3 * n + i];
        let tmp = d[i - 1] / dminus;
        if dminus < ZERO {
            neg2 += 1;
        }
        work[n + i - 1] = l[i - 1] * tmp;
        work[3 * n + i - 1] = work[3 * n + i] * tmp - lambda;
    }
    let sawnan2 = work[3 * n + r1 - 1].is_nan();

    // NaN-safe re-computation of the progressive transform.
    if sawnan2 {
        neg2 = 0;
        // WORK(INDP + BN - 1) is still D(BN) - LAMBDA (unchanged by loop 80).
        // Loop 100: I = BN-1 .. R1 (backwards)
        for i in (r1..bn).rev() {
            let mut dminus = lld[i - 1] + work[3 * n + i];
            if dminus.abs() < pivmin {
                dminus = -pivmin;
            }
            let tmp = d[i - 1] / dminus;
            if dminus < ZERO {
                neg2 += 1;
            }
            work[n + i - 1] = l[i - 1] * tmp;
            work[3 * n + i - 1] = work[3 * n + i] * tmp - lambda;
            if tmp == ZERO {
                work[3 * n + i - 1] = d[i - 1] - lambda;
            }
        }
    }

    // ---------------------------------------------------------------
    // Find the index (from R1 to R2) of the largest (in magnitude)
    // diagonal element of the inverse.
    // ---------------------------------------------------------------
    let mut mingma = work[2 * n + r1 - 1] + work[3 * n + r1 - 1];
    if mingma < ZERO {
        neg1 += 1;
    }

    let negcnt = if wantnc { neg1 + neg2 } else { -1 };

    if mingma.abs() == ZERO {
        mingma = eps * work[2 * n + r1 - 1];
    }

    let mut r = r1;

    // Loop 110: I = R1 .. R2-1
    for i in r1..r2 {
        let mut tmp = work[2 * n + i] + work[3 * n + i];
        if tmp == ZERO {
            tmp = eps * work[2 * n + i];
        }
        if tmp.abs() <= mingma.abs() {
            mingma = tmp;
            r = i + 1;
        }
    }

    // ---------------------------------------------------------------
    // Compute the FP vector: solve N^T v = e_r
    // ---------------------------------------------------------------
    isuppz[0] = b1 as i32;
    isuppz[1] = bn as i32;
    z[r - 1] = ONE;
    let mut ztz = ONE;

    // Compute the FP vector upwards from R.
    if !sawnan1 && !sawnan2 {
        // Loop 210: I = R-1 .. B1 (backwards)
        for i in (b1..r).rev() {
            z[i - 1] = -(work[i - 1] * z[i]);
            if (z[i - 1].abs() + z[i].abs()) * ld[i - 1].abs() < gaptol {
                z[i - 1] = ZERO;
                isuppz[0] = (i + 1) as i32;
                break;
            }
            ztz += z[i - 1] * z[i - 1];
        }

        // Loop 250: I = R .. BN-1
        for i in r..bn {
            z[i] = -(work[n + i - 1] * z[i - 1]);
            if (z[i - 1].abs() + z[i].abs()) * ld[i - 1].abs() < gaptol {
                z[i] = ZERO;
                isuppz[1] = i as i32;
                break;
            }
            ztz += z[i] * z[i];
        }
    } else {
        // NaN-safe upward loop (230): I = R-1 .. B1 (backwards)
        for i in (b1..r).rev() {
            if z[i] == ZERO {
                // Z(I) = -(LD(I+1) / LD(I)) * Z(I+2)
                z[i - 1] = -(ld[i] / ld[i - 1]) * z[i + 1];
            } else {
                z[i - 1] = -(work[i - 1] * z[i]);
            }
            if (z[i - 1].abs() + z[i].abs()) * ld[i - 1].abs() < gaptol {
                z[i - 1] = ZERO;
                isuppz[0] = (i + 1) as i32;
                break;
            }
            ztz += z[i - 1] * z[i - 1];
        }

        // NaN-safe downward loop (270): I = R .. BN-1
        for i in r..bn {
            if z[i - 1] == ZERO {
                // Z(I+1) = -(LD(I-1) / LD(I)) * Z(I-1)
                z[i] = -(ld[i - 2] / ld[i - 1]) * z[i - 2];
            } else {
                z[i] = -(work[n + i - 1] * z[i - 1]);
            }
            if (z[i - 1].abs() + z[i].abs()) * ld[i - 1].abs() < gaptol {
                z[i] = ZERO;
                isuppz[1] = i as i32;
                break;
            }
            ztz += z[i] * z[i];
        }
    }

    // ---------------------------------------------------------------
    // Compute quantities for convergence test.
    // ---------------------------------------------------------------
    let tmp = ONE / ztz;
    let nrminv = tmp.sqrt();
    let resid = mingma.abs() * nrminv;
    let rqcorr = mingma * tmp;

    Dlar1vResult {
        negcnt,
        ztz,
        mingma,
        r,
        nrminv,
        resid,
        rqcorr,
    }
}
