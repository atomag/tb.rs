use crate::Real;

use super::dlasq3::dlasq3;
use super::dlasrt::dlasrt;
use super::support::{dlamch, ilaenv};

const CBIAS: Real = 1.50;
const ZERO: Real = 0.0;
const HALF: Real = 0.5;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const FOUR: Real = 4.0;
const HUNDRD: Real = 100.0;

#[inline]
fn zget(z: &[Real], index1: i32) -> Real {
    z[(index1 as usize) - 1]
}

#[inline]
fn zset(z: &mut [Real], index1: i32, value: Real) {
    z[(index1 as usize) - 1] = value;
}

pub(crate) fn dlasq2(n: usize, z: &mut [Real]) -> i32 {
    if n == 0 {
        return 0;
    }
    if z.len() < 4 * n {
        return -2;
    }

    let mut info = 0_i32;
    let eps = dlamch("Precision");
    let safmin = dlamch("Safe minimum");
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;

    if n == 1 {
        if zget(z, 1) < ZERO {
            return -201;
        }
        return 0;
    }

    if n == 2 {
        if zget(z, 1) < ZERO {
            return -201;
        }
        if zget(z, 2) < ZERO {
            return -202;
        }
        if zget(z, 3) < ZERO {
            return -203;
        }
        if zget(z, 3) > zget(z, 1) {
            let d = zget(z, 3);
            zset(z, 3, zget(z, 1));
            zset(z, 1, d);
        }
        zset(z, 5, zget(z, 1) + zget(z, 2) + zget(z, 3));
        if zget(z, 2) > zget(z, 3) * tol2 {
            let mut t = HALF * ((zget(z, 1) - zget(z, 3)) + zget(z, 2));
            let mut s = zget(z, 3) * (zget(z, 2) / t);
            if s <= t {
                s = zget(z, 3) * (zget(z, 2) / (t * (ONE + (ONE + s / t).sqrt())));
            } else {
                s = zget(z, 3) * (zget(z, 2) / (t + t.sqrt() * (t + s).sqrt()));
            }
            t = zget(z, 1) + (s + zget(z, 2));
            zset(z, 3, zget(z, 3) * (zget(z, 1) / t));
            zset(z, 1, t);
        }
        zset(z, 2, zget(z, 3));
        zset(z, 6, zget(z, 2) + zget(z, 1));
        return 0;
    }

    zset(z, 2 * n as i32, ZERO);
    let mut emin = zget(z, 2);
    let mut qmax = ZERO;
    let mut _zmax = ZERO;
    let mut d = ZERO;
    let mut e = ZERO;

    let mut k = 1_i32;
    while k <= 2 * (n as i32 - 1) {
        if zget(z, k) < ZERO {
            return -(200 + k);
        }
        if zget(z, k + 1) < ZERO {
            return -(200 + k + 1);
        }
        d += zget(z, k);
        e += zget(z, k + 1);
        qmax = qmax.max(zget(z, k));
        emin = emin.min(zget(z, k + 1));
        _zmax = qmax.max(_zmax).max(zget(z, k + 1));
        k += 2;
    }
    if zget(z, 2 * n as i32 - 1) < ZERO {
        return -(200 + 2 * n as i32 - 1);
    }
    d += zget(z, 2 * n as i32 - 1);
    qmax = qmax.max(zget(z, 2 * n as i32 - 1));
    _zmax = qmax.max(_zmax);

    if e == ZERO {
        for k in 2..=n {
            zset(z, k as i32, zget(z, 2 * k as i32 - 1));
        }
        let _ = dlasrt('D', &mut z[..n]);
        zset(z, 2 * n as i32 - 1, d);
        return 0;
    }

    let trace = d + e;
    if trace == ZERO {
        zset(z, 2 * n as i32 - 1, ZERO);
        return 0;
    }

    let ieee = ilaenv(10, "DLASQ2", "N", 1, 2, 3, 4) == 1;

    let mut k = 2 * n as i32;
    while k >= 2 {
        zset(z, 2 * k, ZERO);
        zset(z, 2 * k - 1, zget(z, k));
        zset(z, 2 * k - 2, ZERO);
        zset(z, 2 * k - 3, zget(z, k - 1));
        k -= 2;
    }

    let mut i0 = 1usize;
    let mut n0 = n;

    if CBIAS * zget(z, 4 * i0 as i32 - 3) < zget(z, 4 * n0 as i32 - 3) {
        let ipn4 = 4 * (i0 + n0) as i32;
        let mut i4 = 4 * i0 as i32;
        let end = 2 * (i0 + n0 - 1) as i32;
        while i4 <= end {
            let mut temp = zget(z, i4 - 3);
            zset(z, i4 - 3, zget(z, ipn4 - i4 - 3));
            zset(z, ipn4 - i4 - 3, temp);
            temp = zget(z, i4 - 1);
            zset(z, i4 - 1, zget(z, ipn4 - i4 - 5));
            zset(z, ipn4 - i4 - 5, temp);
            i4 += 4;
        }
    }

    let mut pp = 0_i32;
    for _ in 0..2 {
        d = zget(z, 4 * n0 as i32 + pp - 3);
        let mut i4 = 4 * (n0 as i32 - 1) + pp;
        let end = 4 * i0 as i32 + pp;
        while i4 >= end {
            if zget(z, i4 - 1) <= tol2 * d {
                zset(z, i4 - 1, -ZERO);
                d = zget(z, i4 - 3);
            } else {
                d = zget(z, i4 - 3) * (d / (d + zget(z, i4 - 1)));
            }
            i4 -= 4;
        }

        emin = zget(z, 4 * i0 as i32 + pp + 1);
        d = zget(z, 4 * i0 as i32 + pp - 3);
        let mut i4 = 4 * i0 as i32 + pp;
        let end = 4 * (n0 as i32 - 1) + pp;
        while i4 <= end {
            zset(z, i4 - 2 * pp - 2, d + zget(z, i4 - 1));
            if zget(z, i4 - 1) <= tol2 * d {
                zset(z, i4 - 1, -ZERO);
                zset(z, i4 - 2 * pp - 2, d);
                zset(z, i4 - 2 * pp, ZERO);
                d = zget(z, i4 + 1);
            } else if safmin * zget(z, i4 + 1) < zget(z, i4 - 2 * pp - 2)
                && safmin * zget(z, i4 - 2 * pp - 2) < zget(z, i4 + 1)
            {
                let temp = zget(z, i4 + 1) / zget(z, i4 - 2 * pp - 2);
                zset(z, i4 - 2 * pp, zget(z, i4 - 1) * temp);
                d *= temp;
            } else {
                zset(
                    z,
                    i4 - 2 * pp,
                    zget(z, i4 + 1) * (zget(z, i4 - 1) / zget(z, i4 - 2 * pp - 2)),
                );
                d = zget(z, i4 + 1) * (d / zget(z, i4 - 2 * pp - 2));
            }
            emin = emin.min(zget(z, i4 - 2 * pp));
            i4 += 4;
        }
        zset(z, 4 * n0 as i32 - pp - 2, d);

        qmax = zget(z, 4 * i0 as i32 - pp - 2);
        let mut i4 = 4 * i0 as i32 - pp + 2;
        let end = 4 * n0 as i32 - pp - 2;
        while i4 <= end {
            qmax = qmax.max(zget(z, i4));
            i4 += 4;
        }
        pp = 1 - pp;
    }

    let mut ttype = 0_i32;
    let mut dmin1 = ZERO;
    let mut dmin2 = ZERO;
    let mut dn = ZERO;
    let mut dn1 = ZERO;
    let mut dn2 = ZERO;
    let mut g = ZERO;
    let mut tau = ZERO;
    let mut iter = 2_i32;
    let mut nfail = 0_i32;
    let mut ndiv = 2 * (n0 - i0) as i32;

    let mut finished = false;
    for _ in 1..=n + 1 {
        if n0 < 1 {
            finished = true;
            break;
        }

        let mut desig = ZERO;
        let mut sigma = if n0 == n {
            ZERO
        } else {
            -zget(z, 4 * n0 as i32 - 1)
        };
        if sigma < ZERO {
            return 1;
        }

        let mut emax = ZERO;
        if n0 > i0 {
            emin = zget(z, 4 * n0 as i32 - 5).abs();
        } else {
            emin = ZERO;
        }
        let mut qmin = zget(z, 4 * n0 as i32 - 3);
        qmax = qmin;

        let mut i4 = 4 * n0 as i32;
        let mut split_found = false;
        while i4 >= 8 {
            if zget(z, i4 - 5) <= ZERO {
                split_found = true;
                break;
            }
            if qmin >= FOUR * emax {
                qmin = qmin.min(zget(z, i4 - 3));
                emax = emax.max(zget(z, i4 - 5));
            }
            qmax = qmax.max(zget(z, i4 - 7) + zget(z, i4 - 5));
            emin = emin.min(zget(z, i4 - 5));
            i4 -= 4;
        }
        if !split_found {
            i4 = 4;
        }

        i0 = (i4 / 4) as usize;
        pp = 0;

        if n0 - i0 > 1 {
            let mut dee = zget(z, 4 * i0 as i32 - 3);
            let mut deemin = dee;
            let mut kmin = i0;
            let mut i4 = 4 * i0 as i32 + 1;
            let end = 4 * n0 as i32 - 3;
            while i4 <= end {
                dee = zget(z, i4) * (dee / (dee + zget(z, i4 - 2)));
                if dee <= deemin {
                    deemin = dee;
                    kmin = ((i4 + 3) / 4) as usize;
                }
                i4 += 4;
            }
            if (kmin - i0) * 2 < n0 - kmin && deemin <= HALF * zget(z, 4 * n0 as i32 - 3) {
                let ipn4 = 4 * (i0 + n0) as i32;
                pp = 2;
                let mut i4 = 4 * i0 as i32;
                let end = 2 * (i0 + n0 - 1) as i32;
                while i4 <= end {
                    let mut temp = zget(z, i4 - 3);
                    zset(z, i4 - 3, zget(z, ipn4 - i4 - 3));
                    zset(z, ipn4 - i4 - 3, temp);

                    temp = zget(z, i4 - 2);
                    zset(z, i4 - 2, zget(z, ipn4 - i4 - 2));
                    zset(z, ipn4 - i4 - 2, temp);

                    temp = zget(z, i4 - 1);
                    zset(z, i4 - 1, zget(z, ipn4 - i4 - 5));
                    zset(z, ipn4 - i4 - 5, temp);

                    temp = zget(z, i4);
                    zset(z, i4, zget(z, ipn4 - i4 - 4));
                    zset(z, ipn4 - i4 - 4, temp);
                    i4 += 4;
                }
            }
        }

        let mut dmin = -ZERO.max(qmin - TWO * qmin.sqrt() * emax.sqrt());
        let nbig = 100 * (n0 - i0 + 1);
        let mut converged_block = false;

        for _ in 1..=nbig {
            if i0 > n0 {
                converged_block = true;
                break;
            }

            dlasq3(
                i0, &mut n0, z, &mut pp, &mut dmin, &mut sigma, &mut desig, &mut qmax, &mut nfail,
                &mut iter, &mut ndiv, ieee, &mut ttype, &mut dmin1, &mut dmin2, &mut dn, &mut dn1,
                &mut dn2, &mut g, &mut tau,
            );

            pp = 1 - pp;

            if pp == 0 && n0 - i0 >= 3 {
                if zget(z, 4 * n0 as i32) <= tol2 * qmax
                    || zget(z, 4 * n0 as i32 - 1) <= tol2 * sigma
                {
                    let mut splt = i0 - 1;
                    qmax = zget(z, 4 * i0 as i32 - 3);
                    emin = zget(z, 4 * i0 as i32 - 1);
                    let mut oldemn = zget(z, 4 * i0 as i32);
                    let mut i4 = 4 * i0 as i32;
                    let end = 4 * (n0 as i32 - 3);
                    while i4 <= end {
                        if zget(z, i4) <= tol2 * zget(z, i4 - 3) || zget(z, i4 - 1) <= tol2 * sigma
                        {
                            zset(z, i4 - 1, -sigma);
                            splt = (i4 / 4) as usize;
                            qmax = ZERO;
                            emin = zget(z, i4 + 3);
                            oldemn = zget(z, i4 + 4);
                        } else {
                            qmax = qmax.max(zget(z, i4 + 1));
                            emin = emin.min(zget(z, i4 - 1));
                            oldemn = oldemn.min(zget(z, i4));
                        }
                        i4 += 4;
                    }
                    zset(z, 4 * n0 as i32 - 1, emin);
                    zset(z, 4 * n0 as i32, oldemn);
                    i0 = splt + 1;
                }
            }
        }

        if !converged_block {
            info = 2;

            let mut i1 = i0;
            loop {
                let mut tempq = zget(z, 4 * i0 as i32 - 3);
                zset(z, 4 * i0 as i32 - 3, zget(z, 4 * i0 as i32 - 3) + sigma);
                for k in (i0 + 1)..=n0 {
                    let tempe = zget(z, 4 * k as i32 - 5);
                    zset(
                        z,
                        4 * k as i32 - 5,
                        zget(z, 4 * k as i32 - 5) * (tempq / zget(z, 4 * k as i32 - 7)),
                    );
                    tempq = zget(z, 4 * k as i32 - 3);
                    zset(
                        z,
                        4 * k as i32 - 3,
                        zget(z, 4 * k as i32 - 3) + sigma + tempe - zget(z, 4 * k as i32 - 5),
                    );
                }

                if i1 > 1 {
                    let n1 = i1 - 1;
                    while i1 >= 2 && zget(z, 4 * i1 as i32 - 5) >= ZERO {
                        i1 -= 1;
                    }
                    sigma = -zget(z, 4 * n1 as i32 - 1);
                    continue;
                }
                break;
            }

            for k in 1..=n {
                zset(z, 2 * k as i32 - 1, zget(z, 4 * k as i32 - 3));
                if k < n0 {
                    zset(z, 2 * k as i32, zget(z, 4 * k as i32 - 1));
                } else {
                    zset(z, 2 * k as i32, ZERO);
                }
            }
            return info;
        }
    }

    if !finished {
        return 3;
    }

    for k in 2..=n {
        zset(z, k as i32, zget(z, 4 * k as i32 - 3));
    }

    let _ = dlasrt('D', &mut z[..n]);

    e = ZERO;
    for k in (1..=n).rev() {
        e += zget(z, k as i32);
    }

    zset(z, 2 * n as i32 + 1, trace);
    zset(z, 2 * n as i32 + 2, e);
    zset(z, 2 * n as i32 + 3, iter as Real);
    zset(z, 2 * n as i32 + 4, ndiv as Real / (n * n) as Real);
    zset(z, 2 * n as i32 + 5, HUNDRD * nfail as Real / iter as Real);
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasq2_diagonal_qd_returns_sorted_diagonal() {
        let mut z = vec![0.0; 12];
        z[0] = 4.0;
        z[1] = 0.0;
        z[2] = 1.0;
        z[3] = 0.0;
        z[4] = 3.0;

        let info = dlasq2(3, &mut z);
        assert_eq!(info, 0);
        assert_eq!(z[0], 4.0);
        assert_eq!(z[1], 3.0);
        assert_eq!(z[2], 1.0);
        assert!((z[4] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn test_dlasq2_positive_tridiagonal_qd_runs_and_reports_metrics() {
        let mut z = vec![0.0; 16];
        z[0] = 4.0;
        z[1] = 0.5;
        z[2] = 3.0;
        z[3] = 0.25;
        z[4] = 2.0;

        let info = dlasq2(3, &mut z);
        assert_eq!(info, 0);
        assert!(z[0] >= z[1] && z[1] >= z[2]);
        assert!(z[0] > 0.0 && z[1] > 0.0 && z[2] > 0.0);
        assert!((z[6] - (4.0 + 0.5 + 3.0 + 0.25 + 2.0)).abs() < 1e-12);
        assert!((z[7] - (z[0] + z[1] + z[2])).abs() < 1e-10);
    }
}
