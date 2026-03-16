use crate::Real;

use super::dlasq4::dlasq4;
use super::dlasq5::dlasq5;
use super::dlasq6::dlasq6;
use super::support::{disnan, dlamch};

const CBIAS: Real = 1.50;
const ZERO: Real = 0.0;
const QURTR: Real = 0.250;
const HALF: Real = 0.5;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const HUNDRD: Real = 100.0;

#[inline]
fn zget(z: &[Real], index1: i32) -> Real {
    z[(index1 as usize) - 1]
}

#[inline]
fn zset(z: &mut [Real], index1: i32, value: Real) {
    z[(index1 as usize) - 1] = value;
}

fn deflate_two(n0: &mut usize, z: &mut [Real], nn: i32, sigma: Real, tol2: Real) {
    if zget(z, nn - 3) > zget(z, nn - 7) {
        let s = zget(z, nn - 3);
        zset(z, nn - 3, zget(z, nn - 7));
        zset(z, nn - 7, s);
    }
    let mut t = HALF * ((zget(z, nn - 7) - zget(z, nn - 3)) + zget(z, nn - 5));
    if zget(z, nn - 5) > zget(z, nn - 3) * tol2 && t != ZERO {
        let mut s = zget(z, nn - 3) * (zget(z, nn - 5) / t);
        if s <= t {
            s = zget(z, nn - 3) * (zget(z, nn - 5) / (t * (ONE + (ONE + s / t).sqrt())));
        } else {
            s = zget(z, nn - 3) * (zget(z, nn - 5) / (t + t.sqrt() * (t + s).sqrt()));
        }
        t = zget(z, nn - 7) + (s + zget(z, nn - 5));
        zset(z, nn - 3, zget(z, nn - 3) * (zget(z, nn - 7) / t));
        zset(z, nn - 7, t);
    }
    zset(z, 4 * *n0 as i32 - 7, zget(z, nn - 7) + sigma);
    zset(z, 4 * *n0 as i32 - 3, zget(z, nn - 3) + sigma);
    *n0 -= 2;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlasq3(
    i0: usize,
    n0: &mut usize,
    z: &mut [Real],
    pp: &mut i32,
    dmin: &mut Real,
    sigma: &mut Real,
    desig: &mut Real,
    qmax: &mut Real,
    nfail: &mut i32,
    iter: &mut i32,
    ndiv: &mut i32,
    ieee: bool,
    ttype: &mut i32,
    dmin1: &mut Real,
    dmin2: &mut Real,
    dn: &mut Real,
    dn1: &mut Real,
    dn2: &mut Real,
    g: &mut Real,
    tau: &mut Real,
) {
    let n0in = *n0;
    let eps = dlamch("Precision");
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;

    loop {
        if *n0 < i0 {
            return;
        }
        if *n0 == i0 {
            zset(
                z,
                4 * *n0 as i32 - 3,
                zget(z, 4 * *n0 as i32 + *pp - 3) + *sigma,
            );
            *n0 -= 1;
            continue;
        }

        let nn = 4 * *n0 as i32 + *pp;
        if *n0 == i0 + 1 {
            deflate_two(n0, z, nn, *sigma, tol2);
            continue;
        }

        if !(zget(z, nn - 5) > tol2 * (*sigma + zget(z, nn - 3))
            && zget(z, nn - 2 * *pp - 4) > tol2 * zget(z, nn - 7))
        {
            zset(
                z,
                4 * *n0 as i32 - 3,
                zget(z, 4 * *n0 as i32 + *pp - 3) + *sigma,
            );
            *n0 -= 1;
            continue;
        }

        if !(zget(z, nn - 9) > tol2 * *sigma && zget(z, nn - 2 * *pp - 8) > tol2 * zget(z, nn - 11))
        {
            deflate_two(n0, z, nn, *sigma, tol2);
            continue;
        }

        if *pp == 2 {
            *pp = 0;
        }

        if *dmin <= ZERO || *n0 < n0in {
            if CBIAS * zget(z, 4 * i0 as i32 + *pp - 3) < zget(z, 4 * *n0 as i32 + *pp - 3) {
                let ipn4 = 4 * (i0 + *n0) as i32;
                let mut j4 = 4 * i0 as i32;
                let end = 2 * (i0 + *n0 - 1) as i32;
                while j4 <= end {
                    let mut temp = zget(z, j4 - 3);
                    zset(z, j4 - 3, zget(z, ipn4 - j4 - 3));
                    zset(z, ipn4 - j4 - 3, temp);

                    temp = zget(z, j4 - 2);
                    zset(z, j4 - 2, zget(z, ipn4 - j4 - 2));
                    zset(z, ipn4 - j4 - 2, temp);

                    temp = zget(z, j4 - 1);
                    zset(z, j4 - 1, zget(z, ipn4 - j4 - 5));
                    zset(z, ipn4 - j4 - 5, temp);

                    temp = zget(z, j4);
                    zset(z, j4, zget(z, ipn4 - j4 - 4));
                    zset(z, ipn4 - j4 - 4, temp);
                    j4 += 4;
                }

                if *n0 - i0 <= 4 {
                    zset(
                        z,
                        4 * *n0 as i32 + *pp - 1,
                        zget(z, 4 * i0 as i32 + *pp - 1),
                    );
                    zset(z, 4 * *n0 as i32 - *pp, zget(z, 4 * i0 as i32 - *pp));
                }

                *dmin2 = (*dmin2).min(zget(z, 4 * *n0 as i32 + *pp - 1));
                zset(
                    z,
                    4 * *n0 as i32 + *pp - 1,
                    zget(z, 4 * *n0 as i32 + *pp - 1)
                        .min(zget(z, 4 * i0 as i32 + *pp - 1))
                        .min(zget(z, 4 * i0 as i32 + *pp + 3)),
                );
                zset(
                    z,
                    4 * *n0 as i32 - *pp,
                    zget(z, 4 * *n0 as i32 - *pp)
                        .min(zget(z, 4 * i0 as i32 - *pp))
                        .min(zget(z, 4 * i0 as i32 - *pp + 4)),
                );
                *qmax = (*qmax)
                    .max(zget(z, 4 * i0 as i32 + *pp - 3).max(zget(z, 4 * i0 as i32 + *pp + 1)));
                *dmin = -ZERO;
            }
        }
        break;
    }

    dlasq4(
        i0, *n0, z, *pp, n0in, *dmin, *dmin1, *dmin2, *dn, *dn1, *dn2, tau, ttype, g,
    );

    let mut do_dlasq6 = false;
    loop {
        dlasq5(
            i0, *n0, z, *pp, tau, *sigma, dmin, dmin1, dmin2, dn, dn1, dn2, ieee, eps,
        );
        *ndiv += (*n0 - i0 + 2) as i32;
        *iter += 1;

        if *dmin >= ZERO && *dmin1 >= ZERO {
            break;
        } else if *dmin < ZERO
            && *dmin1 > ZERO
            && zget(z, 4 * (*n0 as i32 - 1) - *pp) < tol * (*sigma + *dn1)
            && dn.abs() < tol * *sigma
        {
            zset(z, 4 * (*n0 as i32 - 1) - *pp + 2, ZERO);
            *dmin = ZERO;
            break;
        } else if *dmin < ZERO {
            *nfail += 1;
            if *ttype < -22 {
                *tau = ZERO;
            } else if *dmin1 > ZERO {
                *tau = (*tau + *dmin) * (ONE - TWO * eps);
                *ttype -= 11;
            } else {
                *tau *= QURTR;
                *ttype -= 12;
            }
            continue;
        } else if disnan(*dmin) {
            if *tau == ZERO {
                do_dlasq6 = true;
                break;
            }
            *tau = ZERO;
            continue;
        } else {
            do_dlasq6 = true;
            break;
        }
    }

    if do_dlasq6 {
        dlasq6(i0, *n0, z, *pp, dmin, dmin1, dmin2, dn, dn1, dn2);
        *ndiv += (*n0 - i0 + 2) as i32;
        *iter += 1;
        *tau = ZERO;
    }

    if *tau < *sigma {
        *desig += *tau;
        let t = *sigma + *desig;
        *desig -= t - *sigma;
        *sigma = t;
    } else {
        let t = *sigma + *tau;
        *desig = *sigma - (t - *tau) + *desig;
        *sigma = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasq3_deflates_singleton_block() {
        let mut z = vec![1.5, 0.0, 0.0, 0.0];
        let mut n0 = 1usize;
        let mut pp = 0;
        let mut dmin = 0.0;
        let mut sigma = 0.25;
        let mut desig = 0.0;
        let mut qmax = 1.5;
        let mut nfail = 0;
        let mut iter = 0;
        let mut ndiv = 0;
        let mut ttype = 0;
        let mut dmin1 = 0.0;
        let mut dmin2 = 0.0;
        let mut dn = 0.0;
        let mut dn1 = 0.0;
        let mut dn2 = 0.0;
        let mut g = 0.0;
        let mut tau = 0.0;

        dlasq3(
            1, &mut n0, &mut z, &mut pp, &mut dmin, &mut sigma, &mut desig, &mut qmax, &mut nfail,
            &mut iter, &mut ndiv, true, &mut ttype, &mut dmin1, &mut dmin2, &mut dn, &mut dn1,
            &mut dn2, &mut g, &mut tau,
        );

        assert_eq!(n0, 0);
        assert!((z[0] - 1.75).abs() < 1e-12);
    }
}
