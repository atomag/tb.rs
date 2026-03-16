use crate::Real;

use super::support::dlamch;

const ZERO: Real = 0.0;

#[inline]
fn zget(z: &[Real], index1: i32) -> Real {
    z[(index1 as usize) - 1]
}

#[inline]
fn zset(z: &mut [Real], index1: i32, value: Real) {
    z[(index1 as usize) - 1] = value;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlasq6(
    i0: usize,
    n0: usize,
    z: &mut [Real],
    pp: i32,
    dmin: &mut Real,
    dmin1: &mut Real,
    dmin2: &mut Real,
    dn: &mut Real,
    dnm1: &mut Real,
    dnm2: &mut Real,
) {
    if n0 <= i0.saturating_add(1) {
        return;
    }

    let safmin = dlamch("Safe minimum");
    let mut j4 = 4 * i0 as i32 + pp - 3;
    let mut emin = zget(z, j4 + 4);
    let mut d = zget(z, j4);
    *dmin = d;

    if pp == 0 {
        let mut loop_j4 = 4 * i0 as i32;
        let end = 4 * (n0 as i32 - 3);
        while loop_j4 <= end {
            zset(z, loop_j4 - 2, d + zget(z, loop_j4 - 1));
            if zget(z, loop_j4 - 2) == ZERO {
                zset(z, loop_j4, ZERO);
                d = zget(z, loop_j4 + 1);
                *dmin = d;
                emin = ZERO;
            } else if safmin * zget(z, loop_j4 + 1) < zget(z, loop_j4 - 2)
                && safmin * zget(z, loop_j4 - 2) < zget(z, loop_j4 + 1)
            {
                let temp = zget(z, loop_j4 + 1) / zget(z, loop_j4 - 2);
                zset(z, loop_j4, zget(z, loop_j4 - 1) * temp);
                d *= temp;
            } else {
                zset(
                    z,
                    loop_j4,
                    zget(z, loop_j4 + 1) * (zget(z, loop_j4 - 1) / zget(z, loop_j4 - 2)),
                );
                d = zget(z, loop_j4 + 1) * (d / zget(z, loop_j4 - 2));
            }
            *dmin = (*dmin).min(d);
            emin = emin.min(zget(z, loop_j4));
            loop_j4 += 4;
        }
    } else {
        let mut loop_j4 = 4 * i0 as i32;
        let end = 4 * (n0 as i32 - 3);
        while loop_j4 <= end {
            zset(z, loop_j4 - 3, d + zget(z, loop_j4));
            if zget(z, loop_j4 - 3) == ZERO {
                zset(z, loop_j4 - 1, ZERO);
                d = zget(z, loop_j4 + 2);
                *dmin = d;
                emin = ZERO;
            } else if safmin * zget(z, loop_j4 + 2) < zget(z, loop_j4 - 3)
                && safmin * zget(z, loop_j4 - 3) < zget(z, loop_j4 + 2)
            {
                let temp = zget(z, loop_j4 + 2) / zget(z, loop_j4 - 3);
                zset(z, loop_j4 - 1, zget(z, loop_j4) * temp);
                d *= temp;
            } else {
                zset(
                    z,
                    loop_j4 - 1,
                    zget(z, loop_j4 + 2) * (zget(z, loop_j4) / zget(z, loop_j4 - 3)),
                );
                d = zget(z, loop_j4 + 2) * (d / zget(z, loop_j4 - 3));
            }
            *dmin = (*dmin).min(d);
            emin = emin.min(zget(z, loop_j4 - 1));
            loop_j4 += 4;
        }
    }

    *dnm2 = d;
    *dmin2 = *dmin;
    j4 = 4 * (n0 as i32 - 2) - pp;
    let mut j4p2 = j4 + 2 * pp - 1;
    zset(z, j4 - 2, *dnm2 + zget(z, j4p2));
    if zget(z, j4 - 2) == ZERO {
        zset(z, j4, ZERO);
        *dnm1 = zget(z, j4p2 + 2);
        *dmin = *dnm1;
        emin = ZERO;
    } else if safmin * zget(z, j4p2 + 2) < zget(z, j4 - 2)
        && safmin * zget(z, j4 - 2) < zget(z, j4p2 + 2)
    {
        let temp = zget(z, j4p2 + 2) / zget(z, j4 - 2);
        zset(z, j4, zget(z, j4p2) * temp);
        *dnm1 = *dnm2 * temp;
    } else {
        zset(z, j4, zget(z, j4p2 + 2) * (zget(z, j4p2) / zget(z, j4 - 2)));
        *dnm1 = zget(z, j4p2 + 2) * (*dnm2 / zget(z, j4 - 2));
    }
    *dmin = (*dmin).min(*dnm1);

    *dmin1 = *dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    zset(z, j4 - 2, *dnm1 + zget(z, j4p2));
    if zget(z, j4 - 2) == ZERO {
        zset(z, j4, ZERO);
        *dn = zget(z, j4p2 + 2);
        *dmin = *dn;
        emin = ZERO;
    } else if safmin * zget(z, j4p2 + 2) < zget(z, j4 - 2)
        && safmin * zget(z, j4 - 2) < zget(z, j4p2 + 2)
    {
        let temp = zget(z, j4p2 + 2) / zget(z, j4 - 2);
        zset(z, j4, zget(z, j4p2) * temp);
        *dn = *dnm1 * temp;
    } else {
        zset(z, j4, zget(z, j4p2 + 2) * (zget(z, j4p2) / zget(z, j4 - 2)));
        *dn = zget(z, j4p2 + 2) * (*dnm1 / zget(z, j4 - 2));
    }
    *dmin = (*dmin).min(*dn);

    zset(z, j4 + 2, *dn);
    zset(z, 4 * n0 as i32 - pp, emin);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasq6_runs_on_small_positive_qd_segment() {
        let mut z = vec![0.0; 16];
        z[0] = 4.0;
        z[2] = 0.6;
        z[4] = 3.0;
        z[6] = 0.4;
        z[8] = 2.0;
        z[10] = 0.2;
        z[12] = 1.0;
        z[15] = 0.2;

        let mut dmin = 0.0;
        let mut dmin1 = 0.0;
        let mut dmin2 = 0.0;
        let mut dn = 0.0;
        let mut dnm1 = 0.0;
        let mut dnm2 = 0.0;

        dlasq6(
            1, 4, &mut z, 0, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dnm1, &mut dnm2,
        );

        assert!(dmin.is_finite());
        assert!(dmin1.is_finite());
        assert!(dmin2.is_finite());
        assert!(dn.is_finite());
        assert!(dnm1.is_finite());
        assert!(dnm2.is_finite());
        assert!(z.iter().all(|value| value.is_finite()));
    }
}
