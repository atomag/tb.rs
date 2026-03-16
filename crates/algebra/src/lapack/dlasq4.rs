use crate::Real;

const CNST1: Real = 0.5630;
const CNST2: Real = 1.010;
const CNST3: Real = 1.050;
const QURTR: Real = 0.250;
const THIRD: Real = 0.3330;
const HALF: Real = 0.50;
const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const HUNDRD: Real = 100.0;

#[inline]
fn zget(z: &[Real], index1: i32) -> Real {
    z[(index1 as usize) - 1]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlasq4(
    i0: usize,
    n0: usize,
    z: &[Real],
    pp: i32,
    n0in: usize,
    dmin: Real,
    dmin1: Real,
    dmin2: Real,
    dn: Real,
    dn1: Real,
    dn2: Real,
    tau: &mut Real,
    ttype: &mut i32,
    g: &mut Real,
) {
    if dmin <= ZERO {
        *tau = -dmin;
        *ttype = -1;
        return;
    }

    let nn = 4 * n0 as i32 + pp;
    let mut s;

    if n0in == n0 {
        if dmin == dn || dmin == dn1 {
            let b1 = zget(z, nn - 3).sqrt() * zget(z, nn - 5).sqrt();
            let b2 = zget(z, nn - 7).sqrt() * zget(z, nn - 9).sqrt();
            let a2 = zget(z, nn - 7) + zget(z, nn - 5);

            if dmin == dn && dmin1 == dn1 {
                let gap2 = dmin2 - a2 - dmin2 * QURTR;
                let gap1 = if gap2 > ZERO && gap2 > b2 {
                    a2 - dn - (b2 / gap2) * b2
                } else {
                    a2 - dn - (b1 + b2)
                };
                if gap1 > ZERO && gap1 > b1 {
                    s = (dn - (b1 / gap1) * b1).max(HALF * dmin);
                    *ttype = -2;
                } else {
                    s = ZERO;
                    if dn > b1 {
                        s = dn - b1;
                    }
                    if a2 > (b1 + b2) {
                        s = s.min(a2 - (b1 + b2));
                    }
                    s = s.max(THIRD * dmin);
                    *ttype = -3;
                }
            } else {
                *ttype = -4;
                s = QURTR * dmin;
                let gam;
                let mut a2 = ZERO;
                let mut b2;
                let mut np;
                if dmin == dn {
                    gam = dn;
                    if zget(z, nn - 5) > zget(z, nn - 7) {
                        return;
                    }
                    b2 = zget(z, nn - 5) / zget(z, nn - 7);
                    np = nn - 9;
                } else {
                    np = nn - 2 * pp;
                    gam = dn1;
                    if zget(z, np - 4) > zget(z, np - 2) {
                        return;
                    }
                    a2 = zget(z, np - 4) / zget(z, np - 2);
                    if zget(z, nn - 9) > zget(z, nn - 11) {
                        return;
                    }
                    b2 = zget(z, nn - 9) / zget(z, nn - 11);
                    np = nn - 13;
                }

                a2 += b2;
                let lower = 4 * i0 as i32 - 1 + pp;
                let mut i4 = np;
                while i4 >= lower {
                    if b2 == ZERO {
                        break;
                    }
                    let b1 = b2;
                    if zget(z, i4) > zget(z, i4 - 2) {
                        return;
                    }
                    b2 *= zget(z, i4) / zget(z, i4 - 2);
                    a2 += b2;
                    if HUNDRD * b2.max(b1) < a2 || CNST1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 = CNST3 * a2;
                if a2 < CNST1 {
                    s = gam * (ONE - a2.sqrt()) / (ONE + a2);
                }
            }
        } else if dmin == dn2 {
            *ttype = -5;
            s = QURTR * dmin;

            let np = nn - 2 * pp;
            let b1 = zget(z, np - 2);
            let mut b2 = zget(z, np - 6);
            let gam = dn2;
            if zget(z, np - 8) > b2 || zget(z, np - 4) > b1 {
                return;
            }
            let mut a2 = (zget(z, np - 8) / b2) * (ONE + zget(z, np - 4) / b1);

            if n0 - i0 > 2 {
                b2 = zget(z, nn - 13) / zget(z, nn - 15);
                a2 += b2;
                let lower = 4 * i0 as i32 - 1 + pp;
                let mut i4 = nn - 17;
                while i4 >= lower {
                    if b2 == ZERO {
                        break;
                    }
                    let b1 = b2;
                    if zget(z, i4) > zget(z, i4 - 2) {
                        return;
                    }
                    b2 *= zget(z, i4) / zget(z, i4 - 2);
                    a2 += b2;
                    if HUNDRD * b2.max(b1) < a2 || CNST1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 = CNST3 * a2;
            }

            if a2 < CNST1 {
                s = gam * (ONE - a2.sqrt()) / (ONE + a2);
            }
        } else {
            if *ttype == -6 {
                *g += THIRD * (ONE - *g);
            } else if *ttype == -18 {
                *g = QURTR * THIRD;
            } else {
                *g = QURTR;
            }
            s = *g * dmin;
            *ttype = -6;
        }
    } else if n0in == n0 + 1 {
        if dmin1 == dn1 && dmin2 == dn2 {
            *ttype = -7;
            s = THIRD * dmin1;
            if zget(z, nn - 5) > zget(z, nn - 7) {
                return;
            }
            let mut b1 = zget(z, nn - 5) / zget(z, nn - 7);
            let mut b2 = b1;
            if b2 != ZERO {
                let lower = 4 * i0 as i32 - 1 + pp;
                let mut i4 = 4 * n0 as i32 - 9 + pp;
                while i4 >= lower {
                    let a2 = b1;
                    if zget(z, i4) > zget(z, i4 - 2) {
                        return;
                    }
                    b1 *= zget(z, i4) / zget(z, i4 - 2);
                    b2 += b1;
                    if HUNDRD * b1.max(a2) < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin1 / (ONE + b2.powi(2));
            let gap2 = HALF * dmin2 - a2;
            if gap2 > ZERO && gap2 > b2 * a2 {
                s = s.max(a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = s.max(a2 * (ONE - CNST2 * b2));
                *ttype = -8;
            }
        } else {
            s = QURTR * dmin1;
            if dmin1 == dn1 {
                s = HALF * dmin1;
            }
            *ttype = -9;
        }
    } else if n0in == n0 + 2 {
        if dmin2 == dn2 && TWO * zget(z, nn - 5) < zget(z, nn - 7) {
            *ttype = -10;
            s = THIRD * dmin2;
            if zget(z, nn - 5) > zget(z, nn - 7) {
                return;
            }
            let mut b1 = zget(z, nn - 5) / zget(z, nn - 7);
            let mut b2 = b1;
            if b2 != ZERO {
                let lower = 4 * i0 as i32 - 1 + pp;
                let mut i4 = 4 * n0 as i32 - 9 + pp;
                while i4 >= lower {
                    if zget(z, i4) > zget(z, i4 - 2) {
                        return;
                    }
                    b1 *= zget(z, i4) / zget(z, i4 - 2);
                    b2 += b1;
                    if HUNDRD * b1 < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin2 / (ONE + b2.powi(2));
            let gap2 = zget(z, nn - 7) + zget(z, nn - 9)
                - zget(z, nn - 11).sqrt() * zget(z, nn - 9).sqrt()
                - a2;
            if gap2 > ZERO && gap2 > b2 * a2 {
                s = s.max(a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = s.max(a2 * (ONE - CNST2 * b2));
            }
        } else {
            s = QURTR * dmin2;
            *ttype = -11;
        }
    } else {
        s = ZERO;
        *ttype = -12;
    }

    *tau = s;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasq4_negative_dmin_forces_shift() {
        let z = vec![0.0; 16];
        let mut tau = 1.0;
        let mut ttype = 0;
        let mut g = 0.0;
        dlasq4(
            1, 4, &z, 0, 4, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, &mut tau, &mut ttype, &mut g,
        );
        assert_eq!(tau, 0.25);
        assert_eq!(ttype, -1);
    }
}
