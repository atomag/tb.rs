//! DLAED6: compute one root of the secular equation.
//!
//! Translated from LAPACK's dlaed6.f.

use crate::{Error, Real, Result};

use super::dlamch::{dlamch_base, dlamch_eps, dlamch_sfmin};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const THREE: Real = 3.0;
const FOUR: Real = 4.0;
const EIGHT: Real = 8.0;
const MAXIT: usize = 40;

#[allow(dead_code)]
pub(crate) fn dlaed6(
    kniter: usize,
    orgati: bool,
    rho: Real,
    d: &[Real; 3],
    z: &[Real; 3],
    finit: Real,
) -> Result<Real> {
    let mut lbd;
    let mut ubd;

    if orgati {
        lbd = d[1];
        ubd = d[2];
    } else {
        lbd = d[0];
        ubd = d[1];
    }

    if finit < ZERO {
        lbd = ZERO;
    } else {
        ubd = ZERO;
    }

    let niter = 1usize;
    let mut tau = ZERO;

    if kniter == 2 {
        let mut temp;
        let mut a;
        let mut b;
        let mut c;

        if orgati {
            temp = (d[2] - d[1]) / TWO;
            c = rho + z[0] / ((d[0] - d[1]) - temp);
            a = c * (d[1] + d[2]) + z[1] + z[2];
            b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
        } else {
            temp = (d[0] - d[1]) / TWO;
            c = rho + z[2] / ((d[2] - d[1]) - temp);
            a = c * (d[0] + d[1]) + z[0] + z[1];
            b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
        }

        temp = a.abs().max(b.abs()).max(c.abs());
        a /= temp;
        b /= temp;
        c /= temp;

        tau = if c == ZERO {
            b / a
        } else if a <= ZERO {
            (a - ((a * a - FOUR * b * c).abs()).sqrt()) / (TWO * c)
        } else {
            TWO * b / (a + ((a * a - FOUR * b * c).abs()).sqrt())
        };

        if tau < lbd || tau > ubd {
            tau = (lbd + ubd) / TWO;
        }

        if d[0] == tau || d[1] == tau || d[2] == tau {
            tau = ZERO;
        } else {
            temp = finit
                + tau * z[0] / (d[0] * (d[0] - tau))
                + tau * z[1] / (d[1] * (d[1] - tau))
                + tau * z[2] / (d[2] * (d[2] - tau));

            if temp <= ZERO {
                lbd = tau;
            } else {
                ubd = tau;
            }

            if finit.abs() <= temp.abs() {
                tau = ZERO;
            }
        }
    }

    let eps = dlamch_eps();
    let base = dlamch_base();
    let small1 = base.powi((dlamch_sfmin().ln() / base.ln() / THREE).trunc() as i32);
    let sminv1 = ONE / small1;
    let small2 = small1 * small1;
    let sminv2 = sminv1 * sminv1;

    let mut dscale = [ZERO; 3];
    let mut zscale = [ZERO; 3];
    let mut scale = false;
    let sclinv: Real;

    let temp_distance = if orgati {
        (d[1] - tau).abs().min((d[2] - tau).abs())
    } else {
        (d[0] - tau).abs().min((d[1] - tau).abs())
    };

    if temp_distance <= small1 {
        scale = true;
        let (sclfac, sclinv_local) = if temp_distance <= small2 {
            (sminv2, small2)
        } else {
            (sminv1, small1)
        };

        for i in 0..3 {
            dscale[i] = d[i] * sclfac;
            zscale[i] = z[i] * sclfac;
        }

        tau *= sclfac;
        lbd *= sclfac;
        ubd *= sclfac;
        sclinv = sclinv_local;
    } else {
        for i in 0..3 {
            dscale[i] = d[i];
            zscale[i] = z[i];
        }
        sclinv = ONE;
    }

    let mut fc;
    let mut df;
    let mut ddf;
    let mut f;
    fc = ZERO;
    df = ZERO;
    ddf = ZERO;
    for i in 0..3 {
        let temp1 = ONE / (dscale[i] - tau);
        let temp2 = zscale[i] * temp1;
        let temp3 = temp2 * temp1;
        fc += temp2 / dscale[i];
        df += temp3;
        ddf += temp3 * temp1;
    }
    f = finit + tau * fc;

    let mut converged = f == ZERO;
    if !converged {
        if f <= ZERO {
            lbd = tau;
        } else {
            ubd = tau;
        }

        for _ in (niter + 1)..=MAXIT {
            let (temp1, temp2) = if orgati {
                (dscale[1] - tau, dscale[2] - tau)
            } else {
                (dscale[0] - tau, dscale[1] - tau)
            };

            let mut a = (temp1 + temp2) * f - temp1 * temp2 * df;
            let mut b = temp1 * temp2 * f;
            let mut c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf;
            let temp = a.abs().max(b.abs()).max(c.abs());
            a /= temp;
            b /= temp;
            c /= temp;

            let eta = if c == ZERO {
                b / a
            } else if a <= ZERO {
                (a - ((a * a - FOUR * b * c).abs()).sqrt()) / (TWO * c)
            } else {
                TWO * b / (a + ((a * a - FOUR * b * c).abs()).sqrt())
            };

            let eta = if f * eta >= ZERO { -f / df } else { eta };

            tau += eta;

            if tau < lbd || tau > ubd {
                tau = (lbd + ubd) / TWO;
            }

            fc = ZERO;
            let mut errexp = ZERO;
            df = ZERO;
            ddf = ZERO;

            let mut zero_step = false;
            for i in 0..3 {
                let tmp = dscale[i] - tau;
                if tmp != ZERO {
                    let temp1 = ONE / tmp;
                    let temp2 = zscale[i] * temp1;
                    let temp3 = temp2 * temp1;
                    fc += temp2 / dscale[i];
                    errexp += (temp2 / dscale[i]).abs();
                    df += temp3;
                    ddf += temp3 * temp1;
                } else {
                    zero_step = true;
                    break;
                }
            }

            if zero_step {
                converged = true;
                break;
            }

            f = finit + tau * fc;
            errexp = EIGHT * (finit.abs() + tau.abs() * errexp) + tau.abs() * df;

            if f.abs() <= FOUR * eps * errexp || (ubd - lbd) <= FOUR * eps * tau.abs() {
                converged = true;
                break;
            }

            if f <= ZERO {
                lbd = tau;
            } else {
                ubd = tau;
            }
        }
    }

    if !converged {
        return Err(Error::Numerical(
            "DLAED6: algorithm failed to converge".to_string(),
        ));
    }

    if scale {
        tau *= sclinv;
    }

    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secular_f(d: &[Real; 3], z: &[Real; 3], rho: Real, x: Real) -> Real {
        rho + z[0] / (d[0] - x) + z[1] / (d[1] - x) + z[2] / (d[2] - x)
    }

    #[test]
    fn dlaed6_orgati_true_root_is_between_d2_and_d3() {
        let d = [-3.0, -2.0, -1.0];
        let z = [1.0, 1.0, 1.0];
        let rho = 2.0;
        let finit = rho + z[0] / d[0] + z[1] / d[1] + z[2] / d[2];

        let tau = dlaed6(2, true, rho, &d, &z, finit).unwrap();

        assert!(d[1] < tau && tau < d[2]);
        assert!(
            (secular_f(&d, &z, rho, d[1] + 1e-12) * secular_f(&d, &z, rho, d[2] - 1e-12)) <= 0.0
        );
        assert!(secular_f(&d, &z, rho, tau).abs() < 1e-12);
    }

    #[test]
    fn dlaed6_orgati_false_root_is_between_d1_and_d2() {
        let d = [-3.0, -2.0, -1.0];
        let z = [1.0, 1.0, 1.0];
        let rho = 2.0;
        let finit = rho + z[0] / d[0] + z[1] / d[1] + z[2] / d[2];

        let tau = dlaed6(2, false, rho, &d, &z, finit).unwrap();

        assert!(d[0] < tau && tau < d[1]);
        assert!(
            (secular_f(&d, &z, rho, d[0] + 1e-12) * secular_f(&d, &z, rho, d[1] - 1e-12)) <= 0.0
        );
        assert!(secular_f(&d, &z, rho, tau).abs() < 1e-12);
    }
}
