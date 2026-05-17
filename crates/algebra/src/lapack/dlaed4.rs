//! DLAED4: compute one root of the secular equation.
//!
//! Translated from LAPACK's `dlaed4.f`.
//!
//! The `i` argument is Rust 0-based; LAPACK's 1-based `I` equals `i + 1`.

use crate::{Error, Real, Result};

use super::dlaed5::dlaed5;
use super::dlaed6::dlaed6;
use super::dlamch::dlamch_eps;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const THREE: Real = 3.0;
const FOUR: Real = 4.0;
const EIGHT: Real = 8.0;
const TEN: Real = 10.0;
const MAXIT: usize = 30;

#[allow(dead_code)]
pub(crate) fn dlaed4(
    n: usize,
    i: usize,
    d: &[Real],
    z: &[Real],
    delta: &mut [Real],
    rho: Real,
) -> Result<Real> {
    let mut orgati = false;
    let mut swtch = false;
    let mut swtch3 = false;

    let mut dltlb = ZERO;
    let mut dltub = ZERO;
    let mut tau = ZERO;
    let mut ii: usize;
    let mut ip1: usize;
    let mut iim1: usize;
    let mut iip1: usize;

    let mut del: Real;
    let mut eps = ZERO;
    let mut rhoinv = ZERO;
    let mut dw = ZERO;
    let mut psi;
    let mut dpsi;
    let mut phi;
    let mut dphi;
    let mut w;
    let mut c;
    let mut a;
    let mut b;
    let mut eta;
    let mut eta1;
    let mut eta2;
    let mut prew;
    let mut temp;
    let mut temp1;
    let mut erretm;

    let mut niter;

    //  INFO = 0
    //  QUICK return for N = 1 and N = 2
    if n == 1 {
        let dlam = d[0] + rho * z[0] * z[0];
        delta[0] = ONE;
        return Ok(dlam);
    }
    if n == 2 {
        let mut d2 = [ZERO; 2];
        let mut z2 = [ZERO; 2];
        let mut delta2 = [ZERO; 2];
        d2.copy_from_slice(&d[..2]);
        z2.copy_from_slice(&z[..2]);
        let dlam = dlaed5(i + 1, &d2, &z2, &mut delta2, rho);
        delta[..2].copy_from_slice(&delta2);
        return Ok(dlam);
    }

    //  Compute machine epsilon
    eps = dlamch_eps();
    rhoinv = ONE / rho;

    //  The case I = N
    if i + 1 == n {
        //  Initialize some basic variables
        ii = n - 1;
        niter = 1;

        //  Calculate initial guess
        let midpt = rho / TWO;
        for j in 0..n {
            delta[j] = (d[j] - d[ii]) - midpt;
        }

        let mut psi_sum = ZERO;
        for j in 0..(n - 2) {
            psi_sum += z[j] * z[j] / delta[j];
        }

        c = rhoinv + psi_sum;
        w = c + z[ii - 1] * z[ii - 1] / delta[ii - 1] + z[ii] * z[ii] / delta[ii];

        if w <= ZERO {
            //  L30
            temp = z[ii - 1] * z[ii - 1] / (d[ii] - d[ii - 1] + rho) + z[ii] * z[ii] / rho;
            if c <= temp {
                tau = rho;
            } else {
                del = d[ii] - d[ii - 1];
                a = -c * del + z[ii - 1] * z[ii - 1] + z[ii] * z[ii];
                b = z[ii] * z[ii] * del;
                if a < ZERO {
                    tau = TWO * b / ((a * a + FOUR * b * c).abs().sqrt() - a);
                } else {
                    tau = (a + (a * a + FOUR * b * c).abs().sqrt()) / (TWO * c);
                }
            }
            //  It can be proved that D(N)+RHO/2 <= LAMBDA(N) < D(N)+TAU <= D(N)+RHO
            dltlb = midpt;
            dltub = rho;
        } else {
            del = d[ii] - d[ii - 1];
            a = -c * del + z[ii - 1] * z[ii - 1] + z[ii] * z[ii];
            b = z[ii] * z[ii] * del;
            if a < ZERO {
                tau = TWO * b / ((a * a + FOUR * b * c).abs().sqrt() - a);
            } else {
                tau = (a + (a * a + FOUR * b * c).abs().sqrt()) / (TWO * c);
            }
            //  It can be proved that D(N) < D(N)+TAU < LAMBDA(N) < D(N)+RHO/2
            dltlb = ZERO;
            dltub = midpt;
        }

        for j in 0..n {
            delta[j] = (d[j] - d[ii]) - tau;
        }

        //  Evaluate PSI and derivative DPSI
        dpsi = ZERO;
        psi = ZERO;
        erretm = ZERO;
        for j in 0..ii {
            temp = z[j] / delta[j];
            psi += z[j] * temp;
            dpsi += temp * temp;
            erretm += psi;
        }
        erretm = erretm.abs();

        //  Evaluate PHI and derivative DPHI
        temp = z[ii] / delta[ii];
        phi = z[ii] * temp;
        dphi = temp * temp;
        erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
        w = rhoinv + phi + psi;

        //  Test for convergence
        if w.abs() <= eps * erretm {
            return Ok(d[ii] + tau);
        }

        if w <= ZERO {
            dltlb = dltlb.max(tau);
        } else {
            dltub = dltub.min(tau);
        }

        //  Calculate the new step
        niter += 1;
        //  L50
        c = w - delta[ii - 1] * dpsi - delta[ii] * dphi;
        a = (delta[ii - 1] + delta[ii]) * w - delta[ii - 1] * delta[ii] * (dpsi + dphi);
        b = delta[ii - 1] * delta[ii] * w;
        if c < ZERO {
            c = c.abs();
        }
        if c == ZERO {
            eta = -w / (dpsi + dphi);
        } else if a >= ZERO {
            eta = (a + (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c);
        } else {
            eta = TWO * b / (a - (a * a - FOUR * b * c).abs().sqrt());
        }
        if w * eta > ZERO {
            eta = -w / (dpsi + dphi);
        }
        temp = tau + eta;
        if temp > dltub || temp < dltlb {
            eta1 = -w / (dpsi + dphi);
            temp = tau + eta1;
            if w < ZERO {
                eta2 = (dltub - tau) / TWO;
            } else {
                eta2 = (dltlb - tau) / TWO;
            }
            if dltlb <= temp && temp <= dltub {
                eta = if eta1 >= ZERO {
                    eta1.abs().sqrt() * eta2.abs().sqrt()
                } else {
                    -(eta1.abs().sqrt() * eta2.abs().sqrt())
                };
            } else {
                eta = eta2;
            }
        }

        for j in 0..n {
            delta[j] -= eta;
        }
        tau += eta;

        //  Evaluate PSI and derivative DPSI
        dpsi = ZERO;
        psi = ZERO;
        erretm = ZERO;
        for j in 0..ii {
            temp = z[j] / delta[j];
            psi += z[j] * temp;
            dpsi += temp * temp;
            erretm += psi;
        }
        erretm = erretm.abs();

        //  Evaluate PHI and derivative DPHI
        temp = z[ii] / delta[ii];
        phi = z[ii] * temp;
        dphi = temp * temp;
        erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
        w = rhoinv + phi + psi;

        for _ in (niter + 1)..=MAXIT {
            //  Test for convergence
            if w.abs() <= eps * erretm {
                return Ok(d[ii] + tau);
            }
            if w <= ZERO {
                dltlb = dltlb.max(tau);
            } else {
                dltub = dltub.min(tau);
            }

            c = w - delta[ii - 1] * dpsi - delta[ii] * dphi;
            a = (delta[ii - 1] + delta[ii]) * w - delta[ii - 1] * delta[ii] * (dpsi + dphi);
            b = delta[ii - 1] * delta[ii] * w;
            if a >= ZERO {
                eta = (a + (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c);
            } else {
                eta = TWO * b / (a - (a * a - FOUR * b * c).abs().sqrt());
            }
            if w * eta > ZERO {
                eta = -w / (dpsi + dphi);
            }
            temp = tau + eta;
            if temp > dltub || temp < dltlb {
                if w < ZERO {
                    eta = (dltub - tau) / TWO;
                } else {
                    eta = (dltlb - tau) / TWO;
                }
            }
            for j in 0..n {
                delta[j] -= eta;
            }
            tau += eta;

            dpsi = ZERO;
            psi = ZERO;
            erretm = ZERO;
            for j in 0..ii {
                temp = z[j] / delta[j];
                psi += z[j] * temp;
                dpsi += temp * temp;
                erretm += psi;
            }
            erretm = erretm.abs();

            temp = z[ii] / delta[ii];
            phi = z[ii] * temp;
            dphi = temp * temp;
            erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv + tau.abs() * (dpsi + dphi);
            w = rhoinv + phi + psi;
        }

        return Err(Error::Numerical(
            "DLAED4: algorithm failed to converge".to_string(),
        ));
    }

    //  The case for I < N
    niter = 1;
    ip1 = i + 1;
    del = d[ip1] - d[i];
    let midpt = del / TWO;
    for j in 0..n {
        delta[j] = (d[j] - d[i]) - midpt;
    }

    psi = ZERO;
    for j in 0..i {
        psi += z[j] * z[j] / delta[j];
    }

    phi = ZERO;
    for j in ((i + 2)..n).rev() {
        phi += z[j] * z[j] / delta[j];
    }
    c = rhoinv + psi + phi;
    w = c + z[i] * z[i] / delta[i] + z[ip1] * z[ip1] / delta[ip1];

    if w > ZERO {
        //  d(i)< the ith eigenvalue < (d(i)+d(i+1))/2
        //  We choose d(i) as origin.
        orgati = true;
        a = c * del + z[i] * z[i] + z[ip1] * z[ip1];
        b = z[i] * z[i] * del;
        if a > ZERO {
            tau = TWO * b / (a + (a * a - FOUR * b * c).abs().sqrt());
        } else {
            tau = (a - (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c);
        }
        dltlb = ZERO;
        dltub = midpt;
    } else {
        //  (d(i)+d(i+1))/2 <= the ith eigenvalue < d(i+1)
        //  We choose d(i+1) as origin.
        orgati = false;
        a = c * del - z[i] * z[i] - z[ip1] * z[ip1];
        b = z[ip1] * z[ip1] * del;
        if a < ZERO {
            tau = TWO * b / (a - (a * a + FOUR * b * c).abs().sqrt());
        } else {
            tau = -(a + (a * a + FOUR * b * c).abs().sqrt()) / (TWO * c);
        }
        dltlb = -midpt;
        dltub = ZERO;
    }

    if orgati {
        for j in 0..n {
            delta[j] = (d[j] - d[i]) - tau;
        }
    } else {
        for j in 0..n {
            delta[j] = (d[j] - d[ip1]) - tau;
        }
    }

    ii = if orgati { i } else { ip1 };
    iim1 = if ii > 0 { ii - 1 } else { 0 };
    iip1 = ii + 1;

    //  Evaluate PSI and derivative DPSI
    dpsi = ZERO;
    psi = ZERO;
    erretm = ZERO;
    for j in 0..ii {
        temp = z[j] / delta[j];
        psi += z[j] * temp;
        dpsi += temp * temp;
        erretm += psi;
    }
    erretm = erretm.abs();

    //  Evaluate PHI and derivative DPHI
    dphi = ZERO;
    phi = ZERO;
    for j in (iip1..n).rev() {
        temp = z[j] / delta[j];
        phi += z[j] * temp;
        dphi += temp * temp;
        erretm += phi;
    }

    //  W is the value of secular function with its ii-th element removed.
    w = rhoinv + phi + psi;
    swtch3 = false;
    if orgati {
        if w < ZERO {
            swtch3 = true;
        }
    } else if w > ZERO {
        swtch3 = true;
    }
    if ii == 0 || ii == n - 1 {
        swtch3 = false;
    }

    temp = z[ii] / delta[ii];
    dw = dpsi + dphi + temp * temp;
    temp = z[ii] * temp;
    w += temp;
    erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs() + tau.abs() * dw;

    //  Test for convergence
    if w.abs() <= eps * erretm {
        return Ok(if orgati { d[i] + tau } else { d[ip1] + tau });
    }

    if w <= ZERO {
        dltlb = dltlb.max(tau);
    } else {
        dltub = dltub.min(tau);
    }

    //  Calculate the new step
    niter += 1;
    if !swtch3 {
        if orgati {
            c = w - delta[ip1] * dw - (d[i] - d[ip1]) * (z[i] / delta[i]) * (z[i] / delta[i]);
        } else {
            c = w - delta[i] * dw - (d[ip1] - d[i]) * (z[ip1] / delta[ip1]) * (z[ip1] / delta[ip1]);
        }
        a = (delta[i] + delta[ip1]) * w - delta[i] * delta[ip1] * dw;
        b = delta[i] * delta[ip1] * w;
        if c == ZERO {
            if a == ZERO {
                a = if orgati {
                    z[i] * z[i] + delta[ip1] * delta[ip1] * (dpsi + dphi)
                } else {
                    z[ip1] * z[ip1] + delta[i] * delta[i] * (dpsi + dphi)
                };
            }
            eta = b / a;
        } else if a <= ZERO {
            eta = (a - (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c);
        } else {
            eta = TWO * b / (a + (a * a - FOUR * b * c).abs().sqrt());
        }
    } else {
        temp = rhoinv + psi + phi;
        let mut zz = [ZERO; 3];
        if orgati {
            temp1 = z[iim1] / delta[iim1];
            temp1 *= temp1;
            c = temp - delta[iip1] * (dpsi + dphi) - (d[iim1] - d[iip1]) * temp1;
            zz[0] = z[iim1] * z[iim1];
            zz[2] = delta[iip1] * delta[iip1] * ((dpsi - temp1) + dphi);
        } else {
            temp1 = z[iip1] / delta[iip1];
            temp1 *= temp1;
            c = temp - delta[iim1] * (dpsi + dphi) - (d[iip1] - d[iim1]) * temp1;
            zz[0] = delta[iim1] * delta[iim1] * (dpsi + (dphi - temp1));
            zz[2] = z[iip1] * z[iip1];
        }
        zz[1] = z[ii] * z[ii];
        let delta3 = [delta[iim1], delta[ii], delta[iip1]];
        eta = dlaed6(niter, orgati, c, &delta3, &zz, w)?;
    }

    if w * eta >= ZERO {
        eta = -w / dw;
    }
    temp = tau + eta;
    if temp > dltub || temp < dltlb {
        if w < ZERO {
            eta = (dltub - tau) / TWO;
        } else {
            eta = (dltlb - tau) / TWO;
        }
    }

    prew = w;
    for j in 0..n {
        delta[j] -= eta;
    }
    tau += eta;

    //  Evaluate PSI and derivative DPSI
    dpsi = ZERO;
    psi = ZERO;
    erretm = ZERO;
    for j in 0..ii {
        temp = z[j] / delta[j];
        psi += z[j] * temp;
        dpsi += temp * temp;
        erretm += psi;
    }
    erretm = erretm.abs();

    //  Evaluate PHI and derivative DPHI
    dphi = ZERO;
    phi = ZERO;
    for j in (iip1..n).rev() {
        temp = z[j] / delta[j];
        phi += z[j] * temp;
        dphi += temp * temp;
        erretm += phi;
    }

    temp = z[ii] / delta[ii];
    dw = dpsi + dphi + temp * temp;
    temp = z[ii] * temp;
    w = rhoinv + phi + psi + temp;
    erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs() + tau.abs() * dw;

    swtch = if orgati {
        -w > prew.abs() / TEN
    } else {
        w > prew.abs() / TEN
    };
    for _ in (niter + 1)..=MAXIT {
        //  Test for convergence
        if w.abs() <= eps * erretm {
            return Ok(if orgati { d[i] + tau } else { d[ip1] + tau });
        }
        if w <= ZERO {
            dltlb = dltlb.max(tau);
        } else {
            dltub = dltub.min(tau);
        }

        if !swtch3 {
            if !swtch {
                if orgati {
                    c = w
                        - delta[ip1] * dw
                        - (d[i] - d[ip1]) * (z[i] / delta[i]) * (z[i] / delta[i]);
                } else {
                    c = w
                        - delta[i] * dw
                        - (d[ip1] - d[i]) * (z[ip1] / delta[ip1]) * (z[ip1] / delta[ip1]);
                }
            } else {
                temp = z[ii] / delta[ii];
                if orgati {
                    dpsi += temp * temp;
                } else {
                    dphi += temp * temp;
                }
                c = w - delta[i] * dpsi - delta[ip1] * dphi;
            }
            a = (delta[i] + delta[ip1]) * w - delta[i] * delta[ip1] * dw;
            b = delta[i] * delta[ip1] * w;
            if c == ZERO {
                if a == ZERO {
                    if !swtch {
                        a = if orgati {
                            z[i] * z[i] + delta[ip1] * delta[ip1] * (dpsi + dphi)
                        } else {
                            z[ip1] * z[ip1] + delta[i] * delta[i] * (dpsi + dphi)
                        };
                    } else {
                        a = delta[i] * delta[i] * dpsi + delta[ip1] * delta[ip1] * dphi;
                    }
                }
                eta = b / a;
            } else if a <= ZERO {
                eta = (a - (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c);
            } else {
                eta = TWO * b / (a + (a * a - FOUR * b * c).abs().sqrt());
            }
        } else {
            temp = rhoinv + psi + phi;
            let mut zz = [ZERO; 3];
            if swtch {
                c = temp - delta[iim1] * dpsi - delta[iip1] * dphi;
                zz[0] = delta[iim1] * delta[iim1] * dpsi;
                zz[2] = delta[iip1] * delta[iip1] * dphi;
            } else {
                if orgati {
                    temp1 = z[iim1] / delta[iim1];
                    temp1 *= temp1;
                    c = temp - delta[iip1] * (dpsi + dphi) - (d[iim1] - d[iip1]) * temp1;
                    zz[0] = z[iim1] * z[iim1];
                    zz[2] = delta[iip1] * delta[iip1] * ((dpsi - temp1) + dphi);
                } else {
                    temp1 = z[iip1] / delta[iip1];
                    temp1 *= temp1;
                    c = temp - delta[iim1] * (dpsi + dphi) - (d[iip1] - d[iim1]) * temp1;
                    zz[0] = delta[iim1] * delta[iim1] * (dpsi + (dphi - temp1));
                    zz[2] = z[iip1] * z[iip1];
                }
            }
            zz[1] = z[ii] * z[ii];
            let delta3 = [delta[iim1], delta[ii], delta[iip1]];
            eta = dlaed6(niter, orgati, c, &delta3, &zz, w)?;
        }

        if w * eta >= ZERO {
            eta = -w / dw;
        }
        temp = tau + eta;
        if temp > dltub || temp < dltlb {
            eta1 = -w / dw;
            temp = tau + eta1;
            if w < ZERO {
                eta2 = (dltub - tau) / TWO;
            } else {
                eta2 = (dltlb - tau) / TWO;
            }
            if dltlb <= temp && temp <= dltub {
                eta = if eta1 >= ZERO {
                    eta1.abs().sqrt() * eta2.abs().sqrt()
                } else {
                    -(eta1.abs().sqrt() * eta2.abs().sqrt())
                };
            } else {
                eta = eta2;
            }
        }
        for j in 0..n {
            delta[j] -= eta;
        }
        tau += eta;
        prew = w;

        dpsi = ZERO;
        psi = ZERO;
        erretm = ZERO;
        for j in 0..ii {
            temp = z[j] / delta[j];
            psi += z[j] * temp;
            dpsi += temp * temp;
            erretm += psi;
        }
        erretm = erretm.abs();

        dphi = ZERO;
        phi = ZERO;
        for j in (iip1..n).rev() {
            temp = z[j] / delta[j];
            phi += z[j] * temp;
            dphi += temp * temp;
            erretm += phi;
        }

        temp = z[ii] / delta[ii];
        dw = dpsi + dphi + temp * temp;
        temp = z[ii] * temp;
        w = rhoinv + phi + psi + temp;
        erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs() + tau.abs() * dw;
        if w * prew > ZERO && w.abs() > prew.abs() / TEN {
            swtch = !swtch;
        }
    }

    //  Return with INFO = 1, NITER = MAXIT and not converged
    Err(Error::Numerical(
        "DLAED4: algorithm failed to converge".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::dlaed4;
    use crate::Real;

    fn secular_residual(d: &[Real], z: &[Real], rho: Real, lambda: Real) -> Real {
        rho.recip()
            + z.iter()
                .zip(d.iter())
                .map(|(zz, dd)| (zz * zz) / (dd - lambda))
                .sum::<Real>()
    }

    #[test]
    fn dlaed4_n1_quick_return_is_n_plus_rho_z_squared() {
        let d = [1.75];
        let z = [0.8];
        let rho = 2.0;
        let mut delta = [0.0];

        let lambda = dlaed4(1, 0, &d, &z, &mut delta, rho).unwrap();

        assert_eq!(delta[0], 1.0);
        assert!((lambda - (d[0] + rho * z[0] * z[0])).abs() < 1e-15);
    }

    #[test]
    fn dlaed4_n2_first_and_second_root_residual() {
        let d = [1.0, 3.2];
        let z_raw = [0.3, 0.9539392014169457];
        let rho = 1.5;
        let mut delta = [0.0; 2];

        let lambda0 = dlaed4(2, 0, &d, &z_raw, &mut delta, rho).unwrap();
        let mat0 = [
            [d[0] + rho * z_raw[0] * z_raw[0], rho * z_raw[0] * z_raw[1]],
            [rho * z_raw[0] * z_raw[1], d[1] + rho * z_raw[1] * z_raw[1]],
        ];
        let r0 = (mat0[0][0] * delta[0] + mat0[0][1] * delta[1] - lambda0 * delta[0])
            .abs()
            .max((mat0[1][0] * delta[0] + mat0[1][1] * delta[1] - lambda0 * delta[1]).abs());
        assert!(r0 < 1e-12, "first root residual too large: {r0}");

        let lambda1 = dlaed4(2, 1, &d, &z_raw, &mut delta, rho).unwrap();
        let r1 = (mat0[0][0] * delta[0] + mat0[0][1] * delta[1] - lambda1 * delta[0])
            .abs()
            .max((mat0[1][0] * delta[0] + mat0[1][1] * delta[1] - lambda1 * delta[1]).abs());
        assert!(r1 < 1e-12, "second root residual too large: {r1}");
        assert!(lambda0 < lambda1);
    }

    #[test]
    fn dlaed4_n3_secular_root_residual() {
        let d = [-3.0, -1.0, 2.0];
        let z_raw = [0.2, 0.7, 0.5];
        let z_norm = (z_raw.iter().map(|x| x * x).sum::<Real>()).sqrt();
        let z = [z_raw[0] / z_norm, z_raw[1] / z_norm, z_raw[2] / z_norm];
        let rho = 1.25;
        let mut delta = [0.0; 3];
        let i = 1;

        let lambda = dlaed4(3, i, &d, &z, &mut delta, rho).unwrap();
        assert!(d[i] < lambda && lambda < d[i + 1]);
        assert!(secular_residual(&d, &z, rho, lambda).abs() < 1e-12);
    }
}
