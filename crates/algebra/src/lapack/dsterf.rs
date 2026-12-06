//! DSTERF: Compute eigenvalues of a symmetric tridiagonal matrix.
//!
//! Translated from LAPACK's dsterf.f.
//!
//! DSTERF computes all eigenvalues of a real symmetric tridiagonal matrix
//! using the Pal-Walker-Kahan variant of the QL/QR algorithm.

use crate::{Error, Real, Result};

use super::dlae2::dlae2;
use super::dlamch::{dlamch_eps, dlamch_ovfl, dlamch_sfmin};
use super::dlanst::dlanst_max;
use super::dlapy2::dlapy2;
use super::dlasrt::dlasrt;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const THREE: Real = 3.0;
const MAXIT: usize = 30;

fn dlascl_slice(cfrom: Real, cto: Real, values: &mut [Real]) -> Result<()> {
    if cfrom == 0.0 || !cfrom.is_finite() {
        return Err(Error::InvalidInput(
            "DLASCL: invalid cfrom value".to_string(),
        ));
    }
    if !cto.is_finite() {
        return Err(Error::InvalidInput("DLASCL: invalid cto value".to_string()));
    }

    let smlnum = Real::MIN_POSITIVE;
    let bignum = ONE / smlnum;

    let mut cfromc = cfrom;
    let mut ctoc = cto;

    loop {
        let cfrom1 = cfromc * smlnum;
        let cto1 = ctoc / bignum;
        let (mul, done, next_cfromc, next_ctoc) = if cfrom1 == cfromc {
            (ctoc / cfromc, true, cfromc, ctoc)
        } else if cto1 == ctoc {
            (ctoc, true, cfromc, ctoc)
        } else if cfrom1.abs() > ctoc.abs() && ctoc != ZERO {
            (smlnum, false, cfrom1, ctoc)
        } else if cto1.abs() > cfromc.abs() {
            (bignum, false, cfromc, cto1)
        } else {
            let mul = ctoc / cfromc;
            if mul == ONE {
                return Ok(());
            }
            (mul, true, cfromc, ctoc)
        };

        for value in values.iter_mut() {
            *value *= mul;
        }

        if done {
            break;
        }
        cfromc = next_cfromc;
        ctoc = next_ctoc;
    }

    Ok(())
}

fn sign(a: Real, b: Real) -> Real {
    if b >= ZERO {
        a.abs()
    } else {
        -a.abs()
    }
}

fn maybe_fail(info: usize) -> Error {
    Error::Numerical(format!(
        "DSTERF: algorithm failed to converge: {} off-diagonal elements did not converge",
        info
    ))
}

#[allow(dead_code)]
pub(crate) fn dsterf(diag: &mut [Real], offdiag: &mut [Real]) -> Result<()> {
    let n = diag.len();

    let e = if offdiag.len() == n.saturating_sub(1) {
        offdiag
    } else if offdiag.len() == n {
        &mut offdiag[..n.saturating_sub(1)]
    } else {
        return Err(Error::InvalidInput(
            "dsterf: offdiag length must be n or n-1".to_string(),
        ));
    };

    if n == 0 || n == 1 {
        return Ok(());
    }

    let eps = dlamch_eps();
    let eps2 = eps * eps;
    let safmin = dlamch_sfmin();
    let safmax = ONE / safmin;
    let ssfmax = safmax.sqrt() / THREE;
    let ssfmin = safmin.sqrt() / eps2;
    let _rmax = dlamch_ovfl();

    let nmaxit = n * MAXIT;
    let mut jtot = 0usize;

    let mut l1 = 0usize;
    let mut failed = false;

    while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = ZERO;
        }

        let mut m = l1;
        while m < n - 1 {
            let tol = (diag[m].abs().sqrt() * diag[m + 1].abs().sqrt()) * eps;
            if e[m].abs() <= tol {
                e[m] = ZERO;
                break;
            }
            m += 1;
        }
        if m == n - 1 {
            // Fortran's DO loop did not find a split point and M = N.
            m = n - 1;
        }

        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;

        if lend == l {
            continue;
        }

        // Scale submatrix rows and columns L..LEND.
        let anorm = dlanst_max(&diag[l..=lend], &e[l..lend]);
        let mut iscale = 0u8;
        if anorm == ZERO {
            continue;
        } else if anorm > ssfmax {
            iscale = 1;
            dlascl_slice(anorm, ssfmax, &mut diag[lsv..=lendsv])?;
            dlascl_slice(anorm, ssfmax, &mut e[l..lend])?;
        } else if anorm < ssfmin {
            iscale = 2;
            dlascl_slice(anorm, ssfmin, &mut diag[lsv..=lendsv])?;
            dlascl_slice(anorm, ssfmin, &mut e[l..lend])?;
        }

        for idx in l..lend {
            e[idx] *= e[idx];
        }

        // Choose between QL and QR iterations.
        if diag[lend].abs() < diag[l].abs() {
            lend = lsv;
            l = lendsv;
        }

        if lend >= l {
            while !failed {
                // QL Iteration
                let m_iter = if l != lend {
                    let mut candidate = l;
                    while candidate < lend {
                        let lim = eps2 * (diag[candidate].abs() * diag[candidate + 1].abs());
                        if e[candidate].abs() <= lim {
                            break;
                        }
                        candidate += 1;
                    }
                    if candidate == lend {
                        lend
                    } else {
                        candidate
                    }
                } else {
                    lend
                };

                let mut p = diag[l];

                if m_iter < lend {
                    e[m_iter] = ZERO;
                }

                if m_iter == l {
                    diag[l] = p;
                    l += 1;
                    if l <= lend {
                        continue;
                    }
                    break;
                }

                if m_iter == l + 1 {
                    let rte = e[l].sqrt();
                    let (rt1, rt2) = dlae2(diag[l], rte, diag[l + 1]);
                    diag[l] = rt1;
                    diag[l + 1] = rt2;
                    e[l] = ZERO;
                    l += 2;
                    if l <= lend {
                        continue;
                    }
                    break;
                }

                if jtot == nmaxit {
                    failed = true;
                    break;
                }
                jtot += 1;

                let rte = e[l].sqrt();
                let mut sigma = (diag[l + 1] - diag[l]) / (TWO * rte);
                let r = dlapy2(sigma, ONE);
                sigma = diag[l] - (rte / (sigma + sign(r, sigma)));

                let mut c = ONE;
                let mut s = ZERO;
                let mut gamma = diag[m_iter] - sigma;
                p = gamma * gamma;

                for i in (l..m_iter).rev() {
                    let bb = e[i];
                    let r = p + bb;
                    if i != m_iter - 1 {
                        e[i + 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgamma = gamma;
                    let alpha = diag[i];
                    gamma = c * (alpha - sigma) - s * oldgamma;
                    diag[i + 1] = oldgamma + (alpha - gamma);
                    if c != ZERO {
                        p = (gamma * gamma) / c;
                    } else {
                        p = oldc * bb;
                    }
                }

                e[l] = s * p;
                diag[l] = sigma + gamma;
            }
        } else {
            while !failed {
                // QR Iteration
                let m_iter = if l > lend {
                    let mut candidate = l;
                    while candidate > lend {
                        if e[candidate - 1].abs()
                            <= eps2 * (diag[candidate].abs() * diag[candidate - 1].abs())
                        {
                            break;
                        }
                        candidate -= 1;
                    }
                    candidate
                } else {
                    lend
                };

                let mut p = diag[l];

                if m_iter > lend {
                    e[m_iter - 1] = ZERO;
                }

                if m_iter == l {
                    diag[l] = p;
                    if l >= 1 {
                        l -= 1;
                    } else {
                        break;
                    }
                    if l >= lend {
                        continue;
                    }
                    break;
                }

                if m_iter == l - 1 {
                    let rte = e[l - 1].sqrt();
                    let (rt1, rt2) = dlae2(diag[l], rte, diag[l - 1]);
                    diag[l] = rt1;
                    diag[l - 1] = rt2;
                    e[l - 1] = ZERO;
                    if l >= 2 {
                        l -= 2;
                    } else {
                        break;
                    }
                    if l >= lend {
                        continue;
                    }
                    break;
                }

                if jtot == nmaxit {
                    failed = true;
                    break;
                }
                jtot += 1;

                let rte = e[l - 1].sqrt();
                let mut sigma = (diag[l - 1] - diag[l]) / (TWO * rte);
                let r = dlapy2(sigma, ONE);
                sigma = diag[l] - (rte / (sigma + sign(r, sigma)));

                let mut c = ONE;
                let mut s = ZERO;
                let mut gamma = diag[m_iter] - sigma;
                p = gamma * gamma;

                for i in m_iter..=l - 1 {
                    let bb = e[i];
                    let r = p + bb;
                    if i != m_iter {
                        e[i - 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgamma = gamma;
                    let alpha = diag[i + 1];
                    gamma = c * (alpha - sigma) - s * oldgamma;
                    diag[i] = oldgamma + (alpha - gamma);
                    if c != ZERO {
                        p = (gamma * gamma) / c;
                    } else {
                        p = oldc * bb;
                    }
                }

                e[l - 1] = s * p;
                diag[l] = sigma + gamma;
            }
        }

        if iscale == 1 {
            dlascl_slice(ssfmax, anorm, &mut diag[lsv..=lendsv])?;
        }
        if iscale == 2 {
            dlascl_slice(ssfmin, anorm, &mut diag[lsv..=lendsv])?;
        }

        if failed {
            break;
        }
    }

    if failed {
        let mut info = 0usize;
        for &value in e.iter() {
            if value != ZERO {
                info += 1;
            }
        }
        return Err(maybe_fail(info));
    }

    dlasrt('I', diag)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: Real, b: Real) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn test_dsterf_n0() {
        let mut d: Vec<Real> = vec![];
        let mut e: Vec<Real> = vec![];
        dsterf(&mut d, &mut e).unwrap();
        assert!(d.is_empty());
        assert!(e.is_empty());
    }

    #[test]
    fn test_dsterf_n1() {
        let mut d = vec![5.0];
        let mut e_empty = vec![];
        dsterf(&mut d, &mut e_empty).unwrap();
        assert_close(d[0], 5.0);

        let mut e_with_tail = vec![123.0];
        dsterf(&mut d, &mut e_with_tail).unwrap();
        assert_close(d[0], 5.0);
        assert_close(e_with_tail[0], 123.0);
    }

    #[test]
    fn test_dsterf_2x2() {
        // [[2, 1], [1, 2]]
        let mut d = vec![2.0, 2.0];
        let mut e = vec![1.0];
        dsterf(&mut d, &mut e).unwrap();
        assert_close(d[0], 1.0);
        assert_close(d[1], 3.0);
    }

    #[test]
    fn test_dsterf_3x3_ql_path() {
        // Tridiagonal matrix:
        // [1, 1, 0]
        // [1, 2, 1]
        // [0, 1, 1]
        // Eigenvalues: 0, 1, 3
        let mut d = vec![1.0, 2.0, 1.0];
        let mut e = vec![1.0, 1.0];
        dsterf(&mut d, &mut e).unwrap();
        let expected = [0.0, 1.0, 3.0];
        for i in 0..3 {
            assert_close(d[i], expected[i]);
        }
    }

    #[test]
    fn test_dsterf_3x3_qr_path() {
        // abs(D(3)) < abs(D(1)) at first split, so QR is used.
        let mut d = vec![3.0, 4.0, 1.0];
        let mut e = vec![1.0, 1.0, 0.0];
        dsterf(&mut d, &mut e).unwrap();
        assert_close(d[0], 0.6570769172228298);
        assert_close(d[1], 2.5293165801288393);
        assert_close(d[2], 4.813606502648331);
    }

    #[test]
    fn test_dsterf_rejects_invalid_offdiag_length() {
        let mut d = vec![1.0, 2.0];
        let mut e = vec![0.5, 0.5, 0.5];
        assert!(dsterf(&mut d, &mut e).is_err());
    }
}
