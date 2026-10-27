//! DSTEQR: Compute eigenvalues and optionally eigenvectors of a symmetric
//! tridiagonal matrix.
//!
//! Translated from LAPACK's dsteqr.f.

use crate::{Error, Real, Result};
#[cfg(test)]
use ndarray::Array2;
use ndarray::ArrayRef2;

use super::dlae2::dlae2;
use super::dlaev2::dlaev2;
use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlanst::dlanst_max;
use super::dlapy2::dlapy2;
use super::dlartg::dlartg;
use super::dlasrt::dlasrt;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const THREE: Real = 3.0;
const MAXIT: usize = 30;

#[allow(dead_code)]
pub(crate) fn dsteqr(
    compz: char,
    diag: &mut [Real],
    offdiag: &mut [Real],
    z: &mut ArrayRef2<Real>,
) -> Result<()> {
    let n = diag.len();
    let m = n.saturating_sub(1);

    let e = if offdiag.len() == m {
        offdiag
    } else if offdiag.len() == n {
        &mut offdiag[..m]
    } else {
        return Err(Error::InvalidInput(
            "dsteqr: offdiag length must be n or n-1".to_string(),
        ));
    };

    let (ldz, z_cols) = z.dim();

    let icompz = if lsame(compz, 'N') {
        0
    } else if lsame(compz, 'V') {
        1
    } else if lsame(compz, 'I') {
        2
    } else {
        -1
    };
    let mut info = 0i32;
    if icompz < 0 {
        info = -1;
    } else if ldz < 1 {
        info = -6;
    } else if icompz > 0 && ldz < n.max(1) {
        info = -6;
    } else if icompz > 0 && z_cols < n {
        return Err(Error::InvalidInput(format!(
            "DSTEQR: Z has {} columns but needs at least {}",
            z_cols, n
        )));
    }
    if info != 0 {
        return Err(xerbla("DSTEQR", info));
    }

    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if icompz == 2 {
            z[[0, 0]] = ONE;
        }
        return Ok(());
    }

    let eps = dlamch_eps();
    let eps2 = eps * eps;
    let safmin = dlamch_sfmin();
    let safmax = ONE / safmin;
    let ssfmax = safmax.sqrt() / THREE;
    let ssfmin = safmin.sqrt() / eps2;

    if icompz == 2 {
        set_identity_prefix(z, n);
    }

    let nmaxit = n * MAXIT;
    let mut jtot = 0usize;
    let mut l1 = 0usize;
    let nm1 = n - 1;
    let mut work = vec![ZERO; 2 * m];

    //10
    while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = ZERO;
        }

        let mut msplit = nm1;
        if l1 < nm1 {
            let mut mscan = l1;
            while mscan < nm1 {
                let tst = e[mscan].abs();
                if tst == ZERO {
                    break;
                }
                if tst <= (diag[mscan].abs().sqrt() * diag[mscan + 1].abs().sqrt()) * eps {
                    e[mscan] = ZERO;
                    break;
                }
                mscan += 1;
            }
            msplit = mscan;
        }

        //30
        let mut l = l1;
        let lsv = l;
        let mut lend = msplit;
        let lendsv = lend;
        l1 = msplit + 1;

        if lend == l {
            continue;
        }

        // Scale submatrix in rows and columns L to LEND
        let anorm = dlanst_max(&diag[l..=lend], &e[l..lend]);
        let mut iscale = 0usize;
        if anorm == ZERO {
            continue;
        } else if anorm > ssfmax {
            iscale = 1;
            dlascl_slice(anorm, ssfmax, &mut diag[l..=lend])?;
            dlascl_slice(anorm, ssfmax, &mut e[l..lend])?;
        } else if anorm < ssfmin {
            iscale = 2;
            dlascl_slice(anorm, ssfmin, &mut diag[l..=lend])?;
            dlascl_slice(anorm, ssfmin, &mut e[l..lend])?;
        }

        if diag[lend].abs() < diag[l].abs() {
            lend = lsv;
            l = lendsv;
        }

        if lend > l {
            //        QL Iteration
            //40
            'ql: loop {
                let m = if l != lend {
                    let mut iter = l;
                    while iter < lend {
                        let tst = e[iter] * e[iter];
                        if tst <= eps2 * diag[iter].abs() * diag[iter + 1].abs() + safmin {
                            break;
                        }
                        iter += 1;
                    }
                    iter
                } else {
                    lend
                };

                if m < lend {
                    e[m] = ZERO;
                }

                let mut p = diag[l];
                if m == l {
                    //80
                    diag[l] = p;
                    l += 1;
                    if l <= lend {
                        continue 'ql;
                    }
                    break;
                }

                if m == l + 1 {
                    if icompz > 0 {
                        let eig = dlaev2(diag[l], e[l], diag[l + 1]);
                        work[l] = eig.cs1;
                        work[n - 1 + l] = eig.sn1;
                        let count = 2usize;
                        let c_slice = &work[l..l + count];
                        let s_slice = &work[n - 1 + l..n - 1 + l + count - 1];
                        apply_dlasr_right_vb(c_slice, s_slice, l, count, n, z)?;
                        diag[l] = eig.rt1;
                        diag[l + 1] = eig.rt2;
                        e[l] = ZERO;
                    } else {
                        let (rt1, rt2) = dlae2(diag[l], e[l], diag[l + 1]);
                        diag[l] = rt1;
                        diag[l + 1] = rt2;
                        e[l] = ZERO;
                        l += 2;
                        if l <= lend {
                            continue 'ql;
                        }
                        break;
                    }
                    l += 2;
                    if l <= lend {
                        continue 'ql;
                    }
                    break;
                }

                if jtot == nmaxit {
                    break;
                }
                jtot += 1;

                let mut g = (diag[l + 1] - p) / (TWO * e[l]);
                let mut r = dlapy2(g, ONE);
                g = diag[m] - p + (e[l] / (g + sign(r, g)));

                let mut s = ONE;
                let mut c = ONE;
                p = ZERO;

                //70 Inner loop
                let mm1 = m - 1;
                for i in (l..=mm1).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    (c, s, r) = dlartg(g, f);
                    if i != m - 1 {
                        e[i + 1] = r;
                    }
                    g = diag[i + 1] - p;
                    r = (diag[i] - g) * s + TWO * c * b;
                    p = s * r;
                    diag[i + 1] = g + p;
                    g = c * r - b;

                    if icompz > 0 {
                        work[i] = c;
                        work[n - 1 + i] = -s;
                    }
                }

                // If eigenvectors are desired, then apply saved rotations.
                if icompz > 0 {
                    let count = m - l + 1;
                    let c_slice = &work[l..l + count];
                    let s_slice = &work[n - 1 + l..n - 1 + l + count - 1];
                    apply_dlasr_right_vb(c_slice, s_slice, l, count, n, z)?;
                }

                diag[l] -= p;
                e[l] = g;
            }
        } else {
            //        QR Iteration
            //90
            'qr: loop {
                let m = if l != lend {
                    let mut iter = l;
                    loop {
                        let idx = iter - 1;
                        let tst = e[idx] * e[idx];
                        if tst <= eps2 * diag[iter].abs() * diag[idx].abs() + safmin {
                            break;
                        }
                        if iter == lend + 1 {
                            iter = lend;
                            break;
                        }
                        iter -= 1;
                    }
                    iter
                } else {
                    l
                };
                if m > lend {
                    e[m - 1] = ZERO;
                }

                let mut p = diag[l];
                if m == l {
                    //130
                    diag[l] = p;
                    if l == 0 {
                        break;
                    }
                    l -= 1;
                    if l >= lend {
                        continue 'qr;
                    }
                    break;
                }

                if m == l - 1 {
                    if icompz > 0 {
                        let eig = dlaev2(diag[l - 1], e[l - 1], diag[l]);
                        work[m] = eig.cs1;
                        work[n - 1 + m] = eig.sn1;
                        let count = 2usize;
                        let c_slice = &work[m..m + count];
                        let s_slice = &work[n - 1 + m..n - 1 + m + count - 1];
                        apply_dlasr_right_vf(c_slice, s_slice, m, count, n, z)?;
                        diag[l - 1] = eig.rt1;
                        diag[l] = eig.rt2;
                        e[l - 1] = ZERO;
                    } else {
                        let (rt1, rt2) = dlae2(diag[l - 1], e[l - 1], diag[l]);
                        diag[l - 1] = rt1;
                        diag[l] = rt2;
                        e[l - 1] = ZERO;
                        if l < 2 {
                            break;
                        }
                        l -= 2;
                        if l >= lend {
                            continue 'qr;
                        }
                        break;
                    }
                    if l < 2 {
                        break;
                    }
                    l -= 2;
                    if l >= lend {
                        continue 'qr;
                    }
                    break;
                }

                if jtot == nmaxit {
                    break;
                }
                jtot += 1;

                let mut g = (diag[l - 1] - p) / (TWO * e[l - 1]);
                let mut r = dlapy2(g, ONE);
                g = diag[m] - p + (e[l - 1] / (g + sign(r, g)));

                let mut s = ONE;
                let mut c = ONE;
                p = ZERO;

                let lm1 = l - 1;
                for i in m..=lm1 {
                    let f = s * e[i];
                    let b = c * e[i];
                    (c, s, r) = dlartg(g, f);
                    if i != m {
                        e[i - 1] = r;
                    }
                    g = diag[i] - p;
                    r = (diag[i + 1] - g) * s + TWO * c * b;
                    p = s * r;
                    diag[i] = g + p;
                    g = c * r - b;

                    if icompz > 0 {
                        work[i] = c;
                        work[n - 1 + i] = s;
                    }
                }

                if icompz > 0 {
                    let count = l - m + 1;
                    let c_slice = &work[m..m + count];
                    let s_slice = &work[n - 1 + m..n - 1 + m + count - 1];
                    apply_dlasr_right_vf(c_slice, s_slice, m, count, n, z)?;
                }

                diag[l] -= p;
                e[l - 1] = g;
            }
        }

        //140
        if iscale == 1 {
            dlascl_slice(ssfmax, anorm, &mut diag[lsv..=lendsv])?;
            dlascl_slice(ssfmax, anorm, &mut e[lsv..lendsv])?;
        } else if iscale == 2 {
            dlascl_slice(ssfmin, anorm, &mut diag[lsv..=lendsv])?;
            dlascl_slice(ssfmin, anorm, &mut e[lsv..lendsv])?;
        }

        if jtot < nmaxit {
            continue;
        }
        let mut fail = 0usize;
        for &value in e.iter() {
            if value != ZERO {
                fail += 1;
            }
        }
        if fail > 0 {
            return Err(maybe_fail(fail));
        }
    }

    //160
    if icompz == 0 {
        dlasrt('I', diag)?;
    } else {
        // Use selection sort to minimize swaps of eigenvectors.
        for ii in 1..n {
            let i = ii - 1;
            let mut k = i;
            let mut p = diag[i];
            for j in ii..n {
                if diag[j] < p {
                    k = j;
                    p = diag[j];
                }
            }
            if k != i {
                diag.swap(i, k);
                swap_first_n_rows(z, n, i, k);
            }
        }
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
        "DSTEQR: algorithm failed to converge: {} off-diagonal elements did not converge",
        info
    ))
}

fn dlascl_slice(cfrom: Real, cto: Real, values: &mut [Real]) -> Result<()> {
    if cfrom == ZERO || !cfrom.is_finite() {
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

fn set_identity_prefix(z: &mut ArrayRef2<Real>, n: usize) {
    for i in 0..n {
        for j in 0..n {
            z[[i, j]] = if i == j { ONE } else { ZERO };
        }
    }
}

fn swap_first_n_rows(z: &mut ArrayRef2<Real>, n: usize, i: usize, j: usize) {
    for row in 0..n {
        z.swap((row, i), (row, j));
    }
}

fn apply_dlasr_right_vb(
    c: &[Real],
    s: &[Real],
    start_col: usize,
    col_count: usize,
    nrows: usize,
    z: &mut ArrayRef2<Real>,
) -> Result<()> {
    if col_count < 2 {
        return Ok(());
    }
    if c.len() < col_count - 1 || s.len() < col_count - 1 {
        return Err(Error::InvalidInput(
            "DSTEQR: insufficient rotation coefficients for DLASR(B)".to_string(),
        ));
    }
    if start_col + col_count > z.ncols() {
        return Err(Error::InvalidInput(
            "DSTEQR: submatrix rotation exceeds Z column dimension".to_string(),
        ));
    }
    if nrows > z.nrows() {
        return Err(Error::InvalidInput(
            "DSTEQR: submatrix rotation exceeds Z row dimension".to_string(),
        ));
    }

    // direct = 'B'
    for jj in (0..(col_count - 1)).rev() {
        let ct = c[jj];
        let st = s[jj];
        if ct != ONE || st != ZERO {
            let col = start_col + jj;
            let col_next = col + 1;
            for row in 0..nrows {
                let temp = z[[row, col_next]];
                let a_j = z[[row, col]];
                z[[row, col_next]] = ct * temp - st * a_j;
                z[[row, col]] = st * temp + ct * a_j;
            }
        }
    }
    Ok(())
}

fn apply_dlasr_right_vf(
    c: &[Real],
    s: &[Real],
    start_col: usize,
    col_count: usize,
    nrows: usize,
    z: &mut ArrayRef2<Real>,
) -> Result<()> {
    if col_count < 2 {
        return Ok(());
    }
    if c.len() < col_count - 1 || s.len() < col_count - 1 {
        return Err(Error::InvalidInput(
            "DSTEQR: insufficient rotation coefficients for DLASR(F)".to_string(),
        ));
    }
    if start_col + col_count > z.ncols() {
        return Err(Error::InvalidInput(
            "DSTEQR: submatrix rotation exceeds Z column dimension".to_string(),
        ));
    }
    if nrows > z.nrows() {
        return Err(Error::InvalidInput(
            "DSTEQR: submatrix rotation exceeds Z row dimension".to_string(),
        ));
    }

    // direct = 'F'
    for jj in 0..(col_count - 1) {
        let ct = c[jj];
        let st = s[jj];
        if ct != ONE || st != ZERO {
            let col = start_col + jj;
            let col_next = col + 1;
            for row in 0..nrows {
                let temp = z[[row, col_next]];
                let a_j = z[[row, col]];
                z[[row, col_next]] = ct * temp - st * a_j;
                z[[row, col]] = st * temp + ct * a_j;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use ndarray::Array1;

    fn max_abs_value(values: &Array2<Real>) -> Real {
        values
            .iter()
            .copied()
            .fold(ZERO, |acc, value| acc.max(value.abs()))
    }

    fn tridiag_to_dense(d: &[Real], e: &[Real]) -> Array2<Real> {
        let n = d.len();
        let mut dense = Array2::zeros((n, n));
        for i in 0..n {
            dense[[i, i]] = d[i];
            if i + 1 < n {
                dense[[i, i + 1]] = e[i];
                dense[[i + 1, i]] = e[i];
            }
        }
        dense
    }

    #[test]
    fn test_dsteqr_compz_n() {
        let mut d = vec![1.0, 2.0, 1.0];
        let mut e = vec![1.0, 1.0];
        let mut z = Array2::<Real>::zeros((1, 1));
        dsteqr('N', &mut d, &mut e, &mut z).unwrap();
        assert!((d[0] - 0.0).abs() < 1e-12);
        assert!((d[1] - 1.0).abs() < 1e-12);
        assert!((d[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_dsteqr_compz_n_accepts_offdiag_length_n() {
        let mut d = vec![2.0, 2.0];
        let mut e = vec![1.0, 99.0];
        let mut z = Array2::<Real>::zeros((1, 1));
        dsteqr('N', &mut d, &mut e, &mut z).unwrap();
        assert!((d[0] - 1.0).abs() < 1e-12);
        assert!((d[1] - 3.0).abs() < 1e-12);
        assert_eq!(e[1], 99.0);
    }

    #[test]
    fn test_dsteqr_compz_i_has_orthogonal_vectors() {
        let mut d = vec![1.0, 2.0, 1.0];
        let mut e = vec![1.0, 1.0];
        let e_ref = e.clone();
        let mut z = Array2::<Real>::zeros((3, 3));
        dsteqr('I', &mut d, &mut e, &mut z).unwrap();

        assert!((d[0] - 0.0).abs() < 1e-12);
        assert!((d[1] - 1.0).abs() < 1e-12);
        assert!((d[2] - 3.0).abs() < 1e-12);

        let id = z.t().dot(&z);
        assert!((id[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((id[[1, 1]] - 1.0).abs() < 1e-12);
        assert!((id[[2, 2]] - 1.0).abs() < 1e-12);
        assert!(id[[0, 1]].abs() < 1e-12);
        assert!(id[[0, 2]].abs() < 1e-12);
        assert!(id[[1, 2]].abs() < 1e-12);

        let t = tridiag_to_dense(&[1.0, 2.0, 1.0], &e_ref);
        let lambda = Array2::from_diag(&Array1::from_vec(d.clone()));
        let residual = max_abs_value(&(&t.dot(&z) - z.dot(&lambda)));
        assert!(residual < 1e-10);
    }

    #[test]
    fn test_dsteqr_compz_v_applies_reduction_matrix() {
        let t_d = vec![3.0, 1.0, 2.0];
        let t_e = vec![0.4, -0.2];
        let t = tridiag_to_dense(&t_d, &t_e);
        let q = array![[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
        let a = q.dot(&t).dot(&q.t());

        let mut d = t_d.clone();
        let mut e = t_e.clone();
        let mut z = q.to_owned();
        dsteqr('V', &mut d, &mut e, &mut z).unwrap();

        let q_out = &z;
        let id = q_out.t().dot(q_out);
        assert!((id[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((id[[1, 1]] - 1.0).abs() < 1e-12);
        assert!((id[[2, 2]] - 1.0).abs() < 1e-12);
        assert!(id[[0, 1]].abs() < 1e-12);
        assert!(id[[1, 2]].abs() < 1e-12);
        assert!(id[[0, 2]].abs() < 1e-12);

        let lambda = Array2::from_diag(&Array1::from_vec(d.clone()));
        let residual = max_abs_value(&(&a.dot(q_out) - q_out.dot(&lambda)));
        assert!(residual < 1e-10);
    }
}
