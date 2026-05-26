//! DSYEVR: eigenvalues and eigenvectors of a real symmetric matrix.
//!
//! This is the full-spectrum pure Rust path corresponding to LAPACK
//! `dsyevr.f`: reduce with `DSYTRD`, solve the tridiagonal problem through
//! `DSTEMR`, then apply the accumulated Householder reflectors with `DORMTR`.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};

use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlansy::dlansy;
use super::dlascl::{dlascl_lower, dlascl_upper};
use super::dormtr::dormtr;
use super::dscal::dscal;
use super::dstemr::dstemr;
use super::dsytrd::dsytrd;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) fn dsyevr(
    jobz: char,
    range: char,
    uplo: char,
    a: &mut Array2<Real>,
) -> Result<(usize, Array1<Real>, Array2<Real>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "DSYEVR: matrix must be square".to_string(),
        ));
    }

    let wantz = lsame(jobz, 'V');
    let alleig = lsame(range, 'A');
    let lower = lsame(uplo, 'L');
    let upper = lsame(uplo, 'U');
    let mut info = 0;
    if !wantz && !lsame(jobz, 'N') {
        info = -1;
    } else if !alleig {
        info = -2;
    } else if !lower && !upper {
        info = -3;
    }
    if info != 0 {
        return Err(xerbla("DSYEVR", info));
    }

    if n == 0 {
        return Ok((0, Array1::zeros(0), Array2::zeros((0, 0))));
    }
    if n == 1 {
        let mut z = Array2::zeros((1, if wantz { 1 } else { 0 }));
        if wantz {
            z[[0, 0]] = ONE;
        }
        return Ok((1, Array1::from_vec(vec![a[[0, 0]]]), z));
    }

    let safmin = dlamch_sfmin();
    let eps = dlamch_eps();
    let smlnum = safmin / eps;
    let bignum = ONE / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();

    let mut norm_work = Vec::new();
    let anrm = dlansy('M', uplo, n, a, &mut norm_work)?;
    let mut iscale = false;
    let mut sigma = ONE;
    if anrm > ZERO && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }

    if iscale {
        if lower {
            dlascl_lower(ONE, sigma, a)?;
        } else {
            dlascl_upper(ONE, sigma, a)?;
        }
    }

    let mut d = vec![ZERO; n];
    let mut e = vec![ZERO; n.saturating_sub(1)];
    let mut tau = vec![ZERO; n.saturating_sub(1)];
    dsytrd(uplo, a, &mut d, &mut e, &mut tau)?;

    let mut d_work = d.clone();
    let mut e_work = e.clone();
    let tryrac = true;
    let mut stemr = dstemr(
        jobz,
        range,
        &mut d_work,
        &mut e_work,
        ZERO,
        ZERO,
        1,
        n,
        tryrac,
    )?;
    if wantz && stemr.isuppz.len() != 2 * stemr.m {
        return Err(Error::Numerical(
            "DSYEVR: DSTEMR returned invalid eigenvector support metadata".to_string(),
        ));
    }

    if wantz && stemr.m > 0 {
        let mut work = vec![ZERO; stemr.m.max(1)];
        dormtr('L', uplo, 'N', n, stemr.m, a, &tau, &mut stemr.z, &mut work)?;
    }

    if iscale {
        dscal(stemr.m, ONE / sigma, &mut stemr.w[..stemr.m], 1);
    }

    Ok((stemr.m, Array1::from_vec(stemr.w), stemr.z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|v| v.abs()).fold(0.0_f64, Real::max)
    }

    #[test]
    fn dsyevr_full_spectrum_upper_returns_orthonormal_vectors() {
        let original = array![
            [4.0, 0.4, -0.2, 0.1],
            [0.4, 3.0, 0.3, -0.15],
            [-0.2, 0.3, 2.0, 0.25],
            [0.1, -0.15, 0.25, 1.5],
        ];
        let mut a = original.clone();

        let (m, w, z) = dsyevr('V', 'A', 'U', &mut a).unwrap();

        assert_eq!(m, 4);
        for pair in w.windows(2) {
            assert!(pair[0] <= pair[1]);
        }
        let ortho = z.t().dot(&z) - Array2::<Real>::eye(4);
        assert!(max_abs(&ortho) < 1.0e-9);

        let lhs = original.dot(&z);
        let mut rhs = z.clone();
        for j in 0..m {
            for i in 0..4 {
                rhs[[i, j]] *= w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-8);
    }
}
