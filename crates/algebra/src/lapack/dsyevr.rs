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
use super::dormtr::{dormtr_with_scratch, DormtrScratch};
use super::dscal::dscal;
use super::dstemr::{dstemr_with_range, DstemrScratch, EigenRange};
use super::dsytrd::{dsytrd_with_scratch, DsytrdScratch};
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct DsyevrScratch {
    d: Vec<Real>,
    e: Vec<Real>,
    tau: Vec<Real>,
    dsytrd: DsytrdScratch,
    dstemr: DstemrScratch,
    dormtr: DormtrScratch,
    dormtr_work: Vec<Real>,
}

impl DsyevrScratch {
    pub(crate) fn new() -> Self {
        Self {
            d: Vec::new(),
            e: Vec::new(),
            tau: Vec::new(),
            dsytrd: DsytrdScratch::new(),
            dstemr: DstemrScratch::new(),
            dormtr: DormtrScratch::new(),
            dormtr_work: Vec::new(),
        }
    }
}

#[cfg(test)]
pub(crate) fn dsyevr(
    jobz: char,
    range: char,
    uplo: char,
    a: &mut Array2<Real>,
) -> Result<(usize, Array1<Real>, Array2<Real>)> {
    if !lsame(range, 'A') {
        return Err(Error::InvalidInput(
            "DSYEVR: compatibility wrapper supports RANGE='A'; use dsyevr_with_range".to_string(),
        ));
    }
    dsyevr_with_range(jobz, EigenRange::All, uplo, a)
}

#[cfg(test)]
pub(crate) fn dsyevr_with_range(
    jobz: char,
    range: EigenRange,
    uplo: char,
    a: &mut Array2<Real>,
) -> Result<(usize, Array1<Real>, Array2<Real>)> {
    let mut scratch = DsyevrScratch::new();
    dsyevr_with_range_and_scratch(jobz, range, uplo, a, &mut scratch, usize::MAX)
}

pub(crate) fn dsyevr_with_range_and_scratch(
    jobz: char,
    range: EigenRange,
    uplo: char,
    a: &mut Array2<Real>,
    scratch: &mut DsyevrScratch,
    value_count_limit: usize,
) -> Result<(usize, Array1<Real>, Array2<Real>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "DSYEVR: matrix must be square".to_string(),
        ));
    }

    let wantz = lsame(jobz, 'V');
    let lower = lsame(uplo, 'L');
    let upper = lsame(uplo, 'U');
    let mut info = 0;
    if !wantz && !lsame(jobz, 'N') {
        info = -1;
    } else if !lower && !upper {
        info = -3;
    }
    if info != 0 {
        return Err(xerbla("DSYEVR", info));
    }

    if n == 0 || value_count_limit == 0 {
        return Ok((0, Array1::zeros(0), Array2::zeros((n, 0))));
    }
    if n == 1 {
        let selected = match range {
            EigenRange::All => true,
            EigenRange::Index { il, iu } => il == 1 && iu == 1,
            EigenRange::Value { vl, vu } => a[[0, 0]] > vl && a[[0, 0]] <= vu,
        };
        if !selected {
            return Ok((0, Array1::zeros(0), Array2::zeros((1, 0))));
        }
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

    scratch.d.resize(n, ZERO);
    scratch.e.resize(n.saturating_sub(1), ZERO);
    scratch.tau.resize(n.saturating_sub(1), ZERO);
    dsytrd_with_scratch(
        uplo,
        a,
        &mut scratch.d,
        &mut scratch.e,
        &mut scratch.tau,
        &mut scratch.dsytrd,
    )?;

    let stemr_range = match range {
        EigenRange::Value { vl, vu } if iscale => EigenRange::Value {
            vl: vl * sigma,
            vu: vu * sigma,
        },
        _ => range,
    };

    let tryrac = true;
    let mut stemr = dstemr_with_range(
        jobz,
        stemr_range,
        &mut scratch.d,
        &mut scratch.e,
        tryrac,
        &mut scratch.dstemr,
        value_count_limit,
    )?;
    if wantz && stemr.isuppz.len() != 2 * stemr.m {
        return Err(Error::Numerical(
            "DSYEVR: DSTEMR returned invalid eigenvector support metadata".to_string(),
        ));
    }

    if wantz && stemr.m > 0 {
        let work_len = stemr.m.max(1) * 64 + 65 * 64;
        scratch.dormtr_work.resize(work_len, ZERO);
        dormtr_with_scratch(
            'L',
            uplo,
            'N',
            n,
            stemr.m,
            a,
            &scratch.tau,
            &mut stemr.z,
            &mut scratch.dormtr_work[..work_len],
            &mut scratch.dormtr,
        )?;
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

    #[test]
    fn dsyevr_index_range_backtransforms_selected_columns_only() {
        let original = array![
            [4.0, 0.4, -0.2, 0.1],
            [0.4, 3.0, 0.3, -0.15],
            [-0.2, 0.3, 2.0, 0.25],
            [0.1, -0.15, 0.25, 1.5],
        ];
        let mut full_work = original.clone();
        let (full_m, full_w, _) = dsyevr('V', 'A', 'U', &mut full_work).unwrap();
        assert_eq!(full_m, 4);

        let mut a = original.clone();
        let (m, w, z) =
            dsyevr_with_range('V', EigenRange::Index { il: 2, iu: 3 }, 'U', &mut a).unwrap();

        assert_eq!(m, 2);
        assert_eq!(z.dim(), (4, 2));
        assert!((w[0] - full_w[1]).abs() < 1.0e-10);
        assert!((w[1] - full_w[2]).abs() < 1.0e-10);

        let ortho = z.t().dot(&z) - Array2::<Real>::eye(2);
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

    #[test]
    fn dsyevr_value_range_backtransforms_selected_columns_only() {
        let original = array![
            [4.0, 0.4, -0.2, 0.1],
            [0.4, 3.0, 0.3, -0.15],
            [-0.2, 0.3, 2.0, 0.25],
            [0.1, -0.15, 0.25, 1.5],
        ];
        let mut full_work = original.clone();
        let (full_m, full_w, _) = dsyevr('V', 'A', 'U', &mut full_work).unwrap();
        assert_eq!(full_m, 4);

        let mut a = original.clone();
        let (m, w, z) = dsyevr_with_range(
            'V',
            EigenRange::Value {
                vl: full_w[0] + 1.0e-6,
                vu: full_w[2] + 1.0e-6,
            },
            'U',
            &mut a,
        )
        .unwrap();

        assert_eq!(m, 2);
        assert_eq!(z.dim(), (4, 2));
        assert!((w[0] - full_w[1]).abs() < 1.0e-8);
        assert!((w[1] - full_w[2]).abs() < 1.0e-8);

        let ortho = z.t().dot(&z) - Array2::<Real>::eye(2);
        assert!(max_abs(&ortho) < 1.0e-8);

        let lhs = original.dot(&z);
        let mut rhs = z.clone();
        for j in 0..m {
            for i in 0..4 {
                rhs[[i, j]] *= w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-7);
    }

    #[test]
    fn dsyevr_index_full_range_matches_all_range() {
        let original = array![
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
        ];
        let mut full_work = original.clone();
        let (full_m, full_w, _) = dsyevr('V', 'A', 'U', &mut full_work).unwrap();
        assert_eq!(full_m, 4);

        let mut range_work = original.clone();
        let (range_m, range_w, _) = dsyevr_with_range(
            'V',
            EigenRange::Index { il: 1, iu: 4 },
            'U',
            &mut range_work,
        )
        .unwrap();

        assert_eq!(range_m, full_m);
        for idx in 0..full_m {
            assert!(
                (range_w[idx] - full_w[idx]).abs() < 1.0e-10,
                "eigenvalue {idx} mismatch: all={} index={}",
                full_w[idx],
                range_w[idx]
            );
        }
    }

    #[test]
    fn dsyevr_toeplitz_tridiagonal_matches_known_eigenvalues() {
        let original = array![
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
        ];
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];

        let mut matrix = original.clone();
        let (m, values, _) = dsyevr('V', 'A', 'U', &mut matrix).unwrap();

        assert_eq!(m, expected.len());
        for idx in 0..m {
            assert!(
                (values[idx] - expected[idx]).abs() < 1.0e-10,
                "eigenvalue {idx} mismatch: expected={} actual={}",
                expected[idx],
                values[idx]
            );
        }
    }
}
