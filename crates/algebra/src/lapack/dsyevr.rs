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
