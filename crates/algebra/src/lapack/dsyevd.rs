//! DSYEVD: eigenvalues and eigenvectors of a real symmetric matrix.
//!
//! Translated from LAPACK's dsyevd.f.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlansy::dlansy;
use super::dlascl::{dlascl_lower, dlascl_upper};
use super::dormtr::{dormtr_with_scratch, DormtrScratch};
use super::dscal::dscal;
use super::dstedc::{dstedc_with_scratch, dstedc_with_scratch_vector_limit, DstedcScratch};
use super::dstemr::{
    selected_eigenvectors_from_eigenvalues_into,
    selected_eigenvectors_in_range_from_eigenvalues_into, DstemrScratch,
};
use super::dsterf::dsterf;
use super::dsytrd::{dsytrd_with_scratch, DsytrdScratch};
use super::ilaenv::ilaenv;
#[cfg(feature = "openblas-eigensolver")]
use super::openblas_dsyevd;
use super::support::{lsame, xerbla};
#[cfg(test)]
use std::cell::Cell;
use std::time::Instant;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct DsyevdScratch {
    work: Vec<Real>,
    iwork: Vec<usize>,
    norm_work: Vec<Real>,
    e: Vec<Real>,
    tridiag_d: Vec<Real>,
    tridiag_e: Vec<Real>,
    tau: Vec<Real>,
    z: Array2<Real>,
    dormtr_work: Vec<Real>,
    dormtr: DormtrScratch,
    dsytrd: DsytrdScratch,
    dstedc: DstedcScratch,
    dstemr: DstemrScratch,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DsyevdVectorStage {
    FullDstedc,
    RootLimitedDstedc,
    SelectedVectors,
}

#[cfg(test)]
thread_local! {
    static LAST_DSYEVD_VECTOR_STAGE: Cell<Option<DsyevdVectorStage>> = const { Cell::new(None) };
}

#[cfg(test)]
fn record_dsyevd_vector_stage(stage: DsyevdVectorStage) {
    LAST_DSYEVD_VECTOR_STAGE.with(|slot| slot.set(Some(stage)));
}

#[cfg(test)]
fn reset_last_dsyevd_vector_stage_for_tests() {
    LAST_DSYEVD_VECTOR_STAGE.with(|slot| slot.set(None));
}

#[cfg(test)]
fn last_dsyevd_vector_stage_for_tests() -> Option<DsyevdVectorStage> {
    LAST_DSYEVD_VECTOR_STAGE.with(Cell::get)
}

impl DsyevdScratch {
    pub(crate) fn new() -> Self {
        Self {
            work: Vec::new(),
            iwork: Vec::new(),
            norm_work: Vec::new(),
            e: Vec::new(),
            tridiag_d: Vec::new(),
            tridiag_e: Vec::new(),
            tau: Vec::new(),
            z: Array2::zeros((0, 0)),
            dormtr_work: Vec::new(),
            dormtr: DormtrScratch::new(),
            dsytrd: DsytrdScratch::new(),
            dstedc: DstedcScratch::new(),
            dstemr: DstemrScratch::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn selected_vector_storage_dim(&self) -> (usize, usize) {
        self.z.dim()
    }
}

#[allow(dead_code)]
pub(crate) fn dsyevd(jobz: char, uplo: char, a: &mut Array2<Real>, w: &mut [Real]) -> Result<()> {
    let mut scratch = DsyevdScratch::new();
    dsyevd_with_scratch(jobz, uplo, a, w, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsyevd_with_scratch(
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    w: &mut [Real],
    scratch: &mut DsyevdScratch,
) -> Result<()> {
    dsyevd_with_scratch_vector_limit(jobz, uplo, a, w, scratch, None)
}

#[allow(dead_code)]
pub(crate) fn dsyevd_with_scratch_vector_limit(
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    w: &mut [Real],
    scratch: &mut DsyevdScratch,
    vector_limit: Option<usize>,
) -> Result<()> {
    dsyevd_with_scratch_vector_limit_dynamic(jobz, uplo, a, w, scratch, vector_limit, None)
        .map(|_| ())
}

pub(crate) fn dsyevd_with_scratch_vector_limit_dynamic(
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    w: &mut [Real],
    scratch: &mut DsyevdScratch,
    vector_limit: Option<usize>,
    vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
) -> Result<usize> {
    dsyevd_with_scratch_vector_range_dynamic(
        jobz,
        uplo,
        a,
        w,
        scratch,
        0,
        vector_limit,
        vector_selector,
    )
}

#[cfg(test)]
pub(crate) fn dsyevd_with_scratch_vector_range(
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    w: &mut [Real],
    scratch: &mut DsyevdScratch,
    first_vector: usize,
    vector_count: usize,
) -> Result<usize> {
    dsyevd_with_scratch_vector_range_dynamic(
        jobz,
        uplo,
        a,
        w,
        scratch,
        first_vector,
        Some(vector_count),
        None,
    )
}

fn dsyevd_with_scratch_vector_range_dynamic(
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    w: &mut [Real],
    scratch: &mut DsyevdScratch,
    first_vector: usize,
    vector_limit: Option<usize>,
    mut vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
) -> Result<usize> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "DSYEVD: matrix must be square".to_string(),
        ));
    }
    if w.len() < n {
        return Err(Error::InvalidInput(format!(
            "DSYEVD: W length {} is less than matrix order {}",
            w.len(),
            n
        )));
    }

    let wantz = lsame(jobz, 'V');
    let lower = lsame(uplo, 'L');
    if first_vector > n {
        return Err(Error::InvalidInput(format!(
            "DSYEVD: first vector {first_vector} exceeds matrix order {n}"
        )));
    }
    if first_vector != 0 && vector_selector.is_some() {
        return Err(Error::InvalidInput(
            "DSYEVD: dynamic vector selectors require a prefix range".to_string(),
        ));
    }
    let mut info = 0;
    if !(wantz || lsame(jobz, 'N')) {
        info = -1;
    } else if !(lower || lsame(uplo, 'U')) {
        info = -2;
    }
    if info != 0 {
        return Err(xerbla("DSYEVD", info));
    }

    #[cfg(feature = "openblas-eigensolver")]
    if first_vector == 0 && vector_limit.is_none() && vector_selector.is_none() {
        openblas_dsyevd::dsyevd(jobz, uplo, a, &mut w[..n])?;
        return Ok(if wantz { n } else { 0 });
    }

    let liwmin;
    let lwmin;
    let lopt;
    if n <= 1 {
        liwmin = 1usize;
        lwmin = 1usize;
        lopt = lwmin;
    } else if wantz {
        liwmin = 3 + 5 * n;
        lwmin = 1 + 6 * n + 2 * n * n;
        lopt = lwmin.max(
            2 * n + n * (ilaenv(1, "DSYTRD", &uplo.to_string(), n as i32, -1, -1, -1) as usize),
        );
    } else {
        liwmin = 1usize;
        lwmin = 2 * n + 1;
        lopt = lwmin.max(
            2 * n + n * (ilaenv(1, "DSYTRD", &uplo.to_string(), n as i32, -1, -1, -1) as usize),
        );
    }

    scratch.work.resize(1, ZERO);
    scratch.iwork.resize(1, 0);
    scratch.work[0] = lopt as Real;
    scratch.iwork[0] = liwmin;

    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w[0] = a[[0, 0]];
        let mut vector_count = if wantz && first_vector == 0 {
            vector_limit.unwrap_or(1).min(1)
        } else {
            0
        };
        if wantz {
            if let Some(selector) = vector_selector.as_deref_mut() {
                vector_count = selector(&w[..1], vector_count).min(1).max(vector_count);
            }
        }
        if wantz {
            a[[0, 0]] = if vector_count > 0 { ONE } else { ZERO };
        }
        return Ok(vector_count);
    }

    let safmin = dlamch_sfmin();
    let eps = dlamch_eps();
    let smlnum = safmin / eps;
    let bignum = ONE / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();

    scratch.norm_work.clear();
    let anrm = dlansy('M', uplo, n, a, &mut scratch.norm_work)?;
    let mut iscale = 0usize;
    let mut sigma = ONE;
    if anrm > ZERO && anrm < rmin {
        iscale = 1;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = 1;
        sigma = rmax / anrm;
    }

    if iscale == 1 {
        if lower {
            dlascl_lower(ONE, sigma, a)?;
        } else {
            dlascl_upper(ONE, sigma, a)?;
        }
    }

    scratch.e.resize(n.saturating_sub(1), ZERO);
    scratch.tau.resize(n.saturating_sub(1), ZERO);
    let debug_timing = diagnostic_env_var_os!("TB_DEBUG_DSYEVD_TIMING").is_some();
    let dsytrd_started = debug_timing.then(Instant::now);
    dsytrd_with_scratch(
        uplo,
        a,
        &mut w[..n],
        &mut scratch.e,
        &mut scratch.tau,
        &mut scratch.dsytrd,
    )?;
    let dsytrd_ms = dsytrd_started
        .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
        .unwrap_or(0.0);

    let mut final_vector_count = 0usize;
    if !wantz {
        dsterf(&mut w[..n], &mut scratch.e)?;
        if debug_timing {
            eprintln!("DBG_DSYEVD_TIMING n={} dsytrd_ms={:.3}", n, dsytrd_ms);
        }
    } else {
        let mut transform_cols = vector_limit
            .unwrap_or_else(|| n.saturating_sub(first_vector))
            .min(n.saturating_sub(first_vector));
        let tridiag_started = debug_timing.then(Instant::now);
        // A vector limit buys two separate things, and they are worth taking
        // independently.
        //
        // The one that always pays is `dormtr`: it back-transforms only the
        // requested prefix no matter how the tridiagonal eigenvectors were
        // obtained.
        //
        // The other is recovering just those tridiagonal eigenvectors one at a
        // time instead of solving the whole tridiagonal problem. That only pays
        // while the requested set is a small part of the spectrum. Once it is
        // most of the spectrum, `dstedc` produces every vector for less than
        // the individual recoveries cost, so routing a large request through
        // the per-vector path spends more in the tridiagonal stage than the
        // shorter `dormtr` gives back. Half the spectrum is the natural
        // dividing line, and at `n = 792` with 444 occupied orbitals the
        // measured g-xTB SCF sits just past it.
        let recovers_small_subset = |cols: usize| cols.saturating_mul(2) < n;
        // A selector cannot choose without the eigenvalues, so that path always
        // computes them first; it then joins the same three-way decision below.
        if transform_cols < n
            && (vector_selector.is_some() || recovers_small_subset(transform_cols))
        {
            scratch.tridiag_d.resize(n, ZERO);
            scratch.tridiag_d[..n].copy_from_slice(&w[..n]);
            scratch.tridiag_e.resize(n.saturating_sub(1), ZERO);
            scratch.tridiag_e[..n.saturating_sub(1)]
                .copy_from_slice(&scratch.e[..n.saturating_sub(1)]);
            dsterf(&mut w[..n], &mut scratch.e)?;
            if let Some(selector) = vector_selector.as_deref_mut() {
                transform_cols = selector(&w[..n], transform_cols).min(n).max(transform_cols);
            }

            if transform_cols < n && recovers_small_subset(transform_cols) {
                if scratch.z.dim() != (n, transform_cols) {
                    scratch.z = Array2::<Real>::zeros((n, transform_cols));
                }
                if first_vector == 0 {
                    selected_eigenvectors_from_eigenvalues_into(
                        &scratch.tridiag_d,
                        &scratch.tridiag_e,
                        &w[..n],
                        transform_cols,
                        &mut scratch.z,
                        &mut scratch.dstemr,
                    )?;
                } else {
                    selected_eigenvectors_in_range_from_eigenvalues_into(
                        &scratch.tridiag_d,
                        &scratch.tridiag_e,
                        &w[..n],
                        first_vector,
                        transform_cols,
                        &mut scratch.z,
                        &mut scratch.dstemr,
                    )?;
                }
                #[cfg(test)]
                record_dsyevd_vector_stage(DsyevdVectorStage::SelectedVectors);
            } else if can_use_root_limited_dstedc(
                first_vector,
                transform_cols,
                &scratch.tridiag_d[..n],
                &scratch.tridiag_e,
            ) {
                if scratch.z.dim() != (n, transform_cols) {
                    scratch.z = Array2::<Real>::zeros((n, transform_cols));
                }
                #[cfg(test)]
                record_dsyevd_vector_stage(DsyevdVectorStage::RootLimitedDstedc);
                dstedc_with_scratch_vector_limit(
                    'I',
                    &mut scratch.tridiag_d[..n],
                    &mut scratch.tridiag_e,
                    &mut scratch.z,
                    transform_cols,
                    &mut scratch.dstedc,
                )?;
                w[..n].copy_from_slice(&scratch.tridiag_d[..n]);
            } else {
                if scratch.z.dim() != (n, n) {
                    scratch.z = Array2::<Real>::zeros((n, n));
                }
                #[cfg(test)]
                record_dsyevd_vector_stage(DsyevdVectorStage::FullDstedc);
                dstedc_with_scratch(
                    'I',
                    &mut scratch.tridiag_d[..n],
                    &mut scratch.tridiag_e,
                    &mut scratch.z,
                    &mut scratch.dstedc,
                )?;
                w[..n].copy_from_slice(&scratch.tridiag_d[..n]);
            }
        } else if can_use_root_limited_dstedc(first_vector, transform_cols, &w[..n], &scratch.e) {
            if scratch.z.dim() != (n, transform_cols) {
                scratch.z = Array2::<Real>::zeros((n, transform_cols));
            }
            #[cfg(test)]
            record_dsyevd_vector_stage(DsyevdVectorStage::RootLimitedDstedc);
            dstedc_with_scratch_vector_limit(
                'I',
                &mut w[..n],
                &mut scratch.e,
                &mut scratch.z,
                transform_cols,
                &mut scratch.dstedc,
            )?;
        } else {
            if scratch.z.dim() != (n, n) {
                scratch.z = Array2::<Real>::zeros((n, n));
            }
            #[cfg(test)]
            record_dsyevd_vector_stage(DsyevdVectorStage::FullDstedc);
            dstedc_with_scratch(
                'I',
                &mut w[..n],
                &mut scratch.e,
                &mut scratch.z,
                &mut scratch.dstedc,
            )?;
        }
        if first_vector > 0 && scratch.z.ncols() == n {
            for output_col in 0..transform_cols {
                let source_col = first_vector + output_col;
                for row in 0..n {
                    scratch.z[[row, output_col]] = scratch.z[[row, source_col]];
                }
            }
        }
        let tridiag_ms = tridiag_started
            .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        scratch
            .dormtr_work
            .resize(transform_cols.max(1) * 64 + 65 * 64, ZERO);
        let dormtr_started = debug_timing.then(Instant::now);
        if transform_cols > 0 {
            dormtr_with_scratch(
                'L',
                uplo,
                'N',
                n,
                transform_cols,
                a,
                &scratch.tau,
                &mut scratch.z,
                &mut scratch.dormtr_work,
                &mut scratch.dormtr,
            )?;
        }
        let dormtr_ms = dormtr_started
            .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let handoff_started = debug_timing.then(Instant::now);
        if transform_cols < n {
            if transform_cols > 0 {
                a.slice_mut(s![.., ..transform_cols])
                    .assign(&scratch.z.slice(s![.., ..transform_cols]));
            }
            a.slice_mut(s![.., transform_cols..]).fill(ZERO);
        } else {
            std::mem::swap(a, &mut scratch.z);
        }
        final_vector_count = transform_cols;
        let handoff_ms = handoff_started
            .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        if debug_timing {
            eprintln!(
                "DBG_DSYEVD_TIMING n={} dsytrd_ms={:.3} tridiag_ms={:.3} dormtr_ms={:.3} handoff_ms={:.3}",
                n, dsytrd_ms, tridiag_ms, dormtr_ms, handoff_ms
            );
        }
    }

    if iscale == 1 {
        dscal(n, ONE / sigma, &mut w[..n], 1);
    }

    scratch.work[0] = lopt as Real;
    scratch.iwork[0] = liwmin;

    Ok(final_vector_count)
}

fn can_use_root_limited_dstedc(
    first_vector: usize,
    vector_count: usize,
    d: &[Real],
    e: &[Real],
) -> bool {
    let n = d.len();
    if first_vector != 0
        || vector_count >= n
        || n <= ilaenv(9, "DSTEDC", " ", 0, 0, 0, 0) as usize
        || e.len() < n.saturating_sub(1)
    {
        return false;
    }

    let eps = dlamch_eps();
    e[..n.saturating_sub(1)]
        .iter()
        .enumerate()
        .all(|(i, value)| {
            let tiny = eps * d[i].abs().sqrt() * d[i + 1].abs().sqrt();
            value.abs() > tiny
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|v| v.abs()).fold(0.0_f64, Real::max)
    }

    #[test]
    fn dsyevd_jobz_n_returns_eigenvalues() {
        let mut a = array![[2.0, 1.0], [999.0, 2.0]];
        let mut w = vec![0.0; 2];

        dsyevd('N', 'U', &mut a, &mut w).unwrap();

        assert!((w[0] - 1.0).abs() < 1e-14);
        assert!((w[1] - 3.0).abs() < 1e-14);
    }

    #[test]
    fn dsyevd_jobz_v_upper_returns_orthonormal_vectors() {
        let original = array![[2.0, 1.0], [1.0, 2.0]];
        let mut a = array![[2.0, 1.0], [999.0, 2.0]];
        let mut w = vec![0.0; 2];

        dsyevd('V', 'U', &mut a, &mut w).unwrap();

        assert!((w[0] - 1.0).abs() < 1e-14);
        assert!((w[1] - 3.0).abs() < 1e-14);

        let ortho = a.t().dot(&a) - Array2::<Real>::eye(2);
        assert!(max_abs(&ortho) < 1e-12);

        let lhs = original.dot(&a);
        let mut rhs = a.clone();
        for j in 0..2 {
            for i in 0..2 {
                rhs[[i, j]] *= w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-12);
    }

    #[test]
    fn dsyevd_jobz_v_lower_returns_orthonormal_vectors() {
        let original = array![[2.0, 1.0], [1.0, 2.0]];
        let mut a = array![[2.0, 999.0], [1.0, 2.0]];
        let mut w = vec![0.0; 2];

        dsyevd('V', 'L', &mut a, &mut w).unwrap();

        let ortho = a.t().dot(&a) - Array2::<Real>::eye(2);
        assert!(max_abs(&ortho) < 1e-12);

        let lhs = original.dot(&a);
        let mut rhs = a.clone();
        for j in 0..2 {
            for i in 0..2 {
                rhs[[i, j]] *= w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-12);
    }

    #[test]
    fn dsyevd_vector_limit_keeps_values_and_clears_unused_vectors() {
        let original = array![
            [4.0, 0.3, -0.2, 0.1],
            [0.3, 3.0, 0.5, -0.4],
            [-0.2, 0.5, 2.0, 0.6],
            [0.1, -0.4, 0.6, 1.0],
        ];
        let mut full = original.clone();
        let mut full_w = vec![0.0; 4];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();

        let mut limited = original;
        let mut limited_w = vec![0.0; 4];
        let mut scratch = DsyevdScratch::new();
        dsyevd_with_scratch_vector_limit(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(2),
        )
        .unwrap();

        for i in 0..4 {
            assert!((limited_w[i] - full_w[i]).abs() < 1.0e-12);
        }
        for row in 0..4 {
            for col in 0..2 {
                assert!((limited[[row, col]].abs() - full[[row, col]].abs()).abs() < 1.0e-12);
            }
            for col in 2..4 {
                assert!(limited[[row, col]].abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn dsyevd_vector_limit_uses_selected_vector_path() {
        let original = array![
            [4.0, 0.3, -0.2, 0.1, 0.0],
            [0.3, 3.2, 0.5, -0.4, 0.2],
            [-0.2, 0.5, 2.1, 0.6, -0.3],
            [0.1, -0.4, 0.6, 1.4, 0.25],
            [0.0, 0.2, -0.3, 0.25, 0.8],
        ];
        let mut full = original.clone();
        let mut full_w = vec![0.0; 5];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();
        let full_projector = full.slice(s![.., ..2]).dot(&full.slice(s![.., ..2]).t());

        let mut limited = original;
        let mut limited_w = vec![0.0; 5];
        let mut scratch = DsyevdScratch::new();
        reset_last_dsyevd_vector_stage_for_tests();
        dsyevd_with_scratch_vector_limit(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(2),
        )
        .unwrap();

        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::SelectedVectors)
        );
        for i in 0..5 {
            assert!((limited_w[i] - full_w[i]).abs() < 1.0e-11);
        }
        let limited_projector = limited
            .slice(s![.., ..2])
            .dot(&limited.slice(s![.., ..2]).t());
        assert!(max_abs(&(limited_projector - full_projector)) < 1.0e-8);
    }

    #[test]
    fn dsyevd_vector_limit_respects_deflated_tridiagonal_blocks() {
        // The second-lowest eigenpair belongs to a singleton block that is
        // separated from the leading 2x2 block.  Compact vector recovery must
        // preserve that split instead of inverse-iterating over the full
        // reducible tridiagonal matrix.
        // Five columns, not four: two requested vectors must stay under half
        // the spectrum so this still exercises the compact recovery path.
        let original = array![
            [1.0, 0.1, 0.0, 0.0, 0.0],
            [0.1, 4.0, 1.0e-18, 0.0, 0.0],
            [0.0, 1.0e-18, 2.0, 1.0e-18, 0.0],
            [0.0, 0.0, 1.0e-18, 3.0, 1.0e-18],
            [0.0, 0.0, 0.0, 1.0e-18, 5.0],
        ];
        let mut full = original.clone();
        let mut full_w = vec![0.0; 5];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();
        let full_projector = full.slice(s![.., ..2]).dot(&full.slice(s![.., ..2]).t());

        let mut limited = original.clone();
        let mut limited_w = vec![0.0; 5];
        let mut scratch = DsyevdScratch::new();
        reset_last_dsyevd_vector_stage_for_tests();
        dsyevd_with_scratch_vector_limit(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(2),
        )
        .unwrap();
        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::SelectedVectors)
        );

        let limited_vectors = limited.slice(s![.., ..2]);
        let limited_projector = limited_vectors.dot(&limited_vectors.t());
        let mut scaled_vectors = limited_vectors.to_owned();
        for col in 0..2 {
            scaled_vectors
                .column_mut(col)
                .mapv_inplace(|value| value * limited_w[col]);
        }
        let residual = original.dot(&limited_vectors) - scaled_vectors;

        assert!(max_abs(&residual) < 1.0e-10);
        assert!(max_abs(&(limited_projector - full_projector)) < 1.0e-10);
    }

    #[test]
    fn dsyevd_vector_limit_keeps_compact_selected_scratch() {
        let n = 6;
        let original = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                3.0 + i as Real
            } else {
                0.05 / (1.0 + i.abs_diff(j) as Real)
            }
        });
        let mut limited = original;
        let mut limited_w = vec![0.0; n];
        let mut scratch = DsyevdScratch::new();
        dsyevd_with_scratch_vector_limit(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(2),
        )
        .unwrap();

        assert_eq!(scratch.z.dim(), (n, 2));
        for row in 0..n {
            for col in 2..n {
                assert!(limited[[row, col]].abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn dsyevd_dynamic_vector_limit_grows_after_values_are_known() {
        let original = array![
            [4.0, 0.3, -0.2, 0.1, 0.0],
            [0.3, 3.2, 0.5, -0.4, 0.2],
            [-0.2, 0.5, 2.1, 0.6, -0.3],
            [0.1, -0.4, 0.6, 1.4, 0.25],
            [0.0, 0.2, -0.3, 0.25, 0.8],
        ];
        let mut full = original.clone();
        let mut full_w = vec![0.0; 5];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();
        let full_projector = full.slice(s![.., ..4]).dot(&full.slice(s![.., ..4]).t());

        let mut limited = original;
        let mut limited_w = vec![0.0; 5];
        let mut scratch = DsyevdScratch::new();
        let mut selector_calls = 0usize;
        let mut selector = |values: &[Real], initial_limit: usize| {
            selector_calls += 1;
            assert_eq!(initial_limit, 2);
            assert_eq!(values.len(), 5);
            for pair in values.windows(2) {
                assert!(pair[0] <= pair[1]);
            }
            4
        };

        reset_last_dsyevd_vector_stage_for_tests();
        let accepted = dsyevd_with_scratch_vector_limit_dynamic(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(2),
            Some(&mut selector),
        )
        .unwrap();

        assert_eq!(selector_calls, 1);
        assert_eq!(accepted, 4);
        // Four of five vectors is most of the spectrum, so the tridiagonal is
        // solved once by `dstedc`; the limit still shortens `dormtr` and the
        // trailing column is still cleared.
        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::FullDstedc)
        );
        for i in 0..5 {
            assert!((limited_w[i] - full_w[i]).abs() < 1.0e-11);
        }
        let limited_projector = limited
            .slice(s![.., ..4])
            .dot(&limited.slice(s![.., ..4]).t());
        assert!(max_abs(&(limited_projector - full_projector)) < 1.0e-8);
        for row in 0..5 {
            assert!(limited[[row, 4]].abs() < 1.0e-14);
        }
    }

    /// A request covering most of the spectrum solves the tridiagonal once and
    /// still back-transforms only the requested prefix.
    #[test]
    fn dsyevd_large_vector_limit_uses_dstedc_and_still_limits_columns() {
        let n = 12;
        let original = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                2.0 + 0.37 * i as Real
            } else {
                0.21 / (1.0 + i.abs_diff(j) as Real)
            }
        });
        let mut full = original.clone();
        let mut full_w = vec![0.0; n];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();

        let limit = 8;
        let mut limited = original;
        let mut limited_w = vec![0.0; n];
        let mut scratch = DsyevdScratch::new();
        reset_last_dsyevd_vector_stage_for_tests();
        dsyevd_with_scratch_vector_limit(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(limit),
        )
        .unwrap();

        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::FullDstedc)
        );
        for i in 0..n {
            assert!((limited_w[i] - full_w[i]).abs() < 1.0e-12);
        }
        let limited_prefix = limited.slice(s![.., ..limit]);
        let full_prefix = full.slice(s![.., ..limit]);
        let projector_error = (limited_prefix.dot(&limited_prefix.t())
            - full_prefix.dot(&full_prefix.t()))
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, Real::max);
        assert!(projector_error < 1.0e-12, "projector {projector_error:e}");
        for row in 0..n {
            for col in limit..n {
                assert!(limited[[row, col]].abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn dsyevd_large_dynamic_prefix_uses_root_limited_dstedc() {
        let n = 76;
        let limit = 50;
        let mut original = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            original[[i, i]] = 2.0 + 0.013 * i as Real + 0.0001 * (i % 7) as Real;
            for j in (i + 1)..n {
                let seed = ((i + 1) * 131 + (j + 1) * 17 + (i + 1) * (j + 3) * 7) % 1009;
                let value = (seed as Real / 1009.0 - 0.5) * 0.08;
                original[[i, j]] = value;
                original[[j, i]] = value;
            }
        }

        let mut full = original.clone();
        let mut full_w = vec![ZERO; n];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();

        let mut limited = original.clone();
        let mut limited_w = vec![ZERO; n];
        let mut scratch = DsyevdScratch::new();
        let mut selector_calls = 0usize;
        let mut selector = |values: &[Real], initial_limit: usize| {
            selector_calls += 1;
            assert_eq!(initial_limit, 4);
            assert_eq!(values.len(), n);
            assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
            limit
        };

        reset_last_dsyevd_vector_stage_for_tests();
        let accepted = dsyevd_with_scratch_vector_limit_dynamic(
            'V',
            'U',
            &mut limited,
            &mut limited_w,
            &mut scratch,
            Some(4),
            Some(&mut selector),
        )
        .unwrap();

        assert_eq!(selector_calls, 1);
        assert_eq!(accepted, limit);
        assert_eq!(scratch.z.dim(), (n, limit));
        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::RootLimitedDstedc)
        );
        assert!(limited_w
            .iter()
            .zip(&full_w)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()));

        let actual = limited.slice(s![.., ..limit]);
        let expected = full.slice(s![.., ..limit]);
        let projector_error = actual.dot(&actual.t()) - expected.dot(&expected.t());
        assert!(max_abs(&projector_error) < 1.0e-9);

        let ortho = actual.t().dot(&actual) - Array2::<Real>::eye(limit);
        assert!(max_abs(&ortho) < 1.0e-9);
        let mut rhs = actual.to_owned();
        for col in 0..limit {
            rhs.column_mut(col)
                .mapv_inplace(|value| value * limited_w[col]);
        }
        let residual = original.dot(&actual) - rhs;
        assert!(max_abs(&residual) < 1.0e-8);
        for row in 0..n {
            for col in limit..n {
                assert_eq!(limited[[row, col]], ZERO);
            }
        }
    }

    #[test]
    fn dsyevd_suffix_range_matches_full_projector_and_keeps_compact_scratch() {
        let n = 10;
        let original = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.7 + 0.29 * i as Real
            } else {
                0.16 / (1.0 + i.abs_diff(j) as Real)
            }
        });
        let mut full = original.clone();
        let mut full_w = vec![0.0; n];
        dsyevd('V', 'U', &mut full, &mut full_w).unwrap();

        let first = 7;
        let count = 3;
        let mut suffix = original;
        let mut suffix_w = vec![0.0; n];
        let mut scratch = DsyevdScratch::new();
        reset_last_dsyevd_vector_stage_for_tests();
        let returned = dsyevd_with_scratch_vector_range(
            'V',
            'U',
            &mut suffix,
            &mut suffix_w,
            &mut scratch,
            first,
            count,
        )
        .unwrap();

        assert_eq!(returned, count);
        assert_eq!(scratch.z.dim(), (n, count));
        assert_eq!(
            last_dsyevd_vector_stage_for_tests(),
            Some(DsyevdVectorStage::SelectedVectors)
        );
        for i in 0..n {
            assert!((suffix_w[i] - full_w[i]).abs() < 1.0e-10);
        }
        let actual = suffix.slice(s![.., ..count]);
        let expected = full.slice(s![.., first..first + count]);
        let projector_error = actual.dot(&actual.t()) - expected.dot(&expected.t());
        assert!(max_abs(&projector_error) < 1.0e-8);
        for row in 0..n {
            for col in count..n {
                assert!(suffix[[row, col]].abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn dsyevd_rejects_invalid_jobz() {
        let mut a = Array2::<Real>::eye(2);
        let mut w = vec![0.0; 2];

        let err = dsyevd('X', 'U', &mut a, &mut w).unwrap_err();
        assert!(err.to_string().contains("DSYEVD"));
    }

    #[test]
    fn dsyevd_large_coupled_vector_problem_uses_dlaed0() {
        let n = 26;
        let original = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                2.0
            } else if i.abs_diff(j) == 1 {
                0.1
            } else {
                0.0
            }
        });
        let mut a = original.clone();
        let mut w = vec![0.0; n];

        dsyevd('V', 'U', &mut a, &mut w).unwrap();

        for pair in w.windows(2) {
            assert!(pair[0] <= pair[1]);
        }
        let ortho = a.t().dot(&a) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1e-10);
        let lhs = original.dot(&a);
        let mut rhs = a.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-9);
    }

    #[test]
    fn dsyevd_large_coupled_vector_problem_with_repeated_poles() {
        let n = 26;
        let original = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                2.0
            } else if i.abs_diff(j) == 1 {
                0.1
            } else {
                0.0
            }
        });
        let mut a = original.clone();
        for i in 0..n {
            for j in 0..n {
                if i != j && i.abs_diff(j) != 1 {
                    a[[i, j]] = 0.0;
                }
            }
        }
        let mut w = vec![0.0; n];

        dsyevd('V', 'U', &mut a, &mut w).unwrap();

        for i in 0..n {
            if i + 1 < n {
                assert!(w[i] <= w[i + 1]);
            }
        }
    }

    #[test]
    fn dsyevd_handles_one_by_one_vector_case() {
        let mut a = array![[7.0]];
        let mut w = Array1::<Real>::zeros(1).to_vec();

        dsyevd('V', 'U', &mut a, &mut w).unwrap();

        assert_eq!(w[0], 7.0);
        assert_eq!(a[[0, 0]], 1.0);
    }
}
