//! DSTEMR: selected eigenpairs of a real symmetric tridiagonal matrix.
//!
//! This module implements the full-spectrum IEEE path used by `DSYEVR`.
//! It follows LAPACK `dstemr.f` structurally: split the tridiagonal matrix,
//! compute eigenvalues by Sturm bisection, and form eigenvectors from
//! relatively robust `L D L^T` representations via `DLAR1V`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlae2::dlae2;
use super::dlaev2::dlaev2;
use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlanst::{dlanst, NormType};
use super::dsterf::dsterf;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const MINRGP: Real = 1.0e-3;

#[derive(Debug)]
pub(crate) struct DstemrResult {
    pub m: usize,
    pub w: Vec<Real>,
    pub z: Array2<Real>,
    pub isuppz: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EigenRange {
    All,
    /// LAPACK-compatible 1-based inclusive index range.
    Index {
        il: usize,
        iu: usize,
    },
    Value {
        vl: Real,
        vu: Real,
    },
}

pub(crate) struct DstemrScratch {
    e2: Vec<Real>,
    probe_values: Vec<Real>,
    range_values: Vec<Real>,
    dlarre_entries: Vec<DlarreEntry>,
    global_vectors: Array2<Real>,
    isuppz: Vec<usize>,
    vector_representation: LdltRepresentation,
    fallback_representation: LdltRepresentation,
    vector_work: Vec<Real>,
    dlar1v_work: Vec<Real>,
    bisection_selected: Vec<Option<Real>>,
    bisection_stack: Vec<BisectionInterval>,
}

impl DstemrScratch {
    pub(crate) fn new() -> Self {
        Self {
            e2: Vec::new(),
            probe_values: Vec::new(),
            range_values: Vec::new(),
            dlarre_entries: Vec::new(),
            global_vectors: Array2::zeros((0, 0)),
            isuppz: Vec::new(),
            vector_representation: LdltRepresentation::new(),
            fallback_representation: LdltRepresentation::new(),
            vector_work: Vec::new(),
            dlar1v_work: Vec::new(),
            bisection_selected: Vec::new(),
            bisection_stack: Vec::new(),
        }
    }
}

pub(crate) fn selected_eigenvectors_from_eigenvalues_into(
    d: &[Real],
    e: &[Real],
    eigenvalues: &[Real],
    vector_count: usize,
    z: &mut Array2<Real>,
    scratch: &mut DstemrScratch,
) -> Result<()> {
    selected_eigenvectors_in_range_from_eigenvalues_into(
        d,
        e,
        eigenvalues,
        0,
        vector_count,
        z,
        scratch,
    )
}

pub(crate) fn selected_eigenvectors_in_range_from_eigenvalues_into(
    d: &[Real],
    e: &[Real],
    eigenvalues: &[Real],
    first_vector: usize,
    vector_count: usize,
    z: &mut Array2<Real>,
    scratch: &mut DstemrScratch,
) -> Result<()> {
    let n = d.len();
    if eigenvalues.len() < n {
        return Err(Error::InvalidInput(format!(
            "DSTEMR selected vectors: eigenvalue length {} is less than matrix order {}",
            eigenvalues.len(),
            n
        )));
    }
    if n > 1 && e.len() < n - 1 {
        return Err(Error::InvalidInput(format!(
            "DSTEMR selected vectors: offdiagonal length {} is less than required {}",
            e.len(),
            n - 1
        )));
    }

    let first_vector = first_vector.min(n);
    let vector_count = vector_count.min(n.saturating_sub(first_vector));
    if n == 0 || vector_count == 0 {
        ensure_matrix(z, n, 0);
        return Ok(());
    }
    ensure_matrix(z, n, vector_count);
    z.fill(ZERO);
    if n == 1 {
        z[[0, 0]] = ONE;
        return Ok(());
    }

    // DSTERF may deflate tiny off-diagonals while producing the complete
    // eigenvalue spectrum.  Reconstructing every requested vector against the
    // original tridiagonal as one block can then select a vector from the wrong
    // invariant subspace.  Resolve the eigenvalue ownership of every deflated
    // block, globally sort those owners, and recover each requested vector only
    // inside its owning block.
    let safmin = dlamch_sfmin();
    let eps = dlamch_eps();
    let tnorm = dlanst(NormType::Max, d, &e[..n - 1]).max(ONE);
    let mut split_e = e[..n - 1].to_vec();
    let mut split_e2 = split_e
        .iter()
        .map(|value| value * value)
        .collect::<Vec<_>>();
    let isplit = split_points(d, &mut split_e, &mut split_e2, -128.0 * eps, tnorm);
    let mut owners = Vec::with_capacity(n);
    let mut block_start = 0usize;
    for &block_end in &isplit {
        let block_n = block_end - block_start + 1;
        let mut block_values = d[block_start..=block_end].to_vec();
        if block_n > 1 {
            let mut block_offdiagonal = split_e[block_start..block_end].to_vec();
            dsterf(&mut block_values, &mut block_offdiagonal)?;
        }
        for (local_index, value) in block_values.into_iter().enumerate() {
            owners.push((value, block_start, block_end, local_index));
        }
        block_start = block_end + 1;
    }
    owners.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.3.cmp(&right.3))
    });
    if owners.len() != n {
        return Err(Error::Numerical(format!(
            "DSTEMR selected-vector block ownership produced {} eigenvalues, expected {n}",
            owners.len()
        )));
    }

    scratch.isuppz.clear();
    scratch.isuppz.reserve(2 * vector_count);
    let mut vector_stats = VectorStats::default();
    for output_col in 0..vector_count {
        let eigen_col = first_vector + output_col;
        let (_, block_start, block_end, local_index) = owners[eigen_col];
        let cluster_start = cluster_start_column_in_range(
            eigenvalues,
            eigen_col,
            output_col,
            first_vector,
            tnorm,
            eps,
        );
        write_block_vector(
            d,
            &split_e,
            block_start,
            block_end,
            eigenvalues[eigen_col],
            Some(local_index),
            output_col,
            cluster_start,
            safmin,
            eps,
            tnorm,
            z,
            &mut scratch.isuppz,
            &mut scratch.vector_representation,
            &mut scratch.vector_work,
            &mut scratch.dlar1v_work,
            &mut vector_stats,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn dstemr(
    jobz: char,
    range: char,
    d: &mut [Real],
    e: &mut [Real],
    vl: Real,
    vu: Real,
    il: usize,
    iu: usize,
    tryrac: bool,
) -> Result<DstemrResult> {
    let eigen_range = match range.to_ascii_uppercase() {
        'A' => EigenRange::All,
        'I' => EigenRange::Index { il, iu },
        'V' => EigenRange::Value { vl, vu },
        _ => return Err(xerbla("DSTEMR", -2)),
    };
    let mut scratch = DstemrScratch::new();
    dstemr_with_range(jobz, eigen_range, d, e, tryrac, &mut scratch, usize::MAX)
}

pub(crate) fn dstemr_with_range(
    jobz: char,
    range: EigenRange,
    d: &mut [Real],
    e: &mut [Real],
    tryrac: bool,
    scratch: &mut DstemrScratch,
    value_count_limit: usize,
) -> Result<DstemrResult> {
    let n = d.len();
    let wantz = lsame(jobz, 'V');
    if !wantz && !lsame(jobz, 'N') {
        return Err(xerbla("DSTEMR", -1));
    }
    validate_range(range, n)?;
    if e.len() < n.saturating_sub(1) {
        return Err(Error::InvalidInput(format!(
            "DSTEMR: E length {} is less than required {}",
            e.len(),
            n.saturating_sub(1)
        )));
    }

    if n == 0 {
        return Ok(DstemrResult {
            m: 0,
            w: Vec::new(),
            z: Array2::zeros((0, 0)),
            isuppz: Vec::new(),
        });
    }
    if n == 1 {
        let mut z = Array2::zeros((1, if wantz { 1 } else { 0 }));
        let mut isuppz = Vec::new();
        if wantz {
            z[[0, 0]] = ONE;
            isuppz.extend([0, 0]);
        }
        let result = DstemrResult {
            m: 1,
            w: vec![d[0]],
            z,
            isuppz,
        };
        return filter_precomputed_result(result, range, value_count_limit);
    }
    if n == 2 {
        let result = two_by_two(jobz, d, e)?;
        return filter_precomputed_result(result, range, value_count_limit);
    }

    let safmin = dlamch_sfmin();
    let eps = dlamch_eps();
    let smlnum = safmin / eps;
    let bignum = ONE / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(ONE / safmin.sqrt().sqrt());

    let mut scale = ONE;
    let mut tnorm = dlanst(NormType::Max, d, &e[..n - 1]);
    if tnorm > ZERO && tnorm < rmin {
        scale = rmin / tnorm;
    } else if tnorm > rmax {
        scale = rmax / tnorm;
    }
    if scale != ONE {
        for value in d.iter_mut() {
            *value *= scale;
        }
        for value in &mut e[..n - 1] {
            *value *= scale;
        }
        tnorm *= scale;
    }

    let thresh = if tryrac { eps } else { -eps };
    scratch.e2.resize(n, ZERO);
    scratch.e2.fill(ZERO);
    for i in 0..n - 1 {
        scratch.e2[i] = e[i] * e[i];
    }
    let isplit = split_points(d, e, &mut scratch.e2, thresh, tnorm);

    if let EigenRange::Index { il, iu } = range {
        return stemr_index_range(
            jobz, d, e, &isplit, il, iu, safmin, eps, tnorm, scale, scratch,
        );
    }
    if let EigenRange::Value { vl, vu } = range {
        return stemr_value_range(
            jobz,
            d,
            e,
            &isplit,
            vl * scale,
            vu * scale,
            safmin,
            eps,
            tnorm,
            scale,
            scratch,
            value_count_limit,
        );
    }

    let mut entries = Vec::<EigenEntry>::with_capacity(n);
    let mut global_vectors = if wantz {
        Array2::<Real>::zeros((n, n))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut isuppz = if wantz {
        Vec::<usize>::with_capacity(2 * n)
    } else {
        Vec::new()
    };

    let mut block_start = 0usize;
    let mut output_col = 0usize;
    for &block_end in &isplit {
        let block_n = block_end - block_start + 1;
        match block_n {
            1 => {
                let lambda = d[block_start];
                if wantz {
                    global_vectors[[block_start, output_col]] = ONE;
                    isuppz.extend([block_start, block_start]);
                }
                entries.push(EigenEntry {
                    value: lambda,
                    column: output_col,
                });
                output_col += 1;
            }
            2 => {
                let result = dlaev2(d[block_start], e[block_start], d[block_start + 1]);
                let mut pairs = [
                    (result.rt2, [-result.sn1, result.cs1]),
                    (result.rt1, [result.cs1, result.sn1]),
                ];
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (lambda, vector) in pairs {
                    if wantz {
                        global_vectors[[block_start, output_col]] = vector[0];
                        global_vectors[[block_start + 1, output_col]] = vector[1];
                        let support = vector_support(&vector);
                        isuppz.extend([block_start + support[0], block_start + support[1]]);
                    }
                    entries.push(EigenEntry {
                        value: lambda,
                        column: output_col,
                    });
                    output_col += 1;
                }
            }
            _ => {
                let block_d = &d[block_start..=block_end];
                let block_e = &e[block_start..block_end];
                let block_e2 = &scratch.e2[block_start..block_end];
                let block_values = bisect_all_eigenvalues(block_d, block_e, block_e2, safmin)?;
                let pivmin = pivmin_for(block_e, safmin);
                for (local_j, &lambda) in block_values.iter().enumerate() {
                    if wantz {
                        let cluster_start_col =
                            cluster_start_column(&block_values, local_j, output_col, tnorm, eps);
                        let representation = ldlt_representation(block_d, block_e, lambda, pivmin);
                        let mut local_vector = match robust_vector_from_representation(
                            &representation,
                            ZERO,
                            pivmin,
                            MINRGP * eps * tnorm.max(ONE),
                        ) {
                            Ok(vector) => vector,
                            Err(err) => {
                                if let Some(completion) = clustered_inverse_iteration_vector(
                                    block_d,
                                    block_e,
                                    lambda,
                                    &global_vectors,
                                    block_start,
                                    cluster_start_col,
                                    output_col,
                                    pivmin,
                                    tnorm.max(ONE),
                                ) {
                                    completion
                                } else {
                                    return Err(err);
                                }
                            }
                        };
                        orthogonalize_against_previous(
                            &mut local_vector,
                            &global_vectors,
                            block_start,
                            cluster_start_col,
                            output_col,
                        );
                        let post_orth_norm = vector_norm(&local_vector);
                        if post_orth_norm <= 128.0 * eps || !post_orth_norm.is_finite() {
                            if let Some(completion) = clustered_inverse_iteration_vector(
                                block_d,
                                block_e,
                                lambda,
                                &global_vectors,
                                block_start,
                                cluster_start_col,
                                output_col,
                                pivmin,
                                tnorm.max(ONE),
                            ) {
                                local_vector = completion;
                            }
                        }
                        normalize(
                            &mut local_vector,
                            NormalizeContext {
                                block_start,
                                block_n,
                                local_j,
                                output_col,
                                lambda,
                            },
                        )?;
                        for (row, &value) in local_vector.iter().enumerate() {
                            global_vectors[[block_start + row, output_col]] = value;
                        }
                        let support = vector_support(&local_vector);
                        isuppz.extend([block_start + support[0], block_start + support[1]]);
                    }
                    entries.push(EigenEntry {
                        value: lambda,
                        column: output_col,
                    });
                    output_col += 1;
                }
            }
        }
        block_start = block_end + 1;
    }

    if scale != ONE {
        for entry in &mut entries {
            entry.value /= scale;
        }
    }

    entries.sort_by(|a, b| a.value.total_cmp(&b.value));
    let mut w = vec![ZERO; entries.len()];
    let mut z_sorted = if wantz {
        Array2::<Real>::zeros((n, entries.len()))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut support_sorted = if wantz {
        vec![0usize; 2 * entries.len()]
    } else {
        Vec::new()
    };

    for (sorted_col, entry) in entries.iter().enumerate() {
        w[sorted_col] = entry.value;
        if wantz {
            for row in 0..n {
                z_sorted[[row, sorted_col]] = global_vectors[[row, entry.column]];
            }
            support_sorted[2 * sorted_col] = isuppz[2 * entry.column];
            support_sorted[2 * sorted_col + 1] = isuppz[2 * entry.column + 1];
        }
    }

    filter_precomputed_result(
        DstemrResult {
            m: w.len(),
            w,
            z: z_sorted,
            isuppz: support_sorted,
        },
        range,
        value_count_limit,
    )
}

fn validate_range(range: EigenRange, n: usize) -> Result<()> {
    match range {
        EigenRange::All => Ok(()),
        EigenRange::Index { il, iu } => {
            if n == 0 {
                return Ok(());
            }
            if il == 0 || iu < il || iu > n {
                return Err(Error::InvalidInput(format!(
                    "DSTEMR: invalid index range IL={} IU={} for N={}",
                    il, iu, n
                )));
            }
            Ok(())
        }
        EigenRange::Value { vl, vu } => {
            if vl >= vu {
                return Err(Error::InvalidInput(format!(
                    "DSTEMR: invalid value range VL={} VU={}",
                    vl, vu
                )));
            }
            Ok(())
        }
    }
}

fn filter_precomputed_result(result: DstemrResult, range: EigenRange, value_count_limit: usize) -> Result<DstemrResult> {
    match range {
        EigenRange::All => Ok(result),
        EigenRange::Index { il, iu } => filter_index_range(result, il, iu),
        EigenRange::Value { vl, vu } => filter_value_range(result, vl, vu, value_count_limit),
    }
}

fn filter_index_range(result: DstemrResult, il: usize, iu: usize) -> Result<DstemrResult> {
    if il == 0 || iu < il || iu > result.w.len() {
        return Err(Error::InvalidInput(format!(
            "DSTEMR: invalid index range IL={} IU={} for M={}",
            il,
            iu,
            result.w.len()
        )));
    }
    let start = il - 1;
    let m = iu - start;
    let wantz = result.z.ncols() != 0;
    let n = result.z.nrows();
    let mut z = if wantz {
        Array2::<Real>::zeros((n, m))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut isuppz = if wantz {
        Vec::with_capacity(2 * m)
    } else {
        Vec::new()
    };
    if wantz {
        for col in 0..m {
            for row in 0..n {
                z[[row, col]] = result.z[[row, start + col]];
            }
            isuppz.push(result.isuppz[2 * (start + col)]);
            isuppz.push(result.isuppz[2 * (start + col) + 1]);
        }
    }
    Ok(DstemrResult {
        m,
        w: result.w[start..=iu - 1].to_vec(),
        z,
        isuppz,
    })
}

fn filter_value_range(result: DstemrResult, vl: Real, vu: Real, value_count_limit: usize) -> Result<DstemrResult> {
    let selected = result
        .w
        .iter()
        .enumerate()
        .filter_map(|(idx, &value)| (value > vl && value <= vu).then_some(idx))
        .take(value_count_limit)
        .collect::<Vec<_>>();
    let wantz = result.z.ncols() != 0;
    let n = result.z.nrows();
    let m = selected.len();
    let mut w = Vec::with_capacity(m);
    let mut z = if wantz {
        Array2::<Real>::zeros((n, m))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut isuppz = if wantz {
        Vec::with_capacity(2 * m)
    } else {
        Vec::new()
    };
    for (out_col, &src_col) in selected.iter().enumerate() {
        w.push(result.w[src_col]);
        if wantz {
            for row in 0..n {
                z[[row, out_col]] = result.z[[row, src_col]];
            }
            isuppz.push(result.isuppz[2 * src_col]);
            isuppz.push(result.isuppz[2 * src_col + 1]);
        }
    }
    Ok(DstemrResult { m, w, z, isuppz })
}

#[allow(clippy::too_many_arguments)]
fn stemr_index_range(
    jobz: char,
    d: &[Real],
    e: &[Real],
    isplit: &[usize],
    il: usize,
    iu: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    scale: Real,
    scratch: &mut DstemrScratch,
) -> Result<DstemrResult> {
    let n = d.len();
    let wantz = lsame(jobz, 'V');
    let debug_timing = diagnostic_env_var_os!("TB_DEBUG_DSTEMR_TIMING").is_some();
    let range_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let rtol = if wantz {
        (eps.sqrt() * 5.0e-8).max(4.0 * eps)
    } else {
        4.0 * eps
    };
    let (expanded_il, _expanded_iu) =
        dlarre_index_range(d, e, isplit, il, iu, safmin, eps, tnorm, rtol, scratch)?;
    let dlarre_ms = range_started
        .as_ref()
        .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
        .unwrap_or(ZERO);
    let expanded_m = scratch.dlarre_entries.len();

    let vector_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut orthogonalized_columns = 0usize;
    let mut vector_stats = VectorStats::default();
    if wantz {
        ensure_matrix(&mut scratch.global_vectors, n, expanded_m);
        scratch.global_vectors.fill(ZERO);
        scratch.isuppz.clear();
        scratch.isuppz.reserve(2 * expanded_m);
        let use_root_rrr = std::env::var_os("TB_DSTEMR_DISABLE_ROOT_RRR").is_none();
        let mut active_block = None;
        for output_col in 0..expanded_m {
            let entry = scratch.dlarre_entries[output_col];
            let cluster_start_col =
                cluster_start_column(&scratch.range_values, output_col, output_col, tnorm, eps);
            orthogonalized_columns += output_col.saturating_sub(cluster_start_col);
            if use_root_rrr && active_block != Some(entry.block_id) {
                let block_d = &d[entry.block_start..=entry.block_end];
                let block_e = &e[entry.block_start..entry.block_end];
                ldlt_representation_into(
                    block_d,
                    block_e,
                    entry.sigma,
                    entry.pivmin,
                    &mut scratch.vector_representation,
                );
                active_block = Some(entry.block_id);
            }
            write_dlarrv_style_vector(
                d,
                e,
                entry,
                output_col,
                cluster_start_col,
                safmin,
                eps,
                tnorm,
                use_root_rrr,
                &mut scratch.global_vectors,
                &mut scratch.isuppz,
                &scratch.vector_representation,
                &mut scratch.fallback_representation,
                &mut scratch.vector_work,
                &mut scratch.dlar1v_work,
                &mut vector_stats,
            )?;
        }
    } else {
        scratch.global_vectors = Array2::zeros((n, 0));
        scratch.isuppz.clear();
    }
    let vector_ms = vector_started
        .as_ref()
        .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
        .unwrap_or(ZERO);

    let output_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let requested_m = iu - il + 1;
    let offset = il - expanded_il;
    let mut w = vec![ZERO; requested_m];
    for (col, value) in w.iter_mut().enumerate() {
        *value = scratch.range_values[offset + col];
        if scale != ONE {
            *value /= scale;
        }
    }

    let mut z = if wantz {
        Array2::<Real>::zeros((n, requested_m))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut isuppz = if wantz {
        Vec::with_capacity(2 * requested_m)
    } else {
        Vec::new()
    };
    if wantz {
        for col in 0..requested_m {
            let src_col = offset + col;
            for row in 0..n {
                z[[row, col]] = scratch.global_vectors[[row, src_col]];
            }
            isuppz.push(scratch.isuppz[2 * src_col]);
            isuppz.push(scratch.isuppz[2 * src_col + 1]);
        }
    }
    if debug_timing {
        let output_ms = output_started
            .as_ref()
            .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
            .unwrap_or(ZERO);
        eprintln!(
            "DBG_DSTEMR_TIMING n={} requested_m={} expanded_m={} dlarre_ms={:.3} vector_ms={:.3} output_ms={:.3} orth_cols={} root_fp={} block_vec={} inv_calls={} inv_success={}",
            n,
            requested_m,
            expanded_m,
            dlarre_ms,
            vector_ms,
            output_ms,
            orthogonalized_columns,
            vector_stats.root_fp_calls,
            vector_stats.block_vector_calls,
            vector_stats.inverse_completion_calls,
            vector_stats.inverse_completion_successes
        );
    }

    Ok(DstemrResult {
        m: requested_m,
        w,
        z,
        isuppz,
    })
}

#[allow(clippy::too_many_arguments)]
fn stemr_value_range(
    jobz: char,
    d: &[Real],
    e: &[Real],
    isplit: &[usize],
    vl: Real,
    vu: Real,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    scale: Real,
    scratch: &mut DstemrScratch,
    value_count_limit: usize,
) -> Result<DstemrResult> {
    let n = d.len();
    let wantz = lsame(jobz, 'V');
    let debug_timing = diagnostic_env_var_os!("TB_DEBUG_DSTEMR_TIMING").is_some();
    let range_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let rtol = if wantz {
        (eps.sqrt() * 5.0e-8).max(4.0 * eps)
    } else {
        4.0 * eps
    };
    dlarre_value_range(d, e, isplit, vl, vu, safmin, eps, tnorm, rtol, scratch)?;
    let dlarre_ms = range_started
        .as_ref()
        .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
        .unwrap_or(ZERO);
    // Preserve value-window bisection and block/cluster metadata. Only the
    // requested prefix needs vectors; later vectors cannot alter that prefix.
    let selected_m = scratch.dlarre_entries.len().min(value_count_limit);

    let vector_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut orthogonalized_columns = 0usize;
    let mut vector_stats = VectorStats::default();
    if wantz {
        ensure_matrix(&mut scratch.global_vectors, n, selected_m);
        scratch.global_vectors.fill(ZERO);
        scratch.isuppz.clear();
        scratch.isuppz.reserve(2 * selected_m);
        let use_root_rrr = std::env::var_os("TB_DSTEMR_DISABLE_ROOT_RRR").is_none();
        let mut active_block = None;
        for output_col in 0..selected_m {
            let entry = scratch.dlarre_entries[output_col];
            let cluster_start_col =
                cluster_start_column(&scratch.range_values, output_col, output_col, tnorm, eps);
            orthogonalized_columns += output_col.saturating_sub(cluster_start_col);
            if use_root_rrr && active_block != Some(entry.block_id) {
                let block_d = &d[entry.block_start..=entry.block_end];
                let block_e = &e[entry.block_start..entry.block_end];
                ldlt_representation_into(
                    block_d,
                    block_e,
                    entry.sigma,
                    entry.pivmin,
                    &mut scratch.vector_representation,
                );
                active_block = Some(entry.block_id);
            }
            write_dlarrv_style_vector(
                d,
                e,
                entry,
                output_col,
                cluster_start_col,
                safmin,
                eps,
                tnorm,
                use_root_rrr,
                &mut scratch.global_vectors,
                &mut scratch.isuppz,
                &scratch.vector_representation,
                &mut scratch.fallback_representation,
                &mut scratch.vector_work,
                &mut scratch.dlar1v_work,
                &mut vector_stats,
            )?;
        }
    } else {
        scratch.global_vectors = Array2::zeros((n, 0));
        scratch.isuppz.clear();
    }
    let vector_ms = vector_started
        .as_ref()
        .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
        .unwrap_or(ZERO);

    let output_started = if debug_timing {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut w = vec![ZERO; selected_m];
    for (col, value) in w.iter_mut().enumerate() {
        *value = scratch.range_values[col];
        if scale != ONE {
            *value /= scale;
        }
    }

    let mut z = if wantz {
        Array2::<Real>::zeros((n, selected_m))
    } else {
        Array2::<Real>::zeros((n, 0))
    };
    let mut isuppz = if wantz {
        Vec::with_capacity(2 * selected_m)
    } else {
        Vec::new()
    };
    if wantz {
        for col in 0..selected_m {
            for row in 0..n {
                z[[row, col]] = scratch.global_vectors[[row, col]];
            }
            isuppz.push(scratch.isuppz[2 * col]);
            isuppz.push(scratch.isuppz[2 * col + 1]);
        }
    }
    if debug_timing {
        let output_ms = output_started
            .as_ref()
            .map(|started| 1.0e3 * started.elapsed().as_secs_f64())
            .unwrap_or(ZERO);
        eprintln!(
            "DBG_DSTEMR_TIMING n={} value_m={} dlarre_ms={:.3} vector_ms={:.3} output_ms={:.3} orth_cols={} root_fp={} block_vec={} inv_calls={} inv_success={}",
            n,
            selected_m,
            dlarre_ms,
            vector_ms,
            output_ms,
            orthogonalized_columns,
            vector_stats.root_fp_calls,
            vector_stats.block_vector_calls,
            vector_stats.inverse_completion_calls,
            vector_stats.inverse_completion_successes
        );
    }

    Ok(DstemrResult {
        m: selected_m,
        w,
        z,
        isuppz,
    })
}

#[allow(clippy::too_many_arguments)]
fn dlarre_value_range(
    d: &[Real],
    e: &[Real],
    isplit: &[usize],
    vl: Real,
    vu: Real,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    rtol: Real,
    scratch: &mut DstemrScratch,
) -> Result<()> {
    let n = d.len();
    scratch.range_values.clear();
    scratch.dlarre_entries.clear();
    scratch.dlarre_entries.reserve(n);

    let mut block_start = 0usize;
    for (block_id, &block_end) in isplit.iter().enumerate() {
        let block_n = block_end - block_start + 1;
        match block_n {
            1 => {
                let value = d[block_start];
                if value > vl && value <= vu {
                    scratch.range_values.push(value);
                    scratch.dlarre_entries.push(DlarreEntry {
                        block_id,
                        block_start,
                        block_end,
                        local_index: 1,
                        value,
                        werr: ZERO,
                        wgap: ZERO,
                        sigma: ZERO,
                        pivmin: safmin,
                    });
                }
            }
            2 => {
                let (rt1, rt2) = dlae2(d[block_start], e[block_start], d[block_start + 1]);
                let mut values = [(rt1, 1usize), (rt2, 2usize)];
                values.sort_by(|left, right| left.0.total_cmp(&right.0));
                for (local_pos, (value, _)) in values.iter().enumerate() {
                    if *value > vl && *value <= vu {
                        scratch.range_values.push(*value);
                        scratch.dlarre_entries.push(DlarreEntry {
                            block_id,
                            block_start,
                            block_end,
                            local_index: local_pos + 1,
                            value: *value,
                            werr: ZERO,
                            wgap: ZERO,
                            sigma: ZERO,
                            pivmin: pivmin_for(&e[block_start..block_end], safmin),
                        });
                    }
                }
            }
            _ => {
                let block_d = &d[block_start..=block_end];
                let block_e = &e[block_start..block_end];
                let block_e2 = &scratch.e2[block_start..block_end];
                let pivmin = pivmin_for_squares(block_e2, safmin);
                let left_count = sturm_count_less_equal_squares(block_d, block_e2, vl, pivmin);
                let right_count = sturm_count_less_equal_squares(block_d, block_e2, vu, pivmin);
                if right_count > left_count {
                    bisect_index_range_with_tolerance(
                        block_d,
                        block_e,
                        block_e2,
                        safmin,
                        left_count + 1,
                        right_count,
                        rtol,
                        &mut scratch.probe_values,
                        &mut scratch.bisection_selected,
                        &mut scratch.bisection_stack,
                    )?;
                    for local_pos in 0..scratch.probe_values.len() {
                        let value = scratch.probe_values[local_pos];
                        scratch.range_values.push(value);
                        scratch.dlarre_entries.push(DlarreEntry {
                            block_id,
                            block_start,
                            block_end,
                            local_index: left_count + local_pos + 1,
                            value,
                            werr: ZERO,
                            wgap: ZERO,
                            sigma: ZERO,
                            pivmin,
                        });
                    }
                }
            }
        }
        block_start = block_end + 1;
    }

    scratch
        .dlarre_entries
        .sort_by(|left, right| left.value.total_cmp(&right.value));
    scratch.range_values.clear();
    scratch
        .range_values
        .extend(scratch.dlarre_entries.iter().map(|entry| entry.value));

    assign_dlarre_block_metadata(
        d,
        e,
        &scratch.e2[..n.saturating_sub(1)],
        isplit,
        eps,
        safmin,
        tnorm,
        &mut scratch.dlarre_entries,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn expand_index_cluster_values(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    il: usize,
    iu: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    rtol: Real,
    probe_values: &mut Vec<Real>,
    range_values: &mut Vec<Real>,
    selected: &mut Vec<Option<Real>>,
    stack: &mut Vec<BisectionInterval>,
) -> Result<(usize, usize)> {
    let n = d.len();
    let mut expanded_il = il;
    let mut expanded_iu = iu;
    loop {
        let probe_il = expanded_il.saturating_sub(1).max(1);
        let probe_iu = (expanded_iu + 1).min(n);
        bisect_index_range_with_tolerance(
            d,
            &e[..n.saturating_sub(1)],
            &e2[..n.saturating_sub(1)],
            safmin,
            probe_il,
            probe_iu,
            rtol,
            probe_values,
            selected,
            stack,
        )?;
        let base = expanded_il - probe_il;
        let requested_last = base + (expanded_iu - expanded_il);
        let mut changed = false;
        if probe_il < expanded_il {
            let lower = probe_values[base - 1];
            let first = probe_values[base];
            if same_boundary_cluster(lower, first, eps, tnorm) {
                expanded_il = probe_il;
                changed = true;
            }
        }
        if probe_iu > expanded_iu {
            let last = probe_values[requested_last];
            let upper = probe_values[requested_last + 1];
            if same_boundary_cluster(last, upper, eps, tnorm) {
                expanded_iu = probe_iu;
                changed = true;
            }
        }
        if !changed {
            range_values.clear();
            range_values
                .extend_from_slice(&probe_values[base..base + (expanded_iu - expanded_il + 1)]);
            return Ok((expanded_il, expanded_iu));
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DlarreEntry {
    block_id: usize,
    block_start: usize,
    block_end: usize,
    local_index: usize,
    value: Real,
    werr: Real,
    wgap: Real,
    sigma: Real,
    pivmin: Real,
}

#[allow(clippy::too_many_arguments)]
fn dlarre_index_range(
    d: &[Real],
    e: &[Real],
    isplit: &[usize],
    il: usize,
    iu: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    rtol: Real,
    scratch: &mut DstemrScratch,
) -> Result<(usize, usize)> {
    let n = d.len();
    let (expanded_il, expanded_iu) = expand_index_cluster_values(
        d,
        e,
        &scratch.e2[..n.saturating_sub(1)],
        il,
        iu,
        safmin,
        eps,
        tnorm,
        rtol,
        &mut scratch.probe_values,
        &mut scratch.range_values,
        &mut scratch.bisection_selected,
        &mut scratch.bisection_stack,
    )?;

    scratch.dlarre_entries.clear();
    scratch.dlarre_entries.reserve(scratch.range_values.len());

    for (col, &value) in scratch.range_values.iter().enumerate() {
        let rank = expanded_il + col;
        let (block_id, block_start, block_end) = locate_block_for_rank_with_id(
            d,
            e,
            &scratch.e2[..n.saturating_sub(1)],
            isplit,
            value,
            rank,
            safmin,
            eps,
            tnorm,
        );
        let block_d = &d[block_start..=block_end];
        let block_e2 = &scratch.e2[block_start..block_end];
        let pivmin = pivmin_for_squares(block_e2, safmin);
        let local_index = if isplit.len() == 1 {
            rank
        } else {
            let probe = value + 128.0 * eps * value.abs().max(tnorm).max(ONE);
            sturm_count_less_equal_squares(block_d, block_e2, probe, pivmin)
                .max(1)
                .min(block_d.len())
        };
        scratch.dlarre_entries.push(DlarreEntry {
            block_id,
            block_start,
            block_end,
            local_index,
            value,
            werr: ZERO,
            wgap: ZERO,
            sigma: ZERO,
            pivmin,
        });
    }

    assign_dlarre_block_metadata(
        d,
        e,
        &scratch.e2[..n.saturating_sub(1)],
        isplit,
        eps,
        safmin,
        tnorm,
        &mut scratch.dlarre_entries,
    );
    Ok((expanded_il, expanded_iu))
}

fn assign_dlarre_block_metadata(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    isplit: &[usize],
    eps: Real,
    safmin: Real,
    tnorm: Real,
    entries: &mut [DlarreEntry],
) {
    if entries.is_empty() {
        return;
    }
    let mut block_start = 0usize;
    for (block_id, &block_end) in isplit.iter().enumerate() {
        let mut selected = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| (entry.block_id == block_id).then_some(idx))
            .collect::<Vec<_>>();
        if selected.is_empty() {
            block_start = block_end + 1;
            continue;
        }
        selected.sort_by_key(|&idx| entries[idx].local_index);

        let block_d = &d[block_start..=block_end];
        let block_e = &e[block_start..block_end];
        let block_e2 = &e2[block_start..block_end];
        let pivmin = pivmin_for_squares(block_e2, safmin);
        let first_local = entries[*selected.first().unwrap()].local_index;
        let last_local = entries[*selected.last().unwrap()].local_index;
        let first_value = entries[*selected.first().unwrap()].value;
        let last_value = entries[*selected.last().unwrap()].value;
        let avgap = if selected.len() > 1 {
            (last_value - first_value).abs() / (selected.len() - 1) as Real
        } else {
            ZERO
        };
        let first_right_gap = if selected.len() > 1 {
            let right = entries[selected[1]].value;
            (right - first_value).abs()
        } else {
            eps * first_value.abs().max(tnorm).max(ONE)
        };
        let last_left_gap = if selected.len() > 1 {
            let left = entries[selected[selected.len() - 2]].value;
            (last_value - left).abs()
        } else {
            eps * last_value.abs().max(tnorm).max(ONE)
        };
        let sigma = choose_dlarre_base_shift(
            block_d,
            block_e,
            block_e2,
            first_local,
            last_local,
            first_value,
            last_value,
            first_right_gap,
            last_left_gap,
            avgap,
            eps,
            pivmin,
            tnorm,
        );

        for (pos, &entry_idx) in selected.iter().enumerate() {
            let value = entries[entry_idx].value;
            let rel_value = value - sigma;
            let werr = 8.0 * eps * rel_value.abs().max(ONE) + 4.0 * safmin;
            let left_gap = if pos == 0 {
                eps * value.abs().max(tnorm).max(ONE)
            } else {
                let left = entries[selected[pos - 1]].value;
                (value - left).abs()
            };
            let right_gap = if pos + 1 == selected.len() {
                eps * value.abs().max(tnorm).max(ONE)
            } else {
                let right = entries[selected[pos + 1]].value;
                (right - value).abs()
            };
            entries[entry_idx].werr = werr;
            entries[entry_idx].wgap = left_gap.min(right_gap).max(ZERO);
            entries[entry_idx].sigma = sigma;
            entries[entry_idx].pivmin = pivmin;
        }
        block_start = block_end + 1;
    }
}

fn choose_dlarre_base_shift(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    first_local: usize,
    last_local: usize,
    first_value: Real,
    last_value: Real,
    first_right_gap: Real,
    last_left_gap: Real,
    avgap: Real,
    eps: Real,
    pivmin: Real,
    tnorm: Real,
) -> Real {
    let (gl, gu) = gershgorin_bounds(d, e);
    let spdiam = (gu - gl).abs().max(tnorm).max(ONE);
    let block_n = d.len();

    let (sgndef, mut sigma) = if first_local == last_local {
        (ONE, gl)
    } else {
        let pad = 100.0 * eps * first_value.abs().max(last_value.abs()).max(ONE);
        let isleft = (first_value - pad).max(gl);
        let isright = (last_value + pad).min(gu);
        let width = (isright - isleft).abs().max(eps * spdiam);
        let s1 = isleft + 0.25 * width;
        let s2 = isright - 0.25 * width;
        let cnt1 = sturm_count_less_equal_squares(d, e2, s1, pivmin);
        let cnt2 = sturm_count_less_equal_squares(d, e2, s2, pivmin);
        if cnt1.saturating_sub(first_local) >= last_local.saturating_sub(cnt2) {
            (ONE, isleft)
        } else {
            (-ONE, isright)
        }
    };

    let edge_gap = if sgndef == ONE {
        first_right_gap
    } else {
        last_left_gap
    };
    let edge_value = if sgndef == ONE {
        first_value
    } else {
        last_value
    };
    let edge_werr = 8.0 * eps * (edge_value - sigma).abs().max(ONE) + 4.0 * pivmin;
    let mut tau = if first_local == last_local {
        edge_werr
    } else {
        0.5 * edge_gap.max(avgap).max(edge_werr)
    };
    tau = tau
        .max(8.0 * eps * spdiam * block_n as Real + 2.0 * pivmin)
        .max(2.0 * eps * sigma.abs().max(ONE));
    for attempt in 0..6 {
        if dlarre_representation_growth_is_ok(d, e, e2, sigma, pivmin, spdiam) {
            return sigma;
        }
        if attempt == 4 {
            sigma = if sgndef == ONE {
                gl - 2.0 * spdiam * eps * block_n as Real - 4.0 * pivmin
            } else {
                gu + 2.0 * spdiam * eps * block_n as Real + 4.0 * pivmin
            };
        } else {
            sigma -= sgndef * tau;
            tau *= 2.0;
        }
    }
    if sgndef == ONE {
        gl - tau
    } else {
        gu + tau
    }
}

fn dlarre_representation_growth_is_ok(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    sigma: Real,
    pivmin: Real,
    spdiam: Real,
) -> bool {
    let n = d.len();
    if n == 0 {
        return true;
    }
    let mut pivot = d[0] - sigma;
    let mut dmax = pivot.abs();
    if pivot.abs() < pivmin || !pivot.is_finite() {
        return false;
    }
    for i in 0..n - 1 {
        let l = e[i] / pivot;
        if !l.is_finite() {
            return false;
        }
        pivot = d[i + 1] - sigma - e2[i] / pivot;
        dmax = dmax.max(pivot.abs());
        if pivot.abs() < pivmin || !pivot.is_finite() {
            return false;
        }
    }
    dmax <= 64.0 * spdiam.max(ONE)
}

fn same_boundary_cluster(left: Real, right: Real, eps: Real, tnorm: Real) -> bool {
    let gap = (right - left).abs();
    let scale = left.abs().max(right.abs()).max(tnorm).max(ONE);
    gap <= 128.0 * eps * scale
}

#[allow(clippy::too_many_arguments)]
fn bisect_index_range_with_tolerance(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    safmin: Real,
    il: usize,
    iu: usize,
    rtol: Real,
    values: &mut Vec<Real>,
    selected: &mut Vec<Option<Real>>,
    stack: &mut Vec<BisectionInterval>,
) -> Result<()> {
    let n = d.len();
    if il == 0 || iu < il || iu > n {
        return Err(Error::InvalidInput(format!(
            "DSTEMR: invalid bisection index range IL={} IU={} for N={}",
            il, iu, n
        )));
    }
    if e2.len() < n.saturating_sub(1) {
        return Err(Error::InvalidInput(format!(
            "DSTEMR: E2 length {} is less than required {}",
            e2.len(),
            n.saturating_sub(1)
        )));
    }
    let (mut gl, mut gu) = gershgorin_bounds(d, e);
    values.clear();
    values.reserve(iu - il + 1);
    if gl == gu {
        values.resize(iu - il + 1, gl);
        return Ok(());
    }

    let radius = (gu - gl).abs().max(ONE);
    let eps = dlamch_eps();
    let pad = 8.0 * eps * radius + 4.0 * safmin;
    gl -= pad;
    gu += pad;

    let pivmin = pivmin_for_squares(e2, safmin);
    let left_count = sturm_count_less_equal_squares(d, e2, gl, pivmin);
    let right_count = sturm_count_less_equal_squares(d, e2, gu, pivmin);
    if left_count >= iu || right_count < il {
        return Err(Error::Numerical(
            "DSTEMR: selected bisection bounds do not bracket requested ranks".to_string(),
        ));
    }

    selected.clear();
    selected.resize(iu - il + 1, None);
    stack.clear();
    stack.push(BisectionInterval {
        left: gl,
        right: gu,
        left_count,
        right_count,
        depth: 0,
    });
    while let Some(interval) = stack.pop() {
        let rank_first = interval.left_count + 1;
        let rank_last = interval.right_count;
        let selected_first = il.max(rank_first);
        let selected_last = iu.min(rank_last);
        if selected_first > selected_last {
            continue;
        }

        let width = (interval.right - interval.left).abs();
        let scale = interval.left.abs().max(interval.right.abs()).max(ONE);
        let converged = width <= rtol.max(eps) * scale || interval.depth >= 512;
        if converged || interval.left == interval.right {
            let value = 0.5 * (interval.left + interval.right);
            for rank in selected_first..=selected_last {
                selected[rank - il] = Some(value);
            }
            continue;
        }

        let mid = 0.5 * (interval.left + interval.right);
        if mid == interval.left || mid == interval.right {
            let value = 0.5 * (interval.left + interval.right);
            for rank in selected_first..=selected_last {
                selected[rank - il] = Some(value);
            }
            continue;
        }

        let mid_count = sturm_count_less_equal_squares(d, e2, mid, pivmin);
        if mid_count < interval.right_count {
            stack.push(BisectionInterval {
                left: mid,
                right: interval.right,
                left_count: mid_count,
                right_count: interval.right_count,
                depth: interval.depth + 1,
            });
        }
        if interval.left_count < mid_count {
            stack.push(BisectionInterval {
                left: interval.left,
                right: mid,
                left_count: interval.left_count,
                right_count: mid_count,
                depth: interval.depth + 1,
            });
        }
    }

    for value in selected.iter() {
        values.push(value.ok_or_else(|| {
            Error::Numerical(
                "DSTEMR: selected bisection failed to resolve a requested rank".to_string(),
            )
        })?);
    }
    for pair in values.windows(2) {
        if pair[0] > pair[1] {
            return Err(Error::Numerical(
                "DSTEMR: selected bisection produced unordered eigenvalues".to_string(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_block_vector(
    d: &[Real],
    e: &[Real],
    block_start: usize,
    block_end: usize,
    lambda: Real,
    local_j_hint: Option<usize>,
    output_col: usize,
    cluster_start_col: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    global_vectors: &mut Array2<Real>,
    isuppz: &mut Vec<usize>,
    representation: &mut LdltRepresentation,
    vector_work: &mut Vec<Real>,
    dlar1v_work: &mut Vec<Real>,
    vector_stats: &mut VectorStats,
) -> Result<Real> {
    let block_n = block_end - block_start + 1;
    match block_n {
        1 => {
            global_vectors[[block_start, output_col]] = ONE;
            isuppz.extend([block_start, block_start]);
            Ok(d[block_start])
        }
        2 => {
            let result = dlaev2(d[block_start], e[block_start], d[block_start + 1]);
            let mut pairs = [
                (result.rt2, [-result.sn1, result.cs1]),
                (result.rt1, [result.cs1, result.sn1]),
            ];
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let pick = local_j_hint
                .map(|local_j| local_j.min(1))
                .unwrap_or_else(|| {
                    if (pairs[0].0 - lambda).abs() <= (pairs[1].0 - lambda).abs() {
                        0
                    } else {
                        1
                    }
                });
            let vector = pairs[pick].1;
            global_vectors[[block_start, output_col]] = vector[0];
            global_vectors[[block_start + 1, output_col]] = vector[1];
            let support = vector_support(&vector);
            isuppz.extend([block_start + support[0], block_start + support[1]]);
            Ok(pairs[pick].0)
        }
        _ => {
            let block_d = &d[block_start..=block_end];
            let block_e = &e[block_start..block_end];
            let pivmin = pivmin_for(block_e, safmin);
            ldlt_representation_into(block_d, block_e, lambda, pivmin, representation);
            if let Err(err) = robust_vector_from_representation_with_work(
                representation,
                ZERO,
                pivmin,
                MINRGP * eps * tnorm.max(ONE),
                vector_work,
                dlar1v_work,
            ) {
                vector_stats.inverse_completion_calls += 1;
                if let Some(completion) = clustered_inverse_iteration_vector(
                    block_d,
                    block_e,
                    lambda,
                    global_vectors,
                    block_start,
                    cluster_start_col,
                    output_col,
                    pivmin,
                    tnorm.max(ONE),
                ) {
                    vector_stats.inverse_completion_successes += 1;
                    *vector_work = completion;
                } else {
                    return Err(err);
                }
            }
            orthogonalize_against_previous(
                vector_work,
                global_vectors,
                block_start,
                cluster_start_col,
                output_col,
            );
            let post_orth_norm = vector_norm(vector_work);
            if post_orth_norm <= 128.0 * eps || !post_orth_norm.is_finite() {
                vector_stats.inverse_completion_calls += 1;
                if let Some(completion) = clustered_inverse_iteration_vector(
                    block_d,
                    block_e,
                    lambda,
                    global_vectors,
                    block_start,
                    cluster_start_col,
                    output_col,
                    pivmin,
                    tnorm.max(ONE),
                ) {
                    vector_stats.inverse_completion_successes += 1;
                    *vector_work = completion;
                }
            }
            let local_j = local_j_hint.unwrap_or_else(|| {
                sturm_count_less_equal(block_d, block_e, lambda, pivmin)
                    .saturating_sub(1)
                    .min(block_n - 1)
            });
            normalize(
                vector_work,
                NormalizeContext {
                    block_start,
                    block_n,
                    local_j,
                    output_col,
                    lambda,
                },
            )?;
            let refined_lambda = tridiagonal_rayleigh_quotient(block_d, block_e, vector_work);
            for (row, &value) in vector_work.iter().enumerate() {
                global_vectors[[block_start + row, output_col]] = value;
            }
            let support = vector_support(vector_work);
            isuppz.extend([block_start + support[0], block_start + support[1]]);
            Ok(refined_lambda)
        }
    }
}

fn locate_block_for_rank_with_id(
    d: &[Real],
    e: &[Real],
    e2: &[Real],
    isplit: &[usize],
    lambda: Real,
    rank: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
) -> (usize, usize, usize) {
    if isplit.len() == 1 {
        return (0, 0, d.len().saturating_sub(1));
    }
    let tol = 128.0 * eps * lambda.abs().max(tnorm).max(ONE);
    let probe = lambda + tol;
    let mut block_start = 0usize;
    let mut cumulative = 0usize;
    for (block_id, &block_end) in isplit.iter().enumerate() {
        let block_n = block_end - block_start + 1;
        let count = match block_n {
            1 => usize::from(d[block_start] <= probe),
            2 => {
                let (rt1, rt2) = dlae2(d[block_start], e[block_start], d[block_start + 1]);
                usize::from(rt1 <= probe) + usize::from(rt2 <= probe)
            }
            _ => {
                let block_d = &d[block_start..=block_end];
                let block_e2 = &e2[block_start..block_end];
                sturm_count_less_equal_squares(
                    block_d,
                    block_e2,
                    probe,
                    pivmin_for_squares(block_e2, safmin),
                )
            }
        };
        cumulative += count;
        if rank <= cumulative {
            return (block_id, block_start, block_end);
        }
        block_start = block_end + 1;
    }
    let last = d.len().saturating_sub(1);
    (isplit.len().saturating_sub(1), last, last)
}

#[allow(clippy::too_many_arguments)]
fn write_dlarrv_style_vector(
    d: &[Real],
    e: &[Real],
    entry: DlarreEntry,
    output_col: usize,
    cluster_start_col: usize,
    safmin: Real,
    eps: Real,
    tnorm: Real,
    use_root_rrr: bool,
    global_vectors: &mut Array2<Real>,
    isuppz: &mut Vec<usize>,
    root_representation: &LdltRepresentation,
    fallback_representation: &mut LdltRepresentation,
    vector_work: &mut Vec<Real>,
    dlar1v_work: &mut Vec<Real>,
    vector_stats: &mut VectorStats,
) -> Result<Real> {
    let block_n = entry.block_end - entry.block_start + 1;
    match block_n {
        1 => {
            global_vectors[[entry.block_start, output_col]] = ONE;
            isuppz.extend([entry.block_start, entry.block_start]);
            Ok(d[entry.block_start])
        }
        2 => write_block_vector(
            d,
            e,
            entry.block_start,
            entry.block_end,
            entry.value,
            Some(entry.local_index.saturating_sub(1)),
            output_col,
            cluster_start_col,
            safmin,
            eps,
            tnorm,
            global_vectors,
            isuppz,
            fallback_representation,
            vector_work,
            dlar1v_work,
            vector_stats,
        ),
        _ => {
            if !use_root_rrr {
                vector_stats.block_vector_calls += 1;
                return write_block_vector(
                    d,
                    e,
                    entry.block_start,
                    entry.block_end,
                    entry.value,
                    Some(entry.local_index.saturating_sub(1)),
                    output_col,
                    cluster_start_col,
                    safmin,
                    eps,
                    tnorm,
                    global_vectors,
                    isuppz,
                    fallback_representation,
                    vector_work,
                    dlar1v_work,
                    vector_stats,
                );
            }
            let lambda = entry.value - entry.sigma;
            let is_boundary = entry.local_index == 1 || entry.local_index == block_n;
            let gaptol = if is_boundary {
                ZERO
            } else {
                entry.wgap.max(entry.werr) * eps
            };
            vector_stats.root_fp_calls += 1;
            fp_vector_from_representation_with_work(
                root_representation,
                lambda,
                entry.pivmin,
                gaptol,
                vector_work,
                dlar1v_work,
            )?;

            orthogonalize_against_previous(
                vector_work,
                global_vectors,
                entry.block_start,
                cluster_start_col,
                output_col,
            );
            let post_orth_norm = vector_norm(vector_work);
            if post_orth_norm <= 128.0 * eps || !post_orth_norm.is_finite() {
                let block_d = &d[entry.block_start..=entry.block_end];
                let block_e = &e[entry.block_start..entry.block_end];
                vector_stats.inverse_completion_calls += 1;
                if let Some(completion) = clustered_inverse_iteration_vector(
                    block_d,
                    block_e,
                    entry.value,
                    global_vectors,
                    entry.block_start,
                    cluster_start_col,
                    output_col,
                    entry.pivmin,
                    tnorm.max(ONE),
                ) {
                    vector_stats.inverse_completion_successes += 1;
                    *vector_work = completion;
                }
            }
            normalize(
                vector_work,
                NormalizeContext {
                    block_start: entry.block_start,
                    block_n,
                    local_j: entry.local_index.saturating_sub(1),
                    output_col,
                    lambda: entry.value,
                },
            )?;
            let block_d = &d[entry.block_start..=entry.block_end];
            let block_e = &e[entry.block_start..entry.block_end];
            let refined_lambda = tridiagonal_rayleigh_quotient(block_d, block_e, vector_work);
            for (row, &value) in vector_work.iter().enumerate() {
                global_vectors[[entry.block_start + row, output_col]] = value;
            }
            let support = vector_support(vector_work);
            isuppz.extend([
                entry.block_start + support[0],
                entry.block_start + support[1],
            ]);
            Ok(refined_lambda)
        }
    }
}

fn ensure_matrix(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.dim() != (rows, cols) {
        *matrix = Array2::zeros((rows, cols));
    }
}

fn two_by_two(jobz: char, d: &[Real], e: &[Real]) -> Result<DstemrResult> {
    let wantz = lsame(jobz, 'V');
    if !wantz {
        let (rt1, rt2) = dlae2(d[0], e[0], d[1]);
        let mut values = vec![rt1, rt2];
        values.sort_by(Real::total_cmp);
        return Ok(DstemrResult {
            m: 2,
            w: values,
            z: Array2::zeros((2, 0)),
            isuppz: Vec::new(),
        });
    }

    let result = dlaev2(d[0], e[0], d[1]);
    let mut pairs = [
        (result.rt2, [-result.sn1, result.cs1]),
        (result.rt1, [result.cs1, result.sn1]),
    ];
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut z = Array2::<Real>::zeros((2, 2));
    let mut isuppz = Vec::with_capacity(4);
    let mut w = Vec::with_capacity(2);
    for (col, (lambda, vector)) in pairs.iter().enumerate() {
        w.push(*lambda);
        z[[0, col]] = vector[0];
        z[[1, col]] = vector[1];
        let support = vector_support(vector);
        isuppz.extend([support[0], support[1]]);
    }

    Ok(DstemrResult { m: 2, w, z, isuppz })
}

fn split_points(
    d: &[Real],
    e: &mut [Real],
    e2: &mut [Real],
    spltol: Real,
    tnorm: Real,
) -> Vec<usize> {
    let n = d.len();
    let mut isplit = Vec::new();
    if n == 0 {
        return isplit;
    }
    if spltol < ZERO {
        let threshold = spltol.abs() * tnorm;
        for i in 0..n - 1 {
            if e[i].abs() <= threshold {
                e[i] = ZERO;
                e2[i] = ZERO;
                isplit.push(i);
            }
        }
    } else {
        for i in 0..n - 1 {
            let threshold = spltol * d[i].abs().sqrt() * d[i + 1].abs().sqrt();
            if e[i].abs() <= threshold {
                e[i] = ZERO;
                e2[i] = ZERO;
                isplit.push(i);
            }
        }
    }
    isplit.push(n - 1);
    isplit
}

fn bisect_all_eigenvalues(d: &[Real], e: &[Real], e2: &[Real], safmin: Real) -> Result<Vec<Real>> {
    let n = d.len();
    if e2.len() < n.saturating_sub(1) {
        return Err(Error::InvalidInput(format!(
            "DSTEMR: E2 length {} is less than required {}",
            e2.len(),
            n.saturating_sub(1)
        )));
    }
    let (mut gl, mut gu) = gershgorin_bounds(d, e);
    if gl == gu {
        return Ok(vec![gl; n]);
    }

    let radius = (gu - gl).abs().max(ONE);
    let eps = dlamch_eps();
    let pad = 8.0 * eps * radius + 4.0 * safmin;
    gl -= pad;
    gu += pad;

    let pivmin = pivmin_for_squares(e2, safmin);
    let mut values = vec![ZERO; n];
    for k in 1..=n {
        let mut left = gl;
        let mut right = gu;
        let mut iterations = 0usize;
        loop {
            iterations += 1;
            let mid = 0.5 * (left + right);
            if mid == left || mid == right {
                break;
            }
            let count = sturm_count_less_equal_squares(d, e2, mid, pivmin);
            if count < k {
                left = mid;
            } else {
                right = mid;
            }

            let width = (right - left).abs();
            let scale = left.abs().max(right.abs()).max(ONE);
            if width <= eps * scale || iterations >= 512 {
                break;
            }
        }
        values[k - 1] = 0.5 * (left + right);
    }

    for pair in values.windows(2) {
        if pair[0] > pair[1] {
            return Err(Error::Numerical(
                "DSTEMR: bisection produced unordered eigenvalues".to_string(),
            ));
        }
    }
    Ok(values)
}

fn gershgorin_bounds(d: &[Real], e: &[Real]) -> (Real, Real) {
    let n = d.len();
    let mut gl = d[0];
    let mut gu = d[0];
    let mut eold = ZERO;
    for i in 0..n {
        let enew = if i < n - 1 { e[i].abs() } else { ZERO };
        let radius = eold + enew;
        gl = gl.min(d[i] - radius);
        gu = gu.max(d[i] + radius);
        eold = enew;
    }
    (gl, gu)
}

fn tridiagonal_rayleigh_quotient(d: &[Real], e: &[Real], vector: &[Real]) -> Real {
    let n = d.len();
    let mut value = ZERO;
    for i in 0..n {
        value += d[i] * vector[i] * vector[i];
    }
    for i in 0..n.saturating_sub(1) {
        value += 2.0 * e[i] * vector[i] * vector[i + 1];
    }
    value
}

fn sturm_count_less_equal(d: &[Real], e: &[Real], x: Real, pivmin: Real) -> usize {
    let n = d.len();
    let mut count = 0usize;
    let mut pivot = d[0] - x;
    if pivot <= ZERO {
        count += 1;
    }
    pivot = guard_pivot(pivot, pivmin);
    for i in 1..n {
        pivot = (d[i] - x) - e[i - 1] * e[i - 1] / pivot;
        if pivot <= ZERO {
            count += 1;
        }
        pivot = guard_pivot(pivot, pivmin);
    }
    count
}

fn sturm_count_less_equal_squares(d: &[Real], e2: &[Real], x: Real, pivmin: Real) -> usize {
    let n = d.len();
    let mut count = 0usize;
    let mut pivot = d[0] - x;
    if pivot <= ZERO {
        count += 1;
    }
    pivot = guard_pivot(pivot, pivmin);
    for i in 1..n {
        pivot = (d[i] - x) - e2[i - 1] / pivot;
        if pivot <= ZERO {
            count += 1;
        }
        pivot = guard_pivot(pivot, pivmin);
    }
    count
}

fn guard_pivot(pivot: Real, pivmin: Real) -> Real {
    if pivot.abs() >= pivmin {
        pivot
    } else if pivot <= ZERO {
        -pivmin
    } else {
        pivmin
    }
}

fn pivmin_for(e: &[Real], safmin: Real) -> Real {
    let emax = e.iter().map(|value| value.abs()).fold(ZERO, Real::max);
    safmin * ONE.max(emax * emax)
}

fn pivmin_for_squares(e2: &[Real], safmin: Real) -> Real {
    let e2max = e2.iter().copied().fold(ZERO, Real::max);
    safmin * ONE.max(e2max)
}

struct BisectionInterval {
    left: Real,
    right: Real,
    left_count: usize,
    right_count: usize,
    depth: usize,
}

#[derive(Default)]
struct VectorStats {
    root_fp_calls: usize,
    block_vector_calls: usize,
    inverse_completion_calls: usize,
    inverse_completion_successes: usize,
}

#[derive(Debug, Clone)]
struct LdltRepresentation {
    d: Vec<Real>,
    l: Vec<Real>,
    ld: Vec<Real>,
    lld: Vec<Real>,
}

impl LdltRepresentation {
    fn new() -> Self {
        Self {
            d: Vec::new(),
            l: Vec::new(),
            ld: Vec::new(),
            lld: Vec::new(),
        }
    }
}

fn ldlt_representation(d: &[Real], e: &[Real], shift: Real, pivmin: Real) -> LdltRepresentation {
    let mut representation = LdltRepresentation::new();
    ldlt_representation_into(d, e, shift, pivmin, &mut representation);
    representation
}

fn ldlt_representation_into(
    d: &[Real],
    e: &[Real],
    shift: Real,
    pivmin: Real,
    representation: &mut LdltRepresentation,
) {
    let n = d.len();
    representation.d.resize(n, ZERO);
    representation.l.resize(n.saturating_sub(1), ZERO);
    representation.ld.resize(n.saturating_sub(1), ZERO);
    representation.lld.resize(n.saturating_sub(1), ZERO);

    representation.d[0] = guard_ldlt_pivot(d[0] - shift, pivmin);
    for i in 0..n - 1 {
        representation.l[i] = e[i] / representation.d[i];
        representation.ld[i] = e[i];
        representation.lld[i] = representation.l[i] * representation.ld[i];
        representation.d[i + 1] =
            guard_ldlt_pivot(d[i + 1] - shift - representation.lld[i], pivmin);
    }
}

fn guard_ldlt_pivot(value: Real, pivmin: Real) -> Real {
    if value.abs() >= pivmin {
        value
    } else if value < ZERO {
        -pivmin
    } else {
        pivmin
    }
}

fn robust_vector_from_representation(
    representation: &LdltRepresentation,
    lambda: Real,
    pivmin: Real,
    gaptol: Real,
) -> Result<Vec<Real>> {
    let mut z = Vec::new();
    let mut dlar1v_work = Vec::new();
    robust_vector_from_representation_with_work(
        representation,
        lambda,
        pivmin,
        gaptol,
        &mut z,
        &mut dlar1v_work,
    )?;
    Ok(z)
}

fn robust_vector_from_representation_with_work(
    representation: &LdltRepresentation,
    lambda: Real,
    pivmin: Real,
    gaptol: Real,
    z: &mut Vec<Real>,
    dlar1v_work: &mut Vec<Real>,
) -> Result<()> {
    let n = representation.d.len();
    z.resize(n, ZERO);
    let mut twist = None;
    let mut shifted_lambda = lambda;
    dlar1v_work.resize(4 * n, ZERO);
    for _ in 0..8 {
        let result = super::dlar1v::dlar1v_with_work(
            n,
            0,
            n - 1,
            shifted_lambda,
            &representation.d,
            &representation.l,
            &representation.ld,
            &representation.lld,
            pivmin,
            gaptol,
            z,
            false,
            twist,
            dlar1v_work,
        )?;
        debug_assert!(result.negcnt >= -1);
        debug_assert!(result.isuppz[0] <= result.isuppz[1]);
        debug_assert!(result.mingma.is_finite() || result.mingma.is_infinite());
        if !dlar1v_result_is_usable(&result, z) {
            return Err(Error::Numerical(
                "DSTEMR: DLAR1V produced a non-finite vector".to_string(),
            ));
        }
        for value in z.iter_mut() {
            *value *= result.nrminv;
        }
        if z.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numerical(
                "DSTEMR: DLAR1V normalization produced a non-finite vector".to_string(),
            ));
        }
        if result.resid <= 64.0 * dlamch_eps() || !result.rqcorr.is_finite() {
            return Ok(());
        }
        shifted_lambda += result.rqcorr;
        twist = Some(result.r);
    }

    if z.iter().all(|value| *value == ZERO || !value.is_finite()) {
        return Err(Error::Numerical(
            "DSTEMR: DLAR1V did not produce a finite vector".to_string(),
        ));
    }
    Ok(())
}

fn fp_vector_from_representation_with_work(
    representation: &LdltRepresentation,
    lambda: Real,
    pivmin: Real,
    gaptol: Real,
    z: &mut Vec<Real>,
    dlar1v_work: &mut Vec<Real>,
) -> Result<super::dlar1v::Dlar1vResult> {
    let n = representation.d.len();
    z.resize(n, ZERO);
    dlar1v_work.resize(4 * n, ZERO);
    let result = super::dlar1v::dlar1v_with_work(
        n,
        0,
        n - 1,
        lambda,
        &representation.d,
        &representation.l,
        &representation.ld,
        &representation.lld,
        pivmin,
        gaptol,
        z,
        false,
        None,
        dlar1v_work,
    )?;
    if !dlar1v_result_is_usable(&result, z) {
        return Err(Error::Numerical(
            "DSTEMR: DLAR1V produced a non-finite root-representation vector".to_string(),
        ));
    }
    for value in z.iter_mut() {
        *value *= result.nrminv;
    }
    if z.iter().any(|value| !value.is_finite()) {
        return Err(Error::Numerical(
            "DSTEMR: root-representation vector normalization produced a non-finite vector"
                .to_string(),
        ));
    }
    Ok(result)
}

fn dlar1v_result_is_usable(result: &super::dlar1v::Dlar1vResult, z: &[Real]) -> bool {
    result.ztz.is_finite()
        && result.ztz > ZERO
        && result.nrminv.is_finite()
        && result.nrminv > ZERO
        && result.resid.is_finite()
        && z.iter().all(|value| value.is_finite())
}

fn cluster_start_column(
    values: &[Real],
    local_j: usize,
    output_col: usize,
    tnorm: Real,
    eps: Real,
) -> usize {
    cluster_start_column_in_range(values, local_j, output_col, 0, tnorm, eps)
}

fn cluster_start_column_in_range(
    values: &[Real],
    local_j: usize,
    output_col: usize,
    first_value: usize,
    tnorm: Real,
    eps: Real,
) -> usize {
    let scale_floor = eps * tnorm.max(ONE);
    let lambda = values[local_j];
    let mut cluster_start = output_col;
    for prev in (first_value..local_j).rev() {
        let prev_lambda = values[prev];
        let gap = (lambda - prev_lambda).abs();
        let scale = lambda.abs().max(prev_lambda.abs()).max(scale_floor);
        if gap > MINRGP * scale {
            break;
        }
        cluster_start -= 1;
    }
    cluster_start
}

fn orthogonalize_against_previous(
    vector: &mut [Real],
    existing: &Array2<Real>,
    block_start: usize,
    first_col: usize,
    existing_cols: usize,
) {
    for col in first_col..existing_cols {
        let mut dot = ZERO;
        for (row, &value) in vector.iter().enumerate() {
            dot += value * existing[[block_start + row, col]];
        }
        if dot != ZERO {
            for (row, value) in vector.iter_mut().enumerate() {
                *value -= dot * existing[[block_start + row, col]];
            }
        }
    }
}

fn clustered_inverse_iteration_vector(
    d: &[Real],
    e: &[Real],
    lambda: Real,
    existing: &Array2<Real>,
    block_start: usize,
    first_col: usize,
    existing_cols: usize,
    pivmin: Real,
    tnorm: Real,
) -> Option<Vec<Real>> {
    let n = d.len();
    if n == 0 {
        return None;
    }

    let eps = dlamch_eps();
    let scale = tnorm.max(
        d.iter()
            .map(|value| value.abs())
            .chain(e.iter().map(|value| value.abs()))
            .fold(ONE, Real::max),
    );
    let shift_step = eps * scale.max(lambda.abs()).max(ONE);
    let accept_residual = 1.0e-12 * scale.max(lambda.abs()).max(ONE);
    let shifts = [
        ZERO,
        16.0 * shift_step,
        -16.0 * shift_step,
        256.0 * shift_step,
        -256.0 * shift_step,
        4096.0 * shift_step,
        -4096.0 * shift_step,
    ];

    let mut best_vector = None;
    let mut best_residual = Real::INFINITY;
    let start_seed = existing_cols.saturating_sub(first_col) % n;
    for seed_offset in 0..n {
        let seed = (start_seed + seed_offset) % n;
        let mut base = vec![ZERO; n];
        base[seed] = ONE;
        orthogonalize_against_previous(&mut base, existing, block_start, first_col, existing_cols);
        if !normalize_unit(&mut base, 128.0 * eps) {
            continue;
        }

        for &shift in &shifts {
            let shifted_lambda = lambda + shift;
            let mut candidate = base.clone();
            let mut usable = true;
            for _ in 0..8 {
                let mut next =
                    match solve_shifted_tridiagonal(d, e, shifted_lambda, &candidate, pivmin) {
                        Some(next) => next,
                        None => {
                            usable = false;
                            break;
                        }
                    };
                orthogonalize_against_previous(
                    &mut next,
                    existing,
                    block_start,
                    first_col,
                    existing_cols,
                );
                if !normalize_unit(&mut next, 128.0 * eps) {
                    usable = false;
                    break;
                }
                candidate = next;
            }
            if !usable {
                continue;
            }

            let residual = tridiagonal_residual_norm(d, e, lambda, &candidate);
            if residual.is_finite() && residual < best_residual {
                if residual <= accept_residual {
                    return Some(candidate);
                }
                best_residual = residual;
                best_vector = Some(candidate);
            }
        }
    }

    best_vector
}

fn solve_shifted_tridiagonal(
    d: &[Real],
    e: &[Real],
    shift: Real,
    rhs: &[Real],
    pivmin: Real,
) -> Option<Vec<Real>> {
    let n = d.len();
    if rhs.len() != n || (n > 1 && e.len() < n - 1) {
        return None;
    }
    if n == 0 {
        return Some(Vec::new());
    }

    let mut c = vec![ZERO; n.saturating_sub(1)];
    let mut y = vec![ZERO; n];
    let mut pivot = guard_pivot(d[0] - shift, pivmin);
    if !pivot.is_finite() {
        return None;
    }
    if n > 1 {
        c[0] = e[0] / pivot;
    }
    y[0] = rhs[0] / pivot;
    if !y[0].is_finite() || (n > 1 && !c[0].is_finite()) {
        return None;
    }

    for i in 1..n {
        pivot = guard_pivot(d[i] - shift - e[i - 1] * c[i - 1], pivmin);
        if !pivot.is_finite() {
            return None;
        }
        if i + 1 < n {
            c[i] = e[i] / pivot;
            if !c[i].is_finite() {
                return None;
            }
        }
        y[i] = (rhs[i] - e[i - 1] * y[i - 1]) / pivot;
        if !y[i].is_finite() {
            return None;
        }
    }

    for i in (0..n.saturating_sub(1)).rev() {
        y[i] -= c[i] * y[i + 1];
        if !y[i].is_finite() {
            return None;
        }
    }

    Some(y)
}

fn tridiagonal_residual_norm(d: &[Real], e: &[Real], lambda: Real, vector: &[Real]) -> Real {
    let n = d.len();
    let mut sum = ZERO;
    for i in 0..n {
        let mut value = (d[i] - lambda) * vector[i];
        if i > 0 {
            value += e[i - 1] * vector[i - 1];
        }
        if i + 1 < n {
            value += e[i] * vector[i + 1];
        }
        sum += value * value;
    }
    sum.sqrt()
}

fn vector_norm(vector: &[Real]) -> Real {
    vector
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn normalize_unit(vector: &mut [Real], min_norm: Real) -> bool {
    let norm = vector_norm(vector);
    if norm <= min_norm || !norm.is_finite() {
        return false;
    }
    for value in vector {
        *value /= norm;
    }
    true
}

#[derive(Clone, Copy)]
struct NormalizeContext {
    block_start: usize,
    block_n: usize,
    local_j: usize,
    output_col: usize,
    lambda: Real,
}

fn normalize(vector: &mut [Real], context: NormalizeContext) -> Result<()> {
    let norm = vector
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    if norm == ZERO || !norm.is_finite() {
        if diagnostic_env_var!("TB_DEBUG_MRRR").is_ok() {
            eprintln!(
                "DBG_MRRR normalize_failed block_start={} block_n={} local_j={} output_col={} lambda={:.16e} norm={:.16e} finite={} max_abs={:.16e}",
                context.block_start,
                context.block_n,
                context.local_j,
                context.output_col,
                context.lambda,
                norm,
                norm.is_finite(),
                vector.iter().map(|value| value.abs()).fold(ZERO, Real::max)
            );
        }
        return Err(Error::Numerical(
            "DSTEMR: failed to normalize eigenvector".to_string(),
        ));
    }
    for value in vector {
        *value /= norm;
    }
    Ok(())
}

fn vector_support(vector: &[Real]) -> [usize; 2] {
    let mut first = None;
    let mut last = 0usize;
    for (idx, &value) in vector.iter().enumerate() {
        if value != ZERO {
            if first.is_none() {
                first = Some(idx);
            }
            last = idx;
        }
    }
    match first {
        Some(first) => [first, last],
        None => [0, 0],
    }
}

#[derive(Debug, Clone)]
struct EigenEntry {
    value: Real,
    column: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|v| v.abs()).fold(0.0_f64, Real::max)
    }

    #[test]
    fn selected_suffix_vectors_match_full_projector_and_use_compact_storage() {
        let d = vec![1.1, 1.7, 2.4, 3.2, 4.3, 5.5];
        let e = vec![0.17, -0.13, 0.21, -0.09, 0.14];
        let mut d_full = d.clone();
        let mut e_full = e.clone();
        let full = dstemr(
            'V',
            'A',
            &mut d_full,
            &mut e_full,
            0.0,
            0.0,
            1,
            d.len(),
            true,
        )
        .unwrap();

        let first = 4;
        let count = 2;
        let mut selected = Array2::zeros((0, 0));
        let mut scratch = DstemrScratch::new();
        selected_eigenvectors_in_range_from_eigenvalues_into(
            &d,
            &e,
            &full.w,
            first,
            count,
            &mut selected,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(selected.dim(), (d.len(), count));
        let expected = full.z.slice(ndarray::s![.., first..first + count]);
        let projector_error = selected.dot(&selected.t()) - expected.dot(&expected.t());
        assert!(max_abs(&projector_error) < 1.0e-9);
    }

    #[test]
    fn dstemr_full_spectrum_tridiagonal_vectors_have_small_residual() {
        let mut d = vec![2.0, 2.4, 3.0, 3.8];
        let mut e = vec![0.25, -0.15, 0.2];
        let d_orig = d.clone();
        let e_orig = e.clone();

        let result = dstemr('V', 'A', &mut d, &mut e, 0.0, 0.0, 1, d_orig.len(), true).unwrap();

        assert_eq!(result.m, d_orig.len());
        for pair in result.w.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        let n = d_orig.len();
        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d_orig[i];
            if i + 1 < n {
                t[[i, i + 1]] = e_orig[i];
                t[[i + 1, i]] = e_orig[i];
            }
        }
        let lhs = t.dot(&result.z);
        let mut rhs = result.z.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= result.w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-9);

        let ortho = result.z.t().dot(&result.z) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1.0e-9);
    }

    #[test]
    fn dstemr_handles_singular_shifted_representation() {
        let mut d = vec![0.0, 0.0, 0.0];
        let mut e = vec![1.0, 1.0];
        let d_orig = d.clone();
        let e_orig = e.clone();

        let result = dstemr('V', 'A', &mut d, &mut e, 0.0, 0.0, 1, d_orig.len(), true).unwrap();

        assert_eq!(result.m, d_orig.len());
        for value in result.z.iter() {
            assert!(value.is_finite());
        }

        let n = d_orig.len();
        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d_orig[i];
            if i + 1 < n {
                t[[i, i + 1]] = e_orig[i];
                t[[i + 1, i]] = e_orig[i];
            }
        }
        let lhs = t.dot(&result.z);
        let mut rhs = result.z.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= result.w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-9);

        let ortho = result.z.t().dot(&result.z) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1.0e-9);
    }

    #[test]
    fn dstemr_splits_zero_offdiagonal_blocks() {
        let mut d = vec![1.0, 3.0, 2.0];
        let mut e = vec![0.0, 0.0];

        let result = dstemr('V', 'A', &mut d, &mut e, 0.0, 0.0, 1, 3, true).unwrap();

        assert_eq!(result.w, vec![1.0, 2.0, 3.0]);
        let ortho = result.z.t().dot(&result.z) - Array2::<Real>::eye(3);
        assert!(max_abs(&ortho) < 1.0e-12);
    }

    #[test]
    fn dstemr_index_range_expands_both_cluster_boundaries() {
        let mut d = vec![0.0, 1.0, 1.0, 1.0, 2.0];
        let mut e = vec![0.0; 4];
        let result = dstemr('V', 'I', &mut d, &mut e, 0.0, 0.0, 3, 3, true).unwrap();
        assert_eq!(result.m, 1);
        assert!((result.w[0] - 1.0).abs() < 1.0e-12);
        assert_eq!(result.z.dim(), (5, 1));
        assert!((result.z.column(0).mapv(|v| v * v).sum() - 1.0).abs() < 1.0e-12);
        assert!(result.z[[0, 0]].abs() < 1.0e-12 && result.z[[4, 0]].abs() < 1.0e-12);
    }

    #[test]
    fn dstemr_index_range_matches_full_subset() {
        let d0 = vec![2.0, 2.4, 3.0, 3.8, 4.2];
        let e0 = vec![0.25, -0.15, 0.2, -0.1];
        let mut d_full = d0.clone();
        let mut e_full = e0.clone();
        let full = dstemr(
            'V',
            'A',
            &mut d_full,
            &mut e_full,
            0.0,
            0.0,
            1,
            d0.len(),
            true,
        )
        .unwrap();

        let mut d = d0.clone();
        let mut e = e0.clone();
        let mut scratch = DstemrScratch::new();
        let partial = dstemr_with_range(
            'V',
            EigenRange::Index { il: 2, iu: 4 },
            &mut d,
            &mut e,
            true,
            &mut scratch,
            usize::MAX,
        )
        .unwrap();

        assert_eq!(partial.m, 3);
        assert_eq!(partial.z.dim(), (d0.len(), 3));
        for col in 0..3 {
            assert!((partial.w[col] - full.w[col + 1]).abs() < 1.0e-10);
        }

        let n = d0.len();
        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d0[i];
            if i + 1 < n {
                t[[i, i + 1]] = e0[i];
                t[[i + 1, i]] = e0[i];
            }
        }
        let lhs = t.dot(&partial.z);
        let mut rhs = partial.z.clone();
        for j in 0..partial.m {
            for i in 0..n {
                rhs[[i, j]] *= partial.w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-8);

        let ortho = partial.z.t().dot(&partial.z) - Array2::<Real>::eye(partial.m);
        assert!(max_abs(&ortho) < 1.0e-9);
    }

    #[test]
    fn dstemr_index_full_range_matches_full_spectrum() {
        let d0 = vec![2.0, 2.0, 2.0, 2.0];
        let e0 = vec![1.0, 1.0, 1.0];
        let mut d_full = d0.clone();
        let mut e_full = e0.clone();
        let full = dstemr(
            'V',
            'A',
            &mut d_full,
            &mut e_full,
            0.0,
            0.0,
            1,
            d0.len(),
            true,
        )
        .unwrap();

        let mut d = d0.clone();
        let mut e = e0.clone();
        let mut scratch = DstemrScratch::new();
        let partial = dstemr_with_range(
            'V',
            EigenRange::Index {
                il: 1,
                iu: d0.len(),
            },
            &mut d,
            &mut e,
            true,
            &mut scratch,
            usize::MAX,
        )
        .unwrap();

        assert_eq!(partial.m, full.m);
        for col in 0..full.m {
            assert!(
                (partial.w[col] - full.w[col]).abs() < 1.0e-10,
                "eigenvalue {col} mismatch: full={} index={}",
                full.w[col],
                partial.w[col]
            );
        }
    }

    #[test]
    fn dstemr_toeplitz_tridiagonal_matches_known_eigenvalues() {
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];
        let mut d = vec![2.0, 2.0, 2.0, 2.0];
        let mut e = vec![1.0, 1.0, 1.0];

        let result = dstemr('V', 'A', &mut d, &mut e, 0.0, 0.0, 1, 4, true).unwrap();

        assert_eq!(result.m, expected.len());
        for idx in 0..result.m {
            assert!(
                (result.w[idx] - expected[idx]).abs() < 1.0e-10,
                "eigenvalue {idx} mismatch: expected={} actual={}",
                expected[idx],
                result.w[idx]
            );
        }
    }

    #[test]
    fn dstemr_index_range_crossing_split_blocks_matches_full_subset() {
        let d0 = vec![1.0, 2.0, 4.0, 5.0, 8.0, 9.0];
        let e0 = vec![0.15, 0.0, -0.2, 0.0, 0.1];
        let mut d_full = d0.clone();
        let mut e_full = e0.clone();
        let full = dstemr(
            'V',
            'A',
            &mut d_full,
            &mut e_full,
            0.0,
            0.0,
            1,
            d0.len(),
            true,
        )
        .unwrap();

        let mut d = d0.clone();
        let mut e = e0.clone();
        let partial = dstemr('V', 'I', &mut d, &mut e, 0.0, 0.0, 2, 5, true).unwrap();

        assert_eq!(partial.m, 4);
        assert_eq!(partial.z.dim(), (d0.len(), 4));
        for col in 0..partial.m {
            assert!((partial.w[col] - full.w[col + 1]).abs() < 1.0e-10);
        }

        let n = d0.len();
        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d0[i];
            if i + 1 < n {
                t[[i, i + 1]] = e0[i];
                t[[i + 1, i]] = e0[i];
            }
        }
        let lhs = t.dot(&partial.z);
        let mut rhs = partial.z.clone();
        for j in 0..partial.m {
            for i in 0..n {
                rhs[[i, j]] *= partial.w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-8);

        let ortho = partial.z.t().dot(&partial.z) - Array2::<Real>::eye(partial.m);
        assert!(max_abs(&ortho) < 1.0e-9);
    }

    #[test]
    fn dstemr_clustered_duplicate_eigenvalues_keep_independent_vectors() {
        let mut d = vec![
            -0.12139922773858025,
            116.17364255153439,
            -0.12124124126415126,
            116.17348456505995,
            -1.530071907420691,
            22.143666569404473,
            154.76484603724134,
            125.33103261489724,
        ];
        let mut e = vec![
            -0.02186461157553765,
            -2.6767169294995463e-11,
            0.13729923497489843,
            -4.735510468074633e-12,
            -1.1572317562724557,
            58.88883569919688,
            -26.290046037863664,
        ];
        let d_orig = d.clone();
        let e_orig = e.clone();

        let result = dstemr('V', 'A', &mut d, &mut e, 0.0, 0.0, 1, d_orig.len(), true).unwrap();

        assert_eq!(result.m, d_orig.len());
        let n = d_orig.len();
        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d_orig[i];
            if i + 1 < n {
                t[[i, i + 1]] = e_orig[i];
                t[[i + 1, i]] = e_orig[i];
            }
        }
        let lhs = t.dot(&result.z);
        let mut rhs = result.z.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= result.w[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1.0e-7);

        let ortho = result.z.t().dot(&result.z) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1.0e-8);
    }
}
