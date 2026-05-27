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

#[allow(clippy::too_many_arguments)]
pub(crate) fn dstemr(
    jobz: char,
    range: char,
    d: &mut [Real],
    e: &mut [Real],
    _vl: Real,
    _vu: Real,
    _il: usize,
    _iu: usize,
    tryrac: bool,
) -> Result<DstemrResult> {
    let n = d.len();
    let wantz = lsame(jobz, 'V');
    let alleig = lsame(range, 'A');
    if !wantz && !lsame(jobz, 'N') {
        return Err(xerbla("DSTEMR", -1));
    }
    if !alleig {
        return Err(Error::InvalidInput(
            "DSTEMR: translated Rust path currently supports RANGE='A'".to_string(),
        ));
    }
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
        return Ok(DstemrResult {
            m: 1,
            w: vec![d[0]],
            z,
            isuppz,
        });
    }
    if n == 2 {
        return two_by_two(jobz, d, e);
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
    let mut e2 = vec![ZERO; n];
    for i in 0..n - 1 {
        e2[i] = e[i] * e[i];
    }
    let isplit = split_points(d, e, &mut e2, thresh, tnorm);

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
                let block_values = bisect_all_eigenvalues(block_d, block_e, safmin)?;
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

    Ok(DstemrResult {
        m: w.len(),
        w,
        z: z_sorted,
        isuppz: support_sorted,
    })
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

fn bisect_all_eigenvalues(d: &[Real], e: &[Real], safmin: Real) -> Result<Vec<Real>> {
    let n = d.len();
    let (mut gl, mut gu) = gershgorin_bounds(d, e);
    if gl == gu {
        return Ok(vec![gl; n]);
    }

    let radius = (gu - gl).abs().max(ONE);
    let eps = dlamch_eps();
    let pad = 8.0 * eps * radius + 4.0 * safmin;
    gl -= pad;
    gu += pad;

    let pivmin = pivmin_for(e, safmin);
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
            let count = sturm_count_less_equal(d, e, mid, pivmin);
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

fn guard_pivot(pivot: Real, pivmin: Real) -> Real {
    if pivot.abs() >= pivmin {
        pivot
    } else if pivot < ZERO {
        -pivmin
    } else {
        pivmin
    }
}

fn pivmin_for(e: &[Real], safmin: Real) -> Real {
    let emax = e.iter().map(|value| value.abs()).fold(ZERO, Real::max);
    safmin * ONE.max(emax * emax)
}

#[derive(Debug, Clone)]
struct LdltRepresentation {
    d: Vec<Real>,
    l: Vec<Real>,
    ld: Vec<Real>,
    lld: Vec<Real>,
}

fn ldlt_representation(d: &[Real], e: &[Real], shift: Real, pivmin: Real) -> LdltRepresentation {
    let n = d.len();
    let mut diag = vec![ZERO; n];
    let mut l = vec![ZERO; n.saturating_sub(1)];
    let mut ld = vec![ZERO; n.saturating_sub(1)];
    let mut lld = vec![ZERO; n.saturating_sub(1)];

    diag[0] = guard_ldlt_pivot(d[0] - shift, pivmin);
    for i in 0..n - 1 {
        l[i] = e[i] / diag[i];
        ld[i] = e[i];
        lld[i] = l[i] * ld[i];
        diag[i + 1] = guard_ldlt_pivot(d[i + 1] - shift - lld[i], pivmin);
    }

    LdltRepresentation {
        d: diag,
        l,
        ld,
        lld,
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
    let n = representation.d.len();
    let mut z = vec![ZERO; n];
    let mut twist = None;
    let mut shifted_lambda = lambda;
    for _ in 0..8 {
        let result = super::dlar1v::dlar1v(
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
            &mut z,
            false,
            twist,
        )?;
        debug_assert!(result.negcnt >= -1);
        debug_assert!(result.isuppz[0] <= result.isuppz[1]);
        debug_assert!(result.mingma.is_finite() || result.mingma.is_infinite());
        if !dlar1v_result_is_usable(&result, &z) {
            return Err(Error::Numerical(
                "DSTEMR: DLAR1V produced a non-finite vector".to_string(),
            ));
        }
        for value in &mut z {
            *value *= result.nrminv;
        }
        if z.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numerical(
                "DSTEMR: DLAR1V normalization produced a non-finite vector".to_string(),
            ));
        }
        if result.resid <= 64.0 * dlamch_eps() || !result.rqcorr.is_finite() {
            return Ok(z);
        }
        shifted_lambda += result.rqcorr;
        twist = Some(result.r);
    }

    if z.iter().all(|value| *value == ZERO || !value.is_finite()) {
        return Err(Error::Numerical(
            "DSTEMR: DLAR1V did not produce a finite vector".to_string(),
        ));
    }
    Ok(z)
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
    let scale_floor = eps * tnorm.max(ONE);
    let lambda = values[local_j];
    let mut cluster_start = output_col;
    for prev in (0..local_j).rev() {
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
        if std::env::var("TB_DEBUG_MRRR").is_ok() {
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
