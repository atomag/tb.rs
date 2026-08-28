use super::{
    metric_orthogonality_error_f32, relative_frobenius_error_f32, thin_gram_f32,
    thin_metric_norm_f32, CompensatedSumF32, OrthogonalityErrorF32,
};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockRangeF32 {
    pub start: usize,
    pub len: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TrustRegionTrialF32 {
    pub q_trial: Vec<f32>,
    pub requested_step: f32,
    pub applied_step: f32,
    pub direction_metric_norm: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RetractionReportF32 {
    pub before: OrthogonalityErrorF32,
    pub after_first_pass: OrthogonalityErrorF32,
    pub after_second_pass: OrthogonalityErrorF32,
    pub minimum_cholesky_diagonal: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RetractedSubspaceF32 {
    pub q: Vec<f32>,
    pub report: RetractionReportF32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AcceptanceThresholdsF32 {
    pub energy_relative_slack: f32,
    pub residual_relative: f32,
    pub residual_growth_factor: f32,
    pub orthogonality_max: f32,
    pub electron_relative: f32,
    pub projector_relative: f32,
    pub gradient_relative: f32,
}

impl Default for AcceptanceThresholdsF32 {
    fn default() -> Self {
        Self {
            energy_relative_slack: 5.0e-5,
            residual_relative: 5.0e-4,
            residual_growth_factor: 1.05,
            orthogonality_max: 5.0e-4,
            electron_relative: 5.0e-5,
            projector_relative: 5.0e-4,
            gradient_relative: 1.0e-3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AcceptanceMetricsF32 {
    pub current_energy: f32,
    pub candidate_energy: f32,
    pub current_residual_relative: f32,
    pub candidate_residual_relative: f32,
    pub orthogonality_max: f32,
    pub electron_relative: f32,
    pub projector_relative: f32,
    pub gradient_relative: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CandidateRejectReasonF32 {
    NonFinite,
    Energy,
    ResidualGrowth,
    Orthogonality,
    ElectronCount,
    Projector,
    Gradient,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CandidateDecisionF32 {
    pub accepted: bool,
    pub converged: bool,
    pub reason: Option<CandidateRejectReasonF32>,
}

fn validate_matrix(values: &[f32], rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        Error::InvalidInput(format!(
            "native-f32 {label} shape ({rows},{cols}) overflows usize"
        ))
    })?;
    if values.len() != expected || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} needs {expected} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

fn solve_pivoted_dense_f32(
    matrix: &mut [f32],
    rhs: &mut [f32],
    n: usize,
    pivot_floor: f32,
) -> Result<()> {
    for column in 0..n {
        let mut pivot = column;
        let mut pivot_abs = matrix[column * n + column].abs();
        for row in (column + 1)..n {
            let candidate = matrix[row * n + column].abs();
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < pivot_floor {
            return Err(Error::Numerical(format!(
                "native-f32 block preconditioner pivot {column} is {pivot_abs}, below floor {pivot_floor}"
            )));
        }
        if pivot != column {
            for entry in 0..n {
                matrix.swap(column * n + entry, pivot * n + entry);
            }
            rhs.swap(column, pivot);
        }
        let diagonal = matrix[column * n + column];
        for row in (column + 1)..n {
            let factor = matrix[row * n + column] / diagonal;
            matrix[row * n + column] = factor;
            for entry in (column + 1)..n {
                matrix[row * n + entry] -= factor * matrix[column * n + entry];
            }
            rhs[row] -= factor * rhs[column];
        }
    }

    for row in (0..n).rev() {
        let mut value = rhs[row];
        for col in (row + 1)..n {
            value -= matrix[row * n + col] * rhs[col];
        }
        rhs[row] = value / matrix[row * n + row];
    }
    Ok(())
}

/// Apply atom/shell-local block-Jacobi Davidson preconditioning.
pub(crate) fn block_precondition_direction_f32(
    fock: &[f32],
    metric: &[f32],
    residual: &[f32],
    projected_eigenvalues: &[f32],
    blocks: &[BlockRangeF32],
    n: usize,
    m: usize,
    level_shift: f32,
    pivot_floor: f32,
) -> Result<Vec<f32>> {
    validate_matrix(fock, n, n, "preconditioner Fock")?;
    validate_matrix(metric, n, n, "preconditioner metric")?;
    validate_matrix(residual, n, m, "preconditioner residual")?;
    if projected_eigenvalues.len() != m
        || !projected_eigenvalues.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 preconditioner needs {m} projected eigenvalues, got {}",
            projected_eigenvalues.len()
        )));
    }
    if !level_shift.is_finite()
        || level_shift < 0.0
        || !pivot_floor.is_finite()
        || pivot_floor <= 0.0
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 preconditioner needs non-negative shift and positive pivot floor, got shift={level_shift}, floor={pivot_floor}"
        )));
    }

    let mut direction = vec![0.0; n * m];
    for (block_index, block) in blocks.iter().copied().enumerate() {
        let end = block.start.checked_add(block.len).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 preconditioner block {block_index} range overflows usize"
            ))
        })?;
        if block.len == 0 || end > n {
            return Err(Error::InvalidInput(format!(
                "native-f32 preconditioner block {block_index} range {}..{end} is invalid for n={n}",
                block.start
            )));
        }
        for orbital in 0..m {
            let lambda = projected_eigenvalues[orbital];
            let mut local_matrix = vec![0.0; block.len * block.len];
            let mut local_rhs = vec![0.0; block.len];
            for local_row in 0..block.len {
                let ao_row = block.start + local_row;
                local_rhs[local_row] = -residual[ao_row * m + orbital];
                for local_col in 0..block.len {
                    let ao_col = block.start + local_col;
                    let mut value =
                        fock[ao_row * n + ao_col] - lambda * metric[ao_row * n + ao_col];
                    if local_row == local_col {
                        value += level_shift;
                    }
                    local_matrix[local_row * block.len + local_col] = value;
                }
            }
            solve_pivoted_dense_f32(&mut local_matrix, &mut local_rhs, block.len, pivot_floor)?;
            for local_row in 0..block.len {
                direction[(block.start + local_row) * m + orbital] = local_rhs[local_row];
            }
        }
    }
    Ok(direction)
}

/// Form `Y = Q + alpha D` with `alpha` clipped by the metric trust radius.
pub(crate) fn trust_region_trial_f32(
    metric: &[f32],
    q: &[f32],
    direction: &[f32],
    n: usize,
    m: usize,
    requested_step: f32,
    trust_radius: f32,
) -> Result<TrustRegionTrialF32> {
    validate_matrix(q, n, m, "trust-region Q")?;
    validate_matrix(direction, n, m, "trust-region direction")?;
    validate_matrix(metric, n, n, "trust-region metric")?;
    if !requested_step.is_finite()
        || requested_step < 0.0
        || !trust_radius.is_finite()
        || trust_radius <= 0.0
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 trust region needs a non-negative step and positive radius, got step={requested_step}, radius={trust_radius}"
        )));
    }
    let direction_metric_norm = thin_metric_norm_f32(metric, direction, n, m)?;
    let radius_limited_step = if direction_metric_norm > 0.0 {
        trust_radius / direction_metric_norm
    } else {
        requested_step
    };
    let applied_step = requested_step.min(radius_limited_step);
    let q_trial = q
        .iter()
        .zip(direction)
        .map(|(&base, &delta)| delta.mul_add(applied_step, base))
        .collect();
    Ok(TrustRegionTrialF32 {
        q_trial,
        requested_step,
        applied_step,
        direction_metric_norm,
    })
}

fn cholesky_lower_f32(matrix: &[f32], n: usize, diagonal_floor: f32) -> Result<(Vec<f32>, f32)> {
    validate_matrix(matrix, n, n, "retraction Gram")?;
    let mut lower = vec![0.0; n * n];
    let mut minimum_diagonal = f32::INFINITY;
    for row in 0..n {
        for col in 0..=row {
            let mut value = 0.5 * (matrix[row * n + col] + matrix[col * n + row]);
            for depth in 0..col {
                value -= lower[row * n + depth] * lower[col * n + depth];
            }
            if row == col {
                if !value.is_finite() || value <= diagonal_floor {
                    return Err(Error::Numerical(format!(
                        "native-f32 metric retraction Gram pivot {row} is {value}, floor is {diagonal_floor}"
                    )));
                }
                let diagonal = value.sqrt();
                lower[row * n + col] = diagonal;
                minimum_diagonal = minimum_diagonal.min(diagonal);
            } else {
                lower[row * n + col] = value / lower[col * n + col];
            }
        }
    }
    Ok((lower, minimum_diagonal))
}

fn right_retract_lower_f32(thin: &[f32], lower: &[f32], n: usize, m: usize) -> Result<Vec<f32>> {
    validate_matrix(thin, n, m, "retraction thin matrix")?;
    validate_matrix(lower, m, m, "retraction Cholesky factor")?;
    let mut output = vec![0.0; n * m];
    for ao in 0..n {
        for row in 0..m {
            let mut value = thin[ao * m + row];
            for col in 0..row {
                value -= lower[row * m + col] * output[ao * m + col];
            }
            output[ao * m + row] = value / lower[row * m + row];
        }
    }
    Ok(output)
}

fn one_metric_retraction_pass_f32(
    metric: &[f32],
    q: &[f32],
    n: usize,
    m: usize,
    diagonal_floor: f32,
) -> Result<(Vec<f32>, f32)> {
    let metric_q = super::apply_square_to_thin_f32(metric, q, n, m)?;
    let gram = thin_gram_f32(q, &metric_q, n, m)?;
    let (lower, minimum_diagonal) = cholesky_lower_f32(&gram, m, diagonal_floor)?;
    Ok((right_retract_lower_f32(q, &lower, n, m)?, minimum_diagonal))
}

/// Two-pass CholeskyQR retraction for a near-identity `Qᵀ S Q`.
pub(crate) fn metric_retract_cholesky2_f32(
    metric: &[f32],
    trial_q: &[f32],
    n: usize,
    m: usize,
    diagonal_floor: f32,
) -> Result<RetractedSubspaceF32> {
    validate_matrix(metric, n, n, "retraction metric")?;
    validate_matrix(trial_q, n, m, "retraction trial Q")?;
    if !diagonal_floor.is_finite() || diagonal_floor <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 retraction diagonal floor must be finite and positive, got {diagonal_floor}"
        )));
    }
    let before = metric_orthogonality_error_f32(metric, trial_q, n, m)?;
    let (first, first_minimum) =
        one_metric_retraction_pass_f32(metric, trial_q, n, m, diagonal_floor)?;
    let after_first_pass = metric_orthogonality_error_f32(metric, &first, n, m)?;
    let (second, second_minimum) =
        one_metric_retraction_pass_f32(metric, &first, n, m, diagonal_floor)?;
    let after_second_pass = metric_orthogonality_error_f32(metric, &second, n, m)?;
    Ok(RetractedSubspaceF32 {
        q: second,
        report: RetractionReportF32 {
            before,
            after_first_pass,
            after_second_pass,
            minimum_cholesky_diagonal: first_minimum.min(second_minimum),
        },
    })
}

pub(crate) fn gradient_relative_error_f32(
    reference: &[[f32; 3]],
    actual: &[[f32; 3]],
) -> Result<f32> {
    if reference.len() != actual.len() {
        return Err(Error::InvalidInput(format!(
            "native-f32 gradient atom count mismatch: reference={}, actual={}",
            reference.len(),
            actual.len()
        )));
    }
    let mut difference = CompensatedSumF32::default();
    let mut scale = CompensatedSumF32::default();
    for (expected, observed) in reference.iter().zip(actual) {
        for component in 0..3 {
            if !expected[component].is_finite() || !observed[component].is_finite() {
                return Err(Error::InvalidInput(
                    "native-f32 gradient comparison contains a non-finite value".to_string(),
                ));
            }
            let delta = observed[component] - expected[component];
            difference.add(delta * delta);
            scale.add(expected[component] * expected[component]);
        }
    }
    Ok(difference.total().max(0.0).sqrt() / scale.total().max(f32::MIN_POSITIVE).sqrt())
}

pub(crate) fn decide_candidate_f32(
    metrics: AcceptanceMetricsF32,
    thresholds: AcceptanceThresholdsF32,
) -> CandidateDecisionF32 {
    let finite = [
        metrics.current_energy,
        metrics.candidate_energy,
        metrics.current_residual_relative,
        metrics.candidate_residual_relative,
        metrics.orthogonality_max,
        metrics.electron_relative,
        metrics.projector_relative,
        thresholds.energy_relative_slack,
        thresholds.residual_relative,
        thresholds.residual_growth_factor,
        thresholds.orthogonality_max,
        thresholds.electron_relative,
        thresholds.projector_relative,
        thresholds.gradient_relative,
    ]
    .into_iter()
    .all(f32::is_finite)
        && metrics.gradient_relative.is_none_or(f32::is_finite);
    if !finite {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::NonFinite),
        };
    }

    let energy_allowance = thresholds.energy_relative_slack * metrics.current_energy.abs().max(1.0);
    if metrics.candidate_energy > metrics.current_energy + energy_allowance {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::Energy),
        };
    }
    let residual_limit = (metrics.current_residual_relative * thresholds.residual_growth_factor)
        .max(thresholds.residual_relative);
    if metrics.candidate_residual_relative > residual_limit {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::ResidualGrowth),
        };
    }
    if metrics.orthogonality_max > thresholds.orthogonality_max {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::Orthogonality),
        };
    }
    if metrics.electron_relative > thresholds.electron_relative {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::ElectronCount),
        };
    }
    if metrics.projector_relative > thresholds.projector_relative {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::Projector),
        };
    }
    if metrics
        .gradient_relative
        .is_some_and(|value| value > thresholds.gradient_relative)
    {
        return CandidateDecisionF32 {
            accepted: false,
            converged: false,
            reason: Some(CandidateRejectReasonF32::Gradient),
        };
    }

    let converged = metrics.candidate_residual_relative <= thresholds.residual_relative
        && metrics.orthogonality_max <= thresholds.orthogonality_max
        && metrics.electron_relative <= thresholds.electron_relative
        && metrics.projector_relative <= thresholds.projector_relative
        && metrics
            .gradient_relative
            .is_none_or(|value| value <= thresholds.gradient_relative);
    CandidateDecisionF32 {
        accepted: true,
        converged,
        reason: None,
    }
}

/// Relative projector change used by candidate acceptance.
pub(crate) fn projector_relative_change_f32(current: &[f32], candidate: &[f32]) -> Result<f32> {
    relative_frobenius_error_f32(current, candidate)
}
