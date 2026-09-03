use crate::error::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConditionedMetricF32 {
    /// Diagonally equilibrated symmetric metric `D S D`, row-major.
    pub matrix: Vec<f32>,
    /// Positive diagonal basis scaling `D`.
    pub scale: Vec<f32>,
    pub diagonal_floor: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScfSpectralOutputF32 {
    /// One ascending eigenvalue vector per logical spin channel.
    pub eigenvalues: Vec<Vec<f32>>,
    /// One row-major AO coefficient matrix per logical spin channel.
    pub coefficients: Vec<Vec<f32>>,
    /// Physical alpha and beta Aufbau occupations.
    pub occupations: [Vec<f32>; 2],
    /// One row-major AO density matrix per logical spin channel.
    pub densities: Vec<Vec<f32>>,
    /// One row-major AO energy-weighted density per logical spin channel.
    pub weighted_densities: Vec<Vec<f32>>,
    /// Optional compact shell/atom state produced in the same GPU submission.
    pub mulliken: Option<super::GxtbMullikenStateF32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeneralizedEigenOutputF32 {
    /// Ascending generalized eigenvalues.
    pub eigenvalues: Vec<f32>,
    /// Row-major AO coefficients satisfying `F C = S C ε`.
    pub coefficients: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MetricResidualF32 {
    pub fock_times_q: Vec<f32>,
    pub metric_times_q: Vec<f32>,
    pub projected_fock: Vec<f32>,
    pub residual: Vec<f32>,
    pub max_abs: f32,
    pub relative_frobenius: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbResidentDensityFockOutputF32 {
    pub(crate) fock: super::GxtbScfFockOutputF32,
    pub(crate) mulliken: super::GxtbMullikenStateF32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResidentSubspaceStepF32 {
    /// Updated metric-orthonormal occupied subspace, row-major `n x m`.
    pub q: Vec<f32>,
    /// Density assembled from the updated subspace and supplied occupations.
    pub density: Vec<f32>,
    /// Residual of the input subspace before the correction step.
    pub residual: Vec<f32>,
    /// Symmetric projected Fock matrix of the input subspace.
    pub projected_fock: Vec<f32>,
    /// Diagonal of the projected Fock matrix used by the block preconditioner.
    pub projected_eigenvalues: Vec<f32>,
    /// Optional shell/atom state projected directly from the resident density.
    pub mulliken: Option<super::GxtbMullikenStateF32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct OrthogonalityErrorF32 {
    pub max_abs: f32,
    pub frobenius: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompensatedSumF32 {
    sum: f32,
    correction: f32,
}

impl CompensatedSumF32 {
    #[inline]
    pub(super) fn add(&mut self, value: f32) {
        let updated = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - updated) + value;
        } else {
            self.correction += (value - updated) + self.sum;
        }
        self.sum = updated;
    }

    #[inline]
    pub(super) fn total(self) -> f32 {
        self.sum + self.correction
    }
}

#[inline]
fn checked_len(rows: usize, cols: usize, label: &str) -> Result<usize> {
    rows.checked_mul(cols).ok_or_else(|| {
        Error::InvalidInput(format!(
            "native-f32 {label} shape ({rows},{cols}) overflows usize"
        ))
    })
}

#[inline]
fn validate_len(values: &[f32], rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = checked_len(rows, cols, label)?;
    if values.len() != expected {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} needs {expected} values for ({rows},{cols}), got {}",
            values.len()
        )));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} contains a non-finite value"
        )));
    }
    Ok(())
}

/// Symmetrize and diagonally equilibrate the AO overlap without an inverse.
pub(crate) fn condition_metric_diagonal_f32(
    overlap: &[f32],
    n: usize,
    diagonal_floor: f32,
) -> Result<ConditionedMetricF32> {
    validate_len(overlap, n, n, "overlap")?;
    if !diagonal_floor.is_finite() || diagonal_floor <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "native-f32 metric diagonal floor must be finite and positive, got {diagonal_floor}"
        )));
    }

    let mut scale = vec![0.0; n];
    for row in 0..n {
        let diagonal = overlap[row * n + row];
        if diagonal <= 0.0 {
            return Err(Error::Numerical(format!(
                "native-f32 overlap diagonal {row} must be positive, got {diagonal}"
            )));
        }
        scale[row] = diagonal.max(diagonal_floor).sqrt().recip();
    }

    let mut matrix = vec![0.0; n * n];
    for row in 0..n {
        for col in row..n {
            let symmetric = 0.5 * (overlap[row * n + col] + overlap[col * n + row]);
            let value = symmetric * scale[row] * scale[col];
            matrix[row * n + col] = value;
            matrix[col * n + row] = value;
        }
    }
    Ok(ConditionedMetricF32 {
        matrix,
        scale,
        diagonal_floor,
    })
}

/// Fixed-order row-major matrix multiplication in native `f32`.
pub(crate) fn matmul_f32(
    lhs: &[f32],
    rows: usize,
    inner: usize,
    rhs: &[f32],
    cols: usize,
) -> Result<Vec<f32>> {
    validate_len(lhs, rows, inner, "matrix-multiply lhs")?;
    validate_len(rhs, inner, cols, "matrix-multiply rhs")?;
    let mut output = vec![0.0; checked_len(rows, cols, "matrix-multiply output")?];
    for row in 0..rows {
        for depth in 0..inner {
            let left = lhs[row * inner + depth];
            for col in 0..cols {
                let index = row * cols + col;
                output[index] = left.mul_add(rhs[depth * cols + col], output[index]);
            }
        }
    }
    Ok(output)
}

/// Apply an `n × n` square operator to an `n × m` thin matrix.
pub(crate) fn apply_square_to_thin_f32(
    matrix: &[f32],
    thin: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    matmul_f32(matrix, n, n, thin, m)
}

/// Compute `leftᵀ right` for two `n × m` row-major thin matrices.
pub(crate) fn thin_gram_f32(left: &[f32], right: &[f32], n: usize, m: usize) -> Result<Vec<f32>> {
    validate_len(left, n, m, "thin Gram lhs")?;
    validate_len(right, n, m, "thin Gram rhs")?;
    let mut gram = vec![0.0; m * m];
    for row in 0..m {
        for col in 0..m {
            let mut sum = 0.0;
            for ao in 0..n {
                sum = left[ao * m + row].mul_add(right[ao * m + col], sum);
            }
            gram[row * m + col] = sum;
        }
    }
    Ok(gram)
}

/// Construct `P = Q diag(f) Qᵀ` using an occupied/frontier subspace.
pub(crate) fn density_from_subspace_f32(
    q: &[f32],
    occupations: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    validate_len(q, n, m, "subspace Q")?;
    if occupations.len() != m || !occupations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 occupations need {m} finite values, got {}",
            occupations.len()
        )));
    }
    let mut density = vec![0.0; n * n];
    for row in 0..n {
        for col in row..n {
            let mut sum = 0.0;
            for orbital in 0..m {
                let weighted = q[row * m + orbital] * occupations[orbital];
                sum = weighted.mul_add(q[col * m + orbital], sum);
            }
            density[row * n + col] = sum;
            density[col * n + row] = sum;
        }
    }
    Ok(density)
}

/// Construct the analytical-gradient energy-weighted density
/// `W = Q diag(f_i * epsilon_i) Qᵀ`.
pub(crate) fn energy_weighted_density_from_subspace_f32(
    q: &[f32],
    occupations: &[f32],
    orbital_energies: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    validate_len(q, n, m, "energy-weighted subspace Q")?;
    if occupations.len() != m
        || orbital_energies.len() != m
        || !occupations
            .iter()
            .chain(orbital_energies)
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 energy-weighted density needs {m} finite occupations and orbital energies, got {} and {}",
            occupations.len(),
            orbital_energies.len()
        )));
    }
    let mut weighted_density = vec![0.0; n * n];
    for row in 0..n {
        for col in row..n {
            let mut sum = 0.0_f32;
            for orbital in 0..m {
                let weight = occupations[orbital] * orbital_energies[orbital];
                let weighted = q[row * m + orbital] * weight;
                sum = weighted.mul_add(q[col * m + orbital], sum);
            }
            weighted_density[row * n + col] = sum;
            weighted_density[col * n + row] = sum;
        }
    }
    Ok(weighted_density)
}

/// Compute `Qᵀ A Q` and explicitly restore symmetry.
pub(crate) fn projected_symmetric_f32(
    matrix: &[f32],
    q: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    let matrix_q = apply_square_to_thin_f32(matrix, q, n, m)?;
    let mut projected = thin_gram_f32(q, &matrix_q, n, m)?;
    for row in 0..m {
        for col in (row + 1)..m {
            let value = 0.5 * (projected[row * m + col] + projected[col * m + row]);
            projected[row * m + col] = value;
            projected[col * m + row] = value;
        }
    }
    Ok(projected)
}

/// Evaluate `G = FQ - SQ(QᵀFQ)` with normalized residual diagnostics.
pub(crate) fn metric_residual_f32(
    fock: &[f32],
    metric: &[f32],
    q: &[f32],
    n: usize,
    m: usize,
) -> Result<MetricResidualF32> {
    validate_len(fock, n, n, "Fock")?;
    validate_len(metric, n, n, "metric")?;
    validate_len(q, n, m, "subspace Q")?;

    let fock_times_q = apply_square_to_thin_f32(fock, q, n, m)?;
    let metric_times_q = apply_square_to_thin_f32(metric, q, n, m)?;
    let mut projected_fock = thin_gram_f32(q, &fock_times_q, n, m)?;
    for row in 0..m {
        for col in (row + 1)..m {
            let value = 0.5 * (projected_fock[row * m + col] + projected_fock[col * m + row]);
            projected_fock[row * m + col] = value;
            projected_fock[col * m + row] = value;
        }
    }
    let metric_q_lambda = matmul_f32(&metric_times_q, n, m, &projected_fock, m)?;
    let mut residual = vec![0.0; n * m];
    let mut residual_norm = CompensatedSumF32::default();
    let mut denominator_left = CompensatedSumF32::default();
    let mut denominator_right = CompensatedSumF32::default();
    let mut max_abs = 0.0_f32;
    for index in 0..residual.len() {
        let value = fock_times_q[index] - metric_q_lambda[index];
        residual[index] = value;
        max_abs = max_abs.max(value.abs());
        residual_norm.add(value * value);
        denominator_left.add(fock_times_q[index] * fock_times_q[index]);
        denominator_right.add(metric_q_lambda[index] * metric_q_lambda[index]);
    }
    let numerator = residual_norm.total().max(0.0).sqrt();
    let denominator = denominator_left.total().max(0.0).sqrt()
        + denominator_right.total().max(0.0).sqrt()
        + f32::MIN_POSITIVE;

    Ok(MetricResidualF32 {
        fock_times_q,
        metric_times_q,
        projected_fock,
        residual,
        max_abs,
        relative_frobenius: numerator / denominator,
    })
}

pub(crate) fn metric_orthogonality_error_f32(
    metric: &[f32],
    q: &[f32],
    n: usize,
    m: usize,
) -> Result<OrthogonalityErrorF32> {
    let metric_q = apply_square_to_thin_f32(metric, q, n, m)?;
    let gram = thin_gram_f32(q, &metric_q, n, m)?;
    let mut norm = CompensatedSumF32::default();
    let mut max_abs = 0.0_f32;
    for row in 0..m {
        for col in 0..m {
            let expected = if row == col { 1.0 } else { 0.0 };
            let error = gram[row * m + col] - expected;
            max_abs = max_abs.max(error.abs());
            norm.add(error * error);
        }
    }
    Ok(OrthogonalityErrorF32 {
        max_abs,
        frobenius: norm.total().max(0.0).sqrt(),
    })
}

/// Compute `Tr(A B)` without materializing the product.
pub(crate) fn trace_product_f32(lhs: &[f32], rhs: &[f32], n: usize) -> Result<f32> {
    validate_len(lhs, n, n, "trace-product lhs")?;
    validate_len(rhs, n, n, "trace-product rhs")?;
    let mut sum = CompensatedSumF32::default();
    for row in 0..n {
        for col in 0..n {
            sum.add(lhs[row * n + col] * rhs[col * n + row]);
        }
    }
    Ok(sum.total())
}

pub(crate) fn electron_count_f32(density: &[f32], metric: &[f32], n: usize) -> Result<f32> {
    trace_product_f32(density, metric, n)
}

pub(crate) fn projector_idempotency_error_f32(
    density: &[f32],
    metric: &[f32],
    n: usize,
) -> Result<f32> {
    validate_len(density, n, n, "density")?;
    validate_len(metric, n, n, "metric")?;
    let density_metric = matmul_f32(density, n, n, metric, n)?;
    let density_metric_density = matmul_f32(&density_metric, n, n, density, n)?;
    relative_frobenius_error_f32(density, &density_metric_density)
}

pub(crate) fn relative_frobenius_error_f32(reference: &[f32], actual: &[f32]) -> Result<f32> {
    if reference.len() != actual.len() {
        return Err(Error::InvalidInput(format!(
            "native-f32 relative error length mismatch: reference={}, actual={}",
            reference.len(),
            actual.len()
        )));
    }
    if !reference
        .iter()
        .chain(actual.iter())
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 relative error input contains a non-finite value".to_string(),
        ));
    }
    let mut difference = CompensatedSumF32::default();
    let mut scale = CompensatedSumF32::default();
    for (&expected, &observed) in reference.iter().zip(actual) {
        let delta = observed - expected;
        difference.add(delta * delta);
        scale.add(expected * expected);
    }
    Ok(difference.total().max(0.0).sqrt() / scale.total().max(f32::MIN_POSITIVE).sqrt())
}

pub(super) fn thin_metric_norm_f32(
    metric: &[f32],
    thin: &[f32],
    n: usize,
    m: usize,
) -> Result<f32> {
    let metric_thin = apply_square_to_thin_f32(metric, thin, n, m)?;
    let mut sum = CompensatedSumF32::default();
    for (&left, &right) in thin.iter().zip(&metric_thin) {
        sum.add(left * right);
    }
    let squared = sum.total();
    if !squared.is_finite() || squared < -64.0 * f32::EPSILON {
        return Err(Error::Numerical(format!(
            "native-f32 metric norm squared is invalid: {squared}"
        )));
    }
    Ok(squared.max(0.0).sqrt())
}
