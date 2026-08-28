use super::super::{CompensatedSumF32, MetricResidualF32};
use super::*;
use crate::error::{Error, Result};

fn checked_len(rows: usize, cols: usize, label: &str) -> Result<usize> {
    rows.checked_mul(cols).ok_or_else(|| {
        Error::InvalidInput(format!(
            "WebGPU {label} shape ({rows},{cols}) overflows usize"
        ))
    })
}

fn validate_matrix(values: &[f32], rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = checked_len(rows, cols, label)?;
    if expected == 0 || values.len() != expected || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "WebGPU {label} requires {expected} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

impl WebGpuContext {
    /// Multiply two row-major `n × n` matrices on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn square_matmul_f32(&self, lhs: &[f32], rhs: &[f32], n: usize) -> Result<Vec<f32>> {
        validate_matrix(lhs, n, n, "square-matmul lhs")?;
        validate_matrix(rhs, n, n, "square-matmul rhs")?;
        let len = checked_len(n, n, "square-matmul output")?;
        let params = MatrixParamsGpu {
            n: to_u32(n, "square-matmul dimension")?,
            m: 0,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("square-matmul params", &params);
        let lhs_buffer = self.create_storage("square-matmul lhs", lhs)?;
        let rhs_buffer = self.create_storage("square-matmul rhs", rhs)?;
        let output = self.create_output::<f32>("square-matmul output", len)?;
        self.dispatch(
            find_kernel("square_matmul_main")?,
            &[
                (0, &params_buffer),
                (1, &lhs_buffer),
                (2, &rhs_buffer),
                (7, &output),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        self.readback(&output, len, "square-matmul output")
    }

    /// Apply a row-major `n × n` matrix to an `n × m` thin matrix on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn apply_square_to_thin_f32(
        &self,
        matrix: &[f32],
        thin: &[f32],
        n: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        validate_matrix(matrix, n, n, "thin-apply matrix")?;
        validate_matrix(thin, n, m, "thin-apply input")?;
        let len = checked_len(n, m, "thin-apply output")?;
        let params = MatrixParamsGpu {
            n: to_u32(n, "thin-apply AO dimension")?,
            m: to_u32(m, "thin-apply column count")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("thin-apply params", &params);
        let matrix_buffer = self.create_storage("thin-apply matrix", matrix)?;
        let thin_buffer = self.create_storage("thin-apply input", thin)?;
        let output = self.create_output::<f32>("thin-apply output", len)?;
        self.dispatch(
            find_kernel("thin_apply_main")?,
            &[
                (0, &params_buffer),
                (1, &matrix_buffer),
                (2, &thin_buffer),
                (8, &output),
            ],
            [div_ceil(params.m, 8), div_ceil(params.n, 8), 1],
        );
        self.readback(&output, len, "thin-apply output")
    }

    /// Compute `leftᵀ right` for two `n × m` thin matrices on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn thin_gram_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        validate_matrix(left, n, m, "thin-Gram lhs")?;
        validate_matrix(right, n, m, "thin-Gram rhs")?;
        let len = checked_len(m, m, "thin-Gram output")?;
        let params = MatrixParamsGpu {
            n: to_u32(n, "thin-Gram AO dimension")?,
            m: to_u32(m, "thin-Gram column count")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("thin-Gram params", &params);
        let left_buffer = self.create_storage("thin-Gram lhs", left)?;
        let right_buffer = self.create_storage("thin-Gram rhs", right)?;
        let output = self.create_output::<f32>("thin-Gram output", len)?;
        self.dispatch(
            find_kernel("thin_gram_main")?,
            &[
                (0, &params_buffer),
                (1, &left_buffer),
                (2, &right_buffer),
                (9, &output),
            ],
            [div_ceil(params.m, 8), div_ceil(params.m, 8), 1],
        );
        self.readback(&output, len, "thin-Gram output")
    }

    /// Evaluate `G = FQ - SQ(QᵀFQ)` through the Slang-generated WebGPU kernels.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn metric_residual_f32(
        &self,
        fock: &[f32],
        metric: &[f32],
        q: &[f32],
        n: usize,
        m: usize,
    ) -> Result<MetricResidualF32> {
        validate_matrix(fock, n, n, "metric-residual Fock")?;
        validate_matrix(metric, n, n, "metric-residual metric")?;
        validate_matrix(q, n, m, "metric-residual Q")?;

        let fock_times_q = self.apply_square_to_thin_f32(fock, q, n, m)?;
        let metric_times_q = self.apply_square_to_thin_f32(metric, q, n, m)?;
        let mut projected_fock = self.thin_gram_f32(q, &fock_times_q, n, m)?;
        for row in 0..m {
            for col in (row + 1)..m {
                let value = 0.5 * (projected_fock[row * m + col] + projected_fock[col * m + row]);
                projected_fock[row * m + col] = value;
                projected_fock[col * m + row] = value;
            }
        }

        let len = checked_len(n, m, "metric-residual output")?;
        let params = MatrixParamsGpu {
            n: to_u32(n, "metric-residual AO dimension")?,
            m: to_u32(m, "metric-residual subspace dimension")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("metric-residual params", &params);
        let fock_q_buffer = self.create_storage("metric-residual FQ", &fock_times_q)?;
        let metric_q_buffer = self.create_storage("metric-residual SQ", &metric_times_q)?;
        let projected_buffer =
            self.create_storage("metric-residual projected Fock", &projected_fock)?;
        let output = self.create_output::<f32>("metric-residual output", len)?;
        self.dispatch(
            find_kernel("metric_residual_main")?,
            &[
                (0, &params_buffer),
                (1, &fock_q_buffer),
                (2, &metric_q_buffer),
                (3, &projected_buffer),
                (11, &output),
            ],
            [div_ceil(params.m, 8), div_ceil(params.n, 8), 1],
        );
        let residual = self.readback::<f32>(&output, len, "metric-residual output")?;
        let metric_projection =
            super::super::matmul_f32(&metric_times_q, n, m, &projected_fock, m)?;

        let mut residual_norm = CompensatedSumF32::default();
        let mut denominator_left = CompensatedSumF32::default();
        let mut denominator_right = CompensatedSumF32::default();
        let mut max_abs = 0.0_f32;
        for index in 0..len {
            max_abs = max_abs.max(residual[index].abs());
            residual_norm.add(residual[index] * residual[index]);
            denominator_left.add(fock_times_q[index] * fock_times_q[index]);
            denominator_right.add(metric_projection[index] * metric_projection[index]);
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
}
