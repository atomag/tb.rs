use super::super::{
    metric_orthogonality_error_f32, BlockRangeF32, RetractedSubspaceF32, RetractionReportF32,
};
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
    /// Apply the local shifted block preconditioner through the Slang optimizer kernel.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn block_precondition_direction_f32(
        &self,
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
        validate_matrix(fock, n, n, "block-preconditioner Fock")?;
        validate_matrix(metric, n, n, "block-preconditioner metric")?;
        validate_matrix(residual, n, m, "block-preconditioner residual")?;
        if blocks.is_empty()
            || projected_eigenvalues.len() != m
            || !projected_eigenvalues.iter().all(|value| value.is_finite())
            || !level_shift.is_finite()
            || level_shift < 0.0
            || !pivot_floor.is_finite()
            || pivot_floor <= 0.0
        {
            return Err(Error::InvalidInput(
                "WebGPU block preconditioner has invalid blocks, eigenvalues, shift, or pivot floor"
                    .to_string(),
            ));
        }
        let mut packed_blocks = Vec::with_capacity(blocks.len());
        for (index, block) in blocks.iter().copied().enumerate() {
            let end = block.start.checked_add(block.len).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "WebGPU block-preconditioner block {index} range overflows usize"
                ))
            })?;
            if block.len == 0 || block.len > 16 || end > n {
                return Err(Error::InvalidInput(format!(
                    "WebGPU block-preconditioner block {index} range {}..{end} is invalid for n={n}; maximum block length is 16",
                    block.start
                )));
            }
            packed_blocks.push([
                to_u32(block.start, "block start")?,
                to_u32(block.len, "block length")?,
            ]);
        }
        let params = OptimizerParamsGpu {
            n: to_u32(n, "block-preconditioner AO dimension")?,
            m: to_u32(m, "block-preconditioner orbital count")?,
            block_count: to_u32(blocks.len(), "block-preconditioner block count")?,
            element_count: 0,
            level_shift,
            pivot_floor,
            applied_step: 0.0,
            diagonal_floor: 0.0,
        };
        let len = checked_len(n, m, "block-preconditioner direction")?;
        let status_len = checked_len(blocks.len(), m, "block-preconditioner status")?;
        let params_buffer = self.create_uniform("block-preconditioner params", &params);
        let fock_buffer = self.create_storage("block-preconditioner Fock", fock)?;
        let metric_buffer = self.create_storage("block-preconditioner metric", metric)?;
        let residual_buffer = self.create_storage("block-preconditioner residual", residual)?;
        let eigenvalue_buffer = self.create_storage(
            "block-preconditioner projected eigenvalues",
            projected_eigenvalues,
        )?;
        let block_buffer = self.create_storage("block-preconditioner blocks", &packed_blocks)?;
        let direction_output = self.create_output::<f32>("block-preconditioner direction", len)?;
        self.queue.write_buffer(
            &direction_output,
            0,
            bytemuck::cast_slice(&vec![0.0_f32; len]),
        );
        let status_output = self.create_output::<u32>("block-preconditioner status", status_len)?;
        self.dispatch(
            find_kernel("block_precondition_main")?,
            &[
                (0, &params_buffer),
                (1, &fock_buffer),
                (2, &metric_buffer),
                (3, &residual_buffer),
                (4, &eigenvalue_buffer),
                (5, &block_buffer),
                (14, &direction_output),
                (17, &status_output),
            ],
            [params.block_count, params.m, 1],
        );
        let status =
            self.readback::<u32>(&status_output, status_len, "block-preconditioner status")?;
        if let Some((task, code)) = status
            .iter()
            .copied()
            .enumerate()
            .find(|(_, code)| *code != 0)
        {
            return Err(Error::Numerical(format!(
                "WebGPU block preconditioner task {task} returned status {code}"
            )));
        }
        self.readback(&direction_output, len, "block-preconditioner direction")
    }

    /// Factor a small symmetric positive-definite Gram matrix on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn small_cholesky_lower_f32(
        &self,
        gram: &[f32],
        m: usize,
        diagonal_floor: f32,
    ) -> Result<(Vec<f32>, f32)> {
        validate_matrix(gram, m, m, "small-Cholesky Gram")?;
        if !diagonal_floor.is_finite() || diagonal_floor <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "WebGPU small-Cholesky diagonal floor must be positive and finite, got {diagonal_floor}"
            )));
        }
        let params = OptimizerParamsGpu {
            n: 0,
            m: to_u32(m, "small-Cholesky dimension")?,
            block_count: 0,
            element_count: 0,
            level_shift: 0.0,
            pivot_floor: 0.0,
            applied_step: 0.0,
            diagonal_floor,
        };
        let params_buffer = self.create_uniform("small-Cholesky params", &params);
        let gram_buffer = self.create_storage("small-Cholesky Gram", gram)?;
        let lower_output = self.create_output::<f32>("small-Cholesky lower", m * m)?;
        let status_output = self.create_output::<u32>("small-Cholesky status", 1)?;
        self.dispatch(
            find_kernel("small_cholesky_main")?,
            &[
                (0, &params_buffer),
                (8, &gram_buffer),
                (16, &lower_output),
                (17, &status_output),
            ],
            [1, 1, 1],
        );
        let status = self.readback::<u32>(&status_output, 1, "small-Cholesky status")?[0];
        if status != 0 {
            return Err(Error::Numerical(format!(
                "WebGPU small-Cholesky failed at one-based pivot {status}"
            )));
        }
        let lower = self.readback::<f32>(&lower_output, m * m, "small-Cholesky lower")?;
        let minimum_diagonal = (0..m)
            .map(|index| lower[index * m + index])
            .fold(f32::INFINITY, f32::min);
        Ok((lower, minimum_diagonal))
    }

    /// Apply the right triangular retraction `Q L^{-T}` on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn right_retract_lower_f32(
        &self,
        q: &[f32],
        lower: &[f32],
        n: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        validate_matrix(q, n, m, "right-retraction Q")?;
        validate_matrix(lower, m, m, "right-retraction lower factor")?;
        for index in 0..m {
            let diagonal = lower[index * m + index];
            if !diagonal.is_finite() || diagonal <= 0.0 {
                return Err(Error::Numerical(format!(
                    "WebGPU right-retraction diagonal {index} is invalid: {diagonal}"
                )));
            }
        }
        let params = OptimizerParamsGpu {
            n: to_u32(n, "right-retraction AO dimension")?,
            m: to_u32(m, "right-retraction column count")?,
            block_count: 0,
            element_count: 0,
            level_shift: 0.0,
            pivot_floor: 0.0,
            applied_step: 0.0,
            diagonal_floor: 0.0,
        };
        let params_buffer = self.create_uniform("right-retraction params", &params);
        let q_buffer = self.create_storage("right-retraction Q", q)?;
        let lower_buffer = self.create_storage("right-retraction lower", lower)?;
        let output = self.create_output::<f32>("right-retraction output", n * m)?;
        self.dispatch(
            find_kernel("right_retract_main")?,
            &[
                (0, &params_buffer),
                (6, &q_buffer),
                (9, &lower_buffer),
                (18, &output),
            ],
            [div_ceil(params.n, 64), 1, 1],
        );
        self.readback(&output, n * m, "right-retraction output")
    }

    /// Perform two WebGPU CholeskyQR retraction passes against the supplied metric.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn metric_retract_cholesky2_f32(
        &self,
        metric: &[f32],
        trial_q: &[f32],
        n: usize,
        m: usize,
        diagonal_floor: f32,
    ) -> Result<RetractedSubspaceF32> {
        validate_matrix(metric, n, n, "metric retraction metric")?;
        validate_matrix(trial_q, n, m, "metric retraction trial Q")?;
        let before = metric_orthogonality_error_f32(metric, trial_q, n, m)?;

        let metric_first = self.apply_square_to_thin_f32(metric, trial_q, n, m)?;
        let gram_first = self.thin_gram_f32(trial_q, &metric_first, n, m)?;
        let (lower_first, minimum_first) =
            self.small_cholesky_lower_f32(&gram_first, m, diagonal_floor)?;
        let first = self.right_retract_lower_f32(trial_q, &lower_first, n, m)?;
        let after_first_pass = metric_orthogonality_error_f32(metric, &first, n, m)?;

        let metric_second = self.apply_square_to_thin_f32(metric, &first, n, m)?;
        let gram_second = self.thin_gram_f32(&first, &metric_second, n, m)?;
        let (lower_second, minimum_second) =
            self.small_cholesky_lower_f32(&gram_second, m, diagonal_floor)?;
        let second = self.right_retract_lower_f32(&first, &lower_second, n, m)?;
        let after_second_pass = metric_orthogonality_error_f32(metric, &second, n, m)?;

        Ok(RetractedSubspaceF32 {
            q: second,
            report: RetractionReportF32 {
                before,
                after_first_pass,
                after_second_pass,
                minimum_cholesky_diagonal: minimum_first.min(minimum_second),
            },
        })
    }

    /// Evaluate elementwise acceptance partials `(Δ², ref², aux0², aux1²)` on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn invariant_elementwise_f32(
        &self,
        reference: &[f32],
        candidate: &[f32],
        aux0: &[f32],
        aux1: &[f32],
    ) -> Result<Vec<[f32; 4]>> {
        let len = reference.len();
        if len == 0
            || candidate.len() != len
            || aux0.len() != len
            || aux1.len() != len
            || !reference
                .iter()
                .chain(candidate)
                .chain(aux0)
                .chain(aux1)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU invariant partial inputs require equal nonempty finite arrays".to_string(),
            ));
        }
        let params = OptimizerParamsGpu {
            n: 0,
            m: 0,
            block_count: 0,
            element_count: to_u32(len, "invariant element count")?,
            level_shift: 0.0,
            pivot_floor: 0.0,
            applied_step: 0.0,
            diagonal_floor: 0.0,
        };
        let params_buffer = self.create_uniform("invariant params", &params);
        let reference_buffer = self.create_storage("invariant reference", reference)?;
        let candidate_buffer = self.create_storage("invariant candidate", candidate)?;
        let aux0_buffer = self.create_storage("invariant aux0", aux0)?;
        let aux1_buffer = self.create_storage("invariant aux1", aux1)?;
        let output = self.create_output::<[f32; 4]>("invariant partials", len)?;
        self.dispatch(
            find_kernel("invariant_elementwise_main")?,
            &[
                (0, &params_buffer),
                (10, &reference_buffer),
                (11, &candidate_buffer),
                (12, &aux0_buffer),
                (13, &aux1_buffer),
                (19, &output),
            ],
            [div_ceil(params.element_count, 64), 1, 1],
        );
        self.readback(&output, len, "invariant partials")
    }
}
