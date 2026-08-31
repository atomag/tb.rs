use super::super::{BlockRangeF32, GxtbMullikenInputF32, ResidentSubspaceStepF32};
use super::gxtb_mulliken::{decode_mulliken_state, GxtbMullikenGraph};
use super::*;
use crate::error::{Error, Result};

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentDispatch {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) workgroups: [u32; 3],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resident_dispatch(
    context: &WebGpuContext,
    label: &'static str,
    entry_point: &'static str,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> Result<ResidentDispatch> {
    let pipeline = context.pipeline(find_kernel(entry_point)?);
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bind_group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        });
    Ok(ResidentDispatch {
        pipeline,
        bind_group,
        workgroups,
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct OccupiedSubspaceResident {
    n: usize,
    m: usize,
    level_shift_bits: u32,
    pivot_floor_bits: u32,
    applied_step_bits: u32,
    diagonal_floor_bits: u32,
    metric_host: Box<[f32]>,
    occupations_host: Box<[f32]>,
    blocks_host: Box<[[u32; 2]]>,
    _matrix_params: wgpu::Buffer,
    _optimizer_params: wgpu::Buffer,
    fock: wgpu::Buffer,
    _metric: wgpu::Buffer,
    q: wgpu::Buffer,
    _fock_q: wgpu::Buffer,
    _metric_q: wgpu::Buffer,
    projected: wgpu::Buffer,
    projected_eigenvalues: wgpu::Buffer,
    residual: wgpu::Buffer,
    _blocks: wgpu::Buffer,
    _direction: wgpu::Buffer,
    block_status: wgpu::Buffer,
    _trial: wgpu::Buffer,
    _metric_trial: wgpu::Buffer,
    _gram: wgpu::Buffer,
    _lower: wgpu::Buffer,
    cholesky_status_first: wgpu::Buffer,
    _q_first: wgpu::Buffer,
    cholesky_status_second: wgpu::Buffer,
    q_final: wgpu::Buffer,
    _occupations: wgpu::Buffer,
    density: wgpu::Buffer,
    mulliken_signature: Option<u64>,
    mulliken: Option<GxtbMullikenGraph>,
    mulliken_dispatch: Option<ResidentDispatch>,
    dispatches: Box<[ResidentDispatch]>,
}

fn resident_mulliken_signature(input: GxtbMullikenInputF32<'_>) -> u64 {
    #[inline]
    fn mix(state: &mut u64, value: u64) {
        *state ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15).rotate_left(17);
        *state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }

    let mut state = 0x243f_6a88_85a3_08d3_u64;
    for &value in input
        .overlap
        .iter()
        .chain(input.dipole_integrals)
        .chain(input.quadrupole_integrals)
        .chain(input.reference_shell)
        .chain(input.reference_atom)
    {
        mix(&mut state, u64::from(value.to_bits()));
    }
    for &value in input.ao_to_shell.iter().chain(input.ao_to_atom) {
        mix(&mut state, u64::from(value));
    }
    state
}

#[cfg(not(target_arch = "wasm32"))]
impl OccupiedSubspaceResident {
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        metric: &[f32],
        occupations: &[f32],
        blocks: &[[u32; 2]],
        n: usize,
        m: usize,
        level_shift: f32,
        pivot_floor: f32,
        applied_step: f32,
        diagonal_floor: f32,
        mulliken_signature: Option<u64>,
    ) -> bool {
        self.n == n
            && self.m == m
            && self.level_shift_bits == level_shift.to_bits()
            && self.pivot_floor_bits == pivot_floor.to_bits()
            && self.applied_step_bits == applied_step.to_bits()
            && self.diagonal_floor_bits == diagonal_floor.to_bits()
            && self.metric_host.as_ref() == metric
            && self.occupations_host.as_ref() == occupations
            && self.blocks_host.as_ref() == blocks
            && self.mulliken_signature == mulliken_signature
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        fock_values: &[f32],
        metric_values: &[f32],
        q_values: &[f32],
        occupations_values: &[f32],
        blocks_values: &[[u32; 2]],
        n: usize,
        m: usize,
        level_shift: f32,
        pivot_floor: f32,
        applied_step: f32,
        diagonal_floor: f32,
        mulliken_input: Option<GxtbMullikenInputF32<'_>>,
    ) -> Result<Self> {
        let fock =
            context.create_mutable_storage("resident occupied-subspace Fock", fock_values)?;
        let density = context.create_output::<f32>(
            "resident occupied-subspace density",
            n.checked_mul(n).ok_or_else(|| {
                Error::InvalidInput(
                    "resident occupied-subspace AO-square overflows usize".to_string(),
                )
            })?,
        )?;
        Self::new_with_buffers(
            context,
            &fock,
            &density,
            metric_values,
            q_values,
            occupations_values,
            blocks_values,
            n,
            m,
            level_shift,
            pivot_floor,
            applied_step,
            diagonal_floor,
            mulliken_input,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_buffers(
        context: &WebGpuContext,
        fock: &wgpu::Buffer,
        density: &wgpu::Buffer,
        metric_values: &[f32],
        q_values: &[f32],
        occupations_values: &[f32],
        blocks_values: &[[u32; 2]],
        n: usize,
        m: usize,
        level_shift: f32,
        pivot_floor: f32,
        applied_step: f32,
        diagonal_floor: f32,
        mulliken_input: Option<GxtbMullikenInputF32<'_>>,
    ) -> Result<Self> {
        let matrix_params_value = MatrixParamsGpu {
            n: to_u32(n, "resident subspace AO dimension")?,
            m: to_u32(m, "resident subspace occupied dimension")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let optimizer_params_value = OptimizerParamsGpu {
            n: matrix_params_value.n,
            m: matrix_params_value.m,
            block_count: to_u32(blocks_values.len(), "resident subspace block count")?,
            element_count: 0,
            level_shift,
            pivot_floor,
            applied_step,
            diagonal_floor,
        };
        let thin = n * m;
        let small = m * m;
        let block_status_len = blocks_values.len() * m;

        let matrix_params = context.create_uniform(
            "resident occupied-subspace matrix params",
            &matrix_params_value,
        );
        let optimizer_params = context.create_uniform(
            "resident occupied-subspace optimizer params",
            &optimizer_params_value,
        );
        let fock = fock.clone();
        let metric = context.create_storage("resident occupied-subspace metric", metric_values)?;
        let q = context.create_mutable_storage("resident occupied-subspace Q", q_values)?;
        let fock_q = context.create_output::<f32>("resident occupied-subspace FQ", thin)?;
        let metric_q = context.create_output::<f32>("resident occupied-subspace SQ", thin)?;
        let projected =
            context.create_output::<f32>("resident occupied-subspace projected Fock", small)?;
        let projected_eigenvalues =
            context.create_output::<f32>("resident occupied-subspace projected diagonal", m)?;
        let residual = context.create_output::<f32>("resident occupied-subspace residual", thin)?;
        let blocks = context.create_storage("resident occupied-subspace blocks", blocks_values)?;
        let direction =
            context.create_output::<f32>("resident occupied-subspace direction", thin)?;
        let block_status = context
            .create_output::<u32>("resident occupied-subspace block status", block_status_len)?;
        let trial = context.create_output::<f32>("resident occupied-subspace trial", thin)?;
        let metric_trial =
            context.create_output::<f32>("resident occupied-subspace metric trial", thin)?;
        let gram = context.create_output::<f32>("resident occupied-subspace Gram", small)?;
        let lower =
            context.create_output::<f32>("resident occupied-subspace Cholesky lower", small)?;
        let cholesky_status_first =
            context.create_output::<u32>("resident occupied-subspace Cholesky status first", 1)?;
        let q_first = context.create_output::<f32>("resident occupied-subspace Q first", thin)?;
        let cholesky_status_second =
            context.create_output::<u32>("resident occupied-subspace Cholesky status second", 1)?;
        let q_final = context.create_output::<f32>("resident occupied-subspace Q final", thin)?;
        let occupations =
            context.create_storage("resident occupied-subspace occupations", occupations_values)?;
        let density = density.clone();
        let mulliken_signature = mulliken_input.map(resident_mulliken_signature);
        let mulliken = mulliken_input
            .map(|input| context.prepare_gxtb_mulliken_graph(input, 1, n))
            .transpose()?;
        let mulliken_dispatch = mulliken
            .as_ref()
            .map(|graph| {
                resident_dispatch(
                    context,
                    "resident occupied-subspace Mulliken",
                    "gxtb_resident_mulliken_main",
                    &[
                        (0, &graph.params),
                        (1, &density),
                        (2, &density),
                        (3, &graph.integrals),
                        (4, &graph.owners),
                        (5, &graph.reference_shell),
                        (6, &graph.reference_atom),
                        (7, &graph.shell_output),
                        (8, &graph.atom_output),
                    ],
                    graph.dispatch,
                )
            })
            .transpose()?;

        let thin_groups = [
            div_ceil(matrix_params_value.m, 8),
            div_ceil(matrix_params_value.n, 8),
            1,
        ];
        let gram_groups = [
            div_ceil(matrix_params_value.m, 8),
            div_ceil(matrix_params_value.m, 8),
            1,
        ];
        let density_groups = [
            div_ceil(matrix_params_value.n, 8),
            div_ceil(matrix_params_value.n, 8),
            1,
        ];
        let mut dispatches = Vec::with_capacity(15);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace FQ",
            "thin_apply_main",
            &[(0, &matrix_params), (1, &fock), (2, &q), (8, &fock_q)],
            thin_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace SQ",
            "thin_apply_main",
            &[(0, &matrix_params), (1, &metric), (2, &q), (8, &metric_q)],
            thin_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace projected Fock",
            "thin_gram_main",
            &[(0, &matrix_params), (1, &q), (2, &fock_q), (9, &projected)],
            gram_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace residual and diagonal",
            "resident_subspace_residual_main",
            &[
                (0, &matrix_params),
                (1, &fock_q),
                (2, &metric_q),
                (3, &projected),
                (4, &residual),
                (5, &projected_eigenvalues),
            ],
            thin_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace block preconditioner",
            "block_precondition_main",
            &[
                (0, &optimizer_params),
                (1, &fock),
                (2, &metric),
                (3, &residual),
                (4, &projected_eigenvalues),
                (5, &blocks),
                (14, &direction),
                (17, &block_status),
            ],
            [
                optimizer_params_value.block_count,
                optimizer_params_value.m,
                1,
            ],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace trust trial",
            "trust_region_trial_main",
            &[
                (0, &optimizer_params),
                (6, &q),
                (7, &direction),
                (15, &trial),
            ],
            [
                div_ceil(to_u32(thin, "resident subspace thin extent")?, 64),
                1,
                1,
            ],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace metric trial",
            "thin_apply_main",
            &[
                (0, &matrix_params),
                (1, &metric),
                (2, &trial),
                (8, &metric_trial),
            ],
            thin_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace Gram first",
            "thin_gram_main",
            &[
                (0, &matrix_params),
                (1, &trial),
                (2, &metric_trial),
                (9, &gram),
            ],
            gram_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace Cholesky first",
            "small_cholesky_main",
            &[
                (0, &optimizer_params),
                (8, &gram),
                (16, &lower),
                (17, &cholesky_status_first),
            ],
            [1, 1, 1],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace retract first",
            "right_retract_main",
            &[
                (0, &optimizer_params),
                (6, &trial),
                (9, &lower),
                (18, &q_first),
            ],
            [div_ceil(matrix_params_value.n, 64), 1, 1],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace metric second",
            "thin_apply_main",
            &[
                (0, &matrix_params),
                (1, &metric),
                (2, &q_first),
                (8, &metric_trial),
            ],
            thin_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace Gram second",
            "thin_gram_main",
            &[
                (0, &matrix_params),
                (1, &q_first),
                (2, &metric_trial),
                (9, &gram),
            ],
            gram_groups,
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace Cholesky second",
            "small_cholesky_main",
            &[
                (0, &optimizer_params),
                (8, &gram),
                (16, &lower),
                (17, &cholesky_status_second),
            ],
            [1, 1, 1],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace retract second",
            "right_retract_main",
            &[
                (0, &optimizer_params),
                (6, &q_first),
                (9, &lower),
                (18, &q_final),
            ],
            [div_ceil(matrix_params_value.n, 64), 1, 1],
        )?);
        dispatches.push(resident_dispatch(
            context,
            "resident subspace density",
            "density_main",
            &[
                (0, &matrix_params),
                (1, &q_final),
                (4, &occupations),
                (10, &density),
            ],
            density_groups,
        )?);

        Ok(Self {
            n,
            m,
            level_shift_bits: level_shift.to_bits(),
            pivot_floor_bits: pivot_floor.to_bits(),
            applied_step_bits: applied_step.to_bits(),
            diagonal_floor_bits: diagonal_floor.to_bits(),
            metric_host: metric_values.into(),
            occupations_host: occupations_values.into(),
            blocks_host: blocks_values.into(),
            _matrix_params: matrix_params,
            _optimizer_params: optimizer_params,
            fock,
            _metric: metric,
            q,
            _fock_q: fock_q,
            _metric_q: metric_q,
            projected,
            projected_eigenvalues,
            residual,
            _blocks: blocks,
            _direction: direction,
            block_status,
            _trial: trial,
            _metric_trial: metric_trial,
            _gram: gram,
            _lower: lower,
            cholesky_status_first,
            _q_first: q_first,
            cholesky_status_second,
            q_final,
            _occupations: occupations,
            density,
            mulliken_signature,
            mulliken,
            mulliken_dispatch,
            dispatches: dispatches.into_boxed_slice(),
        })
    }

    pub(super) fn fock(&self) -> &wgpu::Buffer {
        &self.fock
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        &self.density
    }

    pub(super) fn q(&self) -> &wgpu::Buffer {
        &self.q
    }

    pub(super) fn q_final(&self) -> &wgpu::Buffer {
        &self.q_final
    }

    pub(super) fn residual(&self) -> &wgpu::Buffer {
        &self.residual
    }

    pub(super) fn projected(&self) -> &wgpu::Buffer {
        &self.projected
    }

    pub(super) fn projected_eigenvalues(&self) -> &wgpu::Buffer {
        &self.projected_eigenvalues
    }

    pub(super) fn block_status(&self) -> &wgpu::Buffer {
        &self.block_status
    }

    pub(super) fn cholesky_status_first(&self) -> &wgpu::Buffer {
        &self.cholesky_status_first
    }

    pub(super) fn cholesky_status_second(&self) -> &wgpu::Buffer {
        &self.cholesky_status_second
    }

    pub(super) fn encode_in_pass(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        for dispatch in self.dispatches.iter() {
            pass.set_pipeline(&dispatch.pipeline);
            pass.set_bind_group(0, &dispatch.bind_group, &[]);
            pass.dispatch_workgroups(
                dispatch.workgroups[0],
                dispatch.workgroups[1],
                dispatch.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
        if let Some(dispatch) = self.mulliken_dispatch.as_ref() {
            pass.set_pipeline(&dispatch.pipeline);
            pass.set_bind_group(0, &dispatch.bind_group, &[]);
            pass.dispatch_workgroups(
                dispatch.workgroups[0],
                dispatch.workgroups[1],
                dispatch.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_rollover(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(
            &self.q_final,
            0,
            &self.q,
            0,
            (self.n * self.m * size_of::<f32>()) as u64,
        );
    }
}

fn validate_resident_subspace_input(
    fock: &[f32],
    metric: &[f32],
    q: &[f32],
    occupations: &[f32],
    blocks: &[BlockRangeF32],
    n: usize,
    m: usize,
) -> Result<Vec<[u32; 2]>> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("resident occupied-subspace AO-square overflows usize".to_string())
    })?;
    let thin = n.checked_mul(m).ok_or_else(|| {
        Error::InvalidInput("resident occupied-subspace thin extent overflows usize".to_string())
    })?;
    if n == 0
        || m == 0
        || m > n
        || fock.len() != square
        || metric.len() != square
        || q.len() != thin
        || occupations.len() != m
        || blocks.is_empty()
        || !fock
            .iter()
            .chain(metric)
            .chain(q)
            .chain(occupations)
            .all(|value| value.is_finite())
        || occupations.iter().any(|&value| value < 0.0)
    {
        return Err(Error::InvalidInput(
            "resident occupied-subspace inputs have inconsistent extents or non-finite values"
                .to_string(),
        ));
    }
    let mut packed = Vec::with_capacity(blocks.len());
    let mut expected_start = 0usize;
    for (index, block) in blocks.iter().copied().enumerate() {
        let end = block.start.checked_add(block.len).ok_or_else(|| {
            Error::InvalidInput(format!(
                "resident occupied-subspace block {index} range overflows usize"
            ))
        })?;
        if block.start != expected_start || block.len == 0 || block.len > 16 || end > n {
            return Err(Error::InvalidInput(format!(
                "resident occupied-subspace block {index} range {}..{end} does not form a contiguous partition of 0..{n}",
                block.start
            )));
        }
        packed.push([
            to_u32(block.start, "resident subspace block start")?,
            to_u32(block.len, "resident subspace block length")?,
        ]);
        expected_start = end;
    }
    if expected_start != n {
        return Err(Error::InvalidInput(format!(
            "resident occupied-subspace blocks cover 0..{expected_start}, expected 0..{n}"
        )));
    }
    Ok(packed)
}

impl WebGpuContext {
    /// Apply one warm-started occupied-subspace correction, two-pass CholeskyQR,
    /// and density construction through one resident WebGPU submission.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn occupied_subspace_step_resident_f32(
        &self,
        fock: &[f32],
        metric: &[f32],
        q: &[f32],
        occupations: &[f32],
        blocks: &[BlockRangeF32],
        n: usize,
        m: usize,
        level_shift: f32,
        pivot_floor: f32,
        applied_step: f32,
        diagonal_floor: f32,
    ) -> Result<ResidentSubspaceStepF32> {
        self.occupied_subspace_mulliken_step_resident_f32(
            fock,
            metric,
            q,
            occupations,
            blocks,
            n,
            m,
            level_shift,
            pivot_floor,
            applied_step,
            diagonal_floor,
            None,
        )
    }

    /// Apply one resident occupied-subspace correction and optionally project
    /// the resulting density to shell/atom state in the same command buffer.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn occupied_subspace_mulliken_step_resident_f32(
        &self,
        fock: &[f32],
        metric: &[f32],
        q: &[f32],
        occupations: &[f32],
        blocks: &[BlockRangeF32],
        n: usize,
        m: usize,
        level_shift: f32,
        pivot_floor: f32,
        applied_step: f32,
        diagonal_floor: f32,
        mulliken_input: Option<GxtbMullikenInputF32<'_>>,
    ) -> Result<ResidentSubspaceStepF32> {
        let packed_blocks =
            validate_resident_subspace_input(fock, metric, q, occupations, blocks, n, m)?;
        if !level_shift.is_finite()
            || level_shift < 0.0
            || !pivot_floor.is_finite()
            || pivot_floor <= 0.0
            || !applied_step.is_finite()
            || applied_step < 0.0
            || !diagonal_floor.is_finite()
            || diagonal_floor <= 0.0
        {
            return Err(Error::InvalidInput(
                "resident occupied-subspace solver parameters are invalid".to_string(),
            ));
        }
        let requested_mulliken_signature = mulliken_input.map(resident_mulliken_signature);
        let mut resident_guard = self
            .occupied_subspace_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = resident_guard
            .as_ref()
            .map(|resident| {
                !resident.matches(
                    metric,
                    occupations,
                    &packed_blocks,
                    n,
                    m,
                    level_shift,
                    pivot_floor,
                    applied_step,
                    diagonal_floor,
                    requested_mulliken_signature,
                )
            })
            .unwrap_or(true);
        if rebuild {
            *resident_guard = Some(OccupiedSubspaceResident::new(
                self,
                fock,
                metric,
                q,
                occupations,
                &packed_blocks,
                n,
                m,
                level_shift,
                pivot_floor,
                applied_step,
                diagonal_floor,
                mulliken_input,
            )?);
        } else {
            let resident = resident_guard
                .as_ref()
                .expect("resident occupied-subspace graph exists");
            self.write_buffer(&resident.fock, 0, bytemuck::cast_slice(fock));
            self.write_buffer(&resident.q, 0, bytemuck::cast_slice(q));
        }
        let resident = resident_guard
            .as_ref()
            .expect("resident occupied-subspace graph initialized above");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident occupied-subspace correction graph"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident occupied-subspace correction graph"),
                ..Default::default()
            });
            resident.encode_in_pass(self, &mut pass);
        }
        resident.encode_rollover(&mut encoder);
        let thin = n * m;
        let square = n * n;
        let small = m * m;
        let block_status_len = blocks.len() * m;
        let mut sources = Vec::with_capacity(10);
        sources.extend([
            (&resident.q_final, thin * size_of::<f32>()),
            (&resident.density, square * size_of::<f32>()),
            (&resident.residual, thin * size_of::<f32>()),
            (&resident.projected, small * size_of::<f32>()),
            (&resident.projected_eigenvalues, m * size_of::<f32>()),
            (&resident.block_status, block_status_len * size_of::<u32>()),
            (&resident.cholesky_status_first, size_of::<u32>()),
            (&resident.cholesky_status_second, size_of::<u32>()),
        ]);
        if let Some(graph) = resident.mulliken.as_ref() {
            sources.push((
                &graph.shell_output,
                graph.shell_count * size_of::<[f32; 4]>(),
            ));
            sources.push((
                &graph.atom_output,
                graph.atom_count * size_of::<super::gxtb_mulliken::AtomMullikenStateGpu>(),
            ));
        }
        self.begin_readback_many(
            encoder,
            &sources,
            "resident occupied-subspace outputs",
        )?
        .wait_decode(|slices| {
            let block_status = pod_slice_from_bytes::<u32>(
                slices[5],
                block_status_len,
                "resident occupied-subspace block status",
            )?;
            if let Some((task, code)) = block_status
                .iter()
                .copied()
                .enumerate()
                .find(|(_, code)| *code != 0)
            {
                return Err(Error::Numerical(format!(
                    "resident occupied-subspace block task {task} returned status {code}"
                )));
            }
            let first_status = pod_slice_from_bytes::<u32>(
                slices[6],
                1,
                "resident occupied-subspace first Cholesky status",
            )?[0];
            let second_status = pod_slice_from_bytes::<u32>(
                slices[7],
                1,
                "resident occupied-subspace second Cholesky status",
            )?[0];
            if first_status != 0 || second_status != 0 {
                return Err(Error::Numerical(format!(
                    "resident occupied-subspace Cholesky statuses are first={first_status}, second={second_status}"
                )));
            }
            let mut projected_fock = pod_vec_from_bytes::<f32>(
                slices[3],
                small,
                "resident occupied-subspace projected Fock",
            )?;
            for row in 0..m {
                for col in (row + 1)..m {
                    let value = 0.5
                        * (projected_fock[row * m + col]
                            + projected_fock[col * m + row]);
                    projected_fock[row * m + col] = value;
                    projected_fock[col * m + row] = value;
                }
            }
            Ok(ResidentSubspaceStepF32 {
                q: pod_vec_from_bytes::<f32>(
                    slices[0],
                    thin,
                    "resident occupied-subspace Q",
                )?,
                density: pod_vec_from_bytes::<f32>(
                    slices[1],
                    square,
                    "resident occupied-subspace density",
                )?,
                residual: pod_vec_from_bytes::<f32>(
                    slices[2],
                    thin,
                    "resident occupied-subspace residual",
                )?,
                projected_fock,
                projected_eigenvalues: pod_vec_from_bytes::<f32>(
                    slices[4],
                    m,
                    "resident occupied-subspace projected diagonal",
                )?,
                mulliken: resident
                    .mulliken
                    .as_ref()
                    .map(|graph| {
                        decode_mulliken_state(
                            slices[8],
                            slices[9],
                            graph.shell_count,
                            graph.atom_count,
                        )
                    })
                    .transpose()?,
            })
        })
    }
}
