use super::*;
use crate::scf::fock_diis::{FockDiisSettings, GxtbScfPolicy};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentFockDiisParamsGpu {
    vector_len: u32,
    max_vectors: u32,
    first_history_cycle: u32,
    start_cycle: u32,
    simple_damping: f32,
    reserved0: f32,
    matrix_n: u32,
    history_vector_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentFockDiisStateGpu {
    cycle: u32,
    history_len: u32,
    head: u32,
    flags: u32,
    error_rmsd: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResidentFockDiisStepF32 {
    pub(crate) mixed_fock: Vec<f32>,
    pub(crate) cycle: usize,
    pub(crate) history_len: usize,
    pub(crate) error_rmsd: f32,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) solve_succeeded: bool,
}

pub(super) struct ResidentFockDiisGraph {
    settings: FockDiisSettings,
    vector_len: usize,
    matrix_n: usize,
    max_vectors: usize,
    state: wgpu::Buffer,
    current_fock: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    previous_mixed_fock: wgpu::Buffer,
    latest_error: wgpu::Buffer,
    _raw_history: wgpu::Buffer,
    _error_history: wgpu::Buffer,
    _gram_history: wgpu::Buffer,
    /// Residual, history and Gram-row partials over element groups, the
    /// single-group reduction and solve, then the element-parallel mix.
    stages: [resident_dispatch::ResidentDispatch; 3],
}

/// Elements reduced by one residual group (`ELEMENTS_PER_GROUP` in WGSL).
const DIIS_ELEMENTS_PER_GROUP: usize = 2048;
/// Compensated partial sums per group (`PARTIAL_SLOTS` in WGSL).
const DIIS_PARTIAL_SLOTS: usize = 8;

impl ResidentFockDiisGraph {
    pub(super) fn new(
        context: &WebGpuContext,
        vector_len: usize,
        settings: FockDiisSettings,
    ) -> Result<Self> {
        let current_fock = context.create_mutable_readback_storage(
            "resident full-Fock DIIS current",
            &vec![0.0_f32; vector_len],
        )?;
        Self::new_with_current(context, &current_fock, vector_len, settings)
    }

    pub(super) fn new_with_current(
        context: &WebGpuContext,
        current_fock: &wgpu::Buffer,
        vector_len: usize,
        settings: FockDiisSettings,
    ) -> Result<Self> {
        Self::new_with_layout(context, current_fock, vector_len, 0, settings)
    }

    /// Symmetric AO Focks share each off-diagonal history entry. The current,
    /// previous and latest-error planes retain their public dense layout.
    pub(super) fn new_symmetric_with_current(
        context: &WebGpuContext,
        current_fock: &wgpu::Buffer,
        n: usize,
        settings: FockDiisSettings,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("symmetric DIIS AO extent overflows usize".into())
        })?;
        Self::new_with_layout(context, current_fock, square, n, settings)
    }

    fn new_with_layout(
        context: &WebGpuContext,
        current_fock: &wgpu::Buffer,
        vector_len: usize,
        matrix_n: usize,
        settings: FockDiisSettings,
    ) -> Result<Self> {
        let max_vectors = settings.max_vectors.max(1);
        // Cycle one has no residual; its history slot would never be written.
        if vector_len == 0 || max_vectors > 7 || settings.first_history_cycle < 2 {
            return Err(Error::InvalidInput(
                "resident full-Fock DIIS requires a nonempty vector, at most seven history vectors and history from cycle two"
                    .to_string(),
            ));
        }
        let current_bytes = vector_len.checked_mul(size_of::<f32>()).ok_or_else(|| {
            Error::InvalidInput("DIIS current byte extent overflows usize".into())
        })?;
        if current_fock.size() != current_bytes as u64 {
            return Err(Error::InvalidInput(
                "DIIS current buffer has inconsistent extent".into(),
            ));
        }
        let history_vector_len = if matrix_n == 0 {
            vector_len
        } else {
            matrix_n
                .checked_add(1)
                .and_then(|next| matrix_n.checked_mul(next))
                .map(|twice| twice / 2)
                .ok_or_else(|| {
                    Error::InvalidInput("triangular DIIS extent overflows usize".into())
                })?
        };
        let history_extent = history_vector_len.checked_mul(max_vectors).ok_or_else(|| {
            Error::InvalidInput("resident DIIS history extent overflows usize".to_string())
        })?;
        let vector_state_extent = vector_len.checked_mul(2).ok_or_else(|| {
            Error::InvalidInput("resident DIIS vector-state extent overflows usize".to_string())
        })?;
        let error_history_extent = history_extent.checked_mul(2).ok_or_else(|| {
            Error::InvalidInput("resident DIIS error-history extent overflows usize".to_string())
        })?;
        let params = ResidentFockDiisParamsGpu {
            vector_len: to_u32(vector_len, "resident DIIS vector length")?,
            max_vectors: to_u32(max_vectors, "resident DIIS history length")?,
            first_history_cycle: to_u32(
                settings.first_history_cycle.max(1),
                "resident DIIS first history cycle",
            )?,
            start_cycle: to_u32(settings.start_cycle.max(1), "resident DIIS start cycle")?,
            simple_damping: settings.simple_damping.clamp(0.0, 1.0) as f32,
            reserved0: 0.0,
            matrix_n: to_u32(matrix_n, "symmetric DIIS dimension")?,
            history_vector_len: to_u32(history_vector_len, "DIIS history vector length")?,
        };
        let params_buffer = context.create_uniform("resident full-Fock DIIS params", &params);
        let state = context.create_mutable_readback_storage(
            "resident full-Fock DIIS state",
            &[ResidentFockDiisStateGpu::zeroed()],
        )?;
        let current_fock = current_fock.clone();
        let previous_mixed_fock = context.create_mutable_readback_storage(
            "resident full-Fock DIIS previous",
            &vec![0.0_f32; vector_state_extent],
        )?;
        let latest_error = context.create_mutable_storage(
            "resident full-Fock DIIS error",
            &vec![0.0_f32; vector_state_extent],
        )?;
        let raw_history = context.create_mutable_storage(
            "resident full-Fock DIIS raw history",
            &vec![0.0_f32; history_extent],
        )?;
        // History length starts at zero, so this storage need not be initialized.
        let error_history = context.create_output::<f32>(
            "resident full-Fock DIIS error history",
            error_history_extent,
        )?;
        let coefficients = context.create_mutable_readback_storage(
            "resident full-Fock DIIS coefficients",
            &vec![0.0_f32; max_vectors],
        )?;
        let gram_history = context.create_output::<[f32; 2]>(
            "resident full-Fock DIIS Gram history",
            max_vectors * max_vectors + max_vectors,
        )?;
        let groups = vector_len.div_ceil(DIIS_ELEMENTS_PER_GROUP);
        let partials = context.create_output::<[f32; 2]>(
            "resident full-Fock DIIS partials",
            groups * DIIS_PARTIAL_SLOTS,
        )?;
        let stages = [
            resident_dispatch::resident_dispatch(
                context, "resident DIIS residual and Gram partials", "resident_fock_diis_error_main",
                &[(0, &params_buffer), (1, &state), (2, &current_fock), (3, &previous_mixed_fock),
                  (4, &latest_error), (5, &raw_history), (6, &error_history), (9, &partials)],
                linear_workgroups_2d(to_u32(groups, "resident DIIS groups")?),
            )?,
            resident_dispatch::resident_dispatch(
                context, "resident DIIS solve", "resident_fock_diis_main",
                &[(0, &params_buffer), (1, &state), (7, &coefficients), (8, &gram_history),
                  (9, &partials)],
                [1, 1, 1],
            )?,
            resident_dispatch::resident_dispatch(
                context, "resident AO Fock mixing", "resident_fock_diis_mix_main",
                &[(0, &params_buffer), (1, &state), (2, &current_fock),
                  (3, &previous_mixed_fock), (4, &latest_error), (5, &raw_history),
                  (8, &gram_history)],
                linear_workgroups_2d(div_ceil(params.vector_len, 256)),
            )?,
        ];
        Ok(Self {
            settings,
            vector_len,
            matrix_n,
            max_vectors,
            state,
            current_fock,
            coefficients,
            previous_mixed_fock,
            latest_error,
            _raw_history: raw_history,
            _error_history: error_history,
            _gram_history: gram_history,
            stages,
        })
    }

    fn matches_common(&self, vector_len: usize, settings: &FockDiisSettings) -> bool {
        self.vector_len == vector_len
            && self.max_vectors == settings.max_vectors.max(1)
            && self.settings.first_history_cycle.max(1) == settings.first_history_cycle.max(1)
            && self.settings.start_cycle.max(1) == settings.start_cycle.max(1)
            && (self.settings.simple_damping.clamp(0.0, 1.0) as f32).to_bits()
                == (settings.simple_damping.clamp(0.0, 1.0) as f32).to_bits()
    }

    pub(super) fn matches(&self, vector_len: usize, settings: &FockDiisSettings) -> bool {
        self.matrix_n == 0 && self.matches_common(vector_len, settings)
    }

    pub(super) fn matches_symmetric(&self, n: usize, settings: &FockDiisSettings) -> bool {
        self.matrix_n == n
            && n.checked_mul(n)
                .is_some_and(|square| self.matches_common(square, settings))
    }

    pub(super) fn clear_history(&self, context: &WebGpuContext) {
        context.write_buffer(
            &self.state,
            0,
            bytemuck::bytes_of(&ResidentFockDiisStateGpu::zeroed()),
        );
    }

    pub(super) fn current_fock(&self) -> &wgpu::Buffer {
        &self.current_fock
    }

    pub(super) fn state(&self) -> &wgpu::Buffer {
        &self.state
    }

    pub(super) fn previous_mixed_fock(&self) -> &wgpu::Buffer {
        &self.previous_mixed_fock
    }

    pub(super) fn latest_error(&self) -> &wgpu::Buffer {
        &self.latest_error
    }

    pub(super) fn coefficients(&self) -> &wgpu::Buffer {
        &self.coefficients
    }

    pub(super) fn vector_len(&self) -> usize {
        self.vector_len
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.extend(self.stages.iter().map(|stage| ResidentDispatchIndirectArgs::from(stage.workgroups)));
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        for stage in &self.stages {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            cursor.dispatch(pass, stage.workgroups);
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_in_pass(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_in_pass_with_cursor(context, pass, &mut cursor);
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident full-Fock DIIS"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn packed_gpu_diis_matches_dense_history_through_rollover_and_reset() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for n in [5usize, 17, 33, 65] {
        let square = n * n;
        let settings = FockDiisSettings::from_policy(&GxtbScfPolicy::production_defaults());
        let current = context
            .create_mutable_readback_storage("packed parity current", &vec![0.0_f32; square])
            .unwrap();
        let packed = ResidentFockDiisGraph::new_symmetric_with_current(
            &context,
            &current,
            n,
            settings.clone(),
        )
        .unwrap();
        let dense = ResidentFockDiisGraph::new(&context, square, settings.clone()).unwrap();
        assert_eq!(
            packed._raw_history.size(),
            (7 * n * (n + 1) / 2 * size_of::<f32>()) as u64
        );
        assert_eq!(packed._error_history.size(), 2 * packed._raw_history.size());
        assert!(packed.matches_symmetric(n, &settings));
        assert!(!packed.matches_symmetric(n + 1, &settings));
        assert!(!dense.matches_symmetric(n, &settings));
        for reset in 0..2 {
            packed.clear_history(&context);
            dense.clear_history(&context);
            for cycle in 0..12 {
                let raw: Vec<f32> = (0..square)
                    .map(|i| {
                        let (r, c) = ((i / n).min(i % n), (i / n).max(i % n));
                        let seed = ((r * 997 + c * 271 + cycle * 719 + reset * 11) as u32)
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223);
                        (seed % 65521) as f32 / 65536.0 - 0.5
                    })
                    .collect();
                let mut results = Vec::new();
                for graph in [&dense, &packed] {
                    context.write_buffer(&graph.current_fock, 0, bytemuck::cast_slice(&raw));
                    let mut encoder = context
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                    graph.encode(&context, &mut encoder);
                    context.submit(encoder.finish());
                    let result = context
                        .readback_many(
                            &[
                                (&graph.current_fock, square * 4),
                                (&graph.state, size_of::<ResidentFockDiisStateGpu>()),
                                (&graph.coefficients, graph.max_vectors * 4),
                            ],
                            "DIIS history parity",
                            |slices| {
                                Ok(slices
                                    .iter()
                                    .map(|slice| slice.to_vec())
                                    .collect::<Vec<_>>())
                            },
                        )
                        .unwrap();
                    let state = pod_slice_from_bytes::<ResidentFockDiisStateGpu>(
                        &result[1],
                        1,
                        "DIIS parity state",
                    )
                    .unwrap()[0];
                    assert_eq!(state.cycle as usize, cycle + 1);
                    assert_eq!(state.flags, 0, "n={n} cycle={cycle}");
                    results.push(result);
                }
                let floats = |bytes: &[u8]| -> Vec<f32> {
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                let state = |out: &[Vec<u8>]| {
                    pod_slice_from_bytes::<ResidentFockDiisStateGpu>(&out[1], 1, "DIIS state")
                        .unwrap()[0]
                };
                let (dense_state, packed_state) = (state(&results[0]), state(&results[1]));
                assert_eq!(
                    (dense_state.cycle, dense_state.history_len, dense_state.head, dense_state.flags),
                    (packed_state.cycle, packed_state.history_len, packed_state.head, packed_state.flags),
                    "n={n} cycle={cycle} reset={reset}"
                );
                let mut pairs = vec![(vec![dense_state.error_rmsd], vec![packed_state.error_rmsd])];
                for slot in [0, 2] {
                    pairs.push((floats(&results[0][slot]), floats(&results[1][slot])));
                }
                for (dense_values, packed_values) in pairs {
                    let scale = dense_values.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
                    let error = dense_values
                        .iter()
                        .zip(&packed_values)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        error <= 1.0e-5 * scale,
                        "n={n} cycle={cycle} reset={reset} packed/dense error {error:e} (scale {scale:e})"
                    );
                }
            }
        }
    }
}

impl WebGpuContext {
    pub(crate) fn resident_fock_diis_sequence_f32(
        &self,
        raw_focks: &[&[f32]],
    ) -> Result<Vec<ResidentFockDiisStepF32>> {
        if raw_focks.is_empty() {
            return Err(Error::InvalidInput(
                "resident full-Fock DIIS sequence cannot be empty".to_string(),
            ));
        }
        let vector_len = raw_focks[0].len();
        if vector_len == 0
            || raw_focks
                .iter()
                .any(|values| values.len() != vector_len || !values.iter().all(|x| x.is_finite()))
        {
            return Err(Error::InvalidInput(
                "resident full-Fock DIIS sequence requires equal finite nonempty vectors"
                    .to_string(),
            ));
        }
        let settings = FockDiisSettings::from_policy(&GxtbScfPolicy::production_defaults());
        let graph = ResidentFockDiisGraph::new(self, vector_len, settings)?;
        let mut output = Vec::with_capacity(raw_focks.len());
        for raw in raw_focks {
            self.write_buffer(graph.current_fock(), 0, bytemuck::cast_slice(raw));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident full-Fock DIIS sequence step"),
                });
            graph.encode(self, &mut encoder);
            let current_bytes = vector_len * size_of::<f32>();
            let state_bytes = size_of::<ResidentFockDiisStateGpu>();
            let coefficient_bytes = graph.max_vectors * size_of::<f32>();
            let step = self
                .begin_readback_many(
                    encoder,
                    &[
                        (&graph.current_fock, current_bytes),
                        (&graph.state, state_bytes),
                        (&graph.coefficients, coefficient_bytes),
                    ],
                    "resident full-Fock DIIS step",
                )?
                .wait_decode(|slices| {
                    let mixed_fock = pod_vec_from_bytes::<f32>(
                        slices[0],
                        graph.vector_len,
                        "resident DIIS mixed Fock",
                    )?;
                    let state = pod_slice_from_bytes::<ResidentFockDiisStateGpu>(
                        slices[1],
                        1,
                        "resident DIIS state",
                    )?[0];
                    let coefficients = pod_vec_from_bytes::<f32>(
                        slices[2],
                        graph.max_vectors,
                        "resident DIIS coefficients",
                    )?;
                    Ok(ResidentFockDiisStepF32 {
                        mixed_fock,
                        cycle: state.cycle as usize,
                        history_len: state.history_len as usize,
                        error_rmsd: state.error_rmsd,
                        coefficients,
                        solve_succeeded: state.flags == 0,
                    })
                })?;
            output.push(step);
        }
        Ok(output)
    }
}
