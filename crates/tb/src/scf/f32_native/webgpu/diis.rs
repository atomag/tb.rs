use super::*;
use crate::scf::fock_diis::{FockDiisSettings, GxtbScfPolicy};
use bytemuck::{Pod, Zeroable};

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn predictor_checkpoint_preserves_live_diis_history() {
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let n = 67;
    let graph = ResidentFockDiisGraph::new(&context, n,
        FockDiisSettings::from_policy(&GxtbScfPolicy::recovered_default())).unwrap();
    for cycle in 0..5 {
        let raw: Vec<f32> = (0..n).map(|i| ((i + 3 * cycle) as f32 * 0.11).sin()).collect();
        context.write_buffer(graph.current_fock(), 0, bytemuck::cast_slice(&raw));
        let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.encode(&context, &mut encoder);
        context.queue.submit([encoder.finish()]);
    }
    let words = graph._error_history.size() as usize / 4;
    let read_history = || context.readback_many(&[(&graph._error_history, words * 4)],
        "live history checkpoint test", |s| pod_vec_from_bytes::<u32>(s[0], words, "history")).unwrap();
    let original = read_history();
    assert!(original.iter().any(|&v| v != 0), "real DIIS history must be populated");
    let values: Vec<f32> = (0..n).map(|i| i as f32 + 42.0).collect();
    let density = context.create_mutable_readback_storage("checkpoint source", &values).unwrap();
    let control = context.create_mutable_readback_storage("checkpoint control", &[[0_u32; 16]]).unwrap();
    for flags in [[1,7,0,0], [0,7,0,0], [0,7,1,3], [1,0,0,0]] {
        let mut state = [0_u32;16]; state[..4].copy_from_slice(&flags);
        context.write_buffer(&control,0,bytemuck::cast_slice(&state));
        let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.encode_restart_density_snapshot(&context,&mut encoder,&density,&control).unwrap();
        context.queue.submit([encoder.finish()]);
        assert_eq!(read_history(),original,"speculative checkpoint corrupted live history for {flags:?}");
    }
    let mut state = [0_u32;16]; state[..4].copy_from_slice(&[0,7,1,0]);
    context.write_buffer(&control,0,bytemuck::cast_slice(&state));
    let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    graph.encode_restart_density_snapshot(&context,&mut encoder,&density,&control).unwrap();
    context.queue.submit([encoder.finish()]);
    let copied = read_history();
    assert_eq!(&copied[..n], values.iter().map(|v|v.to_bits()).collect::<Vec<_>>());
    assert_eq!(&copied[n..], &original[n..], "checkpoint overwrote another history plane");
}

const DIIS_GRAM_WGSL: &str = r#"
struct Params {
    vector_len: u32,
    history_len: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> errors: array<f32>;
@group(0) @binding(2) var<storage, read_write> gram: array<f32>;
var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn diis_gram_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let pair = group.x;
    let i = pair / params.history_len;
    let j = pair - i * params.history_len;
    if (i >= params.history_len || j >= params.history_len) {
        return;
    }
    var sum = 0.0;
    var correction = 0.0;
    var k = local.x;
    let i_offset = i * params.vector_len;
    let j_offset = j * params.vector_len;
    loop {
        if (k >= params.vector_len) {
            break;
        }
        let product = errors[i_offset + k] * errors[j_offset + k];
        let adjusted = product - correction;
        let updated = sum + adjusted;
        correction = (updated - sum) - adjusted;
        sum = updated;
        k = k + 256u;
    }
    partial[local.x] = sum - correction;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (local.x < stride) {
            partial[local.x] = partial[local.x] + partial[local.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (local.x == 0u) {
        gram[pair] = partial[0];
    }
}
"#;

const DIIS_GRAM_KERNEL: WgslKernelSource = WgslKernelSource {
    source_name: "diis_gram.wgsl",
    canonical_source_name: "diis_gram.wgsl",
    entry_point: "diis_gram_main",
    source: DIIS_GRAM_WGSL,
    workgroup_size: [256, 1, 1],
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DiisGramParamsGpu {
    vector_len: u32,
    history_len: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentFockDiisParamsGpu {
    vector_len: u32,
    max_vectors: u32,
    first_history_cycle: u32,
    start_cycle: u32,
    simple_damping: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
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

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentFockDiisGraph {
    settings: FockDiisSettings,
    vector_len: usize,
    max_vectors: usize,
    state: wgpu::Buffer,
    current_fock: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    previous_mixed_fock: wgpu::Buffer,
    latest_error: wgpu::Buffer,
    _raw_history: wgpu::Buffer,
    _error_history: wgpu::Buffer,
    _gram_history: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

#[cfg(not(target_arch = "wasm32"))]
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
        let max_vectors = settings.max_vectors.max(1);
        if vector_len == 0 || max_vectors > 7 {
            return Err(Error::InvalidInput(
                "resident full-Fock DIIS requires a nonempty vector and at most seven history vectors"
                    .to_string(),
            ));
        }
        let history_extent = vector_len.checked_mul(max_vectors).ok_or_else(|| {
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
            reserved1: 0.0,
            reserved2: 0.0,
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
        // COPY_SRC lets the first plane double as the post-SCF geometry predictor.
        let error_history = context.create_output::<f32>(
            "resident full-Fock DIIS error history", error_history_extent,
        )?;
        let coefficients = context.create_mutable_readback_storage(
            "resident full-Fock DIIS coefficients",
            &vec![0.0_f32; max_vectors],
        )?;
        let gram_history = context.create_output::<[f32; 2]>(
            "resident full-Fock DIIS Gram history", max_vectors * max_vectors,
        )?;
        let pipeline = context.pipeline(find_kernel("resident_fock_diis_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident full-Fock DIIS"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: current_fock.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: previous_mixed_fock.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: latest_error.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: raw_history.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: error_history.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: coefficients.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: gram_history.as_entire_binding(),
                    },
                ],
            });
        Ok(Self {
            settings,
            vector_len,
            max_vectors,
            state,
            current_fock,
            coefficients,
            previous_mixed_fock,
            latest_error,
            _raw_history: raw_history,
            _error_history: error_history,
            _gram_history: gram_history,
            pipeline,
            bind_group,
        })
    }

    pub(super) fn matches(&self, vector_len: usize, settings: &FockDiisSettings) -> bool {
        self.vector_len == vector_len
            && self.max_vectors == settings.max_vectors.max(1)
            && self.settings.first_history_cycle.max(1) == settings.first_history_cycle.max(1)
            && self.settings.start_cycle.max(1) == settings.start_cycle.max(1)
            && (self.settings.simple_damping.clamp(0.0, 1.0) as f32).to_bits()
                == (settings.simple_damping.clamp(0.0, 1.0) as f32).to_bits()
    }

    pub(super) fn clear_history(&self, context: &WebGpuContext) {
        context.write_buffer(&self.state, 0, bytemuck::bytes_of(&ResidentFockDiisStateGpu::zeroed()));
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

    /// Terminal-only storage for the pre-correction density predictor. DIIS is
    /// finished before this is written; a new geometry consumes the first N²
    /// values before the history is reachable again.
    pub(super) fn restart_density_scratch(&self) -> &wgpu::Buffer {
        &self._error_history
    }

    pub(super) fn encode_restart_density_snapshot(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        density: &wgpu::Buffer, control: &wgpu::Buffer,
    ) -> Result<()> {
        if density.size() != (self.vector_len * size_of::<f32>()) as u64 {
            return Err(Error::InvalidInput("predictor density extent differs from DIIS history".into()));
        }
        context.encode_dispatch(encoder, find_kernel("resident_predictor_snapshot_main")?,
            &[(0, control), (1, density), (2, &self._error_history)],
            [div_ceil(self.vector_len as u32, 256), 1, 1]);
        Ok(())
    }

    pub(super) fn coefficients(&self) -> &wgpu::Buffer {
        &self.coefficients
    }

    pub(super) fn vector_len(&self) -> usize {
        self.vector_len
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push([1, 1, 1].into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, [1, 1, 1]);
        context.telemetry.record_dispatch();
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

impl WebGpuContext {
    /// Drop calculation-local orbital-update history before a new SCF run or geometry.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn clear_resident_orbital_state(&self) {
        *self
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .occupied_subspace_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Apply one released-schedule full-Fock DIIS step while retaining the
    /// history and previous mixed Fock in calculation-local device buffers.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn resident_fock_diis_step_f32(
        &self,
        raw_fock: &[f32],
    ) -> Result<ResidentFockDiisStepF32> {
        if raw_fock.is_empty() || !raw_fock.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident full-Fock DIIS step requires a finite nonempty Fock vector".to_string(),
            ));
        }
        let settings = FockDiisSettings::from_policy(&GxtbScfPolicy::recovered_default());
        let mut graph_guard = self
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = graph_guard
            .as_ref()
            .map(|graph| {
                graph.vector_len != raw_fock.len()
                    || graph.max_vectors != settings.max_vectors.max(1)
            })
            .unwrap_or(true);
        if rebuild {
            *graph_guard = Some(ResidentFockDiisGraph::new(self, raw_fock.len(), settings)?);
        }
        let graph = graph_guard
            .as_ref()
            .expect("resident full-Fock DIIS graph initialized above");
        self.write_buffer(graph.current_fock(), 0, bytemuck::cast_slice(raw_fock));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident full-Fock DIIS cycle"),
            });
        graph.encode(self, &mut encoder);
        let current_bytes = graph.vector_len * size_of::<f32>();
        let state_bytes = size_of::<ResidentFockDiisStateGpu>();
        let coefficient_bytes = graph.max_vectors * size_of::<f32>();
        self.begin_readback_many_static(
            encoder,
            &[
                (&graph.current_fock, current_bytes),
                (&graph.state, state_bytes),
                (&graph.coefficients, coefficient_bytes),
            ],
            "resident full-Fock DIIS cycle",
        )?
        .wait_decode(|slices| {
            let state = pod_slice_from_bytes::<ResidentFockDiisStateGpu>(
                slices[1],
                1,
                "resident DIIS state",
            )?[0];
            Ok(ResidentFockDiisStepF32 {
                mixed_fock: pod_vec_from_bytes::<f32>(
                    slices[0],
                    graph.vector_len,
                    "resident DIIS mixed Fock",
                )?,
                cycle: state.cycle as usize,
                history_len: state.history_len as usize,
                error_rmsd: state.error_rmsd,
                coefficients: pod_vec_from_bytes::<f32>(
                    slices[2],
                    graph.max_vectors,
                    "resident DIIS coefficients",
                )?,
                solve_succeeded: state.flags == 0,
            })
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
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
        let settings = FockDiisSettings::from_policy(&GxtbScfPolicy::recovered_default());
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

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn diis_gram_f32(&self, errors: &[&[f32]]) -> Result<Vec<f32>> {
        if errors.is_empty() || errors.len() > 7 {
            return Err(Error::InvalidInput(
                "WebGPU DIIS Gram requires one through seven history vectors".to_string(),
            ));
        }
        let vector_len = errors[0].len();
        if vector_len == 0
            || errors
                .iter()
                .any(|error| error.len() != vector_len || !error.iter().all(|x| x.is_finite()))
        {
            return Err(Error::InvalidInput(
                "WebGPU DIIS Gram requires equal-length finite nonempty errors".to_string(),
            ));
        }
        let history_len = errors.len();
        let mut packed = Vec::with_capacity(history_len * vector_len);
        for error in errors {
            packed.extend_from_slice(error);
        }
        let params = DiisGramParamsGpu {
            vector_len: to_u32(vector_len, "DIIS error length")?,
            history_len: to_u32(history_len, "DIIS history length")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("DIIS Gram params", &params);
        let errors_buffer = self.create_storage("DIIS Gram errors", &packed)?;
        let output_len = history_len * history_len;
        let output = self.create_output::<f32>("DIIS Gram output", output_len)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("DIIS Gram reduction"),
            });
        self.encode_dispatch(
            &mut encoder,
            DIIS_GRAM_KERNEL,
            &[(0, &params_buffer), (1, &errors_buffer), (2, &output)],
            [to_u32(output_len, "DIIS Gram pair count")?, 1, 1],
        );
        self.begin_readback_many(
            encoder,
            &[(&output, output_len * size_of::<f32>())],
            "DIIS Gram output",
        )?
        .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], output_len, "DIIS Gram output"))
    }
}
