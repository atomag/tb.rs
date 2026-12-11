// SPDX-License-Identifier: LGPL-3.0-or-later
//! Periodic image sums with explicit image virials and GPU neighbor construction.
use super::*;

/// Directly authored periodic shader extension, appended to [`WGSL`].
pub const PERIODIC_WGSL: &str = include_str!("periodic.wgsl");
const PERIODIC_ENTRIES: [&str; 9] = [
    "periodic_cell",
    "periodic_count",
    "periodic_scan",
    "periodic_c6_pairs",
    "periodic_fill",
    "periodic_atm",
    "periodic_gather",
    "periodic_cn_gradient",
    "periodic_result",
];

/// Cartesian-gradient convention for repeated basis indices in ATM image triples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicGradientConvention {
    /// Reproduce simple-dftd3 v1.2.1 Cartesian updates.
    /// That release omits triple multiplicities in Cartesian updates while
    /// retaining them in energy, CN response and sigma. Its periodic gradient
    /// applies only to legacy damping families.
    ReferenceV121,
    /// Differentiate the periodic dispersion energy consistently, including
    /// repeated-index image multiplicities. Energy and sigma are unchanged.
    EnergyDerivative,
}

pub(super) struct PeriodicPipelines {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}
impl PeriodicPipelines {
    async fn get(context: &GpuD3Context) -> GpuResult<Arc<Self>> {
        if let Some(p) = context.periodic_pipelines.get() {
            return Ok(Arc::clone(p));
        }
        let device = &context.device;
        if device.limits().max_storage_buffers_per_shader_stage < 8 {
            return Err(error("periodic D3 requires eight storage buffer bindings"));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding <= 3,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("periodic D3 layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("periodic D3 graph"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        #[cfg(not(feature = "precompiled-shaders"))]
        let source = format!("{WGSL}\n{PERIODIC_WGSL}");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("periodic D3 f32 WGSL"),
            #[cfg(not(feature = "precompiled-shaders"))]
            source: wgpu::ShaderSource::Wgsl(source.into()),
            #[cfg(feature = "precompiled-shaders")]
            source: wgpu::ShaderSource::SpirV(wgpu::util::make_spirv_raw(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/d3_periodic.spv"
            )))),
        });
        let pipelines = PERIODIC_ENTRIES
            .iter()
            .map(|&entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(e) = scope.pop().await {
            return Err(error(e));
        }
        let value = Arc::new(Self { layout, pipelines });
        let _ = context.periodic_pipelines.set(Arc::clone(&value));
        Ok(Arc::clone(
            context.periodic_pipelines.get().unwrap_or(&value),
        ))
    }
}

/// Resident periodic D3 for chain, slab or bulk cells, including skew lattices.
///
/// All lattice inverse/image bounds, neighbor distances/lists, CN, C6, energy,
/// gradient and virial stages execute on the GPU. Cell input is three packed
/// vec4<f32> lattice columns in bohr; each fourth component is unused. Repeated
/// resident evaluations reuse the admitted workspace. Geometry admission reads
/// the device edge count before growing the buffer. The maximum image extent
/// is 32 per periodic axis. Downstream consumers must require header.w == 0.
/// BJ, CSO and Z differentiate the periodic ATM energy including repeated images.
///
/// Each ATM edge record is 32 bytes (`[v, 1/r]`, `[R0, sqrt(C6), dsqrt(C6)/dCN_i, j]`).
/// Every basis atom owns the full list of its ATM image edges and accumulates its own
/// energy, CN derivative, gradient and virial in registers, so no per-edge scatter or
/// gather is needed. Basis-pair C6 records (`N * N * 16` bytes) are owned by this model.
pub struct GpuPeriodicD3 {
    base: GpuD3,
    pipelines: Arc<PeriodicPipelines>,
    workspace: std::sync::Mutex<(wgpu::BindGroup, u64)>,
    uniform: wgpu::Buffer,
    images: wgpu::Buffer,
    pair_table: wgpu::Buffer,
    flags: PeriodicBoundary,
    convention: PeriodicGradientConvention,
    allocated_bytes: u64,
}
impl GpuPeriodicD3 {
    /// Construct periodic GPU-resident D3(BJ) for a named density functional or method.
    pub async fn for_method(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        method: &str,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        Self::new(
            context,
            structure,
            D3Parameters::from_method(method).map_err(error)?,
            cutoff,
        )
        .await
    }

    /// Construct periodic GPU-resident D3 with a named rational parameterization.
    pub async fn for_method_variant(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        method: &str,
        variant: crate::d3::D3RationalVariant,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        Self::new_with_damping(
            context,
            structure,
            D3DampingParameters::from_method(method, variant.into()).map_err(error)?,
            cutoff,
        )
        .await
    }

    /// Construct periodic GPU-resident D3 with a named damping scheme.
    pub async fn for_method_with_damping(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        method: &str,
        scheme: D3DampingScheme,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        Self::new_with_damping(
            context,
            structure,
            D3DampingParameters::from_method(method, scheme).map_err(error)?,
            cutoff,
        )
        .await
    }

    /// Construct BJ dispersion with energy-consistent Cartesian derivatives.
    pub async fn new(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        parameters: D3Parameters,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        Self::new_with_damping(
            context,
            structure,
            D3DampingParameters::Bj(parameters),
            cutoff,
        )
        .await
    }

    /// Construct a supported damping family using its source-version Cartesian convention.
    /// BJ, CSO and Z include repeated-image multiplicities in the Cartesian gradient.
    pub async fn new_with_damping(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        damping: D3DampingParameters,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        let convention = if damping.atm_cartesian_multiplicity() {
            PeriodicGradientConvention::EnergyDerivative
        } else {
            PeriodicGradientConvention::ReferenceV121
        };
        Self::new_with_damping_and_convention(context, structure, damping, cutoff, convention).await
    }

    /// Choose the reference-compatible or energy-consistent gradient explicitly.
    pub async fn new_with_convention(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        parameters: D3Parameters,
        cutoff: D3Cutoff,
        convention: PeriodicGradientConvention,
    ) -> GpuResult<Self> {
        Self::new_with_damping_and_convention(
            context,
            structure,
            D3DampingParameters::Bj(parameters),
            cutoff,
            convention,
        )
        .await
    }

    /// Construct any supported damping family with an explicit periodic gradient convention.
    pub async fn new_with_damping_and_convention(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        damping: D3DampingParameters,
        cutoff: D3Cutoff,
        convention: PeriodicGradientConvention,
    ) -> GpuResult<Self> {
        let cell = cell_data(structure)?;
        if matches!(damping, D3DampingParameters::Bj(_))
            && convention == PeriodicGradientConvention::ReferenceV121
        {
            return Err(error("BJ requires energy-consistent periodic ATM forces"));
        }
        let n = structure.natoms as u64;
        let image_bytes = (8 + n) * 16;
        let partial_bytes = workspace_bytes(n, 0)?;
        let table_bytes = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| error("periodic C6 table size overflow"))?;
        admit(&context, partial_bytes)?;
        admit(&context, image_bytes)?;
        admit(&context, table_bytes)?;
        let packed_damping = pack_damping(damping)?;
        let mut molecule = structure.clone();
        molecule.periodic = PeriodicBoundary::None;
        molecule.lattice = None;
        let base = GpuD3::new_with_damping(Arc::clone(&context), &molecule, damping, cutoff)?;
        let pipelines = PeriodicPipelines::get(&context).await?;
        let ns = base
            .atomic_numbers
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let axis_mask = match structure.periodic {
            PeriodicBoundary::Chain => 1,
            PeriodicBoundary::Slab => 3,
            PeriodicBoundary::Bulk => 7,
            PeriodicBoundary::None => unreachable!(),
        };
        let config = Config {
            dims: [n as u32, ns as u32, 0, axis_mask],
            scales: packed_damping.scales,
            damping: packed_damping.parameters,
            cutoffs: [
                (cutoff.coordination * cutoff.coordination) as f32,
                (cutoff.two_body * cutoff.two_body) as f32,
                (cutoff.three_body * cutoff.three_body) as f32,
                0.0,
            ],
            flags: [
                packed_damping.scheme,
                u32::from(convention == PeriodicGradientConvention::EnergyDerivative),
                0,
                0,
            ],
        };
        let uniform = context
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("periodic D3 config"),
                contents: bytemuck::bytes_of(&config),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let allocate = |label, size| {
            context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let images = allocate("periodic D3 lattice and neighbors", image_bytes);
        let partial = allocate("periodic D3 tile reductions", partial_bytes);
        let pair_table = allocate("periodic D3 basis-pair C6 records", table_bytes);
        context
            .queue
            .write_buffer(&images, 0, bytemuck::cast_slice(&cell));
        let bind_group =
            periodic_group(&base, &pipelines, &uniform, &pair_table, &partial, &images);
        let allocated_bytes = base.allocated_bytes + image_bytes + table_bytes + uniform.size();
        let model = Self {
            base,
            pipelines,
            workspace: std::sync::Mutex::new((bind_group, partial_bytes)),
            uniform,
            images,
            pair_table,
            flags: structure.periodic,
            convention,
            allocated_bytes,
        };
        model.reserve_neighbors().await?;
        Ok(model)
    }
    /// Atom count of the fixed periodic basis.
    pub fn natoms(&self) -> usize {
        self.base.natoms()
    }
    /// Chosen Cartesian-gradient convention.
    pub fn gradient_convention(&self) -> PeriodicGradientConvention {
        self.convention
    }
    /// Total resident buffer allocation, excluding shared shader pipelines.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes + self.workspace.lock().unwrap().1
    }
    /// Shared device context for encoder and consumer composition.
    pub fn context(&self) -> &Arc<GpuD3Context> {
        self.base.context()
    }
    /// GPU Cartesian positions in the same packed vec4 format as molecular D3.
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        self.base.positions_buffer()
    }
    /// First 48 bytes contain three packed lattice columns. GPU producers must
    /// write only this header; the rest is owned by D3's image workspace.
    pub fn cell_buffer(&self) -> &wgpu::Buffer {
        &self.images
    }
    /// Resident result buffer with the same layout as [`GpuD3::result_buffer`].
    /// Sigma includes explicit periodic image vectors.
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        self.base.result_buffer()
    }
    /// Resident basis-pair C6 records for GPU diagnostics: `N * N` vec4<f32>
    /// `[sqrt(C6), (dC6/dCN_i)/sqrt(C6), (dC6/dCN_j)/sqrt(C6), 4/3 R_vdW]`.
    pub fn pairs_buffer(&self) -> &wgpu::Buffer {
        &self.pair_table
    }
    /// Upload changed coordinates and lattice after validating fixed topology and
    /// periodic axes. Submit earlier encoded work before these queue writes.
    pub fn update_geometry(&self, structure: &Structure) -> GpuResult<()> {
        if structure.periodic != self.flags {
            return Err(error("periodic axes changed"));
        }
        let cell = cell_data(structure)?;
        let mut molecule = structure.clone();
        molecule.periodic = PeriodicBoundary::None;
        molecule.lattice = None;
        self.base.update_geometry(&molecule)?;
        self.context()
            .queue
            .write_buffer(&self.images, 0, bytemuck::cast_slice(&cell));
        #[cfg(not(target_arch = "wasm32"))]
        pollster::block_on(self.reserve_neighbors())?;
        Ok(())
    }

    /// Count the current resident geometry and admit its compact workspace.
    /// Submit GPU input writes before this call. Browser callers must await
    /// admission after uploading a geometry that needs more neighbor records.
    pub async fn reserve_neighbors(&self) -> GpuResult<()> {
        use std::task::{Poll, Waker};
        let context = self.context();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        self.encode_stages(&mut encoder, 0..3);
        context.queue.submit([encoder.finish()]);
        let state = Arc::new(std::sync::Mutex::new((None, None::<Waker>)));
        let result = Arc::clone(&state);
        wgpu::util::DownloadBuffer::read_buffer(
            &context.device,
            &context.queue,
            &self.images.slice(112..120),
            move |value| {
                let mut slot = result.lock().unwrap();
                slot.0 =
                    Some(value.map(|bytes| u64::from_le_bytes(bytes[..8].try_into().unwrap())));
                if let Some(waker) = slot.1.take() {
                    waker.wake();
                }
            },
        );
        #[cfg(not(target_arch = "wasm32"))]
        context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(110)),
            })
            .map_err(error)?;
        let count = std::future::poll_fn(|cx| {
            let mut slot = state.lock().unwrap();
            if let Some(value) = slot.0.take() {
                Poll::Ready(value)
            } else {
                slot.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
        .map_err(error)?;
        let bytes = workspace_bytes(self.natoms() as u64, count)?;
        admit(context, bytes)?;
        let mut workspace = self.workspace.lock().unwrap();
        if bytes > workspace.1 {
            let scope = context
                .device
                .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("periodic D3 compact image workspace"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let status = scope.pop();
            // Release the lock before awaiting the device allocation status.
            drop(workspace);
            if let Some(cause) = status.await {
                return Err(error(format!(
                    "cannot allocate {bytes} periodic workspace bytes: {cause}"
                )));
            }
            let group = periodic_group(
                &self.base,
                &self.pipelines,
                &self.uniform,
                &self.pair_table,
                &buffer,
                &self.images,
            );
            workspace = self.workspace.lock().unwrap();
            if bytes > workspace.1 {
                *workspace = (group, bytes);
            }
        }
        Ok(())
    }
    /// Encode complete periodic evaluation, without buffer allocation, submission,
    /// readback, CPU neighbor construction or CPU dispersion evaluation.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_stages(encoder, 0..PERIODIC_ENTRIES.len());
    }

    fn encode_stages(&self, encoder: &mut wgpu::CommandEncoder, stages: std::ops::Range<usize>) {
        let n = self.natoms() as u32;
        let workspace = self.workspace.lock().unwrap();
        for index in stages {
            let pipeline = &self.pipelines.pipelines[index];
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PERIODIC_ENTRIES[index]),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &workspace.0, &[]);
            match index {
                0 | 2 | 8 => pass.dispatch_workgroups(1, 1, 1),
                3 => pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1),
                4 | 5 => pass.dispatch_workgroups(n, 4, 1),
                6 => pass.dispatch_workgroups(n.div_ceil(64), 1, 1),
                _ => pass.dispatch_workgroups(n, 1, 1),
            }
        }
    }
    /// Encode copies of GPU-resident positions and cell, followed by the full D3
    /// graph. No host round trip; both sources must belong to this context's device.
    pub fn encode_from_buffers(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
        cell: &wgpu::Buffer,
    ) -> GpuResult<()> {
        for (source, size) in [(positions, self.base.positions.size()), (cell, 48)] {
            if source.size() < size || !source.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                return Err(error(
                    "resident input needs sufficient size and COPY_SRC usage",
                ));
            }
        }
        if positions != &self.base.positions {
            encoder.copy_buffer_to_buffer(
                positions,
                0,
                &self.base.positions,
                0,
                self.base.positions.size(),
            );
        }
        if cell != &self.images {
            encoder.copy_buffer_to_buffer(cell, 0, &self.images, 0, 48);
        }
        self.encode(encoder);
        Ok(())
    }
    /// Submit a periodic graph, leaving all outputs resident.
    pub fn submit(&self) -> wgpu::SubmissionIndex {
        let mut encoder = self
            .context()
            .device
            .create_command_encoder(&Default::default());
        self.encode(&mut encoder);
        self.context().queue.submit([encoder.finish()])
    }
    /// Explicit native download. Numerical/cell/neighbor-capacity errors are
    /// reported instead of silently accepting truncated image sums.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback(&self) -> GpuResult<GpuD3Result> {
        self.base.readback().map_err(|e| {
            error(format!(
                "periodic result invalid (cell/geometry/neighbor capacity/reference weights): {e}"
            ))
        })
    }
}
/// Workspace: 109 vec4 per atom (8 five-vec4 tile slots, five-vec4 totals and 64
/// per-thread edge offsets) plus 32 bytes per ATM edge.
fn workspace_bytes(atoms: u64, edges: u64) -> GpuResult<u64> {
    edges
        .checked_mul(32)
        .and_then(|bytes| bytes.checked_add(atoms * 109 * 16))
        .ok_or_else(|| {
            error(format!(
                "workspace overflow for {edges} edges and {atoms} atoms"
            ))
        })
}

fn admit(context: &GpuD3Context, bytes: u64) -> GpuResult<()> {
    let limits = context.device.limits();
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if bytes > limit {
        return Err(error(format!(
            "periodic D3 needs a {bytes}-byte binding, device limit {limit}"
        )));
    }
    Ok(())
}

fn periodic_group(
    base: &GpuD3,
    pipelines: &PeriodicPipelines,
    uniform: &wgpu::Buffer,
    pair_table: &wgpu::Buffer,
    partial: &wgpu::Buffer,
    images: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let buffers = [
        uniform,
        &base.positions,
        &base.static_buffers[1],
        &base.static_buffers[2],
        &base.weights,
        pair_table,
        partial,
        &base.output,
        images,
    ];
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    base.context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("periodic D3 buffers"),
            layout: &pipelines.layout,
            entries: &entries,
        })
}

fn cell_data(structure: &Structure) -> GpuResult<[[f32; 4]; 3]> {
    crate::d3::validate_coordinates(structure).map_err(error)?;
    if structure.periodic == PeriodicBoundary::None {
        return Err(error("periodic D3 needs active lattice directions"));
    }
    let cell = structure
        .lattice
        .as_ref()
        .ok_or_else(|| error("periodic D3 needs a lattice"))?;
    if cell
        .vectors
        .iter()
        .any(|x| !x.is_finite() || x.abs() > 4096.0)
        || cell.vectors.determinant().abs() < 1e-3
    {
        return Err(error("invalid or singular periodic lattice"));
    }
    Ok(std::array::from_fn(|c| {
        [
            cell.vectors[(0, c)] as f32,
            cell.vectors[(1, c)] as f32,
            cell.vectors[(2, c)] as f32,
            0.0,
        ]
    }))
}
#[cfg(test)]
mod tests;
