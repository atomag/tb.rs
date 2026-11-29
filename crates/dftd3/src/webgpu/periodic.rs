// SPDX-License-Identifier: LGPL-3.0-or-later
//! Periodic image sums with explicit image virials and GPU neighbor construction.
use super::*;

/// Directly authored periodic shader extension, appended to [`WGSL`].
pub const PERIODIC_WGSL: &str = include_str!("periodic.wgsl");
const PERIODIC_ENTRIES: [&str; 7] = [
    "periodic_cell",
    "periodic_neighbors_weights",
    "c6_pairs",
    "periodic_interactions",
    "periodic_atom_reduce",
    "periodic_cn_gradient",
    "periodic_result",
];

/// Cartesian-gradient convention for repeated basis indices in ATM image triples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicGradientConvention {
    /// Reproduce simple-dftd3 v1.2.1 Cartesian updates.
    /// That release omits triple multiplicities in Cartesian updates while
    /// retaining them in energy, CN response and sigma. Its periodic gradient
    /// can therefore differ from energy finite differences. The v1.2 damping
    /// families select this by default; CSO/Z default to [`Self::EnergyDerivative`].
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
            source: wgpu::ShaderSource::SpirV(wgpu::util::make_spirv_raw(include_bytes!(
                concat!(env!("OUT_DIR"), "/periodic.spv")
            ))),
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
/// evaluations allocate no buffers and perform no intermediate host transfers.
/// Maximum image extent is 32 per active axis; the per-atom enumeration budget
/// is 4,194,304 sites. Neighbor capacity violations and invalid device cells set
/// the output error flag; downstream consumers must require header.w == 0.
/// BJ/zero/modified-zero/optimized-power default to their v1.2.1 convention;
/// CSO/Z default to the corrected v1.6 energy-derivative convention.
pub struct GpuPeriodicD3 {
    base: GpuD3,
    pipelines: Arc<PeriodicPipelines>,
    bind_group: wgpu::BindGroup,
    images: wgpu::Buffer,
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
        variant: crate::D3RationalVariant,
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

    /// Construct with existing Rust CPU / Fortran v1.2.1 Cartesian conventions.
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
    /// v1.2.1 families preserve the historical updates; CSO/Z use the corrected v1.6
    /// multiplicity so GPU gradients differentiate the same periodic energy as CPU.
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
        // Without ATM (s9=0), the WGSL neighbor builder never writes
        // or reads three-body neighbor records. Retaining 128 records per
        // workgroup lane wastes 256 KiB per basis atom and rejects otherwise
        // valid force supercells (for example 6x6x6 graphite on Metal).
        // One slot retains a legal layout; energy, forces and sigma still
        // traverse every pair out to the original two-body cutoff.
        // With ATM enabled preserve the full checked 128-record capacity.
        let per_lane = if super::pack_damping(damping)?.scales[2] == 0.0 {
            1
        } else {
            128
        };
        Self::with_capacity_damping(context, structure, damping, cutoff, convention, per_lane).await
    }

    #[cfg(test)]
    async fn with_capacity(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        parameters: D3Parameters,
        cutoff: D3Cutoff,
        convention: PeriodicGradientConvention,
        per_lane: u32,
    ) -> GpuResult<Self> {
        Self::with_capacity_damping(
            context,
            structure,
            D3DampingParameters::Bj(parameters),
            cutoff,
            convention,
            per_lane,
        )
        .await
    }

    async fn with_capacity_damping(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        damping: D3DampingParameters,
        cutoff: D3Cutoff,
        convention: PeriodicGradientConvention,
        per_lane: u32,
    ) -> GpuResult<Self> {
        let cell = cell_data(structure)?;
        if structure.natoms > 4096 {
            return Err(error("periodic D3 supports at most 4096 basis atoms"));
        }
        if per_lane == 0 || per_lane > 1024 {
            return Err(error("invalid periodic neighbor capacity"));
        }
        let n = structure.natoms as u64;
        let image_bytes = (8 + n * 64 + n * 64 * u64::from(per_lane) * 2) * 16;
        let partial_bytes = n * 65 * 5 * 16;
        let limits = context.device.limits();
        if [image_bytes, partial_bytes].iter().any(|&size| {
            size > limits.max_storage_buffer_binding_size || size > limits.max_buffer_size
        }) {
            return Err(error("periodic D3 buffer capacity exceeds device limits"));
        }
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
            dims: [n as u32, ns as u32, per_lane, axis_mask],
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
                u32::from(convention == PeriodicGradientConvention::ReferenceV121),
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
        context
            .queue
            .write_buffer(&images, 0, bytemuck::cast_slice(&cell));
        let buffers = [
            &uniform,
            &base.positions,
            &base.static_buffers[1],
            &base.static_buffers[2],
            &base.weights,
            &base.pairs,
            &partial,
            &base.output,
            &images,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("periodic D3 buffers"),
                layout: &pipelines.layout,
                entries: &entries,
            });
        let allocated_bytes = base.allocated_bytes + image_bytes + partial_bytes + uniform.size();
        Ok(Self {
            base,
            pipelines,
            bind_group,
            images,
            flags: structure.periodic,
            convention,
            allocated_bytes,
        })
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
        self.allocated_bytes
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
    /// Resident basis C6 coefficient records for GPU diagnostics.
    pub fn pairs_buffer(&self) -> &wgpu::Buffer {
        self.base.pairs_buffer()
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
        Ok(())
    }
    /// Encode complete periodic evaluation, without buffer allocation, submission,
    /// readback, CPU neighbor construction or CPU dispersion evaluation.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.natoms() as u32;
        for (index, pipeline) in self.pipelines.pipelines.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PERIODIC_ENTRIES[index]),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            match index {
                0 | 6 => pass.dispatch_workgroups(1, 1, 1),
                2 => pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1),
                3 => pass.dispatch_workgroups(n, 64, 1),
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
fn cell_data(structure: &Structure) -> GpuResult<[[f32; 4]; 3]> {
    crate::validate_coordinates(structure).map_err(error)?;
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
