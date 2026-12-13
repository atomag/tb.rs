// SPDX-License-Identifier: LGPL-3.0-or-later
//! Periodic image sums with explicit image virials and GPU neighbor construction.
use super::*;

/// Slang generates the complete periodic shader from `periodic.slang`.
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

// One owner per scan lane. The next batch reuses the same edge storage.
const BATCH_ROWS: u32 = 64;
const LANE_OFFSETS: u32 = 64;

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
    #[cfg(not(target_arch = "wasm32"))]
    async fn get(context: &GpuD3Context) -> GpuResult<Arc<Self>> {
        context
            .periodic_pipelines
            .get_or_init(|| pollster::block_on(Self::build(context)))
            .clone()
    }

    #[cfg(target_arch = "wasm32")]
    async fn get(context: &GpuD3Context) -> GpuResult<Arc<Self>> {
        let slot = &context.periodic_pipelines;
        if let Some(result) = slot.get() {
            return result.clone();
        }
        // Browser validation yields to the event loop. Recheck after the first caller finishes.
        let _guard = context.periodic_init.lock().await;
        if let Some(result) = slot.get() {
            return result.clone();
        }
        let result = Self::build(context).await;
        slot.get_or_init(|| result).clone()
    }

    async fn build(context: &GpuD3Context) -> GpuResult<Arc<Self>> {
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
        let module = crate::webgpu::shader_module!(device, "d3_periodic", PERIODIC_WGSL);
        let pipelines = PERIODIC_ENTRIES
            .iter()
            .map(|&entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: context.cache.as_ref().map(|(cache, _)| cache),
                })
            })
            .collect();
        if let Some(e) = scope.pop().await {
            return Err(error(e));
        }
        Ok(Arc::new(Self { layout, pipelines }))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuD3Context {
    /// Prepare both D3 graphs without a structure or any dispatch.
    pub async fn prepare_pipelines(&self) -> GpuResult<usize> {
        let periodic = PeriodicPipelines::get(self).await?;
        crate::webgpu::driver_cache::save::<true>(&self.cache).map_err(error)?;
        Ok(self.pipelines.len() + periodic.pipelines.len())
    }
}

/// Resident periodic D3 for chain, slab or bulk cells, including skew lattices.
///
/// All lattice inverse/image bounds, neighbor distances/lists, CN, C6, energy,
/// gradient and virial stages execute on the GPU. Cell input is three packed
/// vec4<f32> lattice columns in bohr; each fourth component is unused. Repeated
/// evaluations reuse one ATM buffer for 64 owners at a time. The device
/// scan rejects overflow without a count readback. The maximum image extent
/// is 32 per periodic axis. Downstream consumers must require header.w == 0.
/// BJ, CSO and Z differentiate the periodic ATM energy including repeated images.
///
/// Each ATM edge record is 32 bytes (`[v, 1/r]`, `[R0, sqrt(C6), dsqrt(C6)/dCN_i, j]`).
/// Every basis atom owns the full list of its ATM image edges and accumulates its own
/// energy, CN derivative, gradient and virial in registers, so no per-edge scatter or
/// gather is needed. Basis-pair C6 records (`N * N * 16` bytes) are owned by this model.
pub struct GpuPeriodicD3 {
    base: DeviceData,
    pipelines: Arc<PeriodicPipelines>,
    workspace: std::sync::Mutex<(wgpu::BindGroup, u64)>,
    atm_cutoff: f32,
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
        let packed = pack_damping(damping)?;
        let atm_cutoff = atm_radius(packed, cutoff)?;
        let atm = atm_cutoff > 0.0;
        let partial_bytes = cell.workspace(&context, n, atm_cutoff)?;
        let image_bytes = (8 + if atm { n } else { 0 }) * 16;
        let table_bytes = n * n * 16;
        admit(&context, image_bytes)?;
        admit(&context, table_bytes)?;
        let base = DeviceData::new(
            Arc::clone(&context),
            structure,
            packed,
            cutoff,
            cell.mask,
            row_stride(n, atm),
            convention == PeriodicGradientConvention::EnergyDerivative,
        )?;
        let pipelines = PeriodicPipelines::get(&context).await?;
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
            .write_buffer(&images, 0, bytemuck::cast_slice(&cell.columns));
        let bind_group = periodic_group(&base, &pipelines, &pair_table, &partial, &images);
        let allocated_bytes = base.allocated_bytes + image_bytes + table_bytes;
        let model = Self {
            base,
            pipelines,
            workspace: std::sync::Mutex::new((bind_group, partial_bytes)),
            atm_cutoff,
            images,
            pair_table,
            flags: structure.periodic,
            convention,
            allocated_bytes,
        };
        Ok(model)
    }
    /// Atom count of the fixed periodic basis.
    pub fn natoms(&self) -> usize {
        self.base.atomic_numbers.len()
    }
    /// Chosen Cartesian-gradient convention.
    pub fn gradient_convention(&self) -> PeriodicGradientConvention {
        self.convention
    }
    /// Total resident buffer allocation, excluding shared shader pipelines.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes + self.workspace.lock().unwrap().1
    }

    /// Device storage for a new periodic model, excluding readback staging.
    pub fn resident_bytes(
        context: &GpuD3Context,
        structure: &Structure,
        damping: D3DampingParameters,
        cutoff: D3Cutoff,
    ) -> GpuResult<u64> {
        let cell = cell_data(structure)?;
        let n = structure.natoms as u64;
        let radius = atm_radius(pack_damping(damping)?, cutoff)?;
        let atm = radius > 0.0;
        let workspace = cell.workspace(context, n, radius)?;
        let pairs = 16 * n * n;
        admit(context, pairs)?;
        let mut elements = [false; 256];
        for element in &structure.elements {
            elements[usize::from(element.atomic_number())] = true;
        }
        let species = elements.into_iter().filter(|&present| present).count() as u64;
        // Config, topology, positions, weights, results and reference tables.
        let base = std::mem::size_of::<Config>() as u64
            + n * (std::mem::size_of::<Atom>() as u64 + 16 + 64)
            + 16 * (5 + 2 * n)
            + 200 * species * species;
        let images = 16 * (8 + if atm { n } else { 0 });
        Ok(base + images + pairs + workspace)
    }
    /// Shared device context for encoder and consumer composition.
    pub fn context(&self) -> &Arc<GpuD3Context> {
        &self.base.context
    }
    /// GPU Cartesian positions in the same packed vec4 format as molecular D3.
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        &self.base.positions
    }
    /// First 48 bytes contain three packed lattice columns. GPU producers must
    /// write only this header. At byte 112 the device reports four u32
    /// words for peak batch edges (low, high), overflow and next owner.
    pub fn cell_buffer(&self) -> &wgpu::Buffer {
        &self.images
    }
    /// Resident result buffer with the same layout as [`GpuD3::result_buffer`].
    /// Sigma includes explicit periodic image vectors.
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        &self.base.output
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
        let context = self.context();
        let bytes = cell.workspace(context, self.natoms() as u64, self.atm_cutoff)?;
        self.base.update_geometry(structure)?;
        context
            .queue
            .write_buffer(&self.images, 0, bytemuck::cast_slice(&cell.columns));
        let mut workspace = self.workspace.lock().unwrap();
        if bytes > workspace.1 {
            let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("periodic D3 image workspace"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let group = periodic_group(
                &self.base,
                &self.pipelines,
                &self.pair_table,
                &buffer,
                &self.images,
            );
            *workspace = (group, bytes);
        }
        Ok(())
    }
    /// Encode the complete evaluation with no allocation or host synchronization.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.natoms() as u32;
        let workspace = self.workspace.lock().unwrap();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("D3 periodic dispersion"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &workspace.0, &[]);
        let mut dispatch = |stage: usize, x, y| {
            pass.set_pipeline(&self.pipelines.pipelines[stage]);
            pass.dispatch_workgroups(x, y, 1);
        };
        dispatch(0, 1, 1);
        dispatch(1, n, 1);
        dispatch(3, n.div_ceil(8), n.div_ceil(8));
        let stripes = n.div_ceil(64).min(4);
        if self.atm_cutoff > 0.0 {
            for start in (0..n).step_by(BATCH_ROWS as usize) {
                let rows = (n - start).min(BATCH_ROWS);
                dispatch(2, 1, 1);
                dispatch(4, rows, stripes);
                dispatch(5, rows, 4);
            }
        } else {
            dispatch(4, n, stripes);
        }
        dispatch(6, n.div_ceil(64), 1);
        dispatch(7, n, 1);
        dispatch(8, 1, 1);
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

fn atm_radius(damping: PackedDamping, cutoff: D3Cutoff) -> GpuResult<f32> {
    if damping.scales[2] == 0.0 {
        return Ok(0.0);
    }
    let r = cutoff.three_body as f32;
    if !r.is_finite() || r <= 0.0 {
        return Err(error("invalid f32 ATM cutoff"));
    }
    Ok(r)
}

struct CellData {
    mask: u32,
    columns: [[f32; 4]; 3],
    spacing: [f32; 3],
}

impl CellData {
    fn workspace(&self, context: &GpuD3Context, n: u64, cutoff: f32) -> GpuResult<u64> {
        // At most 63 images per axis pass the shader's extent check.
        // Both the edge count per row and the 4N² pair words must fit u32.
        let max_images = 63u64.pow(self.mask.count_ones());
        if n == 0 || n > u64::from(u32::MAX) / max_images || n > 32_767 {
            return Err(error("periodic D3 atom count outside the row index domain"));
        }
        let header = 16 * n * u64::from(row_stride(n, cutoff != 0.0));
        admit(context, header)?;
        if cutoff == 0.0 {
            return Ok(header);
        }
        // Project each lattice vector off the remaining columns. With earlier
        // indices fixed, a sphere intersects at most floor(2R/h)+1 planes
        // spaced h apart. Only accepted edges need storage. The wider search
        // intervals for unwrapped inputs do not change the physical cutoff.
        let mut edges = n * n.min(u64::from(BATCH_ROWS));
        for &h in &self.spacing[..self.mask.count_ones() as usize] {
            let width = 2.0 * cutoff / h;
            let rounded = width + 16.0 * f32::EPSILON * (1.0 + width);
            edges *= rounded.floor().min(62.0) as u64 + 1;
        }
        let limits = context.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let room = (limit - header) / 32;
        Ok(header + 32 * edges.min(room))
    }
}

fn row_stride(n: u64, atm: bool) -> u32 {
    let pair_slots = 5 * n.div_ceil(64).min(4) as u32;
    pair_slots + if atm { LANE_OFFSETS } else { 0 }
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
    base: &DeviceData,
    pipelines: &PeriodicPipelines,
    pair_table: &wgpu::Buffer,
    partial: &wgpu::Buffer,
    images: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let buffers = [
        &base.static_buffers[0],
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

fn cell_data(structure: &Structure) -> GpuResult<CellData> {
    let mask = match structure.periodic {
        PeriodicBoundary::Chain => 1u32,
        PeriodicBoundary::Slab => 3,
        PeriodicBoundary::Bulk => 7,
        PeriodicBoundary::None => return Err(error("periodic D3 needs active lattice directions")),
    };
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| error("missing D3 cell"))?;
    let mut columns = [[0.0; 4]; 3];
    for (i, column) in columns
        .iter_mut()
        .enumerate()
        .take(mask.count_ones() as usize)
    {
        for r in 0..3 {
            let x = lattice.vectors[(r, i)] as f32;
            if !x.is_finite() || x.abs() > 4096.0 {
                return Err(error("invalid periodic lattice"));
            }
            column[r] = x;
        }
    }
    let [a, b, c] = columns.map(|v| nalgebra::Vector3::new(v[0], v[1], v[2]));
    let (measure, spacing) = match structure.periodic {
        PeriodicBoundary::Chain => {
            let length = a.norm();
            (length, [length, 0.0, 0.0])
        }
        PeriodicBoundary::Slab => {
            let area = a.cross(&b).norm();
            let h = b.norm();
            (area, [area / h, h, 0.0])
        }
        _ => {
            let bc = b.cross(&c);
            let volume = a.dot(&bc).abs();
            let area = bc.norm();
            let h = c.norm();
            (volume, [volume / area, area / h, h])
        }
    };
    if !measure.is_finite() || measure < 1e-3 {
        return Err(error("singular periodic lattice"));
    }
    Ok(CellData {
        mask,
        columns,
        spacing,
    })
}
#[cfg(test)]
mod tests;
