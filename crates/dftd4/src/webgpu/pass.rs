use super::{error, AtmCharges, GpuD4Context, GpuResult, Options, Precision, LAYOUTS};
use crate::{DispersionModel, Model, PeriodicBoundary, Structure};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Config {
    counts: [u32; 4],
    values: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReferenceConfig {
    counts: [u32; 4],
    bases: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Species {
    references: [u32; 4],
    charge: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeometryConfig {
    counts: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Task {
    atoms: [u32; 4],
    image_j: [i32; 4],
    image_k: [i32; 4],
    parameters: [[f32; 4]; 4],
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "reduction_test.rs"]
mod reduction_test;

enum Inputs<'a> {
    Host(&'a [f64]),
    Device {
        positions: &'a wgpu::Buffer,
        charges: &'a wgpu::Buffer,
    },
}

/// Retained, independently callable D4-family compute pass for one fixed topology.
///
/// Each encode recomputes all geometry-dependent quantities on the GPU. The
/// reference model is borrowed only during construction. Uploading new geometry
/// and charges reuses all device allocations and pipelines. Input uploads and
/// encoding must follow the intended queue order; copying outputs retains an
/// earlier result before the next evaluation overwrites it.
pub struct GpuD4 {
    context: Arc<GpuD4Context>,
    atomic_numbers: Vec<u8>,
    weight_couplings: u32,
    coefficient_pairs: u32,
    positions: wgpu::Buffer,
    charges: wgpu::Buffer,
    result: wgpu::Buffer,
    status: wgpu::Buffer,
    factors: wgpu::Buffer,
    staging: wgpu::Buffer,
    groups: Vec<wgpu::BindGroup>,
    _owned: Vec<wgpu::Buffer>,
    bytes: u64,
    owns_inputs: bool,
}
/// Terminal GPU output. f64 values reconstruct the retained f32 high/low pair.
/// The reconstruction introduces no host-side numerical reduction.
#[derive(Debug, Clone)]
pub struct GpuD4Result {
    /// Total dispersion energy, Hartree.
    pub energy: f64,
    /// Two-body contribution, Hartree.
    pub two_body_energy: f64,
    /// ATM contribution, Hartree.
    pub three_body_energy: f64,
    /// Per-atom energy partition, Hartree.
    pub atom_energies: Vec<f64>,
    /// Cartesian energy gradient at fixed supplied charges, Hartree/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Raw affine-strain derivative at fixed charges, Hartree; no volume normalization.
    pub sigma: [[f64; 3]; 3],
    /// Partial derivative of the energy with respect to each supplied charge.
    pub charge_potential: Vec<f64>,
    /// Partial derivative with respect to each coordination number.
    pub cn_potential: Vec<f64>,
    /// Coordination numbers computed by the GPU.
    pub coordination_numbers: Vec<f64>,
}
impl GpuD4 {
    /// Prepare immutable references and resident storage for a finite molecule.
    ///
    /// Domain: 1..=1024 atoms, matching model species, finite charges |q|<=128,
    /// centered coordinates within +/-4096 Bohr, and atom separation >=0.01 Bohr.
    /// Molecular charges are explicit; this pass never substitutes an EEQ solve.
    /// Invalid/unsupported input returns an error without CPU fallback.
    pub fn new(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        charges: &[f64],
    ) -> GpuResult<Self> {
        Self::prepare(context, structure, model, options, Inputs::Host(charges))
    }

    /// Bind caller-owned coordinates and charges directly, without input copies.
    ///
    /// The coordinate buffer contains N centered vec4<f32> records in Bohr and
    /// the charge buffer contains N f32 charges. Both must have STORAGE usage,
    /// exactly the documented size, and belong to the context's device. They
    /// remain caller-owned. Encode after each producer update before consuming
    /// results; queued input changes cannot invalidate old status automatically.
    /// Only topology is read from `structure`; device values are checked on GPU.
    pub fn from_device_inputs(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        positions: &wgpu::Buffer,
        charges: &wgpu::Buffer,
    ) -> GpuResult<Self> {
        Self::prepare(
            context,
            structure,
            model,
            options,
            Inputs::Device { positions, charges },
        )
    }

    fn prepare(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        inputs: Inputs<'_>,
    ) -> GpuResult<Self> {
        validate_topology(structure)?;
        let owns_inputs = matches!(inputs, Inputs::Host(_));
        let (packed_positions, packed_charges) = match inputs {
            Inputs::Host(charges) => pack_inputs(structure, charges)?,
            Inputs::Device { positions, charges } => {
                for (buffer, size) in [
                    (positions, structure.natoms * 16),
                    (charges, structure.natoms * 4),
                ] {
                    if buffer.size() != size as u64
                        || !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
                    {
                        return Err(error(
                            "D4 bound inputs require exact N*16/N*4 byte sizes and STORAGE usage",
                        ));
                    }
                }
                (Vec::new(), Vec::new())
            }
        };
        let (pair, atm, screened) = options.packed()?;
        let packed = model.pack_reference_data().map_err(error)?;
        let n = structure.natoms;
        let u = packed.species.len();
        let m = packed.max_reference_count as usize;
        let refs = packed.references.len();
        // Standard D4 interpolation has no partner dependence. Neutral weights
        // and C6 are needed only by an active neutral-charge ATM contribution.
        let weight_couplings = if matches!(model, Model::D4(_)) { 1 } else { u };
        let neutral = options.atm_charges == AtmCharges::Neutral && atm[2] != 0.0 && n >= 3;
        let factor_planes = if neutral { 2 } else { 1 };
        let weight_bytes = (1 + factor_planes) * n * weight_couplings * m * 8;
        let factor_bytes = factor_planes * n * n * 16;
        // Preserve arbitrary explicitly modified reference tables: use the
        // triangular contraction only when the packed table is exactly symmetric.
        let symmetric = (0..refs).all(|i| {
            (0..i).all(|j| packed.c6[i * refs + j].to_bits() == packed.c6[j * refs + i].to_bits())
        });
        let coefficient_pairs = if symmetric { n * (n + 1) / 2 } else { n * n };
        let reference_flags = packed.charge_law
            | if matches!(model, Model::D4(_)) {
                0x100
            } else {
                0
            }
            | if neutral { 0 } else { 0x200 }
            | if symmetric { 0x400 } else { 0 };
        let mut owners = Vec::with_capacity(n);
        let mut metadata = Vec::with_capacity(n);
        for element in &structure.elements {
            let index = model
                .unique_vec()
                .iter()
                .position(|&z| z == element.atomic_number())
                .ok_or_else(|| error("input atom is absent from the model's species table"))?;
            owners.push(index as u32);
            let data = [
                *model
                    .rcov()
                    .get(index)
                    .ok_or_else(|| error("covalent-radius extent"))?,
                *model
                    .en()
                    .get(index)
                    .ok_or_else(|| error("electronegativity extent"))?,
                *model
                    .r4r2()
                    .get(index)
                    .ok_or_else(|| error("radial-moment extent"))?,
                0.0,
            ];
            if data
                .iter()
                .any(|x| !x.is_finite() || !(*x as f32).is_finite())
                || data[0] <= 0.0
                || data[2] <= 0.0
            {
                return Err(error("invalid atomic reference metadata"));
            }
            metadata.push(data.map(|x| x as f32));
        }
        let species = packed
            .species
            .iter()
            .zip(&packed.charge)
            .map(|(&references, &charge)| Species { references, charge })
            .collect::<Vec<_>>();
        let mut tables = packed
            .references
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let wf_base = tables.len();
        tables.extend_from_slice(&packed.wf);
        let c6_base = tables.len();
        tables.extend_from_slice(&packed.c6);
        let precision = u32::from(options.precision == Precision::Compensated);
        let config = Config {
            counts: [n as u32, packed.charge_law, precision, 0],
            values: [options.cutoff.cn as f32, 0.0, 0.0, 0.0],
        };
        let reference_config = ReferenceConfig {
            counts: [n as u32, u as u32, m as u32, refs as u32],
            bases: [0, wf_base as u32, c6_base as u32, reference_flags],
        };
        let mut geometry_config = GeometryConfig {
            counts: [n as u32, n as u32, if neutral { 1 } else { 2 }, 0],
            cell: [[0.0; 4]; 3],
        };
        geometry_config.cell[0][3] = precision as f32;
        let tasks = [options.cutoff.disp2, options.cutoff.disp3]
            .into_iter()
            .enumerate()
            .map(|(i, radius)| Task {
                atoms: [0, 0, 0, (i + 2) as u32],
                image_j: [0; 4],
                image_k: [0; 4],
                parameters: [
                    pair,
                    atm,
                    [screened, options.widths[i].min(radius) as f32, 0.0, 0.0],
                    [radius as f32, 0.0, 0.0, 0.0],
                ],
            })
            .collect::<Vec<_>>();
        let limits = context.device.limits();
        let sizes = [
            n * 64,
            weight_bytes,
            factor_bytes,
            2 * n * 128,
            (2 + 2 * n) * 128,
            tables.len() * 4,
        ];
        if sizes.iter().any(|&size| {
            size as u64 > u64::from(limits.max_storage_buffer_binding_size)
                || size as u64 > limits.max_buffer_size
        }) || n as u32 > limits.max_compute_workgroups_per_dimension
        {
            return Err(error(
                "D4 buffer or dispatch size exceeds the selected device limits",
            ));
        }
        let device = &context.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let init = |label, bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage,
            })
        };
        let allocate = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let config = init(
            "D4 coordination config",
            bytemuck::bytes_of(&config),
            wgpu::BufferUsages::UNIFORM,
        );
        let ref_config = init(
            "D4 reference config",
            bytemuck::bytes_of(&reference_config),
            wgpu::BufferUsages::UNIFORM,
        );
        let geo_config = init(
            "D4 geometry config",
            bytemuck::bytes_of(&geometry_config),
            wgpu::BufferUsages::UNIFORM,
        );
        let (positions, charges) = match inputs {
            Inputs::Host(_) => (
                init(
                    "D4 coordinates",
                    bytemuck::cast_slice(&packed_positions),
                    storage | copy,
                ),
                init(
                    "D4 charges",
                    bytemuck::cast_slice(&packed_charges),
                    storage | copy,
                ),
            ),
            Inputs::Device { positions, charges } => (positions.clone(), charges.clone()),
        };
        let atoms = allocate("D4 descriptor atoms", n * 64, storage | copy);
        let metadata = init(
            "D4 atomic references",
            bytemuck::cast_slice(&metadata),
            storage,
        );
        let owners = init("D4 atom species", bytemuck::cast_slice(&owners), storage);
        let species = init(
            "D4 species references",
            bytemuck::cast_slice(&species),
            storage,
        );
        let tables = init(
            "D4 immutable tables",
            bytemuck::cast_slice(&tables),
            storage,
        );
        // Reference weights die after C6 construction. The next dispatch
        // reuses this allocation for direct pair/ATM response records.
        let weights = allocate(
            "D4 reference/response scratch",
            weight_bytes.max(2 * n * 128),
            storage | copy,
        );
        let factors = allocate("D4 dynamic C6 planes", factor_bytes, storage | copy);
        let tasks = init(
            "D4 damping templates",
            bytemuck::cast_slice(&tasks),
            storage,
        );
        let direct = weights.clone();
        let result = allocate("D4 result hi/lo", (2 + 2 * n) * 128, storage | copy);
        let status = init(
            "D4 terminal status",
            bytemuck::bytes_of(&1_u32),
            storage | copy,
        );
        let staging = allocate(
            "D4 retained readback",
            (2 + 2 * n) * 128 + 4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let bindings: [&[&wgpu::Buffer]; 3] = [
            &[
                &config, &atoms, &metadata, &direct, &result, &status, &positions, &charges,
            ],
            &[
                &ref_config,
                &atoms,
                &owners,
                &species,
                &tables,
                &weights,
                &factors,
                &status,
            ],
            &[&geo_config, &atoms, &tasks, &direct, &status, &factors],
        ];
        let groups = bindings
            .iter()
            .zip(&context.layouts)
            .map(|(buffers, layout)| {
                let entries = buffers
                    .iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("independent D4 buffers"),
                    layout,
                    entries: &entries,
                })
            })
            .collect();
        let owned = vec![
            config, ref_config, geo_config, atoms, metadata, owners, species, tables, weights,
            tasks,
        ];
        let bytes = owned
            .iter()
            .chain([&factors, &result, &status, &staging])
            .map(wgpu::Buffer::size)
            .sum::<u64>()
            + if owns_inputs {
                positions.size() + charges.size()
            } else {
                0
            };
        Ok(Self {
            context,
            atomic_numbers: structure
                .elements
                .iter()
                .map(|e| e.atomic_number())
                .collect(),
            weight_couplings: weight_couplings as u32,
            coefficient_pairs: coefficient_pairs as u32,
            positions,
            charges,
            result,
            status,
            factors,
            staging,
            groups,
            _owned: owned,
            bytes,
            owns_inputs,
        })
    }
    /// Fixed atom count.
    pub fn natoms(&self) -> usize {
        self.atomic_numbers.len()
    }
    /// Owned logical buffer bytes, including retained readback; excludes shared pipelines and borrowed inputs.
    pub fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    /// Number of owned GPU allocations, excluding shared pipelines and borrowed inputs.
    pub fn allocated_buffer_count(&self) -> usize {
        self._owned.len() + 4 + if self.owns_inputs { 2 } else { 0 }
    }
    /// Shared device context.
    pub fn context(&self) -> &Arc<GpuD4Context> {
        &self.context
    }
    /// Raw result records: total high/low, N atom high, then N atom low; 32 f32 per record.
    /// Record offsets: gradient 0..3, total E=3, pair E=7, ATM E=11,
    /// sigma rows=12,16,20, dE/dCN=24, CN=26, dE/dq=28. Check status first.
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        &self.result
    }
    /// One u32 status word; zero means successful evaluation. Nonzero results must be rejected.
    pub fn status_buffer(&self) -> &wgpu::Buffer {
        &self.status
    }
    /// C6 planes, each N*N vec4 in row-major order:
    /// `[C6,dC6/dCN_i,dC6/dCN_j,dC6/dq_i]`. The live plane is always present.
    /// A second, neutral plane exists only for active neutral-charge ATM with
    /// at least three atoms. Use `c6_plane_count` and check terminal status first.
    pub fn c6_buffer(&self) -> &wgpu::Buffer {
        &self.factors
    }
    /// Number of resident C6 planes: live, plus neutral when required by ATM.
    pub fn c6_plane_count(&self) -> usize {
        self.factors.size() as usize / (self.natoms() * self.natoms() * 16)
    }
    /// Transactionally validate and upload new same-topology molecular inputs.
    /// Existing state is preserved on a host validation error. Successful upload
    /// invalidates the last terminal result until the next encode completes.
    pub fn update_inputs(&mut self, structure: &Structure, charges: &[f64]) -> GpuResult<()> {
        if !self.owns_inputs {
            return Err(error(
                "update caller-owned D4 inputs through their producer, then encode",
            ));
        }
        validate_host_inputs(structure, charges)?;
        if !structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .eq(self.atomic_numbers.iter().copied())
        {
            return Err(error("a D4 pass requires unchanged atom topology"));
        }
        let queue = &self.context.queue;
        queue.write_buffer(&self.status, 0, bytemuck::bytes_of(&1_u32));
        // Pack directly into wgpu's upload staging; no temporary Vec or extra
        // host-to-staging copy. Native wgpu still owns its staging allocations.
        {
            let mut staging = queue
                .write_buffer_with(
                    &self.positions,
                    0,
                    wgpu::BufferSize::new(self.positions.size())
                        .expect("validated nonempty coordinates"),
                )
                .ok_or_else(|| error("coordinate staging allocation failed"))?;
            for (i, position) in centered_positions(structure).enumerate() {
                staging
                    .slice(16 * i..16 * (i + 1))
                    .copy_from_slice(bytemuck::bytes_of(&position));
            }
        }
        {
            let mut staging = queue
                .write_buffer_with(
                    &self.charges,
                    0,
                    wgpu::BufferSize::new(self.charges.size()).expect("validated nonempty charges"),
                )
                .ok_or_else(|| error("charge staging allocation failed"))?;
            for (i, &charge) in charges.iter().enumerate() {
                staging
                    .slice(4 * i..4 * (i + 1))
                    .copy_from_slice(&(charge as f32).to_ne_bytes());
            }
        }
        Ok(())
    }
    /// Copy centered device coordinates (vec4<f32>) and charges (f32), then encode.
    /// Sources must belong to this device and have COPY_SRC usage and sufficient size.
    /// No host map, wait, or numerical evaluation occurs. Domain errors surface in status.
    pub fn encode_with_inputs(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
        charges: &wgpu::Buffer,
    ) -> GpuResult<()> {
        for (source, target) in [(positions, &self.positions), (charges, &self.charges)] {
            if source.size() < target.size()
                || (source != target
                    && (!source.usage().contains(wgpu::BufferUsages::COPY_SRC)
                        || !target.usage().contains(wgpu::BufferUsages::COPY_DST)))
            {
                return Err(error(
                    "D4 input copy requires sufficient size, COPY_SRC, and COPY_DST",
                ));
            }
        }
        for (source, target) in [(positions, &self.positions), (charges, &self.charges)] {
            if source != target {
                encoder.copy_buffer_to_buffer(source, 0, target, 0, target.size());
            }
        }
        self.encode(encoder);
        Ok(())
    }
    /// Record six ordered dispatches in one compute pass. No D4 buffer/pipeline
    /// allocation, queue submission, host wait, or readback occurs here. WebGPU
    /// tracks storage hazards between dispatches. Previous outputs are
    /// overwritten; unsupported numerical input sets terminal status.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        let n = self.natoms() as u32;
        let counts = [
            n.div_ceil(64),
            (n * self.weight_couplings).div_ceil(64),
            self.coefficient_pairs.div_ceil(64),
            n,
            n.div_ceil(64),
            1,
        ];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("independent D4 stages"),
            timestamp_writes: None,
        });
        for (i, pipeline) in self.context.pipelines.iter().enumerate() {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.groups[LAYOUTS[i]], &[]);
            pass.dispatch_workgroups(counts[i], 1, 1);
        }
    }
    /// Submit a complete device evaluation and return its queue submission index.
    pub fn submit(&self) -> wgpu::SubmissionIndex {
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("independent D4 pass"),
                });
        self.encode(&mut encoder);
        self.context.queue.submit([encoder.finish()])
    }
    /// Materialize the last queued result on native targets. Reuses the retained staging buffer.
    /// Rejects unevaluated, nonfinite, or device-domain failures. No CPU energy/gradient calculation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback(&mut self) -> GpuResult<GpuD4Result> {
        let encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        self.readback_encoded(encoder)
    }

    /// Evaluate the current inputs and return host results using one submission.
    /// This is the synchronous native convenience path. Resident consumers use
    /// `encode` and the result/status buffers, which require no host readback.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate(&mut self) -> GpuResult<GpuD4Result> {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        self.encode(&mut encoder);
        self.readback_encoded(encoder)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_encoded(&mut self, mut encoder: wgpu::CommandEncoder) -> GpuResult<GpuD4Result> {
        use std::{sync::mpsc, time::Duration};
        let size = self.result.size();
        encoder.copy_buffer_to_buffer(&self.result, 0, &self.staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.staging, size, 4);
        let submission = self.context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        self.staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = sender.send(r);
        });
        let mapped = (|| {
            self.context
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(8)),
                })
                .map_err(error)?;
            receiver
                .recv_timeout(Duration::from_secs(8))
                .map_err(error)?
                .map_err(error)?;
            let view = self.staging.get_mapped_range(..).map_err(error)?;
            let status = u32::from_ne_bytes(
                view[size as usize..size as usize + 4]
                    .try_into()
                    .map_err(error)?,
            );
            if status != 0 {
                return Err(error(format!(
                    "unevaluated or invalid device state (status={status:#x})"
                )));
            }
            let values: &[f32] = bytemuck::try_cast_slice(&view[..size as usize]).map_err(error)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite terminal D4 result"));
            }
            decode(values, self.natoms())
        })();
        self.staging.unmap();
        mapped
    }
}
fn decode(v: &[f32], n: usize) -> GpuResult<GpuD4Result> {
    if v.len() != (2 + 2 * n) * 32 {
        return Err(error("invalid D4 result record extent"));
    }
    let value = |high: usize, low: usize, k: usize| {
        f64::from(v[32 * high + k]) + f64::from(v[32 * low + k])
    };
    let mut out = GpuD4Result {
        energy: value(0, 1, 3),
        two_body_energy: value(0, 1, 7),
        three_body_energy: value(0, 1, 11),
        sigma: std::array::from_fn(|r| std::array::from_fn(|c| value(0, 1, 12 + 4 * r + c))),
        atom_energies: Vec::with_capacity(n),
        gradient: Vec::with_capacity(n),
        charge_potential: Vec::with_capacity(n),
        cn_potential: Vec::with_capacity(n),
        coordination_numbers: Vec::with_capacity(n),
    };
    for i in 0..n {
        let a = 2 + i;
        let b = 2 + n + i;
        out.atom_energies.push(value(a, b, 3));
        out.gradient.push(std::array::from_fn(|k| value(a, b, k)));
        out.charge_potential.push(value(a, b, 28));
        out.cn_potential.push(value(a, b, 24));
        out.coordination_numbers.push(value(a, b, 26));
    }
    Ok(out)
}
fn validate_topology(structure: &Structure) -> GpuResult<()> {
    let n = structure.natoms;
    if n == 0 || n > 1024 || structure.positions.len() != n || structure.elements.len() != n {
        return Err(error(
            "D4 requires 1..=1024 atoms and matching coordinate/element extents",
        ));
    }
    if structure.periodic != PeriodicBoundary::None {
        return Err(error("standalone D4 pass requires a finite molecule; periodic images require the periodic adapter"));
    }
    Ok(())
}
fn validate_host_inputs(structure: &Structure, charges: &[f64]) -> GpuResult<()> {
    validate_topology(structure)?;
    let n = structure.natoms;
    if charges.len() != n {
        return Err(error("D4 requires one supplied charge per atom"));
    }
    if charges.iter().any(|q| !q.is_finite() || q.abs() > 128.0) {
        return Err(error("D4 charges must be finite with |q|<=128"));
    }
    let origin = structure.positions[0];
    for position in &structure.positions {
        let p = [
            position.x - origin.x,
            position.y - origin.y,
            position.z - origin.z,
            0.0,
        ];
        if p.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
            return Err(error("centered D4 coordinates exceed +/-4096 Bohr"));
        }
    }
    Ok(())
}
fn centered_positions(structure: &Structure) -> impl Iterator<Item = [f32; 4]> + '_ {
    let origin = structure.positions[0];
    structure.positions.iter().map(move |position| {
        [
            (position.x - origin.x) as f32,
            (position.y - origin.y) as f32,
            (position.z - origin.z) as f32,
            0.0,
        ]
    })
}
fn pack_inputs(structure: &Structure, charges: &[f64]) -> GpuResult<(Vec<[f32; 4]>, Vec<f32>)> {
    validate_host_inputs(structure, charges)?;
    Ok((
        centered_positions(structure).collect(),
        charges.iter().map(|&q| q as f32).collect(),
    ))
}
