use super::{error, AtmCharges, GpuD4Context, GpuResult, Options, Precision, LAYOUTS};
use crate::d4::{DispersionModel, Model, PeriodicBoundary, Structure};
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
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PeriodicParams {
    counts0: [u32; 4],
    images: [u32; 4],
    flags: [u32; 4],
    cutoffs: [f32; 4],
    pair: [f32; 4],
    atm: [f32; 4],
    widths: [f32; 4],
}

const STATUS_ATM_OVERFLOW: u32 = 16;

/// Largest atom count whose pair planes stay inside 32-bit shader indices.
const INDEX_ATOMS: u64 = 23_170;
/// Bytes of one dense C6 plane entry `[C6, dC6/dCN_i, dC6/dCN_j, dC6/dq_i]`.
const C6_ENTRY_BYTES: u64 = 16;
/// Bytes per periodic ATM neighbor slot: three vec4 precomputed edge records and one index.
const ATM_SLOT_BYTES: u64 = 52;
/// Per-atom device records: descriptor, metadata, species, response scratch,
/// high/low result, retained readback, coordinates and charge.
const ATOM_BYTES: u64 = 64 + 16 + 4 + 2 * 128 + 2 * 2 * 128 + 16 + 4;

/// Resident dense C6 planes: the live plane, plus a neutral-charge plane when
/// an active ATM term uses neutral references.
pub(super) fn c6_planes(options: &Options) -> GpuResult<u64> {
    let (_, atm, _) = options.packed()?;
    Ok(1 + u64::from(options.atm_charges == AtmCharges::Neutral && atm[2] != 0.0))
}

/// Largest single storage binding the device accepts, in bytes.
pub(super) fn binding_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// Largest atom count the device holds: the C6 planes are the only O(N^2)
/// buffer and must fit one storage binding and the 32-bit pair index.
pub(super) fn admitted_atoms(limits: &wgpu::Limits, planes: u64) -> u64 {
    (binding_limit(limits) / (C6_ENTRY_BYTES * planes))
        .isqrt()
        .min(INDEX_ATOMS)
}

/// First periodic ATM neighbor row length: twice the mean neighbor count of
/// the ATM sphere, with a floor that covers dense local environments. Rows
/// grow on device-reported overflow.
fn atm_rows(natoms: usize, volume: f64, disp3: f64) -> usize {
    let mean = if volume > 1.0e-6 {
        let sphere = (4.0 / 3.0) * std::f64::consts::PI * disp3.powi(3);
        ((natoms as f64 / volume) * sphere * 2.0).ceil() as usize
    } else {
        0
    };
    mean.max(2048)
}

/// Model of the retained device bytes before any ATM row growth:
/// `planes * 16 * N^2` C6 planes, `N * 868` per-atom records and, for a
/// periodic ATM term, `52 * N * rows` neighbor slots. `cell_volume` is the
/// periodic cell volume in Bohr^3, `None` for a molecule.
pub(super) fn resident_bytes(
    natoms: usize,
    options: &Options,
    cell_volume: Option<f64>,
) -> GpuResult<u64> {
    let (_, atm, _) = options.packed()?;
    let n = natoms as u64;
    let rows = cell_volume.filter(|_| atm[2] != 0.0).map_or(0, |volume| {
        atm_rows(natoms, volume, options.cutoff.disp3) as u64
    });
    Ok((c6_planes(options)? * C6_ENTRY_BYTES)
        .saturating_mul(n)
        .saturating_mul(n)
        .saturating_add(n.saturating_mul(ATOM_BYTES + ATM_SLOT_BYTES * rows)))
}

struct PeriodicFastState {
    dispatch: [u32; 3],
    atm_enabled: bool,
    atm_cap: usize,
    hard_max_cap: usize,
    direct_bytes: u64,
    params_base: PeriodicParams,
    params_sigma: wgpu::Buffer,
    params_no_sigma: wgpu::Buffer,
    atm_nbr_vecs: wgpu::Buffer,
    atm_nbr_meta: wgpu::Buffer,
    atoms: wgpu::Buffer,
    metadata: wgpu::Buffer,
    direct: wgpu::Buffer,
    groups_sigma: [wgpu::BindGroup; 2],
    groups_no_sigma: [wgpu::BindGroup; 2],
}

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
    geometry: super::geometry::Geometry,
    dispatches: [[u32; 3]; 8],
    neighbor_active: bool,
    compact: bool,
    eeq_terminal_tail: bool,
    positions: wgpu::Buffer,
    charges: wgpu::Buffer,
    result: wgpu::Buffer,
    status: wgpu::Buffer,
    factors: wgpu::Buffer,
    staging: wgpu::Buffer,
    groups: Vec<wgpu::BindGroup>,
    group0_no_sigma: wgpu::BindGroup,
    group2_no_sigma: wgpu::BindGroup,
    periodic_fast: Option<PeriodicFastState>,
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
    /// Prepare a molecule or Chain/Slab/Bulk cell with immutable references and
    /// resident storage. Atom counts use device memory and shader index limits.
    /// Domain: nonempty matching model species, finite charges |q|<=128,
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
        validate_topology(structure)?;
        let canonical;
        let structure = if structure.periodic != PeriodicBoundary::None {
            canonical = structure.central_cell_canonicalized().map_err(error)?;
            &canonical
        } else {
            structure
        };
        Self::prepare(
            context,
            structure,
            model,
            options,
            Inputs::Host(charges),
            false,
            false,
        )
    }

    /// Bind caller-owned coordinates and charges directly, without input copies.
    ///
    /// The coordinate buffer contains N centered vec4<f32> records in Bohr and
    /// the charge buffer contains N f32 charges. Both must have STORAGE usage,
    /// exactly the documented size, and belong to the context's device. They
    /// remain caller-owned. Encode after each producer update before consuming
    /// results; queued input changes cannot invalidate old status automatically.
    /// Topology and lattice are read from `structure`. For periodic cells, the
    /// producer must first wrap active fractional coordinates into one cell,
    /// then use a common centering origin. Numeric device values are checked
    /// on GPU; no host geometry or charge computation is performed.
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
            false,
            false,
        )
    }

    /// Internal EEQ GPU path: retain atom-local interpolation features instead of
    /// a dense NxN C6 plane. Independent GpuD4 constructors keep their public
    /// full coefficient buffer contract.
    pub(super) fn from_eeq_device_inputs(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        positions: &wgpu::Buffer,
        charges: &wgpu::Buffer,
        prefer_compact: bool,
    ) -> GpuResult<Self> {
        Self::prepare(
            context,
            structure,
            model,
            options,
            Inputs::Device { positions, charges },
            prefer_compact,
            true,
        )
    }

    fn prepare(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        inputs: Inputs<'_>,
        compact_requested: bool,
        eeq_terminal_tail: bool,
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
        let limits = context.device.limits();
        let mut geometry = super::geometry::Geometry::new(
            structure,
            options.cutoff.cn,
            options.cutoff.disp2,
            if atm[2] != 0.0 {
                options.cutoff.disp3
            } else {
                0.0
            },
            binding_limit(&limits),
        )?;
        let neutral = options.atm_charges == AtmCharges::Neutral
            && atm[2] != 0.0
            && (n >= 3 || geometry.images != 0);
        let factor_planes = if neutral { 2 } else { 1 };
        let weight_bytes = (1 + factor_planes) * n * weight_couplings * m * 8;
        // The compact evaluator is scoped to molecular standard D4 and is
        // internal to automatic EEQ; all public coefficient-plane readers keep
        // their existing N*N vec4 layout.
        let compact = compact_requested
            && geometry.images == 0
            && matches!(model, Model::D4(_))
            && m <= 64
            && n >= 256;
        let factor_bytes = if compact {
            n * (2 * m + 1) * 16
        } else {
            factor_planes * n * n * 16
        };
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
            | if symmetric { 0x400 } else { 0 }
            | if compact { 0x800 } else { 0 };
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
        metadata.append(&mut geometry.records);
        geometry.records.shrink_to_fit();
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
        if compact {
            while tables.len() % 4 != 0 {
                tables.push(0.0);
            }
        }
        let precision = u32::from(options.precision == Precision::Compensated);
        let config = Config {
            counts: [n as u32, packed.charge_law, precision, 0],
            values: [options.cutoff.cn as f32, geometry.images as f32, 0.0, 0.0],
        };
        let reference_config = ReferenceConfig {
            counts: [n as u32, u as u32, m as u32, refs as u32],
            bases: [0, wf_base as u32, c6_base as u32, reference_flags],
        };
        let mut geometry_config = GeometryConfig {
            counts: [
                n as u32,
                n as u32,
                if compact {
                    3
                } else if neutral {
                    1
                } else {
                    2
                },
                if compact {
                    (m as u32) << 8 | if neutral { 4 } else { 0 }
                } else {
                    0
                },
            ],
            cell: geometry.packed_cell(),
        };
        geometry_config.cell[0][3] = precision as f32;
        geometry_config.cell[1][3] = geometry.interaction_images as f32;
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
                    [
                        radius as f32,
                        0.0,
                        if geometry.images == 0 { 0.0 } else { 1.0 },
                        geometry.images as f32,
                    ],
                ],
            })
            .collect::<Vec<_>>();
        // Each neighbor row stores a [min_word, max_word_plus_1] header in
        // [0..2*N) followed by one bit per candidate atom in [2*N..2*N+N*words),
        // retained entirely on the device across evaluations.
        let neighbor_words = n.div_ceil(32);
        let neighbor_u32s = (n as u64)
            .checked_mul(2_u64 + neighbor_words as u64)
            .ok_or_else(|| error("D4 neighbor bitset size overflow"))?;
        let neighbor_bytes = neighbor_u32s
            .checked_mul(4)
            .ok_or_else(|| error("D4 neighbor bitset size overflow"))?;
        let max_storage = binding_limit(&limits);
        let neighbor_active = geometry.images == 0
            && atm[2] != 0.0
            && n >= 256
            && neighbor_bytes <= max_storage
            && neighbor_u32s <= u64::from(u32::MAX)
            && (2 * n as u64 * 128).saturating_add(neighbor_bytes) <= max_storage
            && neighbor_bytes <= (usize::MAX - 2 * n * 128) as u64;
        // Geometry counts.w bit 1 selects the retained GPU adjacency path;
        // bit 0 retains the independent legacy ATM Cartesian convention;
        // bit 3 (8u) skips virial/sigma accumulation in d4_molecular_main.
        if neighbor_active {
            geometry_config.counts[3] |= 2;
        }
        let mut config_no_sigma_data = config;
        config_no_sigma_data.values[2] = 1.0;
        let mut geo_config_no_sigma_data = geometry_config;
        geo_config_no_sigma_data.counts[3] |= 8;
        let counts = [
            n as u64,
            (n as u64 * weight_couplings as u64).div_ceil(64),
            (coefficient_pairs as u64).div_ceil(64),
            (n as u64).div_ceil(64),
            n as u64,
            n as u64,
            n as u64,
            1,
        ];
        let mut dispatches = [[0; 3]; 8];
        for (output, count) in dispatches.iter_mut().zip(counts) {
            *output =
                super::geometry::dispatch(count, limits.max_compute_workgroups_per_dimension)?;
        }
        let sizes = [
            n * 64,
            weight_bytes,
            factor_bytes,
            2 * n * 128,
            (2 + 2 * n) * 128,
            tables.len() * 4,
            metadata.len() * 16,
        ];
        if sizes.iter().any(|&size| size as u64 > max_storage)
            || (2 + 2 * n) as u64 * 128 + 4 > limits.max_buffer_size
        {
            return Err(error(format!(
                "D4 buffers for {n} atoms exceed the device storage binding limit of \
                 {max_storage} bytes (largest request {} bytes)",
                sizes.iter().max().copied().unwrap_or(0)
            )));
        }
        // The binding limits above bound each buffer; whether the device can
        // hold all of them at once is known only by allocating.
        #[cfg(not(target_arch = "wasm32"))]
        let memory_scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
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
        let config_no_sigma = init(
            "D4 coordination config (no-sigma)",
            bytemuck::bytes_of(&config_no_sigma_data),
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
        let geo_config_no_sigma = init(
            "D4 geometry config (no-sigma)",
            bytemuck::bytes_of(&geo_config_no_sigma_data),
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
        let direct_bytes = 2 * n * 128;
        let neighbor_region = if neighbor_active {
            neighbor_bytes as usize
        } else {
            4
        };
        // Reference weights are dead after C6 construction. Reuse the SAME
        // scratch allocation for responses [0..direct_bytes] and a disjoint
        // resident neighbor region [direct_bytes..], avoiding extra allocations,
        // host copies and redundant GPU storage lifetime transitions.
        let weights = allocate(
            "D4 reference/response/neighbor scratch",
            weight_bytes.max(direct_bytes + neighbor_region),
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
            (2 + 2 * n) * 128 + 4 + if eeq_terminal_tail { n * 64 + 16 } else { 0 },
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
            &[
                &geo_config,
                &atoms,
                &tasks,
                &direct,
                &status,
                &factors,
                if compact { &tables } else { &metadata },
                &direct,
            ],
        ];
        let build_group = |buffers: &[&wgpu::Buffer], layout: &wgpu::BindGroupLayout| {
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: if buffers.len() == 8
                        && (i == 3 || i == 7)
                        && std::ptr::eq(*b, &direct)
                    {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: if i == 7 { direct_bytes as u64 } else { 0 },
                            size: wgpu::BufferSize::new(if i == 7 {
                                neighbor_region as u64
                            } else {
                                direct_bytes as u64
                            }),
                        })
                    } else {
                        b.as_entire_binding()
                    },
                })
                .collect::<Vec<_>>();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("independent D4 buffers"),
                layout,
                entries: &entries,
            })
        };
        let groups = bindings
            .iter()
            .zip(&context.layouts)
            .map(|(buffers, layout)| build_group(buffers, layout))
            .collect();
        let group0_no_sigma = build_group(
            &[
                &config_no_sigma,
                &atoms,
                &metadata,
                &direct,
                &result,
                &status,
                &positions,
                &charges,
            ],
            &context.layouts[0],
        );
        let group2_no_sigma = build_group(
            &[
                &geo_config_no_sigma,
                &atoms,
                &tasks,
                &direct,
                &status,
                &factors,
                if compact { &tables } else { &metadata },
                &direct,
            ],
            &context.layouts[2],
        );
        let periodic_fast = if geometry.images > 0 {
            let p_dispatch =
                super::geometry::dispatch(n as u64, limits.max_compute_workgroups_per_dimension)?;
            let atm_enabled = atm[2] != 0.0 && geometry.atm_images > 0;
            let max_atm_sites = n * geometry.atm_images;
            let max_vecs_elems = (max_storage / 16).min(u64::from(u32::MAX)) / 3;
            let max_cap_by_vecs = (max_vecs_elems / n as u64) as usize;
            let max_meta_elems = (max_storage / 4).min(u64::from(u32::MAX));
            let max_cap_by_meta = (max_meta_elems.saturating_sub(n as u64) / n as u64) as usize;
            let hard_max_cap = if atm_enabled {
                max_atm_sites.min(max_cap_by_vecs).min(max_cap_by_meta)
            } else {
                0
            };
            if atm_enabled && hard_max_cap == 0 {
                return Err(error(
                    "D4 periodic ATM neighbor buffer exceeds device storage limit",
                ));
            }
            let atm_cap = if atm_enabled {
                let vol = geometry
                    .cell
                    .as_ref()
                    .map_or(0.0, |c| c.determinant().abs());
                atm_rows(n, vol, options.cutoff.disp3).min(hard_max_cap)
            } else {
                0
            };
            let vecs_bytes = if atm_enabled {
                3 * n * atm_cap * 16
            } else {
                48
            };
            let meta_bytes = if atm_enabled {
                (n + n * atm_cap) * 4
            } else {
                4
            };
            let atm_nbr_vecs = allocate("D4 periodic ATM neighbor vecs", vecs_bytes, storage);
            let atm_nbr_meta = allocate(
                "D4 periodic ATM neighbor meta",
                meta_bytes,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let c6_mode = if neutral { 1_u32 } else { 2_u32 };
            let params_base = PeriodicParams {
                counts0: [n as u32, packed.charge_law, precision, 0],
                images: [
                    geometry.cn_image_count() as u32,
                    geometry.pair_image_count() as u32,
                    geometry.atm_image_count() as u32,
                    geometry.image_count() as u32,
                ],
                flags: [c6_mode, atm_cap as u32, 1, p_dispatch[0]],
                cutoffs: [
                    options.cutoff.cn as f32,
                    options.cutoff.disp2 as f32,
                    options.cutoff.disp3 as f32,
                    screened,
                ],
                pair,
                atm,
                widths: [
                    options.widths[0].min(options.cutoff.disp2) as f32,
                    options.widths[1].min(options.cutoff.disp3) as f32,
                    0.0,
                    0.0,
                ],
            };
            let mut params_no_sigma_data = params_base;
            params_no_sigma_data.flags[2] = 0;
            let params_sigma = init(
                "D4 periodic fast params (sigma)",
                bytemuck::bytes_of(&params_base),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let params_no_sigma = init(
                "D4 periodic fast params (no-sigma)",
                bytemuck::bytes_of(&params_no_sigma_data),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            let direct_len = direct_bytes as u64;
            let groups_sigma = build_periodic_bind_groups(
                device,
                &context.periodic_layouts,
                &params_sigma,
                &atoms,
                &metadata,
                &direct,
                direct_len,
                &result,
                &status,
                &positions,
                &charges,
                &factors,
                &atm_nbr_vecs,
                &atm_nbr_meta,
            );
            let groups_no_sigma = build_periodic_bind_groups(
                device,
                &context.periodic_layouts,
                &params_no_sigma,
                &atoms,
                &metadata,
                &direct,
                direct_len,
                &result,
                &status,
                &positions,
                &charges,
                &factors,
                &atm_nbr_vecs,
                &atm_nbr_meta,
            );
            Some(PeriodicFastState {
                dispatch: p_dispatch,
                atm_enabled,
                atm_cap,
                hard_max_cap,
                direct_bytes: direct_len,
                params_base,
                params_sigma,
                params_no_sigma,
                atm_nbr_vecs,
                atm_nbr_meta,
                atoms: atoms.clone(),
                metadata: metadata.clone(),
                direct: direct.clone(),
                groups_sigma,
                groups_no_sigma,
            })
        } else {
            None
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(e) = resolved(memory_scope.pop()).flatten() {
            return Err(error(format!(
                "device cannot hold the D4 buffers for {n} atoms: {e}"
            )));
        }
        let owned = vec![
            config,
            config_no_sigma,
            ref_config,
            geo_config,
            geo_config_no_sigma,
            atoms,
            metadata,
            owners,
            species,
            tables,
            weights,
            tasks,
        ];
        let periodic_bytes = periodic_fast.as_ref().map_or(0, |pf| {
            pf.params_sigma.size()
                + pf.params_no_sigma.size()
                + pf.atm_nbr_vecs.size()
                + pf.atm_nbr_meta.size()
        });
        let bytes = owned
            .iter()
            .chain([&factors, &result, &status, &staging])
            .map(wgpu::Buffer::size)
            .sum::<u64>()
            + periodic_bytes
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
            geometry,
            dispatches,
            neighbor_active,
            compact,
            eeq_terminal_tail,
            positions,
            charges,
            result,
            status,
            factors,
            staging,
            groups,
            group0_no_sigma,
            group2_no_sigma,
            periodic_fast,
            _owned: owned,
            bytes,
            owns_inputs,
        })
    }
    /// Lattice images retained by the periodic stencil (zero for molecules).
    pub fn image_count(&self) -> usize {
        self.geometry.image_count()
    }
    /// Pruned periodic image prefix for 3-body ATM interactions.
    pub fn atm_image_count(&self) -> usize {
        self.geometry.atm_image_count()
    }
    /// Pruned periodic image prefix for coordination numbers.
    pub fn cn_image_count(&self) -> usize {
        self.geometry.cn_image_count()
    }
    /// Pruned periodic image prefix for 2-body dispersion pairs.
    pub fn pair_image_count(&self) -> usize {
        self.geometry.pair_image_count()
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
        self._owned.len()
            + 4
            + if self.periodic_fast.is_some() { 4 } else { 0 }
            + if self.owns_inputs { 2 } else { 0 }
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
    /// A second, neutral plane exists for active neutral-charge ATM with at
    /// least three atoms or a periodic cell. Use `c6_plane_count` and check status.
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
        if !self.geometry.matches(structure) {
            return Err(error(
                "D4 lattice or periodicity changed; prepare a new pass for the new cell",
            ));
        }
        let canonical;
        let structure = if structure.periodic != PeriodicBoundary::None {
            canonical = structure.central_cell_canonicalized().map_err(error)?;
            &canonical
        } else {
            structure
        };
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
        self.encode_internal(encoder, true);
    }

    pub(super) fn encode_internal(&self, encoder: &mut wgpu::CommandEncoder, compute_sigma: bool) {
        encoder.clear_buffer(&self.status, 0, None);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("independent D4 stages"),
            timestamp_writes: None,
        });
        if let Some(pf) = &self.periodic_fast {
            let pg = if compute_sigma {
                &pf.groups_sigma
            } else {
                &pf.groups_no_sigma
            };
            let [px, py, pz] = pf.dispatch;
            // 1. Parallel periodic coordination number over [0..cn_images)
            pass.set_pipeline(&self.context.periodic_pipelines[0]);
            pass.set_bind_group(0, &pg[0], &[]);
            pass.dispatch_workgroups(px, py, pz);
            // 2. Reference weights
            pass.set_pipeline(&self.context.pipelines[1]);
            pass.set_bind_group(0, &self.groups[LAYOUTS[1]], &[]);
            let [x, y, z] = self.dispatches[1];
            pass.dispatch_workgroups(x, y, z);
            // 3. Dynamic C6 planes
            pass.set_pipeline(&self.context.pipelines[2]);
            pass.set_bind_group(0, &self.groups[LAYOUTS[2]], &[]);
            let [x, y, z] = self.dispatches[2];
            pass.dispatch_workgroups(x, y, z);
            // 4. Compact periodic ATM neighbor list over [0..atm_images)
            if pf.atm_enabled {
                pass.set_pipeline(&self.context.periodic_pipelines[1]);
                pass.set_bind_group(0, &pg[1], &[]);
                pass.dispatch_workgroups(px, py, pz);
            }
            // 5. Periodic 2-body pair over [0..pair_images) + compact 3-body ATM
            pass.set_pipeline(&self.context.periodic_pipelines[2]);
            pass.set_bind_group(0, &pg[1], &[]);
            pass.dispatch_workgroups(px, py, pz);
            // 6. Parallel periodic CN-chain over [0..cn_images)
            pass.set_pipeline(&self.context.periodic_pipelines[3]);
            pass.set_bind_group(0, &pg[0], &[]);
            pass.dispatch_workgroups(px, py, pz);
            // 7. Terminal reduction
            pass.set_pipeline(&self.context.pipelines[7]);
            pass.set_bind_group(0, &self.groups[LAYOUTS[7]], &[]);
            let [x, y, z] = self.dispatches[7];
            pass.dispatch_workgroups(x, y, z);
            return;
        }
        for (i, pipeline) in self.context.pipelines.iter().enumerate() {
            // The bit adjacency is rebuilt on-device after coordination; no
            // host readback or neighbor-list transfer on geometry changes.
            if (i == 2 && self.compact)
                || (i == 3 && !self.compact)
                || (i == 4 && !self.neighbor_active)
            {
                continue;
            }
            pass.set_pipeline(pipeline);
            let group = match (compute_sigma, LAYOUTS[i]) {
                (false, 0) => &self.group0_no_sigma,
                (false, 2) => &self.group2_no_sigma,
                (_, layout) => &self.groups[layout],
            };
            pass.set_bind_group(0, group, &[]);
            let [x, y, z] = self.dispatches[i];
            pass.dispatch_workgroups(x, y, z);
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
    /// Evaluate in a browser, yielding while WebGPU maps the terminal result.
    /// The worker must keep its event loop running and bound the operation's lifetime.
    /// Dropping this future cancels the map; status and finite-value checks match native readback.
    #[cfg(target_arch = "wasm32")]
    pub async fn evaluate_async(&mut self) -> GpuResult<GpuD4Result> {
        use std::{
            cell::RefCell,
            future::poll_fn,
            rc::Rc,
            task::{Poll, Waker},
        };
        struct Unmap<'a>(&'a wgpu::Buffer);
        impl Drop for Unmap<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }
        let size = self.result.size();
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        self.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(&self.result, 0, &self.staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.staging, size, 4);
        self.context.queue.submit([encoder.finish()]);
        let completion = Rc::new(RefCell::new((None, None::<Waker>)));
        let callback = Rc::clone(&completion);
        self.staging
            .map_async(wgpu::MapMode::Read, .., move |result| {
                let mut state = callback.borrow_mut();
                state.0 = Some(result);
                if let Some(waker) = state.1.take() {
                    waker.wake();
                }
            });
        let _unmap = Unmap(&self.staging);
        poll_fn(|cx| {
            let mut state = completion.borrow_mut();
            if let Some(result) = state.0.take() {
                Poll::Ready(result)
            } else {
                state.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
        .map_err(error)?;
        let view = self.staging.get_mapped_range(..).map_err(error)?;
        let status = u32::from_le_bytes(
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
        self.evaluate_with_sigma(true)
    }

    /// Evaluate the current inputs, optionally skipping virial/stress accumulation
    /// (`compute_sigma = false`) when only energy, forces, and charge/CN potentials
    /// are required.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate_with_sigma(&mut self, compute_sigma: bool) -> GpuResult<GpuD4Result> {
        for attempt in 0..2 {
            let mut encoder = self
                .context
                .device
                .create_command_encoder(&Default::default());
            self.encode_internal(&mut encoder, compute_sigma);
            self.encode_readback(&mut encoder);
            let submission = self.context.queue.submit([encoder.finish()]);
            match self.readback_payload_or_overflow(submission, 0)? {
                ReadbackOutcome::Ready((result, _)) => return Ok(result),
                ReadbackOutcome::AtmOverflow if attempt == 0 => {
                    self.grow_periodic_atm_neighbors()?;
                }
                ReadbackOutcome::AtmOverflow => {
                    return Err(error(
                        "periodic D4 ATM neighbor buffer overflow persisted after resize",
                    ));
                }
            }
        }
        unreachable!()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn grow_periodic_atm_neighbors(&mut self) -> GpuResult<()> {
        use std::{sync::mpsc, time::Duration};
        let n = self.natoms();
        let copy_bytes = (n * 4) as u64;
        let (hard_max_cap, current_cap) = {
            let pf = self
                .periodic_fast
                .as_ref()
                .ok_or_else(|| error("missing periodic state during ATM resize"))?;
            let mut encoder = self
                .context
                .device
                .create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&pf.atm_nbr_meta, 0, &self.staging, 0, copy_bytes);
            let submission = self.context.queue.submit([encoder.finish()]);
            let (sender, receiver) = mpsc::sync_channel(1);
            self.staging
                .map_async(wgpu::MapMode::Read, 0..copy_bytes, move |r| {
                    let _ = sender.send(r);
                });
            let max_count = (|| {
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
                let view = self
                    .staging
                    .get_mapped_range(0..copy_bytes)
                    .map_err(error)?;
                let counts: &[u32] = bytemuck::try_cast_slice(&view).map_err(error)?;
                Ok(counts.iter().copied().max().unwrap_or(0) as usize)
            })();
            self.staging.unmap();
            (pf.hard_max_cap, (pf.atm_cap, max_count?))
        };
        let (old_cap, needed) = current_cap;
        if needed <= old_cap || needed > hard_max_cap {
            return Err(error(format!(
                "periodic D4 ATM neighbor count ({needed}) exceeds device buffer capacity ({hard_max_cap})"
            )));
        }
        let new_cap = (needed + needed / 8 + 16).min(hard_max_cap);
        let device = &self.context.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let new_vecs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("D4 periodic ATM neighbor vecs (grown)"),
            size: (3 * n * new_cap * 16) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let new_meta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("D4 periodic ATM neighbor meta (grown)"),
            size: ((n + n * new_cap) * 4) as u64,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pf = self
            .periodic_fast
            .as_mut()
            .ok_or_else(|| error("missing periodic state during ATM resize"))?;
        let old_bytes = pf.atm_nbr_vecs.size() + pf.atm_nbr_meta.size();
        let new_bytes = new_vecs.size() + new_meta.size();
        pf.atm_cap = new_cap;
        pf.atm_nbr_vecs = new_vecs;
        pf.atm_nbr_meta = new_meta;
        pf.params_base.flags[1] = new_cap as u32;
        let mut params_no_sigma_data = pf.params_base;
        params_no_sigma_data.flags[2] = 0;
        self.context
            .queue
            .write_buffer(&pf.params_sigma, 0, bytemuck::bytes_of(&pf.params_base));
        self.context.queue.write_buffer(
            &pf.params_no_sigma,
            0,
            bytemuck::bytes_of(&params_no_sigma_data),
        );
        pf.groups_sigma[1] = build_periodic_p1_bind_group(
            device,
            &self.context.periodic_layouts[1],
            &pf.params_sigma,
            &pf.atoms,
            &pf.metadata,
            &pf.direct,
            pf.direct_bytes,
            &self.status,
            &self.factors,
            &pf.atm_nbr_vecs,
            &pf.atm_nbr_meta,
        );
        pf.groups_no_sigma[1] = build_periodic_p1_bind_group(
            device,
            &self.context.periodic_layouts[1],
            &pf.params_no_sigma,
            &pf.atoms,
            &pf.metadata,
            &pf.direct,
            pf.direct_bytes,
            &self.status,
            &self.factors,
            &pf.atm_nbr_vecs,
            &pf.atm_nbr_meta,
        );
        self.bytes = self.bytes - old_bytes + new_bytes;
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_encoded(&mut self, mut encoder: wgpu::CommandEncoder) -> GpuResult<GpuD4Result> {
        self.encode_readback(&mut encoder);
        let submission = self.context.queue.submit([encoder.finish()]);
        self.readback_submitted(submission)
    }

    /// Record a terminal copy; subsequent GPU consumers may execute before the host wait.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn encode_readback(&self, encoder: &mut wgpu::CommandEncoder) {
        let size = self.result.size();
        encoder.copy_buffer_to_buffer(&self.result, 0, &self.staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.staging, size, 4);
    }

    /// Internal GPU EEQ tail is copied after the D4 status word. All final
    /// outputs share a single mapped staging range and host completion wait.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn eeq_staging(&self) -> GpuResult<(&wgpu::Buffer, u64)> {
        if !self.eeq_terminal_tail {
            return Err(error("D4 pass has no EEQ response staging tail"));
        }
        Ok((&self.staging, self.result.size() + 4))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn readback_combined_submitted(
        &mut self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuResult<(GpuD4Result, Vec<f32>)> {
        if !self.eeq_terminal_tail {
            return Err(error("D4 pass has no EEQ response staging tail"));
        }
        let (result, response) = self.readback_payload(submission, self.natoms() * 64 + 16)?;
        Ok((
            result,
            response.ok_or_else(|| error("missing combined EEQ payload"))?,
        ))
    }

    /// Combined readback for a periodic pass. `None` means the ATM neighbor
    /// rows overflowed and were grown: the caller encodes the evaluation again.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn readback_combined_or_grow(
        &mut self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuResult<Option<(GpuD4Result, Vec<f32>)>> {
        if !self.eeq_terminal_tail {
            return Err(error("D4 pass has no EEQ response staging tail"));
        }
        match self.readback_payload_or_overflow(submission, self.natoms() * 64 + 16)? {
            ReadbackOutcome::Ready((result, response)) => Ok(Some((
                result,
                response.ok_or_else(|| error("missing combined EEQ payload"))?,
            ))),
            ReadbackOutcome::AtmOverflow => {
                self.grow_periodic_atm_neighbors()?;
                Ok(None)
            }
        }
    }

    /// Materialize an already submitted result with the same validation as `evaluate`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn readback_submitted(
        &mut self,
        submission: wgpu::SubmissionIndex,
    ) -> GpuResult<GpuD4Result> {
        self.readback_payload(submission, 0)
            .map(|(result, _)| result)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_payload(
        &mut self,
        submission: wgpu::SubmissionIndex,
        extra: usize,
    ) -> GpuResult<(GpuD4Result, Option<Vec<f32>>)> {
        match self.readback_payload_or_overflow(submission, extra)? {
            ReadbackOutcome::Ready(v) => Ok(v),
            ReadbackOutcome::AtmOverflow => Err(error(format!(
                "unevaluated or invalid device state (status={STATUS_ATM_OVERFLOW:#x})"
            ))),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_payload_or_overflow(
        &mut self,
        submission: wgpu::SubmissionIndex,
        extra: usize,
    ) -> GpuResult<ReadbackOutcome> {
        use std::{sync::mpsc, time::Duration};
        let size = self.result.size();
        let can_retry_atm = self.periodic_fast.as_ref().is_some_and(|pf| pf.atm_enabled);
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
            if status == STATUS_ATM_OVERFLOW && can_retry_atm {
                return Ok(ReadbackOutcome::AtmOverflow);
            }
            if status != 0 {
                return Err(error(format!(
                    "unevaluated or invalid device state (status={status:#x})"
                )));
            }
            let values: &[f32] = bytemuck::try_cast_slice(&view[..size as usize]).map_err(error)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite terminal D4 result"));
            }
            let result = decode(values, self.natoms())?;
            let response = if extra != 0 {
                let start = size as usize + 4;
                let end = start + extra;
                let floats: &[f32] = bytemuck::try_cast_slice(
                    view.get(start..end)
                        .ok_or_else(|| error("EEQ tail out of range"))?,
                )
                .map_err(error)?;
                Some(floats.to_vec())
            } else {
                None
            };
            Ok(ReadbackOutcome::Ready((result, response)))
        })();
        self.staging.unmap();
        mapped
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum ReadbackOutcome {
    Ready((GpuD4Result, Option<Vec<f32>>)),
    AtmOverflow,
}

#[allow(clippy::too_many_arguments)]
fn build_periodic_p1_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    atoms: &wgpu::Buffer,
    metadata: &wgpu::Buffer,
    direct: &wgpu::Buffer,
    direct_bytes: u64,
    status: &wgpu::Buffer,
    factors: &wgpu::Buffer,
    atm_nbr_vecs: &wgpu::Buffer,
    atm_nbr_meta: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("periodic fast D4 P1 buffers"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: atoms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: metadata.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: direct,
                    offset: 0,
                    size: wgpu::BufferSize::new(direct_bytes),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: status.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: factors.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: atm_nbr_vecs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: atm_nbr_meta.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_periodic_bind_groups(
    device: &wgpu::Device,
    layouts: &[wgpu::BindGroupLayout; 2],
    params: &wgpu::Buffer,
    atoms: &wgpu::Buffer,
    metadata: &wgpu::Buffer,
    direct: &wgpu::Buffer,
    direct_bytes: u64,
    result: &wgpu::Buffer,
    status: &wgpu::Buffer,
    positions: &wgpu::Buffer,
    charges: &wgpu::Buffer,
    factors: &wgpu::Buffer,
    atm_nbr_vecs: &wgpu::Buffer,
    atm_nbr_meta: &wgpu::Buffer,
) -> [wgpu::BindGroup; 2] {
    let p0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("periodic fast D4 P0 buffers"),
        layout: &layouts[0],
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: atoms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: metadata.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: direct,
                    offset: 0,
                    size: wgpu::BufferSize::new(direct_bytes),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: result.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: status.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: positions.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: charges.as_entire_binding(),
            },
        ],
    });
    let p1 = build_periodic_p1_bind_group(
        device,
        &layouts[1],
        params,
        atoms,
        metadata,
        direct,
        direct_bytes,
        status,
        factors,
        atm_nbr_vecs,
        atm_nbr_meta,
    );
    [p0, p1]
}
/// Native error-scope futures resolve without a reactor.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resolved<T>(future: impl std::future::Future<Output = T>) -> Option<T> {
    use std::task::{Context, Poll, Waker};
    match std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => Some(value),
        Poll::Pending => None,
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
    if n == 0 || structure.positions.len() != n || structure.elements.len() != n {
        return Err(error(
            "D4 requires nonempty matching coordinate/element extents",
        ));
    }
    if n as u64 > INDEX_ATOMS {
        return Err(error(format!(
            "D4 pair storage for {n} atoms exceeds 32-bit shader index capacity \
             ({INDEX_ATOMS} atoms)"
        )));
    }
    if structure.periodic != PeriodicBoundary::None && structure.lattice.is_none() {
        return Err(error("periodic D4 requires a lattice"));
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
pub(super) fn centered_positions(structure: &Structure) -> impl Iterator<Item = [f32; 4]> + '_ {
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
