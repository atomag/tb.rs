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
    widths: [f32; 2],
    batch: [u32; 2],
}

/// Largest atom count whose pair planes stay inside 32-bit shader indices.
const INDEX_ATOMS: u64 = 23_170;
/// Bytes of one dense C6 plane entry `[C6, dC6/dCN_i, dC6/dCN_j, dC6/dq_i]`.
const C6_ENTRY_BYTES: u64 = 16;
/// Bytes per periodic ATM neighbor slot: three vec4 precomputed edge records and one index.
const ATM_SLOT_BYTES: u64 = 52;
const ATM_OWNERS: usize = 64;
const PARAM_BYTES: usize = size_of::<PeriodicParams>();

fn uniform_bytes(n: usize, atm: bool, stride: usize) -> usize {
    let batches = if atm { n.div_ceil(ATM_OWNERS) } else { 1 };
    (batches - 1) * stride + PARAM_BYTES
}
const TOTAL_BYTES: u64 = 2 * 128;
const STATUS_BYTES: u64 = 4;

#[derive(Clone, Copy)]
pub(super) enum Terminal {
    Fixed,
    Refined,
    Molecular,
}
impl Terminal {
    fn bytes(self, n: usize) -> usize {
        match self {
            Self::Fixed => 0,
            Self::Refined => 4 * n + 16,
            Self::Molecular => 68 * n + 32,
        }
    }
}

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

/// Upper bound from the C6 storage binding and 32-bit pair indices.
/// The cell-dependent ATM and EEQ buffers have separate limits.
pub(super) fn admitted_atoms(limits: &wgpu::Limits, planes: u64) -> u64 {
    (binding_limit(limits) / (C6_ENTRY_BYTES * planes))
        .isqrt()
        .min(INDEX_ATOMS)
}

// A ball of diameter D intersects at most floor(D/h)+1 parallel lattice
// planes at spacing h. Repeat within each plane and then along each line.
// The smallest bound over column orders handles skew cells without a density
// assumption. Only the origin image of the central atom is always absent.
fn atm_rows(
    n: usize,
    cell: &nalgebra::Matrix3<f32>,
    boundary: PeriodicBoundary,
    cutoff: f32,
) -> usize {
    let diameter = 2. * super::geometry::padded_cutoff(cutoff);
    let count = |spacing: f32| ((diameter / spacing).floor() as usize).saturating_add(1);
    let d = match boundary {
        PeriodicBoundary::None => return 0,
        PeriodicBoundary::Chain => 1,
        PeriodicBoundary::Slab => 2,
        PeriodicBoundary::Bulk => 3,
    };
    let mut images = usize::MAX;
    for i in 0..d {
        let length = cell.column(i).norm();
        let line = count(length);
        if d == 1 {
            images = line;
        }
        for j in 0..d {
            if i == j {
                continue;
            }
            let area = cell.column(i).cross(&cell.column(j)).norm();
            let mut bound = line.saturating_mul(count(area / length));
            if d == 3 {
                bound = bound.saturating_mul(count(cell.determinant().abs() / area));
            }
            images = images.min(bound);
        }
    }
    n.saturating_mul(images).saturating_sub(1).max(1)
}

/// Estimate the standard EEQ-D4 pass. The image box bounds the pruned stencil.
/// EEQ owns the position and charge buffers and accounts for them separately.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resident_bytes(s: &Structure, options: &Options) -> GpuResult<u64> {
    validate_topology(s)?;
    let (_, atm, _) = options.packed()?;
    let n = s.natoms as u64;
    let periodic = s.periodic != PeriodicBoundary::None;
    let active = atm[2] != 0.0;
    let planes =
        1 + u64::from(options.atm_charges == AtmCharges::Neutral && active && (periodic || n >= 3));
    let mut counts = [0_u64; 104];
    for e in &s.elements {
        let z = e.atomic_number();
        if !(1..=103).contains(&z) {
            return Err(error("unsupported GPU EEQ atomic number"));
        }
        counts[z as usize] = crate::d4::reference::reference_count_for_element(z) as u64;
    }
    let u = counts.iter().filter(|&&c| c != 0).count() as u64;
    let refs = counts.iter().sum::<u64>();
    let m = counts.into_iter().max().unwrap_or(0);
    let tables = 32 * u + 16 * refs + 4 * (u * u + refs * refs);
    let neighbors = if periodic {
        0
    } else if active && n >= 256 {
        4 * n * (2 + n.div_ceil(32))
    } else {
        4
    };
    let scratch = (8 * (1 + planes) * n * m).max(TOTAL_BYTES + 256 * n + neighbors);
    let mut bytes = C6_ENTRY_BYTES * planes * n * n
        + tables
        + scratch
        + 84 * n
        + 2 * (TOTAL_BYTES * (1 + n) + STATUS_BYTES)
        + Terminal::Refined.bytes(s.natoms) as u64
        + 2 * 32;
    if !periodic {
        bytes += 32 + 2 * 64 + 2 * size_of::<Task>() as u64;
    } else {
        let cell = super::geometry::device_cell(s)?;
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular D4 lattice"))?;
        let r = (options.cutoff.cn as f32)
            .max(options.cutoff.disp2 as f32)
            .max(if active {
                options.cutoff.disp3 as f32
            } else {
                0.
            });
        let dim = mctc::lattice::periodic_flags(s.periodic)
            .into_iter()
            .filter(|&p| p)
            .count();
        let images = super::geometry::image_bounds(&cell, &inverse, dim, r)?.1;
        // WebGPU guarantees uniform offsets aligned to 256 bytes or less.
        bytes += 2 * uniform_bytes(s.natoms, active, 256) as u64 + 16 * images.min(16_777_216);
        if active {
            let rows = atm_rows(s.natoms, &cell, s.periodic, options.cutoff.disp3 as f32) as u64;
            let owners = n.min(ATM_OWNERS as u64);
            let slots = owners.saturating_mul(rows).min(u64::from(u32::MAX) / 3);
            bytes += 4 * owners + ATM_SLOT_BYTES * slots;
        } else {
            bytes += 16 + 4;
        }
    }
    Ok(bytes)
}

#[derive(Clone, Copy)]
pub(super) enum Stages {
    Complete,
    BeforeAdjoint,
    Energy,
    AfterEnergy,
}

struct PeriodicFastState {
    dispatch: [u32; 3],
    atm_enabled: bool,
    stride: u32,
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
    positions: wgpu::Buffer,
    charges: wgpu::Buffer,
    result: wgpu::Buffer,
    status: wgpu::Buffer,
    factors: wgpu::Buffer,
    staging: wgpu::Buffer,
    groups: Vec<wgpu::BindGroup>,
    no_sigma: Option<[wgpu::BindGroup; 2]>,
    energy: Option<(wgpu::BindGroup, wgpu::Buffer)>,
    periodic_fast: Option<PeriodicFastState>,
    allocation_count: usize,
    bytes: u64,
    owns_inputs: bool,
}
/// Terminal GPU output. Combine high and low words in f32 before widening
/// to the public result type. Device consumers can retain both words.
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
        Self::prepare(
            context,
            structure,
            model,
            options,
            Inputs::Host(charges),
            false,
            Terminal::Fixed,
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
            Terminal::Fixed,
        )
    }

    /// EEQ owns the input buffers. The terminal mode determines the staging
    /// layout. Only the explicit molecular solver supports compact C6.
    pub(super) fn from_eeq_device_inputs(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        positions: &wgpu::Buffer,
        charges: &wgpu::Buffer,
        prefer_compact: bool,
        terminal: Terminal,
    ) -> GpuResult<Self> {
        Self::prepare(
            context,
            structure,
            model,
            options,
            Inputs::Device { positions, charges },
            prefer_compact,
            terminal,
        )
    }

    fn prepare(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        inputs: Inputs<'_>,
        compact_requested: bool,
        terminal: Terminal,
    ) -> GpuResult<Self> {
        validate_topology(structure)?;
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
        let owns_inputs = matches!(inputs, Inputs::Host(_));
        let (packed_positions, packed_charges) = match inputs {
            Inputs::Host(charges) => pack_inputs(structure, charges, &geometry)?,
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
        // Geometry leaves space for the atom descriptors before the translations.
        let mut metadata = std::mem::take(&mut geometry.records);
        if geometry.images == 0 {
            metadata.resize(n, [0.; 4]);
        }
        for (slot, element) in metadata[..n].iter_mut().zip(&structure.elements) {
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
            ]
            .map(|x| x as f32);
            if data.iter().any(|x| !x.is_finite()) || data[0] <= 0.0 || data[2] <= 0.0 {
                return Err(error("invalid atomic reference metadata"));
            }
            *slot = data;
        }
        let species = packed
            .species
            .iter()
            .zip(&packed.charge)
            .map(|(&references, &charge)| Species { references, charge })
            .collect::<Vec<_>>();
        let mut tables = Vec::with_capacity(4 * refs + packed.wf.len() + packed.c6.len() + 3);
        tables.extend_from_slice(packed.references.as_flattened());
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
            // Only the common reduction uses this uniform for periodic cells.
            // All stencil counts belong to the periodic pipelines.
            values: [options.cutoff.cn as f32, 0.0, 0.0, 0.0],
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
            cell: [[0.; 4]; 3],
        };
        geometry_config.cell[0][3] = precision as f32;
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
        let atm_enabled = atm[2] != 0.0 && geometry.atm_images > 0;
        let owner_rows = n.min(ATM_OWNERS);
        let atm_cap = if atm_enabled {
            let cell = geometry
                .device_cell
                .as_ref()
                .ok_or_else(|| error("missing periodic cell"))?;
            let rows = atm_rows(n, cell, geometry.periodic, options.cutoff.disp3 as f32)
                .min((n * geometry.atm_images).saturating_sub(1).max(1));
            // Each slot consumes three vec4 values and one index. The vec4
            // binding reaches the device and index limits before the indices.
            let slots = (max_storage / 16).min(u64::from(u32::MAX)) / 3;
            if rows as u64 > slots / owner_rows as u64 {
                return Err(error(
                    "periodic D4 ATM rows exceed the device storage limit",
                ));
            }
            rows
        } else {
            0
        };
        let header = if matches!(terminal, Terminal::Refined) {
            TOTAL_BYTES as usize
        } else {
            0
        };
        let direct_bytes = 2 * n * 128;
        let neighbor_active = geometry.images == 0
            && atm[2] != 0.0
            && n >= 256
            && neighbor_bytes <= max_storage
            && neighbor_u32s <= u64::from(u32::MAX)
            && ((header + direct_bytes) as u64).saturating_add(neighbor_bytes) <= max_storage
            && neighbor_bytes <= (usize::MAX - header - direct_bytes) as u64;
        let neighbor_region = if geometry.images > 0 {
            0
        } else if neighbor_active {
            neighbor_bytes as usize
        } else {
            4
        };
        let scratch_bytes = weight_bytes.max(header + direct_bytes + neighbor_region);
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
            scratch_bytes,
            factor_bytes,
            direct_bytes,
            (2 + 2 * n) * 128,
            tables.len() * 4,
            metadata.len() * 16,
        ];
        let staging_bytes = sizes[4] + 4 + terminal.bytes(n);
        if sizes.iter().any(|&size| size as u64 > max_storage)
            || staging_bytes as u64 > limits.max_buffer_size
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
        let ref_config = init(
            "D4 reference config",
            bytemuck::bytes_of(&reference_config),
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
        let weights = allocate(
            "D4 weights and response scratch",
            scratch_bytes,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let factors = allocate("D4 dynamic C6 planes", factor_bytes, storage | copy);
        let result = allocate("D4 result hi/lo", (2 + 2 * n) * 128, storage | copy);
        let status = init(
            "D4 terminal status",
            bytemuck::bytes_of(&1_u32),
            storage | copy,
        );
        let staging = allocate(
            "D4 retained readback",
            staging_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        // Responses share the weight scratch. The refined plan reserves two
        // leading records for energy reduction, so the reducer can consume
        // direct pair records without a copy or a CN derivative pass.
        let bindings =
            |layout: &wgpu::BindGroupLayout, ids: [u32; 8], buffers: [&wgpu::Buffer; 8]| {
                let entries = std::array::from_fn::<_, 8, _>(|i| {
                    let binding = ids[i];
                    let b = buffers[i];
                    let resource = if binding == 0 && b.size() > PARAM_BYTES as u64 {
                        // P0 reads the first record. P1 selects the owner batch by dynamic offset.
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: 0,
                            size: wgpu::BufferSize::new(PARAM_BYTES as u64),
                        })
                    } else if std::ptr::eq(b, &weights) && matches!(binding, 3 | 7) {
                        let (offset, size) = if binding == 7 {
                            (header + direct_bytes, neighbor_region)
                        } else {
                            (header, direct_bytes)
                        };
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: offset as u64,
                            size: wgpu::BufferSize::new(size as u64),
                        })
                    } else {
                        b.as_entire_binding()
                    };
                    wgpu::BindGroupEntry { binding, resource }
                });
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("D4 buffers"),
                    layout,
                    entries: &entries,
                })
            };
        let regular = [0, 1, 2, 3, 4, 5, 6, 7];
        let coordination = |params: &wgpu::Buffer, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            bindings(
                &context.layouts[0],
                regular,
                [
                    params, &atoms, &metadata, src, dst, &status, &positions, &charges,
                ],
            )
        };
        let mut groups = vec![
            coordination(&config, &weights, &result),
            bindings(
                &context.layouts[1],
                regular,
                [
                    &ref_config,
                    &atoms,
                    &owners,
                    &species,
                    &tables,
                    &weights,
                    &factors,
                    &status,
                ],
            ),
        ];
        let energy =
            (header != 0).then(|| (coordination(&config, &result, &weights), weights.clone()));
        let mut molecular_bytes = 0;
        let no_sigma = if geometry.images == 0 {
            let config_no_sigma = init(
                "D4 coordination without strain",
                bytemuck::bytes_of(&config_no_sigma_data),
                wgpu::BufferUsages::UNIFORM,
            );
            let tasks = std::array::from_fn::<_, 2, _>(|i| {
                let radius = [options.cutoff.disp2, options.cutoff.disp3][i] as f32;
                Task {
                    atoms: [0, 0, 0, (i + 2) as u32],
                    image_j: [0; 4],
                    image_k: [0; 4],
                    parameters: [
                        pair,
                        atm,
                        [screened, (options.widths[i] as f32).min(radius), 0., 0.],
                        [radius, 0., 0., 0.],
                    ],
                }
            });
            let tasks = init(
                "D4 damping templates",
                bytemuck::cast_slice(&tasks),
                storage,
            );
            let geometry_group = |cfg: &GeometryConfig| {
                let params = init(
                    "D4 molecular geometry",
                    bytemuck::bytes_of(cfg),
                    wgpu::BufferUsages::UNIFORM,
                );
                bindings(
                    &context.layouts[2],
                    regular,
                    [
                        &params,
                        &atoms,
                        &tasks,
                        &weights,
                        &status,
                        &factors,
                        if compact { &tables } else { &metadata },
                        &weights,
                    ],
                )
            };
            groups.push(geometry_group(&geometry_config));
            molecular_bytes =
                config_no_sigma.size() + tasks.size() + 2 * size_of::<GeometryConfig>() as u64;
            Some([
                coordination(&config_no_sigma, &weights, &result),
                geometry_group(&geo_config_no_sigma_data),
            ])
        } else {
            None
        };
        let mut periodic_bytes = 0;
        let periodic_fast = if geometry.images > 0 {
            let p_dispatch = dispatches[0];
            let vecs_bytes = (48 * owner_rows * atm_cap).max(16);
            let meta_bytes = if atm_enabled {
                4 * owner_rows * (1 + atm_cap)
            } else {
                4
            };
            let atm_nbr_vecs = allocate("D4 periodic ATM neighbor vecs", vecs_bytes, storage);
            let atm_nbr_meta = allocate("D4 periodic ATM neighbor meta", meta_bytes, storage);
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
                    (options.widths[0] as f32).min(options.cutoff.disp2 as f32),
                    (options.widths[1] as f32).min(options.cutoff.disp3 as f32),
                ],
                batch: [0, (if atm_enabled { owner_rows } else { n }) as u32],
            };
            let stride =
                PARAM_BYTES.next_multiple_of(limits.min_uniform_buffer_offset_alignment as usize);
            let params = |sigma: bool| {
                let mut data = vec![0_u8; uniform_bytes(n, atm_enabled, stride)];
                let mut record = params_base;
                record.flags[2] = u32::from(sigma);
                for (batch, chunk) in data.chunks_mut(stride).enumerate() {
                    record.batch[0] = (batch * ATM_OWNERS) as u32;
                    chunk[..PARAM_BYTES].copy_from_slice(bytemuck::bytes_of(&record));
                }
                init(
                    "D4 periodic owner batches",
                    &data,
                    wgpu::BufferUsages::UNIFORM,
                )
            };
            let params_sigma = params(true);
            let params_no_sigma = params(false);
            let periodic_groups = |params: &wgpu::Buffer| {
                [
                    bindings(
                        &context.periodic_layouts[0],
                        regular,
                        [
                            params, &atoms, &metadata, &weights, &result, &status, &positions,
                            &charges,
                        ],
                    ),
                    bindings(
                        &context.periodic_layouts[1],
                        [0, 1, 2, 3, 5, 8, 9, 10],
                        [
                            params,
                            &atoms,
                            &metadata,
                            &weights,
                            &status,
                            &factors,
                            &atm_nbr_vecs,
                            &atm_nbr_meta,
                        ],
                    ),
                ]
            };
            let groups_sigma = periodic_groups(&params_sigma);
            let groups_no_sigma = periodic_groups(&params_no_sigma);
            periodic_bytes = params_sigma.size()
                + params_no_sigma.size()
                + atm_nbr_vecs.size()
                + atm_nbr_meta.size();
            Some(PeriodicFastState {
                dispatch: p_dispatch,
                atm_enabled,
                stride: stride as u32,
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
        let owned = [
            config, ref_config, atoms, metadata, owners, species, tables, weights,
        ];
        // Bind groups retain their resources. No parallel list of handles is needed.
        let bytes = owned
            .iter()
            .chain([&factors, &result, &status, &staging])
            .map(wgpu::Buffer::size)
            .sum::<u64>()
            + periodic_bytes
            + molecular_bytes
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
            positions,
            charges,
            result,
            status,
            factors,
            staging,
            groups,
            no_sigma,
            energy,
            periodic_fast,
            allocation_count: owned.len(),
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
        self.allocation_count
            + 4
            + 4 // Molecular templates or periodic parameters and neighbor buffers.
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
    pub(super) fn matches_topology(&self, structure: &Structure) -> bool {
        self.geometry.matches(structure)
            && structure.natoms == self.natoms()
            && structure
                .elements
                .iter()
                .map(|e| e.atomic_number())
                .eq(self.atomic_numbers.iter().copied())
    }

    /// Transactionally validate and upload new same-topology inputs.
    /// Existing state is preserved on a host validation error. Successful upload
    /// invalidates the last terminal result until the next encode completes.
    pub fn update_inputs(&mut self, structure: &Structure, charges: &[f64]) -> GpuResult<()> {
        if !self.owns_inputs {
            return Err(error(
                "update caller-owned D4 inputs through their producer, then encode",
            ));
        }
        if !self.matches_topology(structure) {
            return Err(error(
                "D4 lattice, boundary or species changed. Prepare a new pass.",
            ));
        }
        validate_topology(structure)?;
        let (positions, charges) = pack_inputs(structure, charges, &self.geometry)?;
        let queue = &self.context.queue;
        queue.write_buffer(&self.status, 0, bytemuck::bytes_of(&1_u32));
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&positions));
        queue.write_buffer(&self.charges, 0, bytemuck::cast_slice(&charges));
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
    /// Record the ordered dispatches in one compute pass. No D4 buffer/pipeline
    /// allocation, queue submission, host wait, or readback occurs here. WebGPU
    /// tracks storage hazards between dispatches. Previous outputs are
    /// overwritten; unsupported numerical input sets terminal status.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_internal(encoder, true);
    }

    pub(super) fn encode_internal(&self, encoder: &mut wgpu::CommandEncoder, stress: bool) {
        self.encode_stages(encoder, stress, Stages::Complete);
    }

    pub(super) fn encode_reduction(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("D4 reduction with EEQ response"),
            timestamp_writes: None,
        });
        self.reduce(&mut pass, &self.groups[0]);
    }

    fn reduce(&self, pass: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.context.pipelines[7]);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub(super) fn encode_stages(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stress: bool,
        stages: Stages,
    ) {
        let resume = matches!(stages, Stages::AfterEnergy);
        let chain = !matches!(stages, Stages::Energy);
        encoder.clear_buffer(&self.status, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("independent D4 stages"),
            timestamp_writes: None,
        });
        // Energy leaves the C6 planes and direct records intact. Forces
        // need only the CN derivative. Strain needs new pair records.
        if let Some(pf) = &self.periodic_fast {
            let pg = if stress {
                &pf.groups_sigma
            } else {
                &pf.groups_no_sigma
            };
            let [px, py, pz] = pf.dispatch;
            if !resume {
                pass.set_pipeline(&self.context.periodic_pipelines[0]);
                pass.set_bind_group(0, &pg[0], &[]);
                pass.dispatch_workgroups(px, py, pz);
                for i in [1, 2] {
                    pass.set_pipeline(&self.context.pipelines[i]);
                    pass.set_bind_group(0, &self.groups[1], &[]);
                    let [x, y, z] = self.dispatches[i];
                    pass.dispatch_workgroups(x, y, z);
                }
            }
            if !resume || stress {
                if pf.atm_enabled {
                    // The next batch overwrites the rows only after the pair
                    // kernel stores both response words at global atom indices.
                    let n = self.natoms();
                    let batches = n.div_ceil(ATM_OWNERS);
                    for step in 0..batches {
                        // Stress after energy starts with the last batch. Its
                        // neighbor rows are still resident and independent of strain.
                        let batch = if resume { batches - 1 - step } else { step };
                        let rows = (n - batch * ATM_OWNERS).min(ATM_OWNERS) as u32;
                        let offset = batch as u32 * pf.stride;
                        if !resume || step != 0 {
                            pass.set_pipeline(&self.context.periodic_pipelines[1]);
                            pass.set_bind_group(0, &pg[1], &[offset]);
                            pass.dispatch_workgroups(rows, 1, 1);
                        }
                        pass.set_pipeline(&self.context.periodic_pipelines[2]);
                        pass.set_bind_group(0, &pg[1], &[offset]);
                        pass.dispatch_workgroups(rows, 1, 1);
                    }
                } else {
                    pass.set_pipeline(&self.context.periodic_pipelines[2]);
                    pass.set_bind_group(0, &pg[1], &[0]);
                    pass.dispatch_workgroups(px, py, pz);
                }
            }
            if chain {
                // Each CN derivative reads direct potentials from every owner.
                pass.set_pipeline(&self.context.periodic_pipelines[3]);
                pass.set_bind_group(0, &pg[0], &[]);
                pass.dispatch_workgroups(px, py, pz);
            }
        } else {
            let no_sigma = self.no_sigma.as_ref().expect("molecular bindings");
            let start = if resume {
                if stress {
                    5
                } else {
                    6
                }
            } else {
                0
            };
            let end = if chain { 7 } else { 6 };
            for i in start..end {
                if (i == 2 && self.compact)
                    || (i == 3 && !self.compact)
                    || (i == 4 && !self.neighbor_active)
                {
                    continue;
                }
                let pipeline = if i == 5 && self.compact {
                    &self.context.compact_molecular
                } else {
                    &self.context.pipelines[i]
                };
                pass.set_pipeline(pipeline);
                let group = match (stress, LAYOUTS[i]) {
                    (false, 0) => &no_sigma[0],
                    (false, 2) => &no_sigma[1],
                    (_, layout) => &self.groups[layout],
                };
                pass.set_bind_group(0, group, &[]);
                let [x, y, z] = self.dispatches[i];
                pass.dispatch_workgroups(x, y, z);
            }
        }
        match stages {
            Stages::Complete => self.reduce(&mut pass, &self.groups[0]),
            Stages::Energy => self.reduce(
                &mut pass,
                &self.energy.as_ref().expect("energy reduction").0,
            ),
            Stages::BeforeAdjoint | Stages::AfterEnergy => {}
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
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        self.encode_internal(&mut encoder, compute_sigma);
        self.readback_encoded(encoder)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_encoded(&self, encoder: wgpu::CommandEncoder) -> GpuResult<GpuD4Result> {
        self.finish(encoder, false, |values, _| decode(values, self.natoms()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn staging(&self, totals_only: bool) -> (&wgpu::Buffer, u64) {
        let bytes = if totals_only {
            TOTAL_BYTES
        } else {
            self.result.size()
        };
        (&self.staging, bytes + STATUS_BYTES)
    }

    /// Map only the requested records. Decode EEQ directly from the same mapping.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn finish<T>(
        &self,
        mut encoder: wgpu::CommandEncoder,
        totals_only: bool,
        unpack: impl FnOnce(&[f32], &[f32]) -> GpuResult<T>,
    ) -> GpuResult<T> {
        use std::{sync::mpsc, time::Duration};
        let (_, offset) = self.staging(totals_only);
        let size = offset - STATUS_BYTES;
        let end = self.staging.size() - (self.result.size() - size);
        let result = if totals_only {
            &self.energy.as_ref().expect("energy reduction").1
        } else {
            &self.result
        };
        encoder.copy_buffer_to_buffer(result, 0, &self.staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.staging, size, STATUS_BYTES);
        if totals_only {
            // Validate the original status in staging. Invalidate any older full
            // result on the device before a downstream command can consume it.
            encoder.copy_buffer_to_buffer(
                &self.context.energy_only_status,
                0,
                &self.status,
                0,
                STATUS_BYTES,
            );
        }
        let submission = self.context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        self.staging
            .map_async(wgpu::MapMode::Read, 0..end, move |r| {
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
            let view = self.staging.get_mapped_range(0..end).map_err(error)?;
            let status = u32::from_ne_bytes(
                view[size as usize..offset as usize]
                    .try_into()
                    .map_err(error)?,
            );
            if status != 0 {
                return Err(error(format!("invalid device state (status={status:#x})")));
            }
            let values: &[f32] = bytemuck::try_cast_slice(&view[..size as usize]).map_err(error)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite terminal D4 result"));
            }
            let tail = bytemuck::try_cast_slice(&view[offset as usize..]).map_err(error)?;
            unpack(values, tail)
        })();
        self.staging.unmap();
        mapped
    }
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
pub(super) fn decode(v: &[f32], n: usize) -> GpuResult<GpuD4Result> {
    if v.len() != (2 + 2 * n) * 32 {
        return Err(error("invalid D4 result record extent"));
    }
    let value = |high: usize, low: usize, k: usize| f64::from(v[32 * high + k] + v[32 * low + k]);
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
pub(super) fn centered_positions(structure: &Structure) -> impl Iterator<Item = [f32; 4]> + '_ {
    let origin = structure.positions[0].coords.cast::<f32>();
    structure.positions.iter().map(move |position| {
        let p = position.coords.cast::<f32>() - origin;
        [p.x, p.y, p.z, 0.]
    })
}

fn pack_inputs(
    structure: &Structure,
    charges: &[f64],
    geometry: &super::geometry::Geometry,
) -> GpuResult<(Vec<[f32; 4]>, Vec<f32>)> {
    if charges.len() != structure.natoms {
        return Err(error("D4 requires one supplied charge per atom"));
    }
    let charges: Vec<f32> = charges.iter().map(|&q| q as f32).collect();
    if charges.iter().any(|q| !q.is_finite() || q.abs() > 128.0) {
        return Err(error("D4 charges must be finite with |q|<=128"));
    }
    let flags = mctc::lattice::periodic_flags(geometry.periodic);
    let mut positions = Vec::with_capacity(structure.natoms);
    for [x, y, z, _] in centered_positions(structure) {
        let mut p = nalgebra::Vector3::new(x, y, z);
        if let (Some(cell), Some(dual)) = (&geometry.device_cell, &geometry.inverse) {
            if p.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
                return Err(error("centered D4 coordinates exceed +/-4096 Bohr"));
            }
            let fractional = dual * p;
            let shift = nalgebra::Vector3::from_fn(|a, _| {
                if flags[a] {
                    fractional[a].round_ties_even()
                } else {
                    0.
                }
            });
            p -= cell * shift;
        }
        if p.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
            return Err(error("centered D4 coordinates exceed +/-4096 Bohr"));
        }
        positions.push([p.x, p.y, p.z, 0.]);
    }
    Ok((positions, charges))
}
