//! Resident EEQ2019 charge solve and adjoint response.
//!
//! Split Ewald operator: a triangular f32 tile array built on the
//! device once per geometry, and a matrix-free reciprocal part through an
//! N x K structure-factor table. Charges and the adjoint are solved by
//! iterative refinement: float-float residual, f32 Jacobi-preconditioned CG
//! correction in the sum-zero subspace. The host reads terminal records only.
//! Reference: multicharge/model/eeq.f90 get_amat_3d/get_damat_3d.
use super::{error, geometry, pass, GpuD4Context, GpuResult};
use crate::d4::{
    charges::{get_eeq_chi, get_eeq_eta, get_eeq_kcnchi, get_eeq_rad, EEQ_CUTOFF},
    PeriodicBoundary, Structure,
};
use bytemuck::{Pod, Zeroable};
use nalgebra::{Matrix3, Vector3};
use std::{f32::consts::PI, sync::Arc};
use wgpu::util::DeviceExt;

/// Bulk Ewald sums are truncated where their terms fall below f32 epsilon
/// relative to the leading term: erfc(alpha R) ~ exp(-G^2 / 4 alpha^2) ~ 2^-24.
const TRUNCATION_BITS: f32 = 24.0;
/// CG iterations encoded per refinement sweep. One sweep contracts the
/// residual by 2^-12; at the CG rate of a Jacobi-scaled EEQ spectrum
/// (about 0.6 nats per iteration after the low-G outliers) that takes
/// roughly two dozen iterations.
const SWEEP_ITERATIONS: usize = 32;
/// Refinement sweeps encoded per submission: two contractions of 2^-12
/// reach the 2^-24 outer tolerance from a cold start.
const SWEEPS: usize = 2;
/// Operator products assumed by the splitting cost model: two solves of one
/// submission each.
const MODEL_PRODUCTS: f32 = (2 * SWEEPS * SWEEP_ITERATIONS) as f32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    boundary: [u32; 4],
    counts: [u32; 4],
    cell: [[f32; 4]; 3],
    ewald: [f32; 4],
    dual: [[f32; 4]; 3],
    solve: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Site {
    position: [f32; 4],
    fractional: [f32; 4],
    par: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GVec {
    gw: [f32; 4],
    hkl: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct State {
    x: [f32; 4],
    cg: [f32; 4],
    rhs: [f32; 4],
}

const SETUP: usize = 0;
const FOLD: usize = 1;
const SF_EXACT: usize = 2;
const RESIDUAL: usize = 3;
const START: usize = 4;
const SF: usize = 5;
const MATVEC: usize = 6;
const STEP: usize = 7;
const EXPORT: usize = 8;
const IMPORT: usize = 9;
const SF_RESPONSE: usize = 10;
const RESPONSE: usize = 11;
const MERGE: usize = 12;
const POSITIONS: usize = 13;
const ENTRIES: [&str; 14] = [
    "bulk_setup",
    "bulk_fold",
    "bulk_sf_exact",
    "bulk_residual",
    "bulk_start",
    "bulk_sf",
    "bulk_matvec",
    "bulk_step",
    "bulk_export",
    "bulk_import",
    "bulk_sf_response",
    "bulk_response",
    "bulk_merge",
    "eeq_positions",
];
const CONTROL_BYTES: u64 = 64;
/// Terminal words hold convergence, error, adjoint steps and charge steps.
const HEAD_BYTES: u64 = 16;

pub(super) struct Kernels {
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}
impl Kernels {
    fn new(ctx: &GpuD4Context) -> Self {
        let device = ctx.device();
        let entries = (0..9)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: i == 2 }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("periodic EEQ buffer contract"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("periodic EEQ pipelines"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        #[cfg(feature = "precompiled-shaders")]
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("periodic EEQ SPIR-V"),
            source: wgpu::util::make_spirv(crate::webgpu::precompiled_spv("d4_eeq_bulk")),
        });
        #[cfg(not(feature = "precompiled-shaders"))]
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("periodic EEQ Slang->WGSL"),
            source: wgpu::ShaderSource::Wgsl(crate::d4::shaders::EEQ_BULK.into()),
        });
        let pipelines = ENTRIES
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        Self { layout, pipelines }
    }
}

/// Ewald splitting and reciprocal half-sphere for one cell and atom count.
struct Plan {
    alpha: f32,
    direct_radius: f32,
    loop_radius: f32,
    /// Reciprocal vector (Bohr^-1), half-sphere weight, integer indices.
    reciprocal: Vec<(Vector3<f32>, f32, [i32; 3])>,
    weight_sum: f32,
}

impl Plan {
    /// Choose alpha by minimizing the per-geometry term count
    /// `(1.5 N + 0.5) boxes(alpha) + 2 M K(alpha)` per atom. The two passes run
    /// over unordered pairs for setup and ordered pairs for response. M operator
    /// products use K reciprocal vectors. The split never exceeds
    /// `1 / (sqrt(2) widest)` so the Gaussian-charge term decays inside the
    /// same radius.
    fn new(cell: &Matrix3<f32>, natoms: usize, widest: f32) -> GpuResult<Self> {
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular EEQ lattice"))?;
        let volume = cell.determinant().abs();
        if !volume.is_finite() || volume <= 0.0 || !widest.is_finite() || widest <= 0.0 {
            return Err(error("invalid EEQ lattice or Gaussian radius"));
        }
        let tail = (TRUNCATION_BITS * std::f32::consts::LN_2).sqrt();
        let rows: [f32; 3] = std::array::from_fn(|a| inverse.row(a).norm());
        let cap = 1.0 / (2.0_f32.sqrt() * widest);
        let terms = |alpha: f32| {
            let radius = (tail / alpha).max(EEQ_CUTOFF as f32);
            let boxes: f32 = rows.iter().map(|row| 2.0 * radius * row + 1.0).product();
            let reciprocal = 2.0 * (alpha * tail).powi(3) * volume / (3.0 * PI * PI);
            (1.5 * natoms as f32 + 0.5) * boxes + 2.0 * MODEL_PRODUCTS * reciprocal
        };
        // The count is unimodal in alpha; scan one decade below the cap in
        // steps of 2^(1/8) and keep the minimum.
        let alpha = (0..=80)
            .map(|step| cap * 2.0_f32.powf(-(step as f32) / 8.0))
            .min_by(|a, b| terms(*a).total_cmp(&terms(*b)))
            .expect("nonempty alpha scan");
        let direct_radius = tail / alpha;
        geometry::image_bounds(cell, &inverse, 3, direct_radius.max(EEQ_CUTOFF as f32))?;
        let reciprocal_basis = 2.0 * PI * inverse.transpose();
        let reciprocal_radius = 2.0 * alpha * tail;
        let (bounds, _) = geometry::image_bounds(
            &reciprocal_basis,
            &(cell.transpose() / (2. * PI)),
            3,
            reciprocal_radius,
        )?;
        let mut reciprocal = Vec::new();
        let mut weight_sum = 0.0;
        for h in -bounds[0]..=bounds[0] {
            for k in -bounds[1]..=bounds[1] {
                for l in -bounds[2]..=bounds[2] {
                    let vector = reciprocal_basis * Vector3::new(h as f32, k as f32, l as f32);
                    let squared = vector.norm_squared();
                    // G and -G contribute identically; keep one of each pair.
                    let positive_half = vector.x > 0.0
                        || (vector.x == 0.0
                            && (vector.y > 0.0 || (vector.y == 0.0 && vector.z > 0.0)));
                    if squared > 1e-20 && squared <= reciprocal_radius.powi(2) && positive_half {
                        let weight =
                            8.0 * PI / volume * (-squared / (4.0 * alpha * alpha)).exp() / squared;
                        weight_sum += weight;
                        reciprocal.push((vector, weight, [h, k, l]));
                    }
                }
            }
        }
        if reciprocal.is_empty() {
            // Every reciprocal weight is below the truncation level.
            reciprocal.push((reciprocal_basis.column(0).into_owned(), 0.0, [0, 0, 0]));
        }
        Ok(Self {
            alpha,
            direct_radius,
            loop_radius: direct_radius.max(EEQ_CUTOFF as f32),
            reciprocal,
            weight_sum,
        })
    }
}

// The host prepares only cell constants. All arithmetic uses device precision.
struct DevicePlan {
    dimension: u32,
    k: usize,
    ewald: [f32; 4],
    records: Vec<GVec>,
}

impl DevicePlan {
    fn new(s: &Structure, cell: &Matrix3<f32>, widest: f32) -> GpuResult<Self> {
        let blank = GVec::zeroed();
        match s.periodic {
            PeriodicBoundary::Bulk => {
                let plan = Plan::new(cell, s.natoms, widest)?;
                let records = plan
                    .reciprocal
                    .iter()
                    .map(|&(g, w, [h, k, l])| GVec {
                        gw: [g.x, g.y, g.z, w],
                        hkl: [h, k, l, 0],
                    })
                    .collect::<Vec<_>>();
                Ok(Self {
                    dimension: 3,
                    k: records.len(),
                    ewald: [
                        plan.alpha,
                        plan.loop_radius,
                        plan.weight_sum,
                        plan.direct_radius,
                    ],
                    records,
                })
            }
            PeriodicBoundary::Chain | PeriodicBoundary::Slab => {
                if s.total_charge != 0. {
                    return Err(error("EEQ requires neutral chains and slabs"));
                }
                let chain = s.periodic == PeriodicBoundary::Chain;
                let measure = cell.determinant().abs();
                // Bound exp(-alpha² R²) and exp(-G² / (4 alpha²)) by 2^-30.
                // For a chain the first reciprocal mode already meets this
                // bound. Only the integrated neutral zero mode remains.
                let tail = (30.0 * std::f32::consts::LN_2).sqrt();
                let cap = (2_f32.sqrt() * widest).recip();
                let split = if chain {
                    PI / (tail * cell.column(0).norm())
                } else {
                    (PI / measure).sqrt()
                };
                let alpha = split.min(cap);
                let rc = tail / alpha;
                if !measure.is_finite() || measure <= 0. || !rc.is_finite() || alpha <= 0. {
                    return Err(error("invalid partial EEQ cell or Gaussian radius"));
                }
                let inverse = cell
                    .try_inverse()
                    .ok_or_else(|| error("singular EEQ cell"))?;
                geometry::image_bounds(
                    cell,
                    &inverse,
                    if chain { 1 } else { 2 },
                    rc.max(EEQ_CUTOFF as f32),
                )?;
                let mut records = Vec::new();
                if !chain {
                    let dual = 2. * PI * inverse.transpose();
                    let kc = 2. * alpha * tail;
                    let ([hmax, kmax, _], _) =
                        geometry::image_bounds(&dual, &(cell.transpose() / (2. * PI)), 2, kc)?;
                    for h in 0..=hmax {
                        for k in -kmax..=kmax {
                            if h == 0 && k <= 0 {
                                continue;
                            }
                            let g = dual * Vector3::new(h as f32, k as f32, 0.);
                            let norm = g.norm();
                            if norm < kc {
                                records.push(GVec {
                                    gw: [g.x, g.y, g.z, norm],
                                    hkl: [h, k, 0, 0],
                                });
                            }
                        }
                    }
                }
                let prefactor = (if chain { 2. } else { 2. * PI.sqrt() }) / measure;
                Ok(Self {
                    dimension: if chain { 1 } else { 2 },
                    k: 0,
                    ewald: [alpha, rc.max(EEQ_CUTOFF as f32), prefactor, rc],
                    records,
                })
            }
            PeriodicBoundary::None => {
                let diameter = 8192. * 3_f32.sqrt();
                Ok(Self {
                    dimension: 0,
                    k: 0,
                    ewald: [0., diameter, 0., diameter],
                    records: vec![blank],
                })
            }
        }
    }

    // One 8x8 workgroup owns one unordered tile. Store the symmetric
    // operator separately so CG never loads derivative or CN records.
    fn sizes(&self, n: u64) -> [u64; 3] {
        let blocks = n.div_ceil(8);
        let pairs = 32 * blocks * (blocks + 1);
        let k = self.k as u64;
        let table = match self.dimension {
            1 => 12 * pairs,
            2 => 24 * pairs,
            _ => (8 * n * k).max(8),
        };
        // CN partial sums die before the first structure-factor product.
        // The last matrix read precedes the 16-float response per atom.
        [
            (4 * pairs).max(64 * n),
            table,
            32 * (blocks * blocks).max(k),
        ]
    }
}

fn basis(s: &Structure) -> GpuResult<Matrix3<f32>> {
    if s.periodic == PeriodicBoundary::None {
        Ok(Matrix3::identity())
    } else {
        geometry::device_cell(s)
    }
}

/// GPU-resident EEQ2019 charges and their adjoint response.
pub(super) struct GpuEeqBulk {
    context: Arc<GpuD4Context>,
    kernels: Arc<Kernels>,
    n: usize,
    atomic_numbers: Vec<u8>,
    cell: Matrix3<f32>,
    inverse: Matrix3<f32>,
    params_data: Params,
    total_charge: f32,
    params: wgpu::Buffer,
    sites: wgpu::Buffer,
    positions: wgpu::Buffer,
    state: wgpu::Buffer,
    control: wgpu::Buffer,
    charges: wgpu::Buffer,
    periodic: PeriodicBoundary,
    merge_bind: Option<wgpu::BindGroup>,
    owned: Vec<wgpu::Buffer>,
    solve_bind: wgpu::BindGroup,
    export_bind: wgpu::BindGroup,
    import_bind: Option<wgpu::BindGroup>,
    response_bind: [wgpu::BindGroup; 2],
    position_bind: wgpu::BindGroup,
    plane: wgpu::Buffer,
    io_buffers: [wgpu::Buffer; 6],
    dispatch_atoms: u32,
    dispatch_lanes: u32,
    dispatch_reciprocal: u32,
    charge_values: Vec<f64>,
    iterations: [u32; 2],
}

impl GpuEeqBulk {
    /// Allocate the resident pass for one cell and topology. Positions in Bohr.
    pub(super) fn new(context: Arc<GpuD4Context>, structure: &Structure) -> GpuResult<Self> {
        let n = structure.natoms;
        if n == 0 || n != structure.positions.len() || n != structure.elements.len() {
            return Err(error("invalid GPU EEQ topology"));
        }
        let cell = basis(structure)?;
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular EEQ lattice"))?;
        let atomic_numbers: Vec<u8> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .collect();
        if atomic_numbers.iter().any(|&z| z == 0 || z > 103) {
            return Err(error("unsupported GPU EEQ atomic number"));
        }
        let widest = atomic_numbers
            .iter()
            .map(|&z| get_eeq_rad(z) as f32)
            .fold(0.0, f32::max);
        let plan = DevicePlan::new(structure, &cell, widest)?;
        let k = plan.k;

        let limits = context.device().limits();
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(error("periodic GPU EEQ requires eight storage bindings"));
        }
        let binding = pass::binding_limit(&limits);
        let [plane_bytes, table_bytes, sf_bytes] = plan.sizes(n as u64);
        if plan.records.len() as u64 * 32 > binding || sf_bytes > binding {
            return Err(error("EEQ plan exceeds device binding size"));
        }
        if plane_bytes > binding || table_bytes > binding {
            return Err(error(format!(
                "periodic EEQ for {n} atoms needs a {plane_bytes}-byte real-space plane and a \
                 {table_bytes}-byte coefficient table ({k} bulk reciprocal vectors); the device \
                 storage binding limit is {binding} bytes"
            )));
        }
        let groups = |count: u64| -> GpuResult<u32> {
            let [x, y, _] = geometry::dispatch(count, limits.max_compute_workgroups_per_dimension)?;
            if y != 1 {
                return Err(error(
                    "periodic EEQ dispatch exceeds the device workgroup dimension",
                ));
            }
            Ok(x)
        };
        let dispatch_atoms = groups(n as u64)?;
        let dispatch_lanes = groups((n as u64).div_ceil(64))?;
        let dispatch_reciprocal = if k == 0 { 0 } else { groups(k as u64)? };

        let column = |a: usize| {
            [
                cell[(0, a)],
                cell[(1, a)],
                cell[(2, a)],
                inverse.row(a).norm(),
            ]
        };
        let params_data = Params {
            boundary: [
                plan.dimension,
                if plan.dimension == 2 {
                    plan.records.len() as u32
                } else {
                    0
                },
                n.div_ceil(8) as u32,
                if n <= 64 && k <= 64 {
                    SWEEP_ITERATIONS as u32
                } else {
                    1
                },
            ],
            counts: [n as u32, k as u32, 0, 0],
            cell: [column(0), column(1), column(2)],
            ewald: plan.ewald,
            dual: std::array::from_fn(|i| [inverse[(i, 0)], inverse[(i, 1)], inverse[(i, 2)], 0.]),
            solve: [
                structure.total_charge as f32,
                0.5_f32.powi(TRUNCATION_BITS as i32),
                0.5_f32.powi(TRUNCATION_BITS as i32 / 2),
                EEQ_CUTOFF as f32,
            ],
        };
        let mut reciprocal = plan.records;
        if reciprocal.is_empty() {
            reciprocal.push(GVec::zeroed());
        }
        let device = context.device();
        let memory_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let storage = wgpu::BufferUsages::STORAGE;
        let copy_src = wgpu::BufferUsages::COPY_SRC;
        let copy_dst = wgpu::BufferUsages::COPY_DST;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let make = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = init(
            "periodic EEQ parameters",
            bytemuck::bytes_of(&params_data),
            wgpu::BufferUsages::UNIFORM | copy_dst,
        );
        // Separate response uniforms allow multiple evaluation requests
        // in one encoder without queue writes between dispatches.
        let mut sigma_data = params_data;
        sigma_data.counts[3] = 1;
        let sigma_params = init(
            "EEQ strain response",
            bytemuck::bytes_of(&sigma_data),
            wgpu::BufferUsages::UNIFORM,
        );
        let sites = make(
            "periodic EEQ sites",
            n as u64 * size_of::<Site>() as u64,
            storage | copy_dst,
        );
        let positions = make(
            "periodic EEQ centered positions",
            n as u64 * 16,
            storage | copy_dst,
        );
        let gvecs = init(
            "periodic EEQ reciprocal vectors",
            bytemuck::cast_slice(&reciprocal),
            storage,
        );
        let plane = make(
            "periodic EEQ real-space plane",
            plane_bytes,
            storage | copy_dst,
        );
        let table = make("periodic EEQ structure-factor table", table_bytes, storage);
        let state = make(
            "periodic EEQ solver state",
            n as u64 * size_of::<State>() as u64,
            storage | copy_src | copy_dst,
        );
        let sf = make("periodic EEQ structure factors", sf_bytes, storage);
        let control = make("periodic EEQ control", CONTROL_BYTES, storage | copy_src);
        let operand = make("periodic EEQ solver operand", n as u64 * 8, storage);
        let charges = make(
            "periodic EEQ live charges",
            n as u64 * 4,
            storage | copy_src,
        );
        let kernels = context
            .bulk_kernels
            .get_or_init(|| Arc::new(Kernels::new(&context)))
            .clone();
        let group = |label,
                     params: &wgpu::Buffer,
                     slot3: &wgpu::Buffer,
                     slot4: &wgpu::Buffer,
                     slot6: &wgpu::Buffer| {
            let buffers = [
                params, &sites, &gvecs, slot3, slot4, &state, slot6, &control, &operand,
            ];
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &kernels.layout,
                entries: &entries,
            })
        };
        let solve_bind = group("EEQ solve", &params, &plane, &table, &sf);
        let export_bind = group("EEQ charge export", &params, &charges, &table, &sf);
        let position_bind = group("EEQ coordinate import", &params, &plane, &table, &positions);
        let response_bind = [&params, &sigma_params]
            .map(|uniform| group("EEQ response", uniform, &plane, &table, &sf));
        if let Some(e) = pass::resolved(memory_scope.pop()).flatten() {
            return Err(error(format!(
                "device cannot hold the periodic EEQ buffers for {n} atoms: {e}"
            )));
        }
        let io_buffers = [
            params.clone(),
            sites.clone(),
            gvecs.clone(),
            sf.clone(),
            control.clone(),
            operand.clone(),
        ];
        let mut out = Self {
            context,
            kernels,
            n,
            atomic_numbers,
            cell,
            inverse,
            params_data,
            total_charge: f32::NAN,
            params,
            sites,
            positions,
            state,
            control,
            charges,
            periodic: structure.periodic,
            merge_bind: None,
            owned: vec![gvecs, sigma_params, table, sf, operand],
            position_bind,
            plane,
            solve_bind,
            export_bind,
            import_bind: None,
            response_bind,
            io_buffers,
            dispatch_atoms,
            dispatch_lanes,
            dispatch_reciprocal,
            charge_values: Vec::new(),
            iterations: [0; 2],
        };
        out.update_geometry(structure)?;
        Ok(out)
    }

    /// Upload new positions (and total charge) for the same cell and elements.
    /// The previous charges and adjoint stay resident as the next initial guess.
    pub(super) fn update_geometry(&mut self, structure: &Structure) -> GpuResult<()> {
        if structure.periodic != self.periodic
            || (matches!(
                self.periodic,
                PeriodicBoundary::Chain | PeriodicBoundary::Slab
            ) && structure.total_charge != 0.)
            || structure.natoms != self.n
            || structure.positions.len() != self.n
            || basis(structure)? != self.cell
            || structure
                .elements
                .iter()
                .map(|e| e.atomic_number())
                .ne(self.atomic_numbers.iter().copied())
            || !structure.total_charge.is_finite()
            || structure.total_charge.abs() > 128.0
        {
            return Err(error(
                "GPU EEQ cell, topology or total charge is invalid; prepare a new pass",
            ));
        }
        // Cast coordinates before subtraction. Ignore translations on open axes.
        let mut centered = Vec::with_capacity(self.n);
        let mut sites = Vec::with_capacity(self.n);
        for ([x, y, z0, _], &z) in pass::centered_positions(structure).zip(&self.atomic_numbers) {
            let r = Vector3::new(x, y, z0);
            if r.iter().any(|x| !x.is_finite() || x.abs() > 4096.) {
                return Err(error("centered GPU EEQ coordinates exceed +/-4096 bohr"));
            }
            let mut shift = Vector3::zeros();
            for a in 0..self.params_data.boundary[0] as usize {
                shift[a] = self.inverse.row(a).transpose().dot(&r).round_ties_even();
            }
            // Both models use this same rounded displacement. Subtracting
            // the shift in fractional space loses digits on long translations.
            let v = r - self.cell * shift;
            let f = self.inverse * v;
            if v.iter().any(|x| !x.is_finite() || x.abs() > 4096.)
                || f.iter().any(|x| !x.is_finite())
            {
                return Err(error("GPU EEQ coordinates exceed the f32 domain"));
            }
            centered.push([v.x, v.y, v.z, 0.]);
            sites.push(Site {
                position: [
                    v.x,
                    v.y,
                    v.z,
                    (4. / 3.) * mctc::data::covalent_radius_full(z as usize) as f32,
                ],
                fractional: [f.x, f.y, f.z, get_eeq_rad(z) as f32],
                par: [
                    get_eeq_chi(z) as f32,
                    get_eeq_eta(z) as f32,
                    get_eeq_kcnchi(z) as f32,
                    0.,
                ],
            });
        }
        let queue = self.context.queue();
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&centered));
        queue.write_buffer(&self.sites, 0, bytemuck::cast_slice(&sites));
        let charge = structure.total_charge as f32;
        if charge != self.total_charge {
            // Uniform charges on the constraint plane, zero adjoint.
            let hi = charge / self.n as f32;
            let lo = (-hi).mul_add(self.n as f32, charge) / self.n as f32;
            let initial = vec![
                State {
                    x: [hi, lo, 0.0, 0.0],
                    cg: [0.0; 4],
                    rhs: [0.0; 4],
                };
                self.n
            ];
            queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&initial));
            self.total_charge = charge;
            self.params_data.solve[0] = structure.total_charge as f32;
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params_data));
        }
        self.charge_values.clear();
        Ok(())
    }

    pub(super) fn encode_positions(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
    ) -> GpuResult<()> {
        if positions.size() != self.positions.size()
            || !positions.usage().contains(wgpu::BufferUsages::COPY_SRC)
        {
            return Err(error(
                "EEQ positions require N vec4<f32> records with COPY_SRC",
            ));
        }
        self.charge_values.clear();
        // The coordinate import precedes the matrix build.
        encoder.copy_buffer_to_buffer(positions, 0, &self.plane, 0, positions.size());
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("EEQ device coordinates"),
            timestamp_writes: None,
        });
        self.dispatch(&mut pass, POSITIONS, &self.position_bind);
        Ok(())
    }

    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, entry: usize, bind: &wgpu::BindGroup) {
        let groups = match entry {
            SETUP => self.params_data.boundary[2],
            RESIDUAL | MATVEC | RESPONSE => self.dispatch_atoms,
            SF_EXACT | SF | SF_RESPONSE => self.dispatch_reciprocal,
            START | STEP | IMPORT | MERGE => 1,
            _ => self.dispatch_lanes,
        };
        if groups == 0 {
            return;
        }
        pass.set_pipeline(&self.kernels.pipelines[entry]);
        pass.set_bind_group(0, bind, &[]);
        let rows = if entry == SETUP { groups / 2 + 1 } else { 1 };
        pass.dispatch_workgroups(groups, rows, 1);
    }

    /// Each dispatch observes the device convergence flag.
    fn encode_solve(&self, pass: &mut wgpu::ComputePass<'_>) {
        let residual = |pass: &mut wgpu::ComputePass<'_>| {
            for entry in [FOLD, SF_EXACT, RESIDUAL, START] {
                self.dispatch(pass, entry, &self.solve_bind);
            }
        };
        residual(pass);
        // One extra on-device sweep covers rounding in the two nominal
        // contractions. Converged workgroups skip all remaining arithmetic.
        for _ in 0..=SWEEPS {
            if self.params_data.boundary[3] > 1 {
                self.dispatch(pass, STEP, &self.solve_bind);
            } else {
                for _ in 0..SWEEP_ITERATIONS {
                    for entry in [SF, MATVEC, STEP] {
                        self.dispatch(pass, entry, &self.solve_bind);
                    }
                }
            }
            residual(pass);
        }
    }

    pub(super) fn encode_charges(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("EEQ charge solve"),
            timestamp_writes: None,
        });
        self.dispatch(&mut pass, SETUP, &self.solve_bind);
        self.encode_solve(&mut pass);
        self.dispatch(&mut pass, EXPORT, &self.export_bind);
    }

    /// Bind the D4 terminal high/low records as the adjoint right-hand side source.
    pub(super) fn link_d4_result(
        &mut self,
        d4_result: &wgpu::Buffer,
        status: &wgpu::Buffer,
    ) -> GpuResult<()> {
        let expected = (2_u64 + 2 * self.n as u64) * 128;
        if d4_result.size() < expected
            || !d4_result.usage().contains(wgpu::BufferUsages::STORAGE)
            || status.size() < 4
            || !status.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(error(
                "EEQ/D4 device result buffer extent or usage mismatch",
            ));
        }
        let [params, sites, gvecs, sf, control, operand] = &self.io_buffers;
        let group = |output: &wgpu::Buffer, factors: &wgpu::Buffer| {
            let buffers = [
                params,
                sites,
                gvecs,
                output,
                d4_result,
                &self.state,
                factors,
                control,
                operand,
            ];
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            self.context
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("D4 and EEQ response"),
                    layout: &self.kernels.layout,
                    entries: &entries,
                })
        };
        self.import_bind = Some(group(status, sf));
        self.merge_bind = Some(group(status, &self.plane));
        Ok(())
    }

    pub(super) fn encode_adjoint(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sigma: bool,
    ) -> GpuResult<()> {
        let import = self
            .import_bind
            .as_ref()
            .ok_or_else(|| error("missing D4 potential"))?;
        let merge = self
            .merge_bind
            .as_ref()
            .ok_or_else(|| error("missing D4 response"))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("EEQ adjoint and response"),
            timestamp_writes: None,
        });
        self.dispatch(&mut pass, IMPORT, import);
        self.encode_solve(&mut pass);
        self.dispatch(&mut pass, SF_RESPONSE, &self.solve_bind);
        self.dispatch(&mut pass, RESPONSE, &self.response_bind[usize::from(sigma)]);
        self.dispatch(&mut pass, MERGE, merge);
        Ok(())
    }

    pub(super) fn encode_terminal(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::Buffer,
        offset: u64,
    ) {
        encoder.copy_buffer_to_buffer(&self.charges, 0, dst, offset, self.charges.size());
        encoder.copy_buffer_to_buffer(
            &self.control,
            0,
            dst,
            offset + self.charges.size(),
            HEAD_BYTES,
        );
    }

    pub(super) fn decode_terminal(&mut self, values: &[f32]) -> GpuResult<()> {
        self.charge_values.clear();
        self.iterations = [0; 2];
        if values.len() != self.n + 4 {
            return Err(error("invalid EEQ terminal extent"));
        }
        let (q, head) = values.split_at(self.n);
        if head[0].to_bits() != 1
            || head[1].to_bits() != 0
            || q.iter().any(|x| !x.is_finite() || x.abs() > 128.)
        {
            return Err(error("EEQ charge or adjoint residual failed validation"));
        }
        // The charge solve publishes its count in word 3 before export.
        // Word 2 stays zero until the adjoint takes a step.
        self.iterations = [head[3].to_bits(), head[2].to_bits()];
        self.charge_values.extend(q.iter().copied().map(f64::from));
        Ok(())
    }

    /// GPU-resident f32 charges for the dispersion pass.
    pub(super) fn charge_buffer(&self) -> &wgpu::Buffer {
        &self.charges
    }
    /// GPU-resident centered vec4<f32> positions for the dispersion pass.
    pub(super) fn position_buffer(&self) -> &wgpu::Buffer {
        &self.positions
    }
    /// Charges of the most recent successful solve, electron units.
    pub(super) fn charges(&self) -> &[f64] {
        &self.charge_values
    }
    /// CG iterations of the most recent charge and adjoint solves.
    pub(super) fn iterations(&self) -> [u32; 2] {
        self.iterations
    }
    /// Reciprocal half-sphere size K of the Ewald plan.
    pub(super) fn reciprocal_count(&self) -> usize {
        (self.params_data.counts[1] + self.params_data.boundary[1]) as usize
    }
    /// Retained device bytes, excluding shared pipelines.
    pub(super) fn allocated_bytes(&self) -> u64 {
        self.owned
            .iter()
            .chain([
                &self.params,
                &self.plane,
                &self.sites,
                &self.positions,
                &self.state,
                &self.control,
                &self.charges,
            ])
            .map(wgpu::Buffer::size)
            .sum()
    }
}

/// Retained bytes for the packed operator, scratch, per-site data and constants.
pub(super) fn resident_bytes(structure: &Structure) -> GpuResult<u64> {
    let widest = structure
        .elements
        .iter()
        .map(|e| get_eeq_rad(e.atomic_number()) as f32)
        .fold(0., f32::max);
    let plan = DevicePlan::new(structure, &basis(structure)?, widest)?;
    let n = structure.natoms as u64;
    Ok(plan.sizes(n).into_iter().sum::<u64>()
        + 32 * plan.records.len().max(1) as u64
        + 124 * n
        + CONTROL_BYTES
        + 2 * size_of::<Params>() as u64)
}
