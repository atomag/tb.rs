//! Resident 3D-periodic EEQ2019 charge solve and adjoint response.
//!
//! Split Ewald operator: a dense N x N f32 real-space plane built on the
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
use std::{f64::consts::PI, sync::Arc};
use wgpu::util::DeviceExt;

/// Both Ewald sums are truncated where their terms fall below f32 epsilon
/// relative to the leading term: erfc(alpha R) ~ exp(-G^2 / 4 alpha^2) ~ 2^-24.
const TRUNCATION_BITS: f64 = 24.0;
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
const MODEL_PRODUCTS: f64 = (2 * SWEEPS * SWEEP_ITERATIONS) as f64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    counts: [u32; 4],
    cell: [[f32; 4]; 3],
    ewald: [f32; 4],
    solve: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Site {
    hi: [f32; 4],
    lo: [f32; 4],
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
const ENTRIES: [&str; 12] = [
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
];
const CONTROL_BYTES: u64 = 64;
/// Terminal control words copied to the host: outer_done, error, iterations, sweeps.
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
                        wgpu::BufferBindingType::Storage {
                            read_only: i == 1 || i == 2,
                        }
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
            source: wgpu::util::make_spirv(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/d4_eeq_bulk.spv"
            ))),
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
    alpha: f64,
    direct_radius: f64,
    loop_radius: f64,
    /// Reciprocal vector (Bohr^-1), half-sphere weight, integer indices.
    reciprocal: Vec<(Vector3<f64>, f64, [i32; 3])>,
    weight_sum: f64,
}

impl Plan {
    /// Choose alpha by minimizing the per-geometry term count
    /// `2 N boxes(alpha) + 2 M K(alpha)` per atom: two real-space passes
    /// (plane build, response) over the per-pair image box, and M operator
    /// products over the K reciprocal vectors. alpha never exceeds
    /// `1 / (sqrt(2) widest)` so the Gaussian-charge term decays inside the
    /// same radius.
    fn new(cell: &Matrix3<f64>, natoms: usize, widest: f64) -> GpuResult<Self> {
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular EEQ lattice"))?;
        let volume = cell.determinant().abs();
        if !volume.is_finite() || volume <= 0.0 || !widest.is_finite() || widest <= 0.0 {
            return Err(error("invalid EEQ lattice or Gaussian radius"));
        }
        let tail = (TRUNCATION_BITS * std::f64::consts::LN_2).sqrt();
        let rows: [f64; 3] = std::array::from_fn(|a| inverse.row(a).norm());
        let cap = 1.0 / (2.0_f64.sqrt() * widest);
        let terms = |alpha: f64| {
            let radius = (tail / alpha).max(EEQ_CUTOFF);
            let boxes: f64 = rows.iter().map(|row| 2.0 * radius * row + 1.0).product();
            let reciprocal = 2.0 * (alpha * tail).powi(3) * volume / (3.0 * PI * PI);
            2.0 * natoms as f64 * boxes + 2.0 * MODEL_PRODUCTS * reciprocal
        };
        // The count is unimodal in alpha; scan one decade below the cap in
        // steps of 2^(1/8) and keep the minimum.
        let alpha = (0..=80)
            .map(|step| cap * 2.0_f64.powf(-f64::from(step) / 8.0))
            .min_by(|a, b| terms(*a).total_cmp(&terms(*b)))
            .expect("nonempty alpha scan");
        let direct_radius = tail / alpha;
        let reciprocal_basis = 2.0 * PI * inverse.transpose();
        let reciprocal_radius = 2.0 * alpha * tail;
        let basis_inverse = reciprocal_basis
            .try_inverse()
            .ok_or_else(|| error("singular EEQ reciprocal lattice"))?;
        let bounds: [i32; 3] = std::array::from_fn(|axis| {
            (reciprocal_radius * basis_inverse.row(axis).norm()).ceil() as i32 + 1
        });
        let mut reciprocal = Vec::new();
        let mut weight_sum = 0.0;
        for h in -bounds[0]..=bounds[0] {
            for k in -bounds[1]..=bounds[1] {
                for l in -bounds[2]..=bounds[2] {
                    let vector =
                        reciprocal_basis * Vector3::new(f64::from(h), f64::from(k), f64::from(l));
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
            loop_radius: direct_radius.max(EEQ_CUTOFF),
            reciprocal,
            weight_sum,
        })
    }
}

/// Outcome of one solve submission.
enum Solve {
    Converged,
    Continue,
}

/// GPU-resident bulk EEQ2019 charges and their adjoint response.
pub(super) struct GpuEeqBulk {
    context: Arc<GpuD4Context>,
    kernels: Arc<Kernels>,
    n: usize,
    atomic_numbers: Vec<u8>,
    cell: Matrix3<f64>,
    inverse: Matrix3<f64>,
    params_data: Params,
    total_charge: f64,
    params: wgpu::Buffer,
    sites: wgpu::Buffer,
    positions: wgpu::Buffer,
    state: wgpu::Buffer,
    control: wgpu::Buffer,
    charges: wgpu::Buffer,
    response: wgpu::Buffer,
    staging: wgpu::Buffer,
    owned: Vec<wgpu::Buffer>,
    solve_bind: wgpu::BindGroup,
    export_bind: wgpu::BindGroup,
    import_bind: Option<wgpu::BindGroup>,
    response_bind: wgpu::BindGroup,
    io_buffers: [wgpu::Buffer; 6],
    dispatch_atoms: u32,
    dispatch_lanes: u32,
    dispatch_reciprocal: u32,
    charge_values: Vec<f64>,
    iterations: [u32; 2],
    /// Iteration count at the end of the previous unconverged submission.
    watermark: u32,
}

impl GpuEeqBulk {
    /// Allocate the resident pass for one cell and topology. Positions in Bohr.
    pub(super) fn new(context: Arc<GpuD4Context>, structure: &Structure) -> GpuResult<Self> {
        if structure.periodic != PeriodicBoundary::Bulk {
            return Err(error("periodic GPU EEQ requires a 3D bulk cell"));
        }
        let n = structure.natoms;
        if n == 0 || n != structure.positions.len() || n != structure.elements.len() {
            return Err(error("invalid GPU EEQ topology"));
        }
        let cell = structure
            .lattice
            .as_ref()
            .ok_or_else(|| error("periodic GPU EEQ requires lattice vectors"))?
            .vectors;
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
            .map(|&z| get_eeq_rad(z))
            .fold(0.0, f64::max);
        let plan = Plan::new(&cell, n, widest)?;
        let k = plan.reciprocal.len();

        let limits = context.device().limits();
        if limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(error("periodic GPU EEQ requires eight storage bindings"));
        }
        let binding = pass::binding_limit(&limits);
        let plane_bytes = 4 * (n as u64) * (n as u64);
        let table_bytes = 8 * (n as u64) * (k as u64);
        if plane_bytes > binding || table_bytes > binding {
            return Err(error(format!(
                "periodic EEQ for {n} atoms needs a {plane_bytes}-byte real-space plane and a \
                 {table_bytes}-byte structure-factor table ({k} reciprocal vectors); the device \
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
        let dispatch_reciprocal = groups(k as u64)?;

        let column = |a: usize| {
            [
                cell[(0, a)] as f32,
                cell[(1, a)] as f32,
                cell[(2, a)] as f32,
                inverse.row(a).norm() as f32,
            ]
        };
        let params_data = Params {
            counts: [n as u32, k as u32, 0, 0],
            cell: [column(0), column(1), column(2)],
            ewald: [
                plan.alpha as f32,
                plan.loop_radius as f32,
                plan.weight_sum as f32,
                plan.direct_radius as f32,
            ],
            solve: [
                structure.total_charge as f32,
                0.5_f32.powi(TRUNCATION_BITS as i32),
                0.5_f32.powi(TRUNCATION_BITS as i32 / 2),
                EEQ_CUTOFF as f32,
            ],
        };
        let reciprocal = plan
            .reciprocal
            .iter()
            .map(|&(g, w, [h, k, l])| GVec {
                gw: [g.x as f32, g.y as f32, g.z as f32, w as f32],
                hkl: [h, k, l, 0],
            })
            .collect::<Vec<_>>();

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
        let plane = make("periodic EEQ real-space plane", plane_bytes, storage);
        let table = make("periodic EEQ structure-factor table", table_bytes, storage);
        let state = make(
            "periodic EEQ solver state",
            n as u64 * size_of::<State>() as u64,
            storage | copy_src | copy_dst,
        );
        let sf = make("periodic EEQ structure factors", k as u64 * 32, storage);
        let control = make("periodic EEQ control", CONTROL_BYTES, storage | copy_src);
        let operand = make("periodic EEQ solver operand", n as u64 * 8, storage);
        let charges = make("periodic EEQ live charges", n as u64 * 4, storage);
        let response = make(
            "periodic EEQ adjoint response",
            n as u64 * 64,
            storage | copy_src,
        );
        let staging = make(
            "periodic EEQ charge readback",
            state.size() + CONTROL_BYTES,
            copy_dst | wgpu::BufferUsages::MAP_READ,
        );
        let kernels = context
            .bulk_kernels
            .get_or_init(|| Arc::new(Kernels::new(&context)))
            .clone();
        let group = |label, slot3: &wgpu::Buffer, slot4: &wgpu::Buffer| {
            let buffers = [
                &params, &sites, &gvecs, slot3, slot4, &state, &sf, &control, &operand,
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
        let solve_bind = group("periodic EEQ solve bindings", &plane, &table);
        let export_bind = group("periodic EEQ charge export bindings", &charges, &table);
        let response_bind = group("periodic EEQ response bindings", &response, &table);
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
            total_charge: f64::NAN,
            params,
            sites,
            positions,
            state,
            control,
            charges,
            response,
            staging,
            owned: vec![gvecs, plane, table, sf, operand],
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
            watermark: 0,
        };
        out.update_geometry(structure)?;
        Ok(out)
    }

    /// Upload new positions (and total charge) for the same cell and elements.
    /// The previous charges and adjoint stay resident as the next initial guess.
    pub(super) fn update_geometry(&mut self, structure: &Structure) -> GpuResult<()> {
        if structure.periodic != PeriodicBoundary::Bulk
            || structure.natoms != self.n
            || structure.lattice.as_ref().map(|l| l.vectors) != Some(self.cell)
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
        let canonical = structure.central_cell_canonicalized().map_err(error)?;
        let mut centered = Vec::with_capacity(self.n);
        for position in pass::centered_positions(&canonical) {
            if position.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
                return Err(error("GPU EEQ coordinates exceed the f32 domain"));
            }
            centered.push(position);
        }
        let sites = canonical
            .positions
            .iter()
            .zip(&self.atomic_numbers)
            .map(|(position, &z)| {
                // Fractional coordinates as a 12-bit grid point plus a small
                // remainder: differences and reciprocal phases stay exact to
                // the remainder's f32 precision instead of the coordinate's.
                let fractional = (self.inverse * position.coords).map(|f| f - f.floor());
                let hi = fractional.map(|f| (f * 4096.0).floor() / 4096.0);
                let lo = fractional - hi;
                Site {
                    hi: [
                        hi.x as f32,
                        hi.y as f32,
                        hi.z as f32,
                        ((4.0 / 3.0) * mctc::data::covalent_radius_full(z as usize)) as f32,
                    ],
                    lo: [lo.x as f32, lo.y as f32, lo.z as f32, get_eeq_rad(z) as f32],
                    par: [
                        get_eeq_chi(z) as f32,
                        get_eeq_eta(z) as f32,
                        get_eeq_kcnchi(z) as f32,
                        0.0,
                    ],
                }
            })
            .collect::<Vec<_>>();
        let queue = self.context.queue();
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&centered));
        queue.write_buffer(&self.sites, 0, bytemuck::cast_slice(&sites));
        if structure.total_charge != self.total_charge {
            // Uniform charges on the constraint plane, zero adjoint.
            let uniform = structure.total_charge / self.n as f64;
            let hi = uniform as f32;
            let lo = (uniform - f64::from(hi)) as f32;
            let initial = vec![
                State {
                    x: [hi, lo, 0.0, 0.0],
                    cg: [0.0; 4],
                    rhs: [0.0; 4],
                };
                self.n
            ];
            queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&initial));
            self.total_charge = structure.total_charge;
            self.params_data.solve[0] = structure.total_charge as f32;
        }
        self.charge_values.clear();
        Ok(())
    }

    fn write_params(&mut self, sigma: bool) {
        self.params_data.counts[3] = u32::from(sigma);
        self.context
            .queue()
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&self.params_data));
    }

    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, entry: usize, bind: &wgpu::BindGroup) {
        let groups = match entry {
            SETUP | RESIDUAL | MATVEC | RESPONSE => self.dispatch_atoms,
            SF_EXACT | SF | SF_RESPONSE => self.dispatch_reciprocal,
            START | STEP => 1,
            _ => self.dispatch_lanes,
        };
        pass.set_pipeline(&self.kernels.pipelines[entry]);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Record refinement sweeps. `opening` evaluates the first residual; a
    /// continuation resumes the CG state left by the previous submission.
    /// Every stage tests the resident control record and returns once the
    /// outer tolerance is met.
    fn encode_solve(&self, pass: &mut wgpu::ComputePass<'_>, opening: bool) {
        let residual = |pass: &mut wgpu::ComputePass<'_>| {
            for entry in [FOLD, SF_EXACT, RESIDUAL, START] {
                self.dispatch(pass, entry, &self.solve_bind);
            }
        };
        if opening {
            residual(pass);
        }
        for _ in 0..SWEEPS {
            for _ in 0..SWEEP_ITERATIONS {
                for entry in [SF, MATVEC, STEP] {
                    self.dispatch(pass, entry, &self.solve_bind);
                }
            }
            residual(pass);
        }
    }

    /// Classify the terminal control words `[outer_done, error, iterations, sweeps]`.
    fn outcome(&mut self, head: &[u32], what: &str) -> GpuResult<Solve> {
        let [done, failure, iterations, sweeps] = [head[0], head[1], head[2], head[3]];
        if failure != 0 {
            return Err(error(format!(
                "periodic GPU EEQ {what} solve failed (code {failure}) after {iterations} \
                 iterations in {sweeps} sweeps: nonpositive curvature or nonfinite residual"
            )));
        }
        if done == 1 {
            return Ok(Solve::Converged);
        }
        // CG terminates in at most N steps in exact arithmetic; the classical
        // 4 N allowance covers rounding before the operator is declared unsolved.
        if iterations as usize > (4 * self.n).max(64) {
            return Err(error(format!(
                "periodic GPU EEQ {what} solve did not converge in {iterations} iterations"
            )));
        }
        // A submission that ends unconverged without a CG step cannot make
        // progress on the next one either.
        if iterations <= self.watermark {
            return Err(error(format!(
                "periodic GPU EEQ {what} solve stalled after {iterations} iterations in \
                 {sweeps} sweeps"
            )));
        }
        self.watermark = iterations;
        Ok(Solve::Continue)
    }

    /// Build the operator for the uploaded geometry and solve the charges.
    pub(super) fn solve_charges(&mut self) -> GpuResult<()> {
        let device = self.context.device().clone();
        self.write_params(false);
        let state_bytes = self.state.size();
        let mut opening = true;
        self.watermark = 0;
        loop {
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("periodic EEQ charge solve"),
                    timestamp_writes: None,
                });
                if opening {
                    self.dispatch(&mut pass, SETUP, &self.solve_bind);
                }
                self.encode_solve(&mut pass, opening);
                self.dispatch(&mut pass, EXPORT, &self.export_bind);
            }
            encoder.copy_buffer_to_buffer(&self.control, 0, &self.staging, 0, CONTROL_BYTES);
            encoder.copy_buffer_to_buffer(
                &self.state,
                0,
                &self.staging,
                CONTROL_BYTES,
                state_bytes,
            );
            let submission = self.context.queue().submit([encoder.finish()]);
            let (send, receive) = std::sync::mpsc::channel();
            self.staging.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = send.send(r);
            });
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .map_err(error)?;
            receive.recv().map_err(error)?.map_err(error)?;
            let (head, charges) = {
                let view = self.staging.get_mapped_range(..).map_err(error)?;
                let head: [u32; 4] = bytemuck::pod_read_unaligned(&view[..HEAD_BYTES as usize]);
                let states: &[State] =
                    bytemuck::try_cast_slice(&view[CONTROL_BYTES as usize..]).map_err(error)?;
                let charges = states
                    .iter()
                    .map(|s| f64::from(s.x[0]) + f64::from(s.x[1]))
                    .collect::<Vec<_>>();
                (head, charges)
            };
            self.staging.unmap();
            match self.outcome(&head, "charge")? {
                Solve::Converged => {
                    if charges.iter().any(|q| !q.is_finite()) {
                        return Err(error("periodic GPU EEQ produced nonfinite charges"));
                    }
                    self.iterations[0] = head[2];
                    self.charge_values = charges;
                    return Ok(());
                }
                Solve::Continue => opening = false,
            }
        }
    }

    /// Bind the D4 terminal high/low records as the adjoint right-hand side source.
    pub(super) fn link_d4_result(&mut self, d4_result: &wgpu::Buffer) -> GpuResult<()> {
        let expected = (2_u64 + 2 * self.n as u64) * 128;
        if d4_result.size() < expected || !d4_result.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(error(
                "EEQ/D4 device result buffer extent or usage mismatch",
            ));
        }
        let [params, sites, gvecs, sf, control, operand] = &self.io_buffers;
        let buffers = [
            params,
            sites,
            gvecs,
            &self.charges,
            d4_result,
            &self.state,
            sf,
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
        self.import_bind = Some(self.context.device().create_bind_group(
            &wgpu::BindGroupDescriptor {
                label: Some("D4 charge potential to periodic EEQ adjoint"),
                layout: &self.kernels.layout,
                entries: &entries,
            },
        ));
        Ok(())
    }

    /// Record the adjoint solve and the response contraction. `opening`
    /// imports dE/dq from the D4 records encoded earlier on the same encoder;
    /// a continuation resumes the unfinished adjoint solve.
    pub(super) fn encode_adjoint(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        sigma: bool,
        opening: bool,
    ) -> GpuResult<()> {
        self.write_params(sigma);
        if opening {
            self.watermark = 0;
        }
        let import = self
            .import_bind
            .as_ref()
            .ok_or_else(|| error("EEQ/D4 bridge not linked"))?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("periodic EEQ adjoint and response"),
            timestamp_writes: None,
        });
        if opening {
            self.dispatch(&mut pass, IMPORT, import);
        }
        self.encode_solve(&mut pass, opening);
        self.dispatch(&mut pass, SF_RESPONSE, &self.solve_bind);
        self.dispatch(&mut pass, RESPONSE, &self.response_bind);
        Ok(())
    }

    /// Copy the response records and the terminal control words into the D4
    /// staging tail (`N * 64 + 16` bytes at `offset`).
    pub(super) fn encode_response_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
    ) -> GpuResult<()> {
        let bytes = self.response.size();
        if !destination.usage().contains(wgpu::BufferUsages::COPY_DST)
            || offset
                .checked_add(bytes + HEAD_BYTES)
                .is_none_or(|end| end > destination.size())
        {
            return Err(error("combined EEQ terminal buffer capacity mismatch"));
        }
        encoder.copy_buffer_to_buffer(&self.response, 0, destination, offset, bytes);
        encoder.copy_buffer_to_buffer(&self.control, 0, destination, offset + bytes, HEAD_BYTES);
        Ok(())
    }

    /// Decode the staging tail. `None` means the adjoint solve needs another
    /// submission; the response records are then not yet meaningful.
    #[allow(clippy::type_complexity)]
    pub(super) fn decode_response(
        &mut self,
        values: &[f32],
    ) -> GpuResult<Option<(Vec<[f64; 3]>, [[f64; 3]; 3])>> {
        if values.len() != self.n * 16 + 4 {
            return Err(error("invalid periodic GPU EEQ response extent"));
        }
        let (records, head) = values.split_at(self.n * 16);
        let head: Vec<u32> = head.iter().map(|v| v.to_bits()).collect();
        if matches!(self.outcome(&head, "adjoint")?, Solve::Continue) {
            return Ok(None);
        }
        self.iterations[1] = head[2];
        let mut gradients = vec![[0.0; 3]; self.n];
        let mut virial = [[0.0; 3]; 3];
        for (gradient, record) in gradients.iter_mut().zip(records.chunks_exact(16)) {
            for axis in 0..3 {
                gradient[axis] = f64::from(record[axis]);
                for col in 0..3 {
                    virial[axis][col] += f64::from(record[4 + 4 * axis + col]);
                }
            }
        }
        if gradients
            .iter()
            .flatten()
            .chain(virial.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(error("periodic GPU EEQ response produced nonfinite values"));
        }
        Ok(Some((gradients, virial)))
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
        self.params_data.counts[1] as usize
    }
    /// Retained device bytes, excluding shared pipelines.
    pub(super) fn allocated_bytes(&self) -> u64 {
        self.owned
            .iter()
            .chain([
                &self.params,
                &self.sites,
                &self.positions,
                &self.state,
                &self.control,
                &self.charges,
                &self.response,
                &self.staging,
            ])
            .map(wgpu::Buffer::size)
            .sum()
    }
}

/// Modeled device bytes of the periodic EEQ pass: `4 N^2` real-space plane,
/// `8 N K` structure-factor table, `64 K` reciprocal records and `236 N + 64`
/// per-atom records and readback, with K from the Ewald plan for this cell.
pub(super) fn resident_bytes(structure: &Structure) -> GpuResult<u64> {
    let cell = structure
        .lattice
        .as_ref()
        .ok_or_else(|| error("periodic GPU EEQ requires lattice vectors"))?
        .vectors;
    let widest = structure
        .elements
        .iter()
        .map(|e| get_eeq_rad(e.atomic_number()))
        .fold(0.0, f64::max);
    let n = structure.natoms as u64;
    let k = Plan::new(&cell, structure.natoms, widest)?.reciprocal.len() as u64;
    Ok(4 * n * n + 8 * n * k + 64 * k + 236 * n + 2 * CONTROL_BYTES + 96)
}
