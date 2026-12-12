//! Resident f32 EEQ2019 charge and adjoint solver for finite molecules.
//! KKT constraint is eliminated analytically: PJP is solved in sum-zero space.
//! The curvature and terminal projected residual are explicit acceptance gates.
//! References: multicharge/model/eeq.f90 get_amat_0d/get_damat_0d.
use super::{error, geometry, GpuD4Context, GpuResult};
use crate::d4::{
    charges::{get_eeq_chi, get_eeq_eta, get_eeq_kcnchi, get_eeq_rad},
    PeriodicBoundary, Structure,
};
use bytemuck::{Pod, Zeroable};
use std::{sync::Arc, time::Duration};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Config {
    dims: [u32; 4],
    values: [f32; 4],
}

const ENTRIES: [&str; 11] = [
    "eeq_cn",
    "eeq_matrix",
    "eeq_init",
    "eeq_start",
    "eeq_matvec",
    "eeq_step",
    "eeq_finalize",
    "eeq_response",
    "eeq_fused",
    "eeq_prepare_indirect",
    "eeq_import_d4_potential",
];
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
            label: Some("independent EEQ buffer contract"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("independent EEQ pipelines"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        #[cfg(feature = "precompiled-shaders")]
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("EEQ2019 projected CG and response SPIR-V"),
            source: wgpu::util::make_spirv(crate::webgpu::precompiled_spv("d4_eeq2019")),
        });
        #[cfg(not(feature = "precompiled-shaders"))]
        let module = {
            let source = include_str!("../shaders/eeq2019.wgsl");
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("EEQ2019 projected CG and response"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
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

/// GPU-resident finite-molecule EEQ2019 CN, charge and adjoint-response pass.
///
/// This is an explicitly f32 solver. Callers must check the returned convergence
/// certificate and the documented accuracy against their scientific tolerances.
/// It does not substitute a CPU f64 solve on failure.
pub struct GpuEeq2019 {
    context: Arc<GpuD4Context>,
    kernels: Arc<Kernels>,
    n: usize,
    atomic_numbers: Vec<u8>,
    total_charge: f64,
    config: wgpu::Buffer,
    pub(crate) positions: wgpu::Buffer,
    properties: wgpu::Buffer,
    matrix: wgpu::Buffer,
    vectors: wgpu::Buffer,
    aux: wgpu::Buffer,
    control: wgpu::Buffer,
    indirect: wgpu::Buffer,
    pub(crate) charges: wgpu::Buffer,
    response: wgpu::Buffer,
    staging: Option<wgpu::Buffer>,
    adjoint_mode: Option<wgpu::Buffer>,
    bind: wgpu::BindGroup,
    step_bind: wgpu::BindGroup,
    bridge_bind: Option<wgpu::BindGroup>,
    dispatch_atom: [u32; 3],
    dispatch_matrix: [u32; 3],
    charge_values: Vec<f64>,
}
impl GpuEeq2019 {
    /// Allocate the resident molecular EEQ pass. Atomic positions are in Bohr.
    pub fn new(context: Arc<GpuD4Context>, structure: &Structure) -> GpuResult<Self> {
        Self::new_with_staging(context, structure, false)
    }

    /// The D4 pass owns staging for both solves.
    pub(super) fn new_for_d4(context: Arc<GpuD4Context>, structure: &Structure) -> GpuResult<Self> {
        Self::new_with_staging(context, structure, true)
    }

    fn new_with_staging(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        linked: bool,
    ) -> GpuResult<Self> {
        if structure.periodic != PeriodicBoundary::None {
            return Err(error(
                "GpuEeq2019 requires a molecule. Use EeqGpuD4 for periodic EEQ.",
            ));
        }
        let n = structure.natoms;
        if n == 0
            || n != structure.positions.len()
            || n != structure.elements.len()
            || n > u32::MAX as usize
            || !structure.total_charge.is_finite()
            || structure.total_charge.abs() > 128.0
        {
            return Err(error("invalid GPU EEQ2019 topology"));
        }
        let limit = context.device().limits();
        if limit.max_storage_buffers_per_shader_stage < 8 {
            return Err(error("GPU EEQ2019 requires eight storage buffer bindings"));
        }
        let matrix_bytes = (n as u64)
            .checked_mul(n as u64)
            .and_then(|x| x.checked_mul(4))
            .ok_or_else(|| error("GPU EEQ matrix size overflow"))?;
        if matrix_bytes
            > u64::from(limit.max_storage_buffer_binding_size).min(limit.max_buffer_size)
        {
            return Err(error("GPU EEQ2019 matrix exceeds device limit"));
        }
        let max_group = limit.max_compute_workgroups_per_dimension;
        let dispatch_atom = geometry::dispatch((n as u64).div_ceil(64), max_group)?;
        let dispatch_matrix =
            geometry::dispatch(((n as u64) * (n as u64)).div_ceil(64), max_group)?;
        let origin = structure.positions[0].coords.cast::<f32>();
        let mut coordinates = Vec::with_capacity(n);
        let mut properties = Vec::with_capacity(n);
        for (p, e) in structure.positions.iter().zip(&structure.elements) {
            let z = e.atomic_number();
            if z == 0 || z > 103 {
                return Err(error("unsupported GPU EEQ2019 atomic number"));
            }
            let xyz = p.coords.cast::<f32>() - origin;
            if xyz.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
                return Err(error("GPU EEQ coordinates exceed f32 domain"));
            }
            let cov = (4.0 / 3.0) * mctc::data::covalent_radius_full(z as usize) as f32;
            coordinates.push([xyz[0], xyz[1], xyz[2], cov]);
            let prop = [
                get_eeq_chi(z),
                get_eeq_eta(z),
                get_eeq_kcnchi(z),
                get_eeq_rad(z),
            ];
            if prop.iter().any(|x| !x.is_finite()) || prop[3] <= 0.0 {
                return Err(error("invalid EEQ species data"));
            }
            properties.push(prop.map(|x| x as f32));
        }
        let device = context.device();
        let flags = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let init = |label, values: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: values,
                usage,
            })
        };
        let make = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: flags,
                mapped_at_creation: false,
            })
        };
        let config = init(
            "GPU EEQ configuration",
            bytemuck::bytes_of(&Config {
                dims: [n as u32, 0, 96, dispatch_atom[0]],
                values: [structure.total_charge as f32, 1.0e-6, 0.0, 0.0],
            }),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let positions = init(
            "GPU EEQ positions and covalent radii",
            bytemuck::cast_slice(&coordinates),
            flags,
        );
        let properties = init(
            "GPU EEQ atomic parameters",
            bytemuck::cast_slice(&properties),
            wgpu::BufferUsages::STORAGE,
        );
        let matrix = make("GPU EEQ Coulomb matrix", matrix_bytes);
        let vectors = make("GPU EEQ projected Krylov vectors", n as u64 * 16);
        let aux = make("GPU EEQ descriptors and RHS", n as u64 * 16);
        let control = make("GPU EEQ convergence state", 16);
        let indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU EEQ dynamic matvec dispatch arguments"),
            size: 16,
            usage: flags | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let charges = make("GPU EEQ live charges", n as u64 * 4);
        let response = make("GPU EEQ potentials / adjoint responses", n as u64 * 64);
        let staging = (!linked).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU EEQ retained readback"),
                size: n as u64 * 64 + 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        // Queue writes precede every dispatch in a submission. Change modes
        // with ordered commands so both solves can share one submission.
        let adjoint_mode = linked.then(|| {
            init(
                "EEQ adjoint mode",
                bytemuck::bytes_of(&1_u32),
                wgpu::BufferUsages::COPY_SRC,
            )
        });
        let kernels = context
            .eeq_kernels
            .get_or_init(|| Arc::new(Kernels::new(&context)))
            .clone();
        let buffers = [
            &config,
            &positions,
            &properties,
            &matrix,
            &vectors,
            &aux,
            &control,
            &charges,
            &response,
        ];
        let entries = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GPU EEQ bindings"),
            layout: &kernels.layout,
            entries: &entries,
        });
        let step_entries = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: if i == 8 { &indirect } else { *b }.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let step_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GPU EEQ indirect writer bindings"),
            layout: &kernels.layout,
            entries: &step_entries,
        });
        let atomic_numbers = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .collect();
        Ok(Self {
            context,
            kernels,
            n,
            atomic_numbers,
            total_charge: structure.total_charge,
            config,
            positions,
            properties,
            matrix,
            vectors,
            aux,
            control,
            indirect,
            charges,
            response,
            staging,
            adjoint_mode,
            bind,
            step_bind,
            bridge_bind: None,
            dispatch_atom,
            dispatch_matrix,
            charge_values: Vec::new(),
        })
    }
    fn record(&self, encoder: &mut wgpu::CommandEncoder, mode: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GPU EEQ full Krylov solve"),
            timestamp_writes: None,
        });
        macro_rules! dispatch {
            ($stage:expr, $grid:expr) => {{
                let [x, y, z] = $grid;
                pass.set_pipeline(&self.kernels.pipelines[$stage]);
                pass.set_bind_group(0, &self.bind, &[]);
                pass.dispatch_workgroups(x, y, z);
            }};
        }
        if mode == 0 {
            dispatch!(0, self.dispatch_atom);
            dispatch!(1, self.dispatch_matrix);
        }
        if self.n <= 128 {
            dispatch!(8, [1, 1, 1]);
        } else {
            dispatch!(2, self.dispatch_atom);
            dispatch!(3, [1, 1, 1]);
            if self.dispatch_atom[1] == 1 && self.dispatch_atom[2] == 1 {
                pass.set_pipeline(&self.kernels.pipelines[9]);
                pass.set_bind_group(0, &self.step_bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            for _ in 0..96 {
                if self.dispatch_atom[1] == 1 && self.dispatch_atom[2] == 1 {
                    pass.set_pipeline(&self.kernels.pipelines[4]);
                    pass.set_bind_group(0, &self.bind, &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect, 0);
                    pass.set_pipeline(&self.kernels.pipelines[5]);
                    pass.set_bind_group(0, &self.step_bind, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                } else {
                    dispatch!(4, self.dispatch_atom);
                    dispatch!(5, [1, 1, 1]);
                }
            }
            dispatch!(6, [1, 1, 1]);
        }
        if mode == 1 {
            dispatch!(7, self.dispatch_atom);
        }
    }
    /// Bind the D4 terminal high/low records for an entirely GPU-side adjoint RHS.
    /// Once linked, every subsequent evaluation can import dE/dq without host copies.
    pub(super) fn link_d4_result(&mut self, d4_result: &wgpu::Buffer) -> GpuResult<()> {
        let expected = (2_u64 + 2 * self.n as u64) * 128;
        if d4_result.size() < expected || !d4_result.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(error(
                "EEQ/D4 device result buffer extent or usage mismatch",
            ));
        }
        let buffers = [
            &self.config,
            &self.positions,
            &self.properties,
            &self.response,
            &self.vectors,
            &self.aux,
            &self.control,
            &self.charges,
            d4_result,
        ];
        let entries = buffers
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        self.bridge_bind = Some(self.context.device().create_bind_group(
            &wgpu::BindGroupDescriptor {
                label: Some("D4 terminal charge potential to EEQ adjoint"),
                layout: &self.kernels.layout,
                entries: &entries,
            },
        ));
        Ok(())
    }

    pub(super) fn encode_d4_charges(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        offset: u64,
    ) {
        encoder.clear_buffer(&self.config, 4, Some(4));
        self.record(encoder, 0);
        // The adjoint reuses control. Preserve the charge certificate first.
        encoder.copy_buffer_to_buffer(&self.control, 0, staging, offset, 16);
        encoder.copy_buffer_to_buffer(&self.charges, 0, staging, offset + 16, self.charges.size());
    }

    /// Import the charge potential and solve the adjoint in the same submission.
    pub(super) fn encode_d4_adjoint(&self, encoder: &mut wgpu::CommandEncoder) -> GpuResult<()> {
        let bridge = self
            .bridge_bind
            .as_ref()
            .ok_or_else(|| error("EEQ/D4 bridge not linked"))?;
        let mode = self
            .adjoint_mode
            .as_ref()
            .ok_or_else(|| error("missing EEQ adjoint mode"))?;
        encoder.copy_buffer_to_buffer(mode, 0, &self.config, 4, 4);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("D4 charge potential device-to-device import"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernels.pipelines[10]);
            pass.set_bind_group(0, bridge, &[]);
            let [x, y, z] = self.dispatch_atom;
            pass.dispatch_workgroups(x, y, z);
        }
        self.record(encoder, 1);
        Ok(())
    }

    /// Record both EEQ terminal output and convergence certificate directly
    /// into D4's retained staging tail, without another staging allocation.
    pub(super) fn encode_response_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
    ) -> GpuResult<()> {
        let offset = offset + 16 + self.charges.size();
        let bytes = self.n as u64 * 64;
        if !destination.usage().contains(wgpu::BufferUsages::COPY_DST)
            || offset
                .checked_add(bytes + 16)
                .is_none_or(|end| end > destination.size())
        {
            return Err(error("combined EEQ terminal buffer capacity mismatch"));
        }
        encoder.copy_buffer_to_buffer(&self.response, 0, destination, offset, bytes);
        encoder.copy_buffer_to_buffer(&self.control, 0, destination, offset + bytes, 16);
        Ok(())
    }

    pub(super) fn decode_combined_response(
        &mut self,
        values: &[f32],
        result: &mut super::GpuD4Result,
        stress: bool,
    ) -> GpuResult<()> {
        if values.len() != self.n * 17 + 8 {
            return Err(error("invalid combined GPU EEQ response extent"));
        }
        let (charge, response) = values.split_at(4 + self.n);
        Self::validate_control(&charge[..4])?;
        Self::validate_control(&response[16 * self.n..])?;
        Self::add_response(
            &response[..16 * self.n],
            &mut result.gradient,
            &mut result.sigma,
            stress,
        )?;
        self.cache_charges(&charge[4..])
    }

    fn validate_control(state: &[f32]) -> GpuResult<()> {
        if state[1] != 1.0 || state[3] != 0.0 || !state.iter().all(|x| x.is_finite()) {
            return Err(error(format!(
                "GPU EEQ projected CG failed: residual_sq={}, status={}, iterations={}, error={}",
                state[0], state[1], state[2], state[3]
            )));
        }
        Ok(())
    }

    fn submit_read(&self, mode: u32) -> GpuResult<Vec<f32>> {
        let device = self.context.device();
        let queue = self.context.queue();
        let config = Config {
            dims: [self.n as u32, mode, 96, self.dispatch_atom[0]],
            values: [self.total_charge as f32, 1.0e-6, 0.0, 0.0],
        };
        queue.write_buffer(&self.config, 0, bytemuck::bytes_of(&config));
        let mut encoder = device.create_command_encoder(&Default::default());
        self.record(&mut encoder, mode);
        let bytes = if mode == 0 {
            self.n as u64 * 4
        } else {
            self.n as u64 * 64
        };
        let staging = self
            .staging
            .as_ref()
            .ok_or_else(|| error("D4 owns EEQ staging"))?;
        let control_offset = bytes;
        encoder.copy_buffer_to_buffer(
            if mode == 0 {
                &self.charges
            } else {
                &self.response
            },
            0,
            staging,
            0,
            bytes,
        );
        encoder.copy_buffer_to_buffer(&self.control, 0, staging, control_offset, 16);
        let submission = queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..bytes + 16, move |result| {
            let _ = send.send(result);
        });
        let result = (|| {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(8)),
                })
                .map_err(error)?;
            receive
                .recv_timeout(Duration::from_secs(8))
                .map_err(error)?
                .map_err(error)?;
            let view = staging.get_mapped_range(0..bytes + 16).map_err(error)?;
            let (values, control) =
                bytemuck::cast_slice::<u8, f32>(&view).split_at(bytes as usize / 4);
            Self::validate_control(control)?;
            Ok(values.to_vec())
        })();
        staging.unmap();
        result
    }

    /// Solve q with the atomic sum constraint. No host-side Coulomb matrix is built.
    pub fn solve_charges(&mut self) -> GpuResult<&[f64]> {
        if !self.total_charge.is_finite() || self.total_charge.abs() > 128.0 {
            return Err(error("EEQ total charge exceeds GPU domain"));
        }
        let values = self.submit_read(0)?;
        self.cache_charges(&values)?;
        Ok(&self.charge_values)
    }

    fn cache_charges(&mut self, values: &[f32]) -> GpuResult<()> {
        let charge = self.total_charge as f32;
        let mut sum = 0_f32;
        let mut compensation = 0_f32;
        for &q in values {
            let y = q - compensation;
            let next = sum + y;
            compensation = (next - sum) - y;
            sum = next;
        }
        let residual = (sum - charge).abs();
        if !residual.is_finite() || residual > 1.0e-5 * (1.0 + charge.abs()) {
            return Err(error(format!(
                "GPU EEQ total charge constraint residual {residual}"
            )));
        }
        self.charge_values.clear();
        self.charge_values
            .extend(values.iter().copied().map(f64::from));
        Ok(())
    }
    /// Solve the projected adjoint for dE/dq, then evaluate dE/dR and strain on GPU.
    pub fn contract_response(
        &mut self,
        potential: &[f64],
    ) -> GpuResult<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
        if self.staging.is_none() {
            return Err(error(
                "EEQ D4-owned mode returns responses through D4 terminal staging",
            ));
        }
        if potential.len() != self.n || potential.iter().any(|x| !x.is_finite() || x.abs() > 1e10) {
            return Err(error("invalid GPU EEQ charge potential"));
        }
        let mut upload = vec![[0.0_f32; 4]; 4 * self.n];
        for (i, &x) in potential.iter().enumerate() {
            upload[4 * i][0] = x as f32;
        }
        self.context
            .queue()
            .write_buffer(&self.response, 0, bytemuck::cast_slice(&upload));
        let values = self.submit_read(1)?;
        let mut gradients = vec![[0.0; 3]; self.n];
        let mut virial = [[0.0; 3]; 3];
        Self::add_response(&values, &mut gradients, &mut virial, true)?;
        Ok((gradients, virial))
    }

    // The explicit molecular solver exports one response record per atom.
    // Sum its nine strain entries with compensated f32 additions at readback.
    fn add_response(
        values: &[f32],
        gradients: &mut [[f64; 3]],
        virial: &mut [[f64; 3]; 3],
        stress: bool,
    ) -> GpuResult<()> {
        let mut sum = virial.map(|row| row.map(|x| x as f32));
        let mut correction = [[0_f32; 3]; 3];
        for (g, record) in gradients.iter_mut().zip(values.chunks_exact(16)) {
            for axis in 0..3 {
                g[axis] = f64::from(g[axis] as f32 + record[axis]);
                if stress {
                    for col in 0..3 {
                        let y = record[4 + 4 * axis + col] - correction[axis][col];
                        let next = sum[axis][col] + y;
                        correction[axis][col] = (next - sum[axis][col]) - y;
                        sum[axis][col] = next;
                    }
                }
            }
        }
        *virial = if stress {
            sum.map(|row| row.map(f64::from))
        } else {
            [[0.; 3]; 3]
        };
        if gradients
            .iter()
            .flatten()
            .chain(virial.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(error("GPU EEQ response produced nonfinite values"));
        }
        Ok(())
    }
    /// Update positions and total charge with unchanged elements, reusing all GPU storage.
    /// The charge solve must be called again after this update.
    pub fn update_geometry(&mut self, structure: &Structure) -> GpuResult<()> {
        if structure.periodic != PeriodicBoundary::None
            || structure.natoms != self.n
            || structure.positions.len() != self.n
            || structure
                .elements
                .iter()
                .map(|e| e.atomic_number())
                .ne(self.atomic_numbers.iter().copied())
            || !structure.total_charge.is_finite()
            || structure.total_charge.abs() > 128.0
        {
            return Err(error(
                "GPU EEQ geometry, topology or total charge is invalid",
            ));
        }
        let mut positions = Vec::with_capacity(self.n);
        for ([x, y, z, _], &number) in
            super::pass::centered_positions(structure).zip(&self.atomic_numbers)
        {
            if [x, y, z].iter().any(|v| !v.is_finite() || v.abs() > 4096.0) {
                return Err(error("GPU EEQ updated positions exceed coordinate domain"));
            }
            let radius = (4. / 3.) * mctc::data::covalent_radius_full(number as usize) as f32;
            positions.push([x, y, z, radius]);
        }
        let queue = self.context.queue();
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&positions));
        if self.total_charge != structure.total_charge {
            queue.write_buffer(
                &self.config,
                16,
                bytemuck::bytes_of(&(structure.total_charge as f32)),
            );
        }
        self.total_charge = structure.total_charge;
        self.charge_values.clear();
        Ok(())
    }
    /// GPU-resident output buffer with f32 charges for downstream dispersion work.
    pub fn charge_buffer(&self) -> &wgpu::Buffer {
        &self.charges
    }
    /// GPU-resident centered position buffer; w stores a covalent radius.
    pub fn position_buffer(&self) -> &wgpu::Buffer {
        &self.positions
    }
    /// Solution q materialized at the most recent successful charge solve.
    pub fn charges(&self) -> &[f64] {
        &self.charge_values
    }
    /// Retained matrix, buffers and staging bytes, excluding shared pipelines.
    pub fn allocated_bytes(&self) -> u64 {
        [
            &self.config,
            &self.positions,
            &self.properties,
            &self.matrix,
            &self.vectors,
            &self.aux,
            &self.control,
            &self.indirect,
            &self.charges,
            &self.response,
        ]
        .into_iter()
        .chain(self.staging.iter())
        .chain(self.adjoint_mode.iter())
        .map(|b| b.size())
        .sum()
    }
}
