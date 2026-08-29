use super::{wgsl_kernels, ConditionedMetricF32, PairGeometryF32, WgslKernelSource};
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::mem::size_of;
use wgpu::util::DeviceExt;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GeometryBasisParamsGpu {
    pair_count: u32,
    atom_count: u32,
    primitive_count: u32,
    reserved0: u32,
    distance_floor: f32,
    reserved1: f32,
    reserved2: f32,
    reserved3: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MatrixParamsGpu {
    n: u32,
    m: u32,
    inner: u32,
    cols: u32,
    diagonal_floor: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OptimizerParamsGpu {
    n: u32,
    m: u32,
    block_count: u32,
    element_count: u32,
    level_shift: f32,
    pivot_floor: f32,
    applied_step: f32,
    diagonal_floor: f32,
}

/// Native `wgpu` device used to execute the registered generated/direct WGSL kernels.
pub(crate) struct WebGpuContext {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
}

impl WebGpuContext {
    /// Request a high-performance WebGPU adapter and a device using portable limits.
    pub(crate) async fn request() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|error| Error::External(format!("request WebGPU adapter: {error}")))?;
        let adapter_info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("tb native-f32 WebGPU device"),
                ..Default::default()
            })
            .await
            .map_err(|error| Error::External(format!("request WebGPU device: {error}")))?;
        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            adapter_info,
        })
    }

    /// Request a native WebGPU context synchronously.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn request_blocking() -> Result<Self> {
        pollster::block_on(Self::request())
    }

    pub(crate) fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    pub(crate) fn limits(&self) -> wgpu::Limits {
        self.adapter.limits()
    }

    /// Compile every registered WGSL entry through the selected WebGPU backend.
    pub(crate) async fn validate_all_pipelines(&self) -> Result<()> {
        for kernel in wgsl_kernels() {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _pipeline = self.create_pipeline(kernel);
            if let Some(error) = scope.pop().await {
                return Err(Error::External(format!(
                    "WebGPU pipeline validation failed for {}/{}: {error}",
                    kernel.source_name, kernel.entry_point
                )));
            }
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn validate_all_pipelines_blocking(&self) -> Result<()> {
        pollster::block_on(self.validate_all_pipelines())
    }

    fn create_pipeline(&self, kernel: WgslKernelSource) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kernel.source_name),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(kernel.source)),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.entry_point),
                layout: None,
                module: &module,
                entry_point: Some(kernel.entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    fn create_uniform<T: Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(value),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn create_storage<T: Pod>(&self, label: &str, values: &[T]) -> Result<wgpu::Buffer> {
        if values.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU storage buffer {label} cannot be empty"
            )));
        }
        Ok(self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            }))
    }

    fn create_output<T: Pod>(&self, label: &str, len: usize) -> Result<wgpu::Buffer> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            Error::InvalidInput(format!("WebGPU output buffer {label} size overflows usize"))
        })?;
        if bytes == 0 {
            return Err(Error::InvalidInput(format!(
                "WebGPU output buffer {label} cannot be empty"
            )));
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn dispatch(
        &self,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
    ) -> wgpu::SubmissionIndex {
        let pipeline = self.create_pipeline(kernel);
        let layout = pipeline.get_bind_group_layout(0);
        let entries = bindings
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.entry_point),
            layout: &layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(kernel.entry_point),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(kernel.entry_point),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
        }
        self.queue.submit(Some(encoder.finish()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback<T: Pod>(&self, source: &wgpu::Buffer, len: usize, label: &str) -> Result<Vec<T>> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            Error::InvalidInput(format!("WebGPU readback {label} size overflows usize"))
        })?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes as u64);
        let submission = self.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = mpsc::sync_channel(1);
        staging.map_async(wgpu::MapMode::Read, 0..bytes as u64, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|error| Error::External(format!("poll WebGPU readback {label}: {error}")))?;
        receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|error| Error::External(format!("wait for WebGPU readback {label}: {error}")))?
            .map_err(|error| Error::External(format!("map WebGPU readback {label}: {error}")))?;

        let view = staging
            .get_mapped_range(0..bytes as u64)
            .map_err(|error| Error::External(format!("view WebGPU readback {label}: {error}")))?;
        let output = bytemuck::try_cast_slice::<u8, T>(&view)
            .map_err(|error| Error::External(format!("cast WebGPU readback {label}: {error}")))?
            .to_vec();
        drop(view);
        staging.unmap();
        Ok(output)
    }

    /// Execute directed pair geometry on WebGPU and return packed f32 results.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn pair_geometry_f32(
        &self,
        positions: &[[f32; 3]],
        pairs: &[[u32; 2]],
        distance_floor: f32,
    ) -> Result<Vec<PairGeometryF32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        if positions.is_empty()
            || !distance_floor.is_finite()
            || distance_floor <= 0.0
            || !positions.iter().flatten().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU pair geometry requires finite positions and a positive distance floor"
                    .to_string(),
            ));
        }
        for (pair_index, pair) in pairs.iter().enumerate() {
            if pair[0] as usize >= positions.len() || pair[1] as usize >= positions.len() {
                return Err(Error::InvalidInput(format!(
                    "WebGPU pair {pair_index} indexes {:?} exceed {} positions",
                    pair,
                    positions.len()
                )));
            }
        }

        let params = GeometryBasisParamsGpu {
            pair_count: to_u32(pairs.len(), "pair count")?,
            atom_count: to_u32(positions.len(), "atom count")?,
            primitive_count: 0,
            reserved0: 0,
            distance_floor,
            reserved1: 0.0,
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let packed_positions = positions
            .iter()
            .map(|position| [position[0], position[1], position[2], 0.0])
            .collect::<Vec<_>>();
        let params_buffer = self.create_uniform("pair geometry params", &params);
        let positions_buffer = self.create_storage("pair positions", &packed_positions)?;
        let pairs_buffer = self.create_storage("pair indices", pairs)?;
        let delta_buffer = self.create_output::<[f32; 4]>("pair delta-distance", pairs.len())?;
        let direction_buffer =
            self.create_output::<[f32; 4]>("pair direction-inverse", pairs.len())?;
        let kernel = find_kernel("pair_geometry_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (1, &positions_buffer),
                (2, &pairs_buffer),
                (11, &delta_buffer),
                (12, &direction_buffer),
            ],
            [div_ceil(params.pair_count, 64), 1, 1],
        );
        let delta = self.readback::<[f32; 4]>(&delta_buffer, pairs.len(), "pair delta-distance")?;
        let direction =
            self.readback::<[f32; 4]>(&direction_buffer, pairs.len(), "pair direction-inverse")?;
        Ok(delta
            .into_iter()
            .zip(direction)
            .map(|(delta, direction)| PairGeometryF32 {
                displacement: [delta[0], delta[1], delta[2]],
                distance: delta[3],
                inverse_distance: direction[3],
                direction: [direction[0], direction[1], direction[2]],
            })
            .collect())
    }

    /// Evaluate the q-vSZP effective-charge descriptor for every atom on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn qvszp_effective_charges_f32(
        &self,
        charges: &[f32],
        eeqbc_charges: &[f32],
        coordination_numbers: &[f32],
        parameters: &[[f32; 4]],
    ) -> Result<Vec<f32>> {
        let atom_count = charges.len();
        if atom_count == 0
            || eeqbc_charges.len() != atom_count
            || coordination_numbers.len() != atom_count
            || parameters.len() != atom_count
            || !charges
                .iter()
                .chain(eeqbc_charges)
                .chain(coordination_numbers)
                .all(|value| value.is_finite())
            || coordination_numbers.iter().any(|&value| value < 0.0)
            || !parameters.iter().flatten().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU q-vSZP descriptors require equal nonempty finite atom arrays and non-negative CN"
                    .to_string(),
            ));
        }
        let params = GeometryBasisParamsGpu {
            pair_count: 0,
            atom_count: to_u32(atom_count, "atom count")?,
            primitive_count: 0,
            reserved0: 0,
            distance_floor: 1.0,
            reserved1: 0.0,
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let params_buffer = self.create_uniform("q-vSZP params", &params);
        let charge_buffer = self.create_storage("q-vSZP charges", charges)?;
        let eeqbc_buffer = self.create_storage("q-vSZP EEQBC charges", eeqbc_charges)?;
        let cn_buffer = self.create_storage("q-vSZP CN", coordination_numbers)?;
        let parameter_buffer = self.create_storage("q-vSZP coefficients", parameters)?;
        let output = self.create_output::<f32>("q-vSZP effective charge", atom_count)?;
        let kernel = find_kernel("qvszp_effective_charge_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (3, &charge_buffer),
                (4, &cn_buffer),
                (5, &parameter_buffer),
                (10, &eeqbc_buffer),
                (13, &output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        self.readback(&output, atom_count, "q-vSZP effective charge")
    }

    /// Evaluate environment-dependent q-vSZP contraction coefficients on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn qvszp_contractions_f32(
        &self,
        base: &[f32],
        response: &[f32],
        primitive_atoms: &[u32],
        atom_effective_charges: &[f32],
    ) -> Result<Vec<f32>> {
        let primitive_count = base.len();
        if primitive_count == 0
            || response.len() != primitive_count
            || primitive_atoms.len() != primitive_count
            || atom_effective_charges.is_empty()
            || !base
                .iter()
                .chain(response)
                .chain(atom_effective_charges)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU q-vSZP contraction arrays have incompatible shape or non-finite data"
                    .to_string(),
            ));
        }
        for (primitive, &atom) in primitive_atoms.iter().enumerate() {
            if atom as usize >= atom_effective_charges.len() {
                return Err(Error::InvalidInput(format!(
                    "WebGPU q-vSZP primitive {primitive} atom {atom} exceeds {} atoms",
                    atom_effective_charges.len()
                )));
            }
        }
        let params = GeometryBasisParamsGpu {
            pair_count: 0,
            atom_count: to_u32(atom_effective_charges.len(), "atom count")?,
            primitive_count: to_u32(primitive_count, "primitive count")?,
            reserved0: 0,
            distance_floor: 1.0,
            reserved1: 0.0,
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let params_buffer = self.create_uniform("q-vSZP contraction params", &params);
        let base_buffer = self.create_storage("q-vSZP contraction base", base)?;
        let response_buffer = self.create_storage("q-vSZP contraction response", response)?;
        let atoms_buffer = self.create_storage("q-vSZP primitive atoms", primitive_atoms)?;
        let effective_buffer =
            self.create_storage("q-vSZP atom effective charges", atom_effective_charges)?;
        let output = self.create_output::<f32>("q-vSZP contraction output", primitive_count)?;
        let kernel = find_kernel("qvszp_contraction_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (6, &base_buffer),
                (7, &response_buffer),
                (8, &atoms_buffer),
                (9, &effective_buffer),
                (14, &output),
            ],
            [div_ceil(params.primitive_count, 64), 1, 1],
        );
        self.readback(&output, primitive_count, "q-vSZP contraction output")
    }

    /// Symmetrize and diagonally equilibrate an AO metric on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn condition_metric_f32(
        &self,
        overlap: &[f32],
        n: usize,
        diagonal_floor: f32,
    ) -> Result<ConditionedMetricF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU metric shape overflows usize".to_string())
        })?;
        if n == 0
            || overlap.len() != square
            || !overlap.iter().all(|value| value.is_finite())
            || !diagonal_floor.is_finite()
            || diagonal_floor <= 0.0
        {
            return Err(Error::InvalidInput(
                "WebGPU metric requires a nonempty finite square matrix and positive floor"
                    .to_string(),
            ));
        }
        for row in 0..n {
            if overlap[row * n + row] <= 0.0 {
                return Err(Error::Numerical(format!(
                    "WebGPU overlap diagonal {row} must be positive"
                )));
            }
        }
        let params = MatrixParamsGpu {
            n: to_u32(n, "metric dimension")?,
            m: 0,
            inner: 0,
            cols: 0,
            diagonal_floor,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("metric params", &params);
        let overlap_buffer = self.create_storage("metric overlap", overlap)?;
        let scale_buffer = self.create_output::<f32>("metric scale", n)?;
        let matrix_buffer = self.create_output::<f32>("conditioned metric", square)?;
        let scale_kernel = find_kernel("metric_scale_main")?;
        self.dispatch(
            scale_kernel,
            &[
                (0, &params_buffer),
                (1, &overlap_buffer),
                (6, &scale_buffer),
            ],
            [div_ceil(params.n, 64), 1, 1],
        );
        let condition_kernel = find_kernel("condition_metric_main")?;
        self.dispatch(
            condition_kernel,
            &[
                (0, &params_buffer),
                (1, &overlap_buffer),
                (5, &scale_buffer),
                (7, &matrix_buffer),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        Ok(ConditionedMetricF32 {
            matrix: self.readback(&matrix_buffer, square, "conditioned metric")?,
            scale: self.readback(&scale_buffer, n, "metric scale")?,
            diagonal_floor,
        })
    }

    /// Construct `P = Q diag(f) Qᵀ` on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn density_from_subspace_f32(
        &self,
        q: &[f32],
        occupations: &[f32],
        n: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        let q_len = n
            .checked_mul(m)
            .ok_or_else(|| Error::InvalidInput("WebGPU Q shape overflows usize".to_string()))?;
        let density_len = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU density shape overflows usize".to_string())
        })?;
        if n == 0
            || m == 0
            || q.len() != q_len
            || occupations.len() != m
            || !q.iter().chain(occupations).all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU density requires finite nonempty Q and occupation arrays with matching shape"
                    .to_string(),
            ));
        }
        let params = MatrixParamsGpu {
            n: to_u32(n, "density AO dimension")?,
            m: to_u32(m, "density subspace dimension")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("density params", &params);
        let q_buffer = self.create_storage("density Q", q)?;
        let occupation_buffer = self.create_storage("density occupations", occupations)?;
        let output = self.create_output::<f32>("density output", density_len)?;
        let kernel = find_kernel("density_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (1, &q_buffer),
                (4, &occupation_buffer),
                (10, &output),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        self.readback(&output, density_len, "density output")
    }

    /// Construct the analytical-gradient energy-weighted density
    /// `W = Q diag(f_i * epsilon_i) Qᵀ` on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn energy_weighted_density_from_subspace_f32(
        &self,
        q: &[f32],
        occupations: &[f32],
        orbital_energies: &[f32],
        n: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        let q_len = n.checked_mul(m).ok_or_else(|| {
            Error::InvalidInput("WebGPU energy-weighted Q shape overflows usize".to_string())
        })?;
        let output_len = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU energy-weighted density shape overflows usize".to_string())
        })?;
        if n == 0
            || m == 0
            || q.len() != q_len
            || occupations.len() != m
            || orbital_energies.len() != m
            || !q
                .iter()
                .chain(occupations)
                .chain(orbital_energies)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU energy-weighted density requires finite nonempty Q, occupation, and orbital-energy arrays with matching shape"
                    .to_string(),
            ));
        }
        let params = MatrixParamsGpu {
            n: to_u32(n, "energy-weighted density AO dimension")?,
            m: to_u32(m, "energy-weighted density subspace dimension")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("energy-weighted density params", &params);
        let q_buffer = self.create_storage("energy-weighted density Q", q)?;
        let energy_buffer =
            self.create_storage("energy-weighted density orbital energies", orbital_energies)?;
        let occupation_buffer =
            self.create_storage("energy-weighted density occupations", occupations)?;
        let output = self.create_output::<f32>("energy-weighted density output", output_len)?;
        let kernel = find_kernel("energy_weighted_density_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (1, &q_buffer),
                (2, &energy_buffer),
                (4, &occupation_buffer),
                (10, &output),
            ],
            [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
        );
        self.readback(&output, output_len, "energy-weighted density output")
    }

    /// Form `Q + αD` on WebGPU after the host trust-region controller selects `α`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn apply_trust_step_f32(
        &self,
        q: &[f32],
        direction: &[f32],
        n: usize,
        m: usize,
        applied_step: f32,
    ) -> Result<Vec<f32>> {
        let len = n.checked_mul(m).ok_or_else(|| {
            Error::InvalidInput("WebGPU trust-step shape overflows usize".to_string())
        })?;
        if len == 0
            || q.len() != len
            || direction.len() != len
            || !applied_step.is_finite()
            || !q.iter().chain(direction).all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU trust step requires finite matching nonempty Q and direction arrays"
                    .to_string(),
            ));
        }
        let params = OptimizerParamsGpu {
            n: to_u32(n, "trust-step AO dimension")?,
            m: to_u32(m, "trust-step subspace dimension")?,
            block_count: 0,
            element_count: 0,
            level_shift: 0.0,
            pivot_floor: 0.0,
            applied_step,
            diagonal_floor: 0.0,
        };
        let params_buffer = self.create_uniform("trust-step params", &params);
        let q_buffer = self.create_storage("trust-step Q", q)?;
        let direction_buffer = self.create_storage("trust-step direction", direction)?;
        let output = self.create_output::<f32>("trust-step output", len)?;
        let kernel = find_kernel("trust_region_trial_main")?;
        self.dispatch(
            kernel,
            &[
                (0, &params_buffer),
                (6, &q_buffer),
                (7, &direction_buffer),
                (15, &output),
            ],
            [div_ceil(to_u32(len, "trust-step element count")?, 64), 1, 1],
        );
        self.readback(&output, len, "trust-step output")
    }
}

mod electronic;
mod gxtb_acp;
mod gxtb_acp_pipeline;
mod gxtb_charge;
mod gxtb_diatomic;
mod gxtb_eht;
mod gxtb_h0;
mod gxtb_h0_pipeline;
mod gxtb_h1;
mod gxtb_h1_field;
mod gxtb_multipole;
mod gxtb_one_electron;
mod gxtb_pair;
mod gxtb_prepared;
mod gxtb_qvszp;
mod gxtb_scf;
mod gxtb_theory;
mod linalg;
mod optimizer;

fn find_kernel(entry_point: &str) -> Result<WgslKernelSource> {
    wgsl_kernels()
        .find(|kernel| kernel.entry_point == entry_point)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "WebGPU kernel manifest does not contain {entry_point}"
            ))
        })
}

fn to_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidInput(format!("WebGPU {label} exceeds u32")))
}

#[inline]
fn div_ceil(value: u32, divisor: u32) -> u32 {
    value.div_ceil(divisor)
}
