//! Independent molecular/periodic GPU D4, D4S, and revD4.
//!
//! [`GpuD4::encode`] records CN, reference interpolation, C6, pair/ATM,
//! CN-chain, and terminal reduction stages. Geometry-dependent numerical work
//! stays on the device after input packing. Host inputs use f32 centering,
//! wrapping and lattice stencils. Device coordinates stay on the GPU.
//! All coordinates are Bohr, energies Hartree, and gradients Hartree/Bohr.
//!
//! Cartesian/strain derivatives hold the supplied charges fixed. The result
//! also returns `dE/dq` for a caller-owned EEQ or electronic response chain.
//! The independent constructor accepts molecules and Chain/Slab/Bulk cells.
//! Atom counts are bounded by device memory and checked shader/dispatch indices.
//! Native `EeqGpuD4::new` runs EEQ2019 and the adjoint on the GPU.
//! Neutral chains and slabs use mixed Ewald sums. The gradient and strain
//! derivative include charge response before the terminal reduction.
//! Energy-only evaluation reduces the direct pair and ATM records.
//! A subsequent gradient evaluation reuses those records and the EEQ operator.
//! The explicit CPU reference constructor selects host EEQ at construction.

use crate::webgpu::shader_module;
use std::{fmt, sync::Arc};
#[cfg(not(target_arch = "wasm32"))]
mod eeq;
#[cfg(not(target_arch = "wasm32"))]
mod eeq_bulk;
#[cfg(not(target_arch = "wasm32"))]
mod eeq_gpu;
mod geometry;
mod options;
mod pass;
#[cfg(not(target_arch = "wasm32"))]
pub use eeq::{EeqEvaluationTiming, EeqGpuD4};
#[cfg(not(target_arch = "wasm32"))]
pub use eeq_gpu::GpuEeq2019;
pub use options::{AtmCharges, Damping, Options, Precision};
pub use pass::{GpuD4, GpuD4Result};

/// A device, input-domain, or terminal numerical error. CPU fallback is never selected.
#[derive(Clone, Debug)]
pub struct GpuError(pub String);
impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "D4 WebGPU: {}", self.0)
    }
}
impl std::error::Error for GpuError {}
/// Result of an independent D4 GPU operation.
pub type GpuResult<T> = Result<T, GpuError>;
fn error(e: impl fmt::Display) -> GpuError {
    GpuError(e.to_string())
}

const ENTRIES: [&str; 8] = [
    "d4_coordination_main",
    "gxtb_response_d4_weights_main",
    "gxtb_response_d4_c6_main",
    "gxtb_response_d4_compact_main",
    "d4_molecular_neighbors_main",
    "d4_molecular_main",
    "d4_cn_chain_main",
    "d4_reduce_main",
];
const LAYOUTS: [usize; 8] = [0, 1, 1, 1, 2, 2, 0, 0];

const PERIODIC_ENTRIES: [(&str, usize); 4] = [
    ("d4_periodic_cn_main", 0),
    ("d4_periodic_atm_neighbors_main", 1),
    ("d4_periodic_pair_atm_main", 1),
    ("d4_periodic_cn_chain_main", 0),
];

/// Shared device, queue, and pipelines for any number of D4-family instances.
/// Different instances have independent state; reuse of one instance is queue-ordered.
pub struct GpuD4Context {
    cache: crate::webgpu::driver_cache::Cache,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layouts: Vec<wgpu::BindGroupLayout>,
    pipelines: Vec<wgpu::ComputePipeline>,
    compact_molecular: wgpu::ComputePipeline,
    periodic_layouts: [wgpu::BindGroupLayout; 2],
    periodic_pipelines: [wgpu::ComputePipeline; 4],
    #[cfg(not(target_arch = "wasm32"))]
    energy_only_status: wgpu::Buffer,
    adapter: Option<wgpu::AdapterInfo>,
    #[cfg(not(target_arch = "wasm32"))]
    eeq_kernels: std::sync::OnceLock<GpuResult<Arc<eeq_gpu::Kernels>>>,
    #[cfg(not(target_arch = "wasm32"))]
    bulk_kernels: std::sync::OnceLock<GpuResult<Arc<eeq_bulk::Kernels>>>,
}
impl GpuD4Context {
    /// Request a hardware adapter. A software/CPU adapter is an explicit error.
    pub async fn request() -> GpuResult<Arc<Self>> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(error)?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(error("hardware GPU required"));
        }
        let supported = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            max_buffer_size: supported.max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("independent D4 device"),
                #[cfg(not(target_arch = "wasm32"))]
                required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(error)?;
        Self::selected(device, queue, info).await
    }

    /// Use the same D4 driver cache when the calculator selected the device.
    pub async fn from_selected_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> GpuResult<Arc<Self>> {
        let info = device.adapter_info();
        Self::selected(device, queue, info).await
    }

    async fn selected(
        device: wgpu::Device,
        queue: wgpu::Queue,
        info: wgpu::AdapterInfo,
    ) -> GpuResult<Arc<Self>> {
        #[cfg(not(target_arch = "wasm32"))]
        let cache = crate::webgpu::driver_cache::open(&device, &info, "ctb/d4");
        #[cfg(target_arch = "wasm32")]
        let cache = None;
        let mut context = Self::build(device, queue, cache).await?;
        context.adapter = Some(info);
        Ok(Arc::new(context))
    }
    /// Share a caller-owned device and its queue. The caller must use matching handles.
    pub async fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> GpuResult<Arc<Self>> {
        Ok(Arc::new(Self::build(device, queue, None).await?))
    }
    async fn build(
        device: wgpu::Device,
        queue: wgpu::Queue,
        cache: crate::webgpu::driver_cache::Cache,
    ) -> GpuResult<Self> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 7
            || limits.max_compute_workgroup_size_x < 64
            || limits.max_compute_invocations_per_workgroup < 64
            || limits.max_compute_workgroup_storage_size < 10240
        {
            return Err(error(
                "D4 requires seven storage bindings, 64 lanes, and 10 KiB workgroup storage",
            ));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let definitions: [&[bool]; 3] = [
            &[false, false, true, true, false, false, true, true],
            &[false, true, true, true, true, false, false, false],
            &[false, true, true, false, false, true, true, false],
        ];
        let mut layouts = Vec::with_capacity(3);
        let mut pipeline_layouts = Vec::with_capacity(3);
        for read_only in definitions {
            let entries = read_only
                .iter()
                .enumerate()
                .map(|(binding, &read_only)| wgpu::BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if binding == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage { read_only }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shared D4 buffer ABI"),
                entries: &entries,
            });
            pipeline_layouts.push(
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("shared D4 pipeline ABI"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                }),
            );
            layouts.push(layout);
        }
        let modules = [
            shader_module!(device, "d4_standalone", crate::d4::shaders::STANDALONE),
            shader_module!(device, "d4_reference", crate::d4::shaders::REFERENCE),
            shader_module!(device, "d4_geometry", crate::d4::shaders::GEOMETRY),
        ];
        let pipeline = |entry: &str, layout: usize| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layouts[layout]),
                module: &modules[layout],
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: cache.as_ref().map(|(cache, _)| cache),
            })
        };
        let pipelines = ENTRIES
            .iter()
            .zip(LAYOUTS)
            .map(|(&entry, layout)| pipeline(entry, layout))
            .collect();
        let compact_molecular = pipeline("d4_molecular_compact_main", 2);
        let periodic_defs: [&[(u32, Option<bool>)]; 2] = [
            // P0: CN and CN-chain (1 uniform + 7 storage)
            &[
                (0, None),
                (1, Some(false)),
                (2, Some(true)),
                (3, Some(false)),
                (4, Some(false)),
                (5, Some(false)),
                (6, Some(true)),
                (7, Some(true)),
            ],
            // P1: ATM neighbor builder and Pair+ATM (1 uniform + 7 storage)
            &[
                (0, None),
                (1, Some(false)),
                (2, Some(true)),
                (3, Some(false)),
                (5, Some(false)),
                (8, Some(true)),
                (9, Some(false)),
                (10, Some(false)),
            ],
        ];
        let mut periodic_layout_vec = Vec::with_capacity(2);
        let mut periodic_pipeline_layouts = Vec::with_capacity(2);
        for (index, spec) in periodic_defs.into_iter().enumerate() {
            let entries = spec
                .iter()
                .map(|&(binding, storage_ro)| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: match storage_ro {
                            None => wgpu::BufferBindingType::Uniform,
                            Some(read_only) => wgpu::BufferBindingType::Storage { read_only },
                        },
                        has_dynamic_offset: index == 1 && binding == 0,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("periodic fast D4 buffer ABI"),
                entries: &entries,
            });
            periodic_pipeline_layouts.push(device.create_pipeline_layout(
                &wgpu::PipelineLayoutDescriptor {
                    label: Some("periodic fast D4 pipeline ABI"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                },
            ));
            periodic_layout_vec.push(layout);
        }
        let periodic_module =
            shader_module!(device, "d4_periodic_fast", crate::d4::shaders::PERIODIC_FAST);
        let periodic_pipelines: [wgpu::ComputePipeline; 4] = std::array::from_fn(|idx| {
            let (entry, layout_idx) = PERIODIC_ENTRIES[idx];
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&periodic_pipeline_layouts[layout_idx]),
                module: &periodic_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: cache.as_ref().map(|(cache, _)| cache),
            })
        });
        let [p_layout0, p_layout1] = periodic_layout_vec
            .try_into()
            .expect("two periodic bind group layouts");
        if let Some(e) = scope.pop().await {
            return Err(error(e));
        }
        #[cfg(not(target_arch = "wasm32"))]
        let energy_only_status = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("D4 energy only"),
                contents: bytemuck::bytes_of(&0x40_u32),
                usage: wgpu::BufferUsages::COPY_SRC,
            })
        };
        Ok(Self {
            cache,
            device,
            queue,
            #[cfg(not(target_arch = "wasm32"))]
            energy_only_status,
            layouts,
            pipelines,
            compact_molecular,
            periodic_layouts: [p_layout0, p_layout1],
            periodic_pipelines,
            adapter: None,
            #[cfg(not(target_arch = "wasm32"))]
            eeq_kernels: std::sync::OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            bulk_kernels: std::sync::OnceLock::new(),
        })
    }
    // Installation and both solvers share each validation result. Only the
    // initializing thread opens a scope. Popping it does not wait for GPU work.
    #[cfg(not(target_arch = "wasm32"))]
    fn kernels<'a, K>(
        &self,
        slot: &'a std::sync::OnceLock<GpuResult<Arc<K>>>,
        build: fn(&Self) -> K,
    ) -> GpuResult<&'a Arc<K>> {
        slot.get_or_init(|| {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let kernels = build(self);
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(error(err));
            }
            Ok(Arc::new(kernels))
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    /// Prepare molecular and periodic EEQ on the calculator device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prepare_pipelines(&self) -> GpuResult<usize> {
        let molecular = self.kernels(&self.eeq_kernels, eeq_gpu::Kernels::new)?;
        let bulk = self.kernels(&self.bulk_kernels, eeq_bulk::Kernels::new)?;
        crate::webgpu::driver_cache::save::<true>(&self.cache).map_err(error)?;
        // The compact molecular pipeline has its own slot outside both arrays.
        Ok(self.pipelines.len()
            + 1
            + self.periodic_pipelines.len()
            + molecular.pipelines.len()
            + bulk.pipelines.len())
    }

    /// Device for command encoding and downstream resident consumers.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    /// Queue used for all D4 submissions and input uploads.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// Hardware identity for default and explicitly selected devices.
    pub fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter.as_ref()
    }
}
