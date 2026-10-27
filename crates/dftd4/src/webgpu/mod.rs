//! Independent molecular/periodic GPU D4, D4S, and revD4.
//!
//! [`GpuD4::encode`] records CN, reference interpolation, C6, pair/ATM,
//! CN-chain, and terminal reduction stages. Geometry-dependent numerical work
//! stays on the device. CPU preparation packs model tables and a cell image stencil.
//! All coordinates are Bohr, energies Hartree, and gradients Hartree/Bohr.
//!
//! Cartesian/strain derivatives hold the supplied charges fixed. The result
//! also returns `dE/dq` for a caller-owned EEQ or electronic response chain.
//! The independent constructor accepts molecules and Chain/Slab/Bulk cells.
//! Atom counts are bounded by device memory and checked shader/dispatch indices.
//! Native `EeqGpuD4` explicitly combines CPU-f64 EEQ2019 charges and adjoint
//! response with GPU dispersion for molecules and bulk Ewald cells. Its returned
//! gradients/strain include the charge response. There is no TB/SCF dependency.

use crate::shaders;
use std::{fmt, sync::Arc};
#[cfg(not(target_arch = "wasm32"))]
mod eeq;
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
#[derive(Debug)]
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

/// Shared device, queue, and pipelines for any number of D4-family instances.
/// Different instances have independent state; reuse of one instance is queue-ordered.
pub struct GpuD4Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layouts: Vec<wgpu::BindGroupLayout>,
    pipelines: Vec<wgpu::ComputePipeline>,
    adapter: Option<wgpu::AdapterInfo>,
    #[cfg(not(target_arch = "wasm32"))]
    eeq_kernels: std::sync::OnceLock<Arc<eeq_gpu::Kernels>>,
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
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(error)?;
        let mut context = Self::build(device, queue).await?;
        context.adapter = Some(info);
        Ok(Arc::new(context))
    }
    /// Share a caller-owned device and its queue. The caller must use matching handles.
    pub async fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> GpuResult<Arc<Self>> {
        Ok(Arc::new(Self::build(device, queue).await?))
    }
    async fn build(device: wgpu::Device, queue: wgpu::Queue) -> GpuResult<Self> {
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
        let modules = [shaders::STANDALONE, shaders::REFERENCE, shaders::GEOMETRY].map(|source| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("canonical D4 WGSL"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        });
        let pipelines = ENTRIES
            .iter()
            .zip(LAYOUTS)
            .map(|(&entry, layout)| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layouts[layout]),
                    module: &modules[layout],
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(e) = scope.pop().await {
            return Err(error(e));
        }
        Ok(Self {
            device,
            queue,
            layouts,
            pipelines,
            adapter: None,
            #[cfg(not(target_arch = "wasm32"))]
            eeq_kernels: std::sync::OnceLock::new(),
        })
    }
    /// Device for command encoding and downstream resident consumers.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    /// Queue used for all D4 submissions and input uploads.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// Hardware identity when the context requested its own adapter.
    pub fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter.as_ref()
    }
}
