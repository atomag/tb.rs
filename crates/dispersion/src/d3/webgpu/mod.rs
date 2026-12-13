// SPDX-License-Identifier: LGPL-3.0-or-later
//! Resident molecular and periodic D3 in Slang with f32 arithmetic.
//!
//! [`GpuD3::encode`] records five device stages into the caller's encoder. All
//! geometry-dependent CN, interpolation, C6, pair damping, ATM and analytical derivatives
//! remain on the device. Host preparation only packs static element data and
//! converts input coordinates. No CPU D3 evaluation or fallback is performed.
//!
//! Molecular device state is O(N) apart from a 1-bit ATM adjacency mask
//! (`N * ceil(N/32) * 4` bytes): no pair records are stored. C6 coefficients are
//! formed on the fly from per-(atom, species) reference projections
//! `Y_a^s = W_a^T C6ref(s_a, s)`, so `C6_ab = Y_a^{s_b} . w_b`. ATM triangles are
//! enumerated per owner atom from AND-ed mask rows, so out-of-cutoff `k` are never
//! visited. The ATM kernel uses dimensionless cosines, one `log2`/`exp2` pair and a
//! single division per triangle; every intermediate is bounded in
//! `[1e-35, 1e35]` for distances in `[0.01, 4096]` bohr (SymPy-verified).
//!
//! The result buffer contains vec4<f32> records: [E, E_pair, E_ATM, error], three
//! sigma rows, net gradient, then two records per atom [E_i, pair_i, ATM_i, CN_i]
//! and [gradient.xyz, dE/dCN]. Energies/sigma are Hartree; gradients Hartree/Bohr.
//! The error field must equal zero before a downstream consumer uses results.
//!
//! [`GpuPeriodicD3`] adds GPU image construction and explicit periodic virials
//! for chain, slab and bulk cells. See [`PeriodicGradientConvention`] for the
//! pinned v1.2.1 reference convention versus energy-consistent derivatives.
//!
//! Molecular [`GpuD3`] domain: finite nonperiodic molecules, Z=1..103, distinct atoms at
//! least 0.01 Bohr apart, centered f32 coordinates within +/-4096 Bohr, finite
//! scales of magnitude <=100, scheme-specific radius parameters within their documented
//! f32 domains, base ATM exponent <=100, and cutoffs <=4096 Bohr. Rational presets with
//! negative `a1` remain outside the validated f32 domain. Z damping accepts positive `a1`
//! through 1e9 to cover the tagged v1.6 source oracle. Very high CN causing reference
//! exponents below -700 is an explicit device error. Unsupported inputs never select the CPU implementation.

use crate::d3::{
    reference_data as data, D3Cutoff, D3DampingParameters, D3DampingScheme, D3Parameters,
};
use bytemuck::{Pod, Zeroable};
use mctc::io::{PeriodicBoundary, Structure};
use std::{fmt, sync::Arc};
use wgpu::util::DeviceExt;

/// Slang generates the complete molecular shader from `d3.slang`.
pub const WGSL: &str = include_str!("d3.wgsl");
mod periodic;
pub use periodic::{GpuPeriodicD3, PeriodicGradientConvention, PERIODIC_WGSL};

const ENTRIES: [&str; 5] = [
    "coordination_weights",
    "two_body",
    "bj_atm",
    "cn_gradient",
    "reduce_result",
];

/// A device, input-domain, or readback error. No CPU fallback is attempted.
#[derive(Clone, Debug)]
pub struct GpuError(pub String);
impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "D3 WebGPU: {}", self.0)
    }
}
impl std::error::Error for GpuError {}
/// Result of a WebGPU D3 operation.
pub type GpuResult<T> = std::result::Result<T, GpuError>;
fn error(e: impl fmt::Display) -> GpuError {
    GpuError(e.to_string())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Config {
    dims: [u32; 4],
    scales: [f32; 4],
    damping: [f32; 4],
    cutoffs: [f32; 4],
    flags: [u32; 4],
}

#[derive(Clone, Copy)]
pub(super) struct PackedDamping {
    scales: [f32; 4],
    parameters: [f32; 4],
    scheme: u32,
}

pub(super) fn pack_damping(damping: D3DampingParameters) -> GpuResult<PackedDamping> {
    let damping = damping.validate().map_err(error)?;
    let (s6, s8, s9, alp, first, second, third, fourth, scheme) = match damping {
        D3DampingParameters::Bj(p) | D3DampingParameters::ModifiedBj(p) => {
            if !(0.0..=10.0).contains(&p.a1) || !(0.1..=100.0).contains(&p.a2) {
                return Err(error(
                    "rational D3 parameters exceed the documented f32 numerical domain",
                ));
            }
            (p.s6, p.s8, p.s9, p.alp, p.a1, p.a2, 0.0, 0.0, 0u32)
        }
        D3DampingParameters::Zero(p) => {
            if !(0.01..=100.0).contains(&p.rs6) || !(0.01..=100.0).contains(&p.rs8) {
                return Err(error(
                    "zero-damping D3 radii exceed the documented f32 numerical domain",
                ));
            }
            (p.s6, p.s8, p.s9, p.alp, p.rs6, p.rs8, 0.0, 0.0, 1u32)
        }
        D3DampingParameters::ModifiedZero(p) => {
            if !(0.01..=100.0).contains(&p.rs6)
                || !(0.01..=100.0).contains(&p.rs8)
                || !(0.0..=100.0).contains(&p.bet)
            {
                return Err(error(
                    "modified-zero D3 parameters exceed the documented f32 numerical domain",
                ));
            }
            (p.s6, p.s8, p.s9, p.alp, p.rs6, p.rs8, p.bet, 0.0, 2u32)
        }
        D3DampingParameters::OptimizedPower(p) => {
            if !(0.0..=10.0).contains(&p.a1)
                || !(0.1..=100.0).contains(&p.a2)
                || !(0.0..=100.0).contains(&p.bet)
            {
                return Err(error(
                    "optimized-power D3 parameters exceed the documented f32 numerical domain",
                ));
            }
            (p.s6, p.s8, p.s9, p.alp, p.a1, p.a2, p.bet, 0.0, 3u32)
        }
        D3DampingParameters::Cso(p) => {
            if [p.a1, p.a2, p.a3, p.a4]
                .iter()
                .any(|value| value.abs() > 100.0)
            {
                return Err(error(
                    "CSO D3 parameters exceed the documented f32 numerical domain",
                ));
            }
            (p.s6, 0.0, p.s9, p.alp, p.a1, p.a2, p.a3, p.a4, 4u32)
        }
        D3DampingParameters::Z(p) => {
            if !(0.0..=1.0e9).contains(&p.a1) {
                return Err(error(
                    "Z-damping D3 a1 exceeds the documented f32 numerical domain",
                ));
            }
            (p.s6, p.s8, p.s9, p.alp, p.a1, 0.0, 0.0, 0.0, 5u32)
        }
    };
    if [s6, s8, s9].iter().any(|value| value.abs() > 100.0) || alp > 100.0 {
        return Err(error(
            "D3 scales or exponents exceed the documented f32 numerical domain",
        ));
    }
    let (s6, s8) = if s6.abs() < f64::EPSILON && s8.abs() < f64::EPSILON {
        (0.0, 0.0)
    } else {
        (s6, s8)
    };
    let s9 = if s9.abs() < f64::EPSILON { 0.0 } else { s9 };
    Ok(PackedDamping {
        scales: [s6 as f32, s8 as f32, s9 as f32, alp as f32 + 2.0],
        parameters: [first as f32, second as f32, third as f32, fourth as f32],
        scheme,
    })
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Atom {
    radial: [f32; 4],
    meta: [u32; 4],
    refs: [[f32; 4]; 2],
}

// Split the static reference radii at compile time. Near the sigmoid midpoint
// the low part contributes to the small difference between radius and distance.
static CN_RADII: [[f32; 2]; data::MAX_ELEMENT + 1] = {
    let mut table = [[0.0; 2]; data::MAX_ELEMENT + 1];
    let mut z = 1;
    while z <= data::MAX_ELEMENT {
        let radius = data::covalent_radius(z);
        let hi = radius as f32;
        table[z] = [hi, (radius - hi as f64) as f32];
        z += 1;
    }
    table
};

/// Device/queue and cached compute pipelines, shared across independent molecules.
pub struct GpuD3Context {
    cache: crate::webgpu::driver_cache::Cache,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    adapter: Option<wgpu::AdapterInfo>,
    periodic_pipelines: std::sync::OnceLock<GpuResult<Arc<periodic::PeriodicPipelines>>>,
    #[cfg(target_arch = "wasm32")]
    periodic_init: futures_util::lock::Mutex<()>,
}
impl GpuD3Context {
    /// Request a hardware adapter. Missing adapters and software adapters are errors.
    pub async fn request() -> GpuResult<Arc<Self>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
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
            return Err(error("a hardware GPU is required"));
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("D3 resident device"),
                #[cfg(not(target_arch = "wasm32"))]
                required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: adapter
                        .limits()
                        .max_storage_buffer_binding_size,
                    max_buffer_size: adapter.limits().max_buffer_size,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .map_err(error)?;
        Self::selected(device, queue, info).await
    }

    /// Use the same D3 driver cache when the calculator selected the device.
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
        let cache = crate::webgpu::driver_cache::open(&device, &info, "ctb/d3");
        #[cfg(target_arch = "wasm32")]
        let cache = None;
        let mut context = Self::build(device, queue, cache).await?;
        context.adapter = Some(info);
        Ok(Arc::new(context))
    }

    /// Share an existing device/queue with the rest of a GPU-resident application.
    /// The caller must supply a queue belonging to this device.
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
            || limits.max_compute_invocations_per_workgroup < 64
            || limits.max_compute_workgroup_size_x < 64
            || limits.max_compute_workgroup_size_y < 8
            || limits.max_compute_workgroup_storage_size < 5120
        {
            return Err(error("device limits do not support the D3 compute graph"));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..8)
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
            label: Some("D3 resident layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("D3 compute graph"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = crate::webgpu::shader_module!(device, "d3_molecular", WGSL);
        let pipelines = ENTRIES
            .iter()
            .map(|&entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: cache.as_ref().map(|(cache, _)| cache),
                })
            })
            .collect();
        if let Some(e) = scope.pop().await {
            return Err(error(e));
        }
        Ok(Self {
            cache,
            device,
            queue,
            layout,
            pipelines,
            adapter: None,
            periodic_pipelines: std::sync::OnceLock::new(),
            #[cfg(target_arch = "wasm32")]
            periodic_init: futures_util::lock::Mutex::new(()),
        })
    }
    /// Device used by this context for buffer consumers and command encoding.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
    /// Queue shared by D3 and downstream device consumers.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
    /// Hardware identity for default and explicitly selected devices.
    pub fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter.as_ref()
    }
}

/// Persistent topology, geometry, intermediate and result buffers for one molecule.
///
/// Different models may execute concurrently on one context. Encoding the same
/// model twice is queue-ordered reuse; copy its output first to retain both results.
/// The model never caches a geometry-dependent CPU result.
pub struct GpuD3 {
    base: DeviceData,
    atm_mask: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    allocated_bytes: u64,
}

// The two graphs share topology, geometry and results. Each graph owns
// only the intermediate buffers its kernels actually consume.
struct DeviceData {
    context: Arc<GpuD3Context>,
    atomic_numbers: Vec<u8>,
    nspecies: usize,
    positions: wgpu::Buffer,
    output: wgpu::Buffer,
    weights: wgpu::Buffer,
    allocated_bytes: u64,
    static_buffers: [wgpu::Buffer; 3],
}

/// Materialized device results, read back only on explicit request.
#[derive(Debug, Clone)]
pub struct GpuD3Result {
    /// Total D3 energy in Hartree.
    pub energy: f32,
    /// Two-body damped D3 energy in Hartree.
    pub two_body_energy: f32,
    /// Three-body ATM energy in Hartree.
    pub three_body_energy: f32,
    /// Atom-resolved energy in Hartree.
    pub atom_energies: Vec<f32>,
    /// Analytic Cartesian gradients in Hartree/Bohr, atom-major.
    pub gradient: Vec<[f32; 3]>,
    /// Raw deformation derivative in Hartree, row-major.
    pub sigma: [[f32; 3]; 3],
    /// Exponential coordination numbers, evaluated on the GPU.
    pub coordination_numbers: Vec<f32>,
}
impl GpuD3 {
    /// Construct GPU-resident D3(BJ) for a named density functional or method.
    pub fn for_method(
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
    }

    /// Construct GPU-resident D3 with a named rational damping parameterization.
    pub fn for_method_variant(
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
    }

    /// Construct GPU-resident D3 with a named damping scheme.
    pub fn for_method_with_damping(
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
    }

    /// Pack static reference data and initialize persistent device allocations.
    /// No CPU coordination numbers, coefficients, energies or derivatives are computed.
    pub fn new(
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
    }

    /// Pack any supported damping family and initialize persistent device allocations.
    pub fn new_with_damping(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        damping: D3DampingParameters,
        cutoff: D3Cutoff,
    ) -> GpuResult<Self> {
        if structure.periodic != PeriodicBoundary::None {
            return Err(error("use GpuPeriodicD3 for periodic structures"));
        }
        let base = DeviceData::new(
            context,
            structure,
            pack_damping(damping)?,
            cutoff,
            0,
            0,
            false,
        )?;
        let n = structure.natoms;
        let device = &base.context.device;
        let limits = device.limits();
        let mask_bytes = (n as u64)
            .checked_mul((n as u64).div_ceil(32))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| error("ATM mask size overflow"))?
            .max(4);
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if mask_bytes > binding_limit {
            return Err(error(format!(
                "{n} atoms need {mask_bytes} ATM mask bytes and {n} workgroups per dimension"
            )));
        }
        let ns = base.nspecies;
        // Two result records per atom, then two projection records per (atom, species).
        let partial_bytes = (n as u64)
            .checked_mul(
                (ns as u64)
                    .checked_add(1)
                    .ok_or_else(|| error("projection size overflow"))?,
            )
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(|| error("projection size overflow"))?;
        if partial_bytes > binding_limit {
            return Err(error(format!(
                "{n} atoms and {ns} species need {partial_bytes} projection bytes"
            )));
        }
        let allocate = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let atm_mask = allocate("D3 GPU ATM adjacency mask", mask_bytes);
        let partial = allocate("D3 GPU partials and C6 projections", partial_bytes);
        let [uniform, topology, refs] = &base.static_buffers;
        let buffers = [
            uniform,
            &base.positions,
            topology,
            refs,
            &base.weights,
            &atm_mask,
            &partial,
            &base.output,
        ];
        let allocated_bytes = base.allocated_bytes + mask_bytes + partial_bytes;
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("D3 resident buffers"),
            layout: &base.context.layout,
            entries: &entries,
        });
        Ok(Self {
            base,
            atm_mask,
            bind_group,
            allocated_bytes,
        })
    }
    /// Number of atoms in the fixed topology.
    pub fn natoms(&self) -> usize {
        self.base.atomic_numbers.len()
    }
    /// Total persistent buffer bytes, excluding shared pipelines and readback staging.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }
    /// Shared context for encoder submission and downstream consumers.
    pub fn context(&self) -> &Arc<GpuD3Context> {
        &self.base.context
    }
    /// Packed vec4<f32> XYZ positions in Bohr, common origin, fourth component unused.
    /// GPU producers may write this storage buffer before [`Self::encode`].
    pub fn positions_buffer(&self) -> &wgpu::Buffer {
        &self.base.positions
    }
    /// GPU-readable packed output with layout documented at module level.
    /// Only consume after encoding/submitting D3, and require header.w == 0.
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        &self.base.output
    }
    /// Resident reference weights/CN/status (16 f32 values per atom), for diagnostics.
    pub fn weights_buffer(&self) -> &wgpu::Buffer {
        &self.base.weights
    }
    /// Resident ATM adjacency bitmask: `ceil(N/32)` u32 words per atom row, bit `k` of
    /// row `i` set when `r_ik` is inside the ATM cutoff. Rebuilt by every [`Self::encode`].
    pub fn pairs_buffer(&self) -> &wgpu::Buffer {
        &self.atm_mask
    }

    /// Upload a new finite molecular geometry with unchanged topology.
    /// Structural/host-coordinate validation precedes writes; rejected updates leave the old geometry intact.
    /// Pair-distance and reference-weight domain validation runs on the GPU in [`Self::encode`].
    /// Submit previously encoded work before calling this queue-write method. For multiple
    /// geometries in one command buffer, use [`Self::encode_from_positions`] instead.
    pub fn update_geometry(&self, structure: &Structure) -> GpuResult<()> {
        if structure.periodic != PeriodicBoundary::None {
            return Err(error("use GpuPeriodicD3 for periodic structures"));
        }
        self.base.update_geometry(structure)
    }
    /// Copy already GPU-resident vec4<f32> positions, then encode D3 in the same command buffer.
    /// The producer must use this context's device and the documented coordinate domain.
    pub fn encode_from_positions(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
    ) -> GpuResult<()> {
        if source.size() < self.base.positions.size()
            || !source.usage().contains(wgpu::BufferUsages::COPY_SRC)
        {
            return Err(error(
                "GPU position source needs sufficient size and COPY_SRC usage",
            ));
        }
        if source != &self.base.positions {
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &self.base.positions,
                0,
                self.base.positions.size(),
            );
        }
        self.encode(encoder);
        Ok(())
    }
    /// Record all five GPU stages, without submission, synchronization, readback or allocation.
    /// Every stage overwrites its output, so repeated and changed geometries are safe.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.natoms() as u32;
        // Dispatch boundaries order the shared buffers across all five stages.
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("D3 molecular dispersion"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        for (i, pipeline) in self.base.context.pipelines.iter().enumerate() {
            pass.set_pipeline(pipeline);
            // Tiled stages own 64 atoms per workgroup; ATM owns one atom per workgroup.
            let groups = match i {
                2 => n,
                4 => 1,
                _ => n.div_ceil(64),
            };
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
    /// Submit a full resident evaluation. Returns immediately with a queue submission index.
    pub fn submit(&self) -> wgpu::SubmissionIndex {
        let mut encoder =
            self.base
                .context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("D3 graph"),
                });
        self.encode(&mut encoder);
        self.base.context.queue.submit([encoder.finish()])
    }
    /// Explicit synchronous native readback of the last queued result. Initial/invalid results are errors.
    /// No D3 calculations or host-side numerical reductions occur here.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback(&self) -> GpuResult<GpuD3Result> {
        self.base.readback()
    }
}

impl DeviceData {
    fn new(
        context: Arc<GpuD3Context>,
        structure: &Structure,
        packed_damping: PackedDamping,
        cutoff: D3Cutoff,
        axis_mask: u32,
        row_stride: u32,
        energy_derivative: bool,
    ) -> GpuResult<Self> {
        let cutoff = cutoff.validate().map_err(error)?;
        if [cutoff.coordination, cutoff.two_body, cutoff.three_body]
            .iter()
            .any(|&x| x > 4096.0)
        {
            return Err(error("cutoffs exceed the documented f32 numerical domain"));
        }
        let packed_positions = pack_positions(structure)?;
        let n = structure.natoms;
        let limits = context.device.limits();
        if n > limits.max_compute_workgroups_per_dimension as usize {
            return Err(error("D3 atom count exceeds the workgroup limit"));
        }
        let atomic_numbers: Vec<_> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .collect();
        if atomic_numbers
            .iter()
            .any(|&z| z == 0 || usize::from(z) > data::MAX_ELEMENT)
        {
            return Err(error("D3 GPU supports Z=1..103"));
        }
        // Decode the shared integer tables directly into the f32 device layout.
        const SCALE: f32 = data::DECIMAL_SCALE as f32;
        const BOHR: f32 = data::ANGSTROM_TO_BOHR as f32;
        let mut species = Vec::new();
        let mut templates = [None; data::MAX_ELEMENT + 1];
        let atom_data: Vec<_> = atomic_numbers
            .iter()
            .map(|&z| {
                let z = usize::from(z);
                if let Some(atom) = templates[z] {
                    return atom;
                }
                let count = data::reference_count(z);
                let mut atom = Atom::zeroed();
                let [radius, residual] = CN_RADII[z];
                let raw = data::R4_OVER_R2_SCALED[z] as f32 / SCALE;
                let r4r2 = (0.5 * raw * (z as f32).sqrt()).sqrt();
                atom.radial = [radius, r4r2, residual, 0.0];
                atom.meta = [species.len() as u32, count as u32, 0, z as u32];
                for r in 0..count {
                    let index = z * data::MAX_REFERENCE + r;
                    atom.refs[r / 4][r % 4] = data::REFERENCE_CN_SCALED[index] as f32 / SCALE;
                }
                templates[z] = Some(atom);
                species.push(z);
                atom
            })
            .collect();
        let ns = species.len();
        let mut tables = vec![0.0_f32; ns * ns * 50];
        for (i, &zi) in species.iter().enumerate() {
            for (j, &zj) in species.iter().enumerate() {
                tables[i * ns + j] = f32::from(data::vdw_radius_scaled(zi, zj)) / SCALE * BOHR;
                for a in 0..data::reference_count(zi) {
                    for b in 0..data::reference_count(zj) {
                        tables[ns * ns + (i * ns + j) * 49 + a * 7 + b] =
                            data::reference_c6_scaled(zi, zj, a, b) as f32 / SCALE;
                    }
                }
            }
        }
        let config = Config {
            dims: [n as u32, ns as u32, row_stride, axis_mask],
            scales: packed_damping.scales,
            damping: packed_damping.parameters,
            cutoffs: [
                (cutoff.coordination as f32).powi(2),
                (cutoff.two_body as f32).powi(2),
                (cutoff.three_body as f32).powi(2),
                0.0,
            ],
            flags: [packed_damping.scheme, u32::from(energy_derivative), 0, 0],
        };
        let device = &context.device;
        let init = |label, bytes: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let uniform = init(
            "D3 parameters",
            bytemuck::bytes_of(&config),
            wgpu::BufferUsages::UNIFORM,
        );
        let positions = init(
            "D3 positions",
            bytemuck::cast_slice(&packed_positions),
            storage | copy,
        );
        let topology = init("D3 static atoms", bytemuck::cast_slice(&atom_data), storage);
        let refs = init(
            "D3 static reference tables",
            bytemuck::cast_slice(&tables),
            storage,
        );
        let allocate = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: storage | copy,
                mapped_at_creation: false,
            })
        };
        let weights = allocate("D3 GPU weights", n as u64 * 64);
        // An unevaluated buffer is explicitly invalid, rather than a plausible zero energy.
        let mut initial_output = vec![[0.0_f32; 4]; 5 + 2 * n];
        initial_output[0][3] = 1.0;
        let output = init(
            "D3 resident result",
            bytemuck::cast_slice(&initial_output),
            storage | copy,
        );
        let allocated_bytes = [&uniform, &topology, &refs, &positions, &weights, &output]
            .iter()
            .map(|b| b.size())
            .sum();
        Ok(Self {
            context,
            atomic_numbers,
            nspecies: ns,
            positions,
            output,
            weights,
            allocated_bytes,
            static_buffers: [uniform, topology, refs],
        })
    }

    fn update_geometry(&self, structure: &Structure) -> GpuResult<()> {
        if structure.natoms != self.atomic_numbers.len()
            || structure
                .elements
                .iter()
                .map(|e| e.atomic_number())
                .ne(self.atomic_numbers.iter().copied())
        {
            return Err(error("GPU D3 topology changed"));
        }
        let positions = pack_positions(structure)?;
        self.context
            .queue
            .write_buffer(&self.positions, 0, bytemuck::cast_slice(&positions));
        self.context
            .queue
            .write_buffer(&self.output, 12, bytemuck::bytes_of(&1.0_f32));
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn readback(&self) -> GpuResult<GpuD3Result> {
        let bytes = read_buffer(&self.context, &self.output)?;
        let values: &[f32] = bytemuck::try_cast_slice(&bytes).map_err(error)?;
        if values[3] < 0.0 {
            let peak = values[7] as u64 | ((values[11] as u64) << 16) | ((values[15] as u64) << 32);
            return Err(error(format!(
                "periodic ATM capacity exceeded, one batch needs {peak} edges ({} bytes)",
                peak * 32
            )));
        }
        if values.iter().any(|x| !x.is_finite()) || values[3] != 0.0 {
            return Err(error(
                "unevaluated result or GPU numerical-domain error (geometry/reference weights)",
            ));
        }
        let mut result = GpuD3Result {
            energy: values[0],
            two_body_energy: values[1],
            three_body_energy: values[2],
            sigma: std::array::from_fn(|r| std::array::from_fn(|c| values[4 + 4 * r + c])),
            atom_energies: Vec::with_capacity(self.atomic_numbers.len()),
            gradient: Vec::with_capacity(self.atomic_numbers.len()),
            coordination_numbers: Vec::with_capacity(self.atomic_numbers.len()),
        };
        for i in 0..self.atomic_numbers.len() {
            let offset = 20 + 8 * i;
            result.atom_energies.push(values[offset]);
            result.coordination_numbers.push(values[offset + 3]);
            result
                .gradient
                .push([values[offset + 4], values[offset + 5], values[offset + 6]]);
        }
        Ok(result)
    }
}

fn pack_positions(structure: &Structure) -> GpuResult<Vec<[f32; 4]>> {
    crate::d3::validate_coordinates(structure).map_err(error)?;
    let origin = structure.positions[0].cast::<f32>();
    let mut positions = Vec::with_capacity(structure.natoms);
    for p in &structure.positions {
        let p = p.cast::<f32>();
        let q = [p.x - origin.x, p.y - origin.y, p.z - origin.z, 0.0];
        if q.iter().any(|x| !x.is_finite() || x.abs() > 4096.0) {
            return Err(error("centered coordinates exceed +/-4096 Bohr"));
        }
        positions.push(q);
    }
    Ok(positions)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_buffer(context: &GpuD3Context, source: &wgpu::Buffer) -> GpuResult<Vec<u8>> {
    use std::{sync::mpsc, time::Duration};
    let size = source.size();
    let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("explicit D3 readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
    let submission = context.queue.submit([encoder.finish()]);
    let (sender, receiver) = mpsc::sync_channel(1);
    staging.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = sender.send(result);
    });
    context
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(110)),
        })
        .map_err(error)?;
    receiver
        .recv_timeout(Duration::from_secs(110))
        .map_err(error)?
        .map_err(error)?;
    let view = staging.get_mapped_range(..).map_err(error)?;
    let bytes = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(bytes)
}

#[cfg(test)]
mod tests;
