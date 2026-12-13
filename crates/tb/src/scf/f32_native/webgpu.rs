use super::{wgsl_kernels, WgslKernelSource};
use crate::error::{Error, Result};
use crate::xtb::gxtb;
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::size_of;
use std::ops::{Deref, Range};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use wgpu::util::DeviceExt;
#[cfg(target_arch = "wasm32")]
use crate::browser::block_on;
#[cfg(not(target_arch = "wasm32"))]
use pollster::block_on;

// Unrestricted gradients can use 12 state and potential ranges, one timestamp
// range, three derivative ranges, seven parity ranges and four orbital ranges.
const MAX_READBACK_RANGES: usize = 27;
pub(super) const DISPATCH_INDIRECT_ARGUMENT_BYTES: u64 = 3 * size_of::<u32>() as u64;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(super) struct ResidentDispatchIndirectArgs {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) z: u32,
}

impl From<[u32; 3]> for ResidentDispatchIndirectArgs {
    fn from([x, y, z]: [u32; 3]) -> Self {
        // Indirect dispatches beyond the per-dimension limit are dropped by
        // the device without an error, so reject them while building templates.
        if let Err(error) = check_workgroup_dimensions("indirect template", [x, y, z]) {
            panic!("{error}");
        }
        Self { x, y, z }
    }
}

enum ResidentDispatchMode<'a> {
    Direct,
    Indirect {
        buffer: &'a wgpu::Buffer,
        next_offset: u64,
    },
}

pub(super) struct ResidentDispatchCursor<'a> {
    mode: ResidentDispatchMode<'a>,
    count: usize,
    cycle: Option<resident_dispatch::CycleRecording<'a>>,
}

impl<'a> ResidentDispatchCursor<'a> {
    pub(super) fn direct() -> Self {
        Self {
            mode: ResidentDispatchMode::Direct,
            count: 0,
            cycle: None,
        }
    }

    pub(super) fn indirect(buffer: &'a wgpu::Buffer) -> Self {
        Self::indirect_at(buffer, 0)
    }

    pub(super) fn indirect_at(buffer: &'a wgpu::Buffer, byte_offset: u64) -> Self {
        Self {
            mode: ResidentDispatchMode::Indirect {
                buffer,
                next_offset: byte_offset,
            },
            count: 0,
            cycle: None,
        }
    }

    pub(super) fn dispatch(&mut self, pass: &mut wgpu::ComputePass<'_>, workgroups: [u32; 3]) {
        match &mut self.mode {
            ResidentDispatchMode::Direct => {
                pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
            }
            ResidentDispatchMode::Indirect {
                buffer,
                next_offset,
            } => {
                pass.dispatch_workgroups_indirect(buffer, *next_offset);
                *next_offset += DISPATCH_INDIRECT_ARGUMENT_BYTES;
            }
        }
        self.count += 1;
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }
}

mod telemetry;
mod completion;
#[cfg(any(not(target_arch = "wasm32"), feature = "precompiled-shaders"))]
#[path = "../../../../tb-shaders/spirv.rs"]
mod spirv;
use telemetry::WebGpuTelemetry;
pub(crate) use telemetry::WebGpuTelemetrySnapshot;

use std::time::Duration;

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

// Cache pack errors with the module so all entries see the same resolution.
type ShaderResult<T> = std::result::Result<T, String>;
type ShaderSlot<T> = Arc<OnceLock<ShaderResult<T>>>;

pub(crate) struct WebGpuShared {
    _instance: wgpu::Instance,
    // Only the Vulkan memory heap query needs the adapter after device creation.
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    lost_reason: Arc<Mutex<Option<String>>>,
    uncaptured_error: Arc<Mutex<Option<String>>>,
    modules: Mutex<HashMap<usize, ShaderSlot<wgpu::ShaderModule>>>,
    /// Compiles run outside the map lock. A request for a pipeline that is
    /// still compiling joins that compile instead of starting another.
    pipelines: Mutex<HashMap<(&'static str, &'static str), ShaderSlot<wgpu::ComputePipeline>>>,
    #[cfg(not(target_arch = "wasm32"))]
    prewarm_started: std::sync::atomic::AtomicBool,
    /// Driver pipeline cache persisted across processes (Vulkan only).
    #[cfg(not(target_arch = "wasm32"))]
    pipeline_cache: driver_cache::Cache,
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "../../../../tb-shaders/driver_cache.rs"]
mod driver_cache;

/// Kernels of the molecular resident g-xTB path in first-use order: device
/// one-electron preparation, SCF, then the energy-weighted density for forces.
#[cfg(not(target_arch = "wasm32"))]
const RESIDENT_GXTB_KERNELS: &[&str] = &[
    "gxtb_overlap_shell_pair_positions_main",
    "gxtb_acp_hamiltonian_from_weight_output_main",
    "gxtb_first_order_energy_potential_main",
    "gxtb_second_order_energy_potential_main",
    "gxtb_third_order_energy_potential_main",
    "gxtb_fourth_order_shell_energy_potential_main",
    "gxtb_aes_atom_potential_main",
    "gxtb_scf_fock_main",
    "block_jacobi_init_main",
    "block_jacobi_rotation_main",
    "block_jacobi_right_main",
    "block_jacobi_norm_main",
    "block_jacobi_control_main",
    "block_jacobi_sort_main",
    "lowdin_main",
    "lowdin_metric_main",
    "lowdin_refine_main",
    "gxtb_repulsion_pair_main",
    "gxtb_repulsion_matrix_main",
    "resident_fock_diis_error_main",
    "resident_fock_diis_main",
    "resident_fock_diis_mix_main",
    "gxtb_resident_mulliken_indexed_main",
    "gxtb_resident_repulsion_main",
    "gxtb_resident_d4_main",
    "gxtb_scf_atom_potential_resident_main",
    "gxtb_scf_shell_potential_resident_main",
    "gxtb_resident_final_atom_scalar_main",
    "gxtb_kfock_sparse_right_main",
    "gxtb_kfock_sparse_transpose_right_main",
    "gxtb_kfock_hadamard_shell_main",
    "gxtb_kfock_scalar_onsite_main",
    "gxtb_kfock_sparse_source_main",
    "gxtb_kfock_finalize_complete_main",
    "gxtb_kfock_energy_pair_main",
    "gxtb_kfock_coefficients_resident_main",
    "gxtb_resident_potential_energy_reduce_main",
    "gxtb_resident_total_energy_partial_main",
    "gxtb_resident_total_energy_reduce_main",
    "gxtb_resident_scf_control_main",
    "gxtb_resident_scf_handoff_main",
    "gxtb_resident_final_energy_main",
    "aufbau_occupation_main",
    "spectral_metric_product_main",
    "spectral_rayleigh_main",
    "spectral_terminal_frame_materialize_main",
    "spectral_metric_error_main",
    "spectral_metric_correct_main",
    "density_compensated_rollover_main",
    "occupied_products_main",
    "occupied_projection_main",
    "occupied_residual_main",
    "occupied_residual_reduce_main",
    "occupied_weighted_factor_main",
    "occupied_weighted_density_main",
];

impl WebGpuShared {
    fn device_local_bytes(&self) -> Option<u64> {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
        if self.adapter_info.backend == wgpu::Backend::Vulkan {
            // The adapter retains its physical device during this read-only capacity query.
            return unsafe { self.adapter.as_hal::<wgpu::hal::api::Vulkan>().and_then(|hal| {
                let properties = hal.shared_instance().raw_instance()
                    .get_physical_device_memory_properties(hal.raw_physical_device());
                properties.memory_heaps[..properties.memory_heap_count as usize].iter()
                    .filter(|heap| heap.flags.as_raw() & 1 != 0).map(|heap| heap.size).max()
            }) };
        }
        None
    }

    fn check_health(&self) -> Result<()> {
        if let Some(reason) = self.lost_reason.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return Err(Error::External(format!("WebGPU device lost: {reason}")));
        }
        if let Some(error) = self.uncaptured_error.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return Err(Error::External(format!("WebGPU validation or resource error: {error}")));
        }
        Ok(())
    }
}

enum ReadbackSignalState {
    Idle,
    Pending,
    Ready,
    Failed(String),
}

struct ReadbackSignal {
    state: Mutex<ReadbackSignalState>,
    ready: Condvar,
}

impl ReadbackSignal {
    fn new() -> Self {
        Self {
            state: Mutex::new(ReadbackSignalState::Idle),
            ready: Condvar::new(),
        }
    }

    fn arm(&self, label: &str) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(*state, ReadbackSignalState::Idle) {
            return Err(Error::External(format!(
                "WebGPU readback signal {label} was reused while active"
            )));
        }
        *state = ReadbackSignalState::Pending;
        Ok(())
    }

    fn complete(&self, result: std::result::Result<(), wgpu::BufferAsyncError>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = match result {
            Ok(()) => ReadbackSignalState::Ready,
            Err(error) => ReadbackSignalState::Failed(error.to_string()),
        };
        self.ready.notify_one();
    }

    fn try_reclaim(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match *state {
            ReadbackSignalState::Ready | ReadbackSignalState::Failed(_) => {
                *state = ReadbackSignalState::Idle;
                true
            }
            ReadbackSignalState::Idle => true,
            ReadbackSignalState::Pending => false,
        }
    }

    fn wait(&self, label: &str) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match &*state {
                ReadbackSignalState::Ready => {
                    *state = ReadbackSignalState::Idle;
                    return Ok(());
                }
                ReadbackSignalState::Failed(_) => {
                    let failed = std::mem::replace(&mut *state, ReadbackSignalState::Idle);
                    let ReadbackSignalState::Failed(message) = failed else {
                        unreachable!("readback signal failure changed under lock")
                    };
                    return Err(Error::External(format!(
                        "map WebGPU readback {label}: {message}"
                    )));
                }
                ReadbackSignalState::Pending => {
                    #[cfg(target_arch = "wasm32")]
                    {
                        drop(state);
                        crate::browser::yield_pending();
                        state = self
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (next, timeout) = self
                            .ready
                            .wait_timeout(state, Duration::from_secs(30))
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        state = next;
                        if timeout.timed_out() && matches!(*state, ReadbackSignalState::Pending) {
                            *state = ReadbackSignalState::Idle;
                            return Err(Error::External(format!(
                                "wait for WebGPU readback {label}: timed out"
                            )));
                        }
                    }
                }
                ReadbackSignalState::Idle => {
                    return Err(Error::External(format!(
                        "WebGPU readback signal {label} was not armed"
                    )));
                }
            }
        }
    }
}

struct ReadbackStaging {
    buffer: wgpu::Buffer,
    capacity: usize,
    signal: Arc<ReadbackSignal>,
}

#[derive(Default)]
struct ReadbackPool {
    free: Vec<ReadbackStaging>,
    pending: Vec<ReadbackStaging>,
}

impl ReadbackPool {
    fn reclaim_completed(&mut self) {
        let mut index = 0;
        while index < self.pending.len() {
            if self.pending[index].signal.try_reclaim() {
                let staging = self.pending.swap_remove(index);
                staging.buffer.unmap();
                if self.free.len() < 8 {
                    self.free.push(staging);
                } else {
                    staging.buffer.destroy();
                }
            } else {
                index += 1;
            }
        }
    }
}

#[derive(Default)]
struct GeometryBufferEntry {
    size: u64,
    usage: u32,
    buffers: Vec<wgpu::Buffer>,
    small_contents: Vec<Option<Box<[u8]>>>,
    cursor: usize,
}

#[derive(Default)]
struct GeometryBufferPool {
    entries: HashMap<String, Vec<GeometryBufferEntry>>,
    rewind_pending: bool,
}

impl GeometryBufferPool {
    fn entry_mut(&mut self, label: &str, size: u64, usage: u32) -> &mut GeometryBufferEntry {
        // A finite replay needs no scratch. Other builders still start at slot zero.
        if self.rewind_pending {
            self.rewind();
        }
        if !self.entries.contains_key(label) {
            self.entries.insert(label.to_owned(), Vec::new());
        }
        let entries = self
            .entries
            .get_mut(label)
            .expect("geometry label inserted above");
        if let Some(index) = entries
            .iter()
            .position(|entry| entry.size == size && entry.usage == usage)
        {
            return &mut entries[index];
        }
        entries.push(GeometryBufferEntry {
            size,
            usage,
            buffers: Vec::new(),
            small_contents: Vec::new(),
            cursor: 0,
        });
        entries.last_mut().expect("geometry variant inserted above")
    }

    fn rewind(&mut self) {
        self.rewind_pending = false;
        for entries in self.entries.values_mut() {
            for entry in entries {
                entry.cursor = 0;
            }
        }
    }
}

struct GeometryStaticBufferEntry {
    key: Box<[u8]>,
    size: u64,
    buffer: wgpu::Buffer,
}

struct PreparedGeometryBufferEntry {
    size: u64,
    usage: u32,
    buffer: wgpu::Buffer,
}

#[derive(Default)]
struct PreparedGeometryBufferPool {
    pending: bool,
    previous_signature: Option<u64>,
    finite_update: Option<gxtb_periodic::FiniteGeometryUpdate>,
    entries: HashMap<String, PreparedGeometryBufferEntry>,
}

fn geometry_reusable_label(label: &str) -> bool {
    // Algebra graphs survive a geometry rewind. Their Jacobi metadata must
    // remain private when a canonical subproblem is constructed afterwards;
    // occurrence-indexed reuse would overwrite the retained solver's uniforms.
    label.starts_with("resident ") || label.starts_with("g-xTB ") || label.starts_with("Löwdin ")
}

fn prepared_geometry_output_label(label: &str) -> bool {
    matches!(
        label,
        "resident prepared H1 overlap"
            | "resident prepared SCF integrals"
            | "resident prepared one-electron Hamiltonian"
    )
}

/// An owned readback whose GPU copy and map have already been submitted.
///
/// The ticket is deliberately raw: callers choose the typed decoder at the join
/// point, allowing CPU work to proceed while the GPU completes the copy.
pub(super) struct ReadbackTicket {
    shared: Arc<WebGpuShared>,
    telemetry: Arc<WebGpuTelemetry>,
    pool: Arc<Mutex<ReadbackPool>>,
    staging: Option<ReadbackStaging>,
    ranges: [Range<usize>; MAX_READBACK_RANGES],
    range_count: usize,
    total_bytes: usize,
    submission: wgpu::SubmissionIndex,
    label: Cow<'static, str>,
    mapped: bool,
}

impl ReadbackTicket {
    fn ensure_mapped(&mut self) -> Result<()> {
        self.shared.check_health()?;
        if self.mapped {
            return Ok(());
        }
        self.telemetry.record_hard_wait();
        let wait_started = crate::time::Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        self.shared
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.submission.clone()),
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|error| {
                let lost = self
                    .shared
                    .lost_reason
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Error::External(format!(
                    "poll WebGPU readback {}: {error}; device loss: {}",
                    self.label,
                    lost.as_deref().unwrap_or("none reported")
                ))
            })?;
        let staging = self
            .staging
            .as_ref()
            .expect("readback ticket must own its staging buffer");
        staging.signal.wait(&self.label).map_err(|error| {
            #[cfg(target_arch = "wasm32")]
            crate::browser::yield_pending();
            let lost = self.shared.lost_reason.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let validation = self.shared.uncaptured_error.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Error::External(format!(
                "{error}; device loss: {}; WebGPU error: {}",
                lost.as_deref().unwrap_or("none reported"),
                validation.as_deref().unwrap_or("none reported"),
            ))
        })?;
        self.shared.check_health()?;
        self.telemetry.record_wait_time(wait_started.elapsed());
        self.mapped = true;
        Ok(())
    }

    fn decode_mapped<R>(&self, decode: impl FnOnce(&[&[u8]]) -> Result<R>) -> Result<R> {
        debug_assert!(self.mapped);
        let decode_started = crate::time::Instant::now();
        let staging = self
            .staging
            .as_ref()
            .expect("mapped readback ticket must own its staging buffer");
        let view = staging
            .buffer
            .get_mapped_range(0..self.total_bytes as u64)
            .map_err(|error| {
                Error::External(format!("view WebGPU readback {}: {error}", self.label))
            })?;
        let slices: [&[u8]; MAX_READBACK_RANGES] = std::array::from_fn(|index| {
            if index < self.range_count {
                &view[self.ranges[index].clone()]
            } else {
                &view[0..0]
            }
        });
        let output = decode(&slices[..self.range_count]);
        drop(view);
        self.telemetry.record_decode_time(decode_started.elapsed());
        output
    }

    pub(super) fn wait_decode<R>(self, decode: impl FnOnce(&[&[u8]]) -> Result<R>) -> Result<R> {
        self.finish(decode)
    }

    pub(super) fn finish<R>(mut self, decode: impl FnOnce(&[&[u8]]) -> Result<R>) -> Result<R> {
        self.ensure_mapped()?;
        let output = self.decode_mapped(decode);
        let staging = self
            .staging
            .take()
            .expect("readback staging buffer disappeared before recycle");
        staging.buffer.unmap();
        self.mapped = false;
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.free.len() < 8 {
            pool.free.push(staging);
        } else {
            staging.buffer.destroy();
        }
        output
    }

}

impl Drop for ReadbackTicket {
    fn drop(&mut self) {
        let Some(staging) = self.staging.take() else {
            return;
        };
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.reclaim_completed();
        if self.mapped {
            staging.buffer.unmap();
            self.mapped = false;
            if pool.free.len() < 8 {
                pool.free.push(staging);
            } else {
                staging.buffer.destroy();
            }
        } else if staging.signal.try_reclaim() {
            staging.buffer.destroy();
        } else if pool.pending.len() < 8 {
            pool.pending.push(staging);
        }
    }
}

static WEBGPU_SHARED: LazyLock<
    Mutex<HashMap<gxtb::scf::AdapterSelector, Arc<WebGpuShared>>>,
> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Calculation-resident WebGPU resources backed by one process-shared device and pipeline cache.
pub(crate) struct WebGpuContext(Arc<WebGpuResources>);

/// A prepared system can request host data while the session moves between owners.
/// The reader does not keep the session or its staging buffers alive.
pub(crate) struct WebGpuReader(std::sync::Weak<WebGpuResources>);

impl WebGpuReader {
    pub(crate) fn context(&self) -> Result<WebGpuContext> {
        self.0.upgrade().map(WebGpuContext)
            .ok_or_else(|| Error::InvalidInput("the molecular GPU session has ended".into()))
    }
}

impl Deref for WebGpuContext {
    type Target = WebGpuResources;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub(crate) struct WebGpuResources {
    shared: Arc<WebGpuShared>,
    // Immutable parameters survive geometry invalidation. Keys include every
    // byte and the length; equal payloads are safe across uniform layouts.
    uniforms: Mutex<HashMap<Box<[u8]>, wgpu::Buffer>>,
    geometry_buffers: Mutex<GeometryBufferPool>,
    geometry_static_buffers: Mutex<HashMap<String, GeometryStaticBufferEntry>>,
    prepared_geometry_buffers: Mutex<PreparedGeometryBufferPool>,
    spectral_resident: Mutex<Option<eigensolver::ScfSpectralResident>>,
    resident_fock_diis: Mutex<Option<diis::ResidentFockDiisGraph>>,
    gxtb_scf_fock: Mutex<Option<gxtb_scf::GxtbScfFockResident>>,
    gxtb_potential: Mutex<Option<gxtb_potential::GxtbPotentialResident>>,
    gxtb_resident_density_fock: Mutex<Option<gxtb_resident_fock::GxtbResidentDensityFockGraph>>,
    gxtb_geometry_signature: Mutex<Option<u64>>,
    gxtb_resident_scf: Mutex<Option<gxtb_resident_scf::GxtbResidentCanonicalMacrocycle>>,
    gxtb_restart_density: Mutex<Option<(wgpu::Buffer, Option<wgpu::Buffer>)>>,
    gxtb_independent_density: Mutex<Option<crate::fields::ResidentDensity>>,
    gxtb_last_resident_cycles: Mutex<Option<usize>>,
    telemetry: Arc<WebGpuTelemetry>,
    readback_pool: Arc<Mutex<ReadbackPool>>,
}

impl Deref for WebGpuResources {
    type Target = WebGpuShared;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl Drop for WebGpuResources {
    fn drop(&mut self) {
        for (_, buffer) in self
            .uniforms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain()
        {
            buffer.destroy();
        }
        for (_, entries) in self
            .geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .drain()
        {
            for entry in entries {
                for buffer in entry.buffers {
                    buffer.destroy();
                }
            }
        }
        for (_, entry) in self
            .geometry_static_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain()
        {
            entry.buffer.destroy();
        }
        for (_, entry) in self
            .prepared_geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .drain()
        {
            entry.buffer.destroy();
        }
        *self
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        if let Some((buffer, buffer_beta)) = self
            .gxtb_restart_density
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            buffer.destroy();
            if let Some(beta) = buffer_beta {
                beta.destroy();
            }
        }
        {
            let mut pool = self
                .readback_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.reclaim_completed();
            for staging in pool.free.drain(..) {
                staging.buffer.destroy();
            }
            for staging in pool.pending.drain(..) {
                staging.buffer.destroy();
            }
        }
        for (_, buffer) in self
            .uniforms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain()
        {
            buffer.destroy();
        }
        self.reclaim_resources();
    }
}

impl WebGpuContext {
    fn instance_descriptor() -> wgpu::InstanceDescriptor {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.flags = wgpu::InstanceFlags::empty().with_env();
        #[cfg(target_arch = "wasm32")]
        {
            descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
        {
            descriptor.backends = wgpu::Backends::METAL;
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            descriptor.backends = wgpu::Backends::VULKAN;
        }
        descriptor
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn selected_adapter_index(
        selector: &gxtb::scf::AdapterSelector,
        infos: &[wgpu::AdapterInfo],
    ) -> Result<usize> {
        let matches = match selector {
            gxtb::scf::AdapterSelector::Default => {
                return Err(Error::InvalidInput(
                    "default WebGPU adapter selection must use request_adapter".to_string(),
                ));
            }
            gxtb::scf::AdapterSelector::Index(index) => {
                if *index < infos.len() {
                    return Ok(*index);
                }
                Vec::new()
            }
            gxtb::scf::AdapterSelector::PciBusId(wanted) => infos
                .iter()
                .enumerate()
                .filter(|(_, info)| info.device_pci_bus_id.eq_ignore_ascii_case(wanted))
                .map(|(index, _)| index)
                .collect(),
            gxtb::scf::AdapterSelector::Name(wanted) => {
                let wanted = wanted.to_lowercase();
                infos
                    .iter()
                    .enumerate()
                    .filter(|(_, info)| info.name.to_lowercase().contains(&wanted))
                    .map(|(index, _)| index)
                    .collect()
            }
        };
        let listing = infos
            .iter()
            .enumerate()
            .map(|(index, info)| {
                let pci = if info.device_pci_bus_id.is_empty() {
                    "pci unavailable".to_string()
                } else {
                    format!("pci {}", info.device_pci_bus_id)
                };
                format!(
                    "{index}: {} [{:?}; {:?}; {pci}]",
                    info.name, info.backend, info.device_type
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        match matches.as_slice() {
            [index] => Ok(*index),
            [] => Err(Error::InvalidInput(format!(
                "WebGPU adapter selector {selector:?} matched no adapter; available: [{listing}]"
            ))),
            _ => Err(Error::InvalidInput(format!(
                "WebGPU adapter selector {selector:?} is ambiguous and matched indices {matches:?}; available: [{listing}]"
            ))),
        }
    }

    async fn request_shared(selector: &gxtb::scf::AdapterSelector) -> Result<WebGpuShared> {
        let descriptor = Self::instance_descriptor();
        #[cfg(not(target_arch = "wasm32"))]
        let backends = descriptor.backends;
        let instance = wgpu::Instance::new(descriptor);
        #[cfg(target_arch = "wasm32")]
        if !matches!(selector, gxtb::scf::AdapterSelector::Default) {
            return Err(Error::InvalidInput(
                "explicit physical-adapter selection is unavailable in browser WebGPU".to_string(),
            ));
        }
        let adapter = match selector {
            gxtb::scf::AdapterSelector::Default => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(|error| Error::External(format!("request WebGPU adapter: {error}")))?,
            #[cfg(not(target_arch = "wasm32"))]
            _ => {
                let adapters = instance.enumerate_adapters(backends).await;
                let infos = adapters
                    .iter()
                    .map(wgpu::Adapter::get_info)
                    .collect::<Vec<_>>();
                let index = Self::selected_adapter_index(selector, &infos)?;
                adapters.into_iter().nth(index).ok_or_else(|| {
                    Error::External(
                        "selected WebGPU adapter disappeared during enumeration".to_string(),
                    )
                })?
            }
            #[cfg(target_arch = "wasm32")]
            _ => unreachable!("explicit browser adapter selection rejected above"),
        };
        let adapter_info = adapter.get_info();
        if matches!(selector, gxtb::scf::AdapterSelector::Default)
            && adapter_info.device_type == wgpu::DeviceType::Cpu
        {
            return Err(Error::InvalidInput(format!(
                "device='gpu' requires a hardware GPU, but WGPU selected CPU adapter {:?}; select this adapter explicitly to use the emulated GPU backend",
                adapter_info.name
            )));
        }
        let timestamp_features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let pipeline_cache_feature = if cfg!(not(target_arch = "wasm32"))
            && adapter.features().contains(wgpu::Features::PIPELINE_CACHE)
        {
            wgpu::Features::PIPELINE_CACHE
        } else {
            wgpu::Features::empty()
        };
        // QC imports resident densities on this device using its Vulkan SPIR-V pack.
        let density_features = if adapter_info.backend == wgpu::Backend::Vulkan {
            adapter.features() & wgpu::Features::PASSTHROUGH_SHADERS
        } else {
            wgpu::Features::empty()
        };
        let required_features = pipeline_cache_feature
            | density_features
            | if std::env::var_os("TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS").is_some()
                && adapter.features().contains(timestamp_features)
            {
                timestamp_features
            } else {
                wgpu::Features::empty()
            };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("tb native-f32 WebGPU device"),
                required_features,
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .map_err(|error| Error::External(format!("request WebGPU device: {error}")))?;
        let lost_reason = Arc::new(Mutex::new(None));
        let uncaptured_error = Arc::new(Mutex::new(None));
        let callback_error = Arc::clone(&uncaptured_error);
        device.on_uncaptured_error(Arc::new(move |error| {
            let mut cause = callback_error.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cause.is_none() { *cause = Some(error.to_string()); }
        }));
        let callback_reason = Arc::clone(&lost_reason);
        device.set_device_lost_callback(move |reason, message| {
            *callback_reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(format!("{reason:?}: {message}"));
        });
        #[cfg(not(target_arch = "wasm32"))]
        let pipeline_cache = driver_cache::open(&device, &adapter_info, "ctb");
        Ok(WebGpuShared {
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_cache,
            _instance: instance,
            #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
            adapter,
            device,
            queue,
            adapter_info,
            lost_reason,
            uncaptured_error,
            modules: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            #[cfg(not(target_arch = "wasm32"))]
            prewarm_started: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn from_shared(shared: Arc<WebGpuShared>, device_requests: u64) -> Self {
        Self(Arc::new(WebGpuResources {
            shared,
            uniforms: Mutex::new(HashMap::new()),
            geometry_buffers: Mutex::new(GeometryBufferPool::default()),
            geometry_static_buffers: Mutex::new(HashMap::new()),
            prepared_geometry_buffers: Mutex::new(PreparedGeometryBufferPool::default()),
            spectral_resident: Mutex::new(None),
            resident_fock_diis: Mutex::new(None),
            gxtb_scf_fock: Mutex::new(None),
            gxtb_potential: Mutex::new(None),
            gxtb_resident_density_fock: Mutex::new(None),
            gxtb_geometry_signature: Mutex::new(None),
            gxtb_resident_scf: Mutex::new(None),
            gxtb_restart_density: Mutex::new(None),
            gxtb_independent_density: Mutex::new(None),
            gxtb_last_resident_cycles: Mutex::new(None),
            telemetry: Arc::new(WebGpuTelemetry::new(
                cfg!(test) || crate::diagnostics::flag("TB_DEBUG_WEBGPU_TELEMETRY"),
                device_requests,
            )),
            readback_pool: Arc::new(Mutex::new(ReadbackPool::default())),
        }))
    }

    pub(crate) fn finite_basis_reader(&self) -> WebGpuReader {
        WebGpuReader(Arc::downgrade(&self.0))
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn request_blocking() -> Result<Self> {
        Self::request_blocking_with_selector(&gxtb::scf::AdapterSelector::Default)
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn request_blocking_with_selector(selector: &gxtb::scf::AdapterSelector) -> Result<Self> {
        {
            let shared = WEBGPU_SHARED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = shared.get(selector) {
                if existing.check_health().is_ok() {
                    return Ok(Self::from_shared(Arc::clone(existing), 0));
                }
            }
        }
        let created = Arc::new(crate::browser::block_on(Self::request_shared(selector))?);
        let mut shared = WEBGPU_SHARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        shared.insert(selector.clone(), Arc::clone(&created));
        Ok(Self::from_shared(created, 1))
    }

    /// Request a native calculation context backed by the process-shared device.
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(test)]
    pub(crate) fn request_blocking() -> Result<Self> {
        Self::request_blocking_with_selector(&gxtb::scf::AdapterSelector::Default)
    }

    /// Request a native context pinned to one physical adapter.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn request_blocking_with_selector(
        selector: &gxtb::scf::AdapterSelector,
    ) -> Result<Self> {
        let (shared, started) = Self::shared_device(selector)?;
        let context = Self::from_shared(shared, u64::from(started.is_some()));
        if let Some(started) = started {
            context
                .telemetry
                .record_device_initialization(started.elapsed());
        }
        Ok(context)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn shared_device(
        selector: &gxtb::scf::AdapterSelector,
    ) -> Result<(Arc<WebGpuShared>, Option<std::time::Instant>)> {
        let mut shared = WEBGPU_SHARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = shared.get(selector) {
            if existing.check_health().is_ok() {
                return Ok((Arc::clone(existing), None));
            }
        }
        shared.remove(selector);
        let started = std::time::Instant::now();
        let created = Arc::new(pollster::block_on(Self::request_shared(selector))?);
        shared.insert(selector.clone(), Arc::clone(&created));
        Ok((created, Some(started)))
    }

    /// Create a calculation session sharing the device and pipeline cache while
    /// owning independent resident graphs, staging storage, and telemetry.
    pub(crate) fn fork_session(&self) -> Self {
        Self::from_shared(Arc::clone(&self.shared), 0)
    }

    #[cfg(test)]
    pub(crate) fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Compile every registered entry through the selected WebGPU backend.
    #[cfg(test)]
    pub(crate) async fn validate_all_pipelines(&self) -> Result<()> {
        for kernel in wgsl_kernels() {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _pipeline = self.pipeline(kernel);
            if let Some(error) = scope.pop().await {
                return Err(Error::External(format!(
                    "WebGPU pipeline validation failed for {}/{}: {error}",
                    kernel.source_name, kernel.entry_point
                )));
            }
        }
        Ok(())
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn validate_all_pipelines_blocking(&self) -> Result<()> {
        pollster::block_on(self.validate_all_pipelines())
    }

    fn pipeline(&self, kernel: WgslKernelSource) -> wgpu::ComputePipeline {
        let (pipeline, compiled) = self
            .shared
            .pipeline(kernel)
            .unwrap_or_else(|err| panic!("{err}"));
        if compiled {
            self.telemetry.record_pipeline_compilation();
        }
        pipeline
    }
}

impl WebGpuResources {
    pub(crate) fn reclaim_resources(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            });
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }
}

impl WebGpuContext {
    /// Explicit installation waits for each shared pipeline, including any
    /// compilation already in progress. No geometry or SCF graph is needed.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prepare_resident(
        backend: wgpu::Backend,
        selector: &gxtb::scf::AdapterSelector,
    ) -> Result<(usize, wgpu::Device, wgpu::Queue)> {
        let (shared, _) = Self::shared_device(selector)?;
        if shared.adapter_info.device_type == wgpu::DeviceType::Cpu {
            return Err(Error::InvalidInput(format!(
                "xTB preparation requires a hardware GPU, selected {:?}",
                shared.adapter_info.name
            )));
        }
        if shared.adapter_info.backend != backend {
            return Err(Error::InvalidInput(format!(
                "xTB requested {backend:?}, selected {:?}",
                shared.adapter_info.backend
            )));
        }
        let mut prepared = 0;
        for entry in RESIDENT_GXTB_KERNELS {
            let kernel = find_kernel(entry)?;
            shared.pipeline(kernel).map_err(Error::External)?;
            shared
                .check_health()
                .map_err(|err| Error::External(format!("{entry}: {err}")))?;
            prepared += 1;
        }
        shared
            .prewarm_started
            .store(true, std::sync::atomic::Ordering::Release);
        driver_cache::save::<true>(&shared.pipeline_cache)
            .map_err(|err| Error::External(format!("cannot save xTB GPU pipeline cache: {err}")))?;
        Ok((prepared, shared.device.clone(), shared.queue.clone()))
    }

    /// Compile the resident g-xTB kernels on background threads, once per
    /// device. Driver compilation then overlaps host setup and earlier device
    /// stages instead of running serially inside the first command encoding.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prewarm_resident_gxtb_pipelines(&self) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        if self.shared.prewarm_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let next = Arc::new(AtomicUsize::new(0));
        let running = Arc::new(AtomicUsize::new(0));
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 8);
        running.store(workers, Ordering::Release);
        for _ in 0..workers {
            let shared = Arc::clone(&self.shared);
            let next = Arc::clone(&next);
            let running = Arc::clone(&running);
            std::thread::spawn(move || {
                while let Some(entry) = RESIDENT_GXTB_KERNELS.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Ok(kernel) = find_kernel(entry) {
                        let _ = shared.pipeline(kernel);
                    }
                }
                // The last prewarm worker persists the driver cache; failures only
                // cost a cold compile in a later process.
                if running.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let _ = driver_cache::save::<false>(&shared.pipeline_cache);
                }
            });
        }
    }
}

impl WebGpuShared {
    fn shader_module(&self, kernel: WgslKernelSource) -> ShaderResult<wgpu::ShaderModule> {
        // Several legacy filenames can refer to one native Slang module.
        let slot = Arc::clone(
            self.modules
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(kernel.module_index)
                .or_default(),
        );
        slot.get_or_init(|| self.create_shader_module(kernel)).clone()
    }

    fn create_shader_module(&self, kernel: WgslKernelSource) -> ShaderResult<wgpu::ShaderModule> {
        // wgpu validates SPIR-V with Naga. On Apple, Naga emits Metal Shading Language.
        let source = match kernel.shader_source()? {
            tb_shaders::ShaderSource::Wgsl(text) => wgpu::ShaderSource::Wgsl(Cow::Borrowed(text)),
            #[cfg(any(not(target_arch = "wasm32"), feature = "precompiled-shaders"))]
            tb_shaders::ShaderSource::SpirV(bytes) => {
                spirv::source(&self.device, kernel.source_name, bytes)
            }
            #[cfg(all(target_arch = "wasm32", not(feature = "precompiled-shaders")))]
            tb_shaders::ShaderSource::SpirV(_) => panic!("The browser catalog requires WGSL"),
        };
        Ok(self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kernel.source_name),
                source,
            }))
    }

    /// Return the cached pipeline and whether this call compiled it.
    fn pipeline(&self, kernel: WgslKernelSource) -> ShaderResult<(wgpu::ComputePipeline, bool)> {
        let slot = Arc::clone(
            self.pipelines
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry((kernel.source_name, kernel.entry_point))
                .or_default(),
        );
        let mut compiled = false;
        let pipeline = slot
            .get_or_init(|| {
                compiled = true;
                Ok(self.compile_pipeline(kernel, &self.shader_module(kernel)?))
            })
            .clone()?;
        Ok((pipeline, compiled))
    }

    fn compile_pipeline(
        &self,
        kernel: WgslKernelSource,
        module: &wgpu::ShaderModule,
    ) -> wgpu::ComputePipeline {
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.entry_point),
                layout: None,
                module,
                entry_point: Some(kernel.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    // WebAssembly always keeps WebGPU workgroup initialization.
                    zero_initialize_workgroup_memory: cfg!(target_arch = "wasm32")
                        || !kernel.initializes_workgroup_memory,
                    ..Default::default()
                },
                #[cfg(not(target_arch = "wasm32"))]
                cache: self.pipeline_cache.as_ref().map(|(cache, _)| cache),
                #[cfg(target_arch = "wasm32")]
                cache: None,
            })
    }
}

impl WebGpuContext {
    fn allocate_buffer(&self, descriptor: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(descriptor);
        self.telemetry.record_buffer_allocation(buffer.size());
        buffer
    }

    fn allocate_buffer_init(
        &self,
        descriptor: &wgpu::util::BufferInitDescriptor<'_>,
    ) -> wgpu::Buffer {
        #[cfg(test)]
        if std::env::var_os("CTB_TEST_WEBGPU_UPLOAD_TRACE").is_some() {
            eprintln!("GPU_INITIALIZATION bytes={} label={:?}",descriptor.contents.len(),descriptor.label);
        }
        let buffer = self.device.create_buffer_init(descriptor);
        self.telemetry.record_buffer_allocation(buffer.size());
        self.telemetry
            .record_initialization(descriptor.contents.len());
        buffer
    }

    fn create_buffer(&self, descriptor: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
        if let Some(label) = descriptor.label.filter(|label| {
            geometry_reusable_label(label)
                && !prepared_geometry_output_label(label)
                && !descriptor
                    .usage
                    .intersects(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE)
        }) {
            let mut pool = self
                .geometry_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = pool.entry_mut(label, descriptor.size, descriptor.usage.bits());
            let index = entry.cursor;
            entry.cursor += 1;
            if let Some(buffer) = entry.buffers.get(index) {
                return buffer.clone();
            }
            let buffer = self.allocate_buffer(descriptor);
            entry.buffers.push(buffer.clone());
            entry.small_contents.push(None);
            return buffer;
        }
        self.allocate_buffer(descriptor)
    }

    fn create_buffer_init(
        &self,
        descriptor: &wgpu::util::BufferInitDescriptor<'_>,
    ) -> wgpu::Buffer {
        if let Some(label) = descriptor
            .label
            .filter(|label| geometry_reusable_label(label))
        {
            const MAX_EXACT_SHADOW_BYTES: usize = 64 * 1024;
            let usage = descriptor.usage | wgpu::BufferUsages::COPY_DST;
            let mut pool = self
                .geometry_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = pool.entry_mut(label, descriptor.contents.len() as u64, usage.bits());
            let index = entry.cursor;
            entry.cursor += 1;
            if let Some(buffer) = entry.buffers.get(index).cloned() {
                let unchanged = entry
                    .small_contents
                    .get(index)
                    .and_then(Option::as_deref)
                    .is_some_and(|previous| previous == descriptor.contents);
                if !unchanged && descriptor.contents.len() <= MAX_EXACT_SHADOW_BYTES {
                    if let Some(previous) = entry.small_contents[index].as_deref_mut() {
                        previous.copy_from_slice(descriptor.contents);
                    } else {
                        entry.small_contents[index] = Some(descriptor.contents.into());
                    }
                }
                drop(pool);
                if !unchanged {
                    self.write_buffer(&buffer, 0, descriptor.contents);
                }
                return buffer;
            }
            let reusable = wgpu::util::BufferInitDescriptor {
                label: descriptor.label,
                contents: descriptor.contents,
                usage,
            };
            let buffer = self.allocate_buffer_init(&reusable);
            entry.buffers.push(buffer.clone());
            entry.small_contents.push(
                (descriptor.contents.len() <= MAX_EXACT_SHADOW_BYTES)
                    .then(|| descriptor.contents.into()),
            );
            return buffer;
        }
        self.allocate_buffer_init(descriptor)
    }

    fn create_uniform<T: Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        // Geometry-owned uniforms are mutable across a same-topology update and
        // are occurrence-indexed by the geometry pool. Other small immutable
        // payloads remain content-addressed.
        const MAX_ENTRIES: usize = 4096;
        const MAX_PAYLOAD: usize = 256;
        let contents = bytemuck::bytes_of(value);
        let descriptor = wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        };
        if geometry_reusable_label(label) {
            return self.create_buffer_init(&descriptor);
        }
        if contents.len() > MAX_PAYLOAD {
            return self.create_buffer_init(&descriptor);
        }
        let mut uniforms = self
            .uniforms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(buffer) = uniforms.get(contents) {
            return buffer.clone();
        }
        let buffer = self.create_buffer_init(&descriptor);
        if uniforms.len() == MAX_ENTRIES {
            // Dropping cache handles leaves bind groups and pending commands
            // holding their own handles. No cached buffer is ever overwritten.
            uniforms.clear();
        }
        uniforms.insert(contents.into(), buffer.clone());
        buffer
    }

    fn create_geometry_static_storage_with<T: Pod>(
        &self,
        label: &str,
        key: &[u8],
        len: usize,
        build: impl FnOnce() -> Result<Vec<T>>,
    ) -> Result<wgpu::Buffer> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            Error::InvalidInput(format!(
                "WebGPU static storage buffer {label} size overflows usize"
            ))
        })?;
        if bytes == 0 {
            return Err(Error::InvalidInput(format!(
                "WebGPU static storage buffer {label} cannot be empty"
            )));
        }
        let mut cache = self
            .geometry_static_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = cache.get(label) {
            if entry.size == bytes as u64 && entry.key.as_ref() == key {
                return Ok(entry.buffer.clone());
            }
        }
        let values = build()?;
        if values.len() != len {
            return Err(Error::InvalidInput(format!(
                "WebGPU static storage buffer {label} built {} values, expected {len}",
                values.len()
            )));
        }
        let buffer = self.allocate_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::STORAGE,
        });
        cache.insert(
            label.to_owned(),
            GeometryStaticBufferEntry {
                key: key.into(),
                size: bytes as u64,
                buffer: buffer.clone(),
            },
        );
        Ok(buffer)
    }

    fn create_storage<T: Pod>(&self, label: &str, values: &[T]) -> Result<wgpu::Buffer> {
        if values.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU storage buffer {label} cannot be empty"
            )));
        }
        Ok(self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE,
        }))
    }

    fn create_storage_mutable<T: Pod>(&self, label: &str, values: &[T]) -> Result<wgpu::Buffer> {
        if values.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU mutable storage buffer {label} cannot be empty"
            )));
        }
        Ok(self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        }))
    }

    fn create_mutable_storage<T: Pod>(&self, label: &str, values: &[T]) -> Result<wgpu::Buffer> {
        if values.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU mutable storage buffer {label} cannot be empty"
            )));
        }
        Ok(self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        }))
    }

    fn create_mutable_readback_storage<T: Pod>(
        &self,
        label: &str,
        values: &[T],
    ) -> Result<wgpu::Buffer> {
        if values.is_empty() {
            return Err(Error::InvalidInput(format!(
                "WebGPU mutable readback storage buffer {label} cannot be empty"
            )));
        }
        Ok(self.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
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
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        if prepared_geometry_output_label(label) {
            let mut pool = self
                .prepared_geometry_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let usage_bits = usage.bits();
            let needs_rebuild = pool
                .entries
                .get(label)
                .is_none_or(|entry| entry.size != bytes as u64 || entry.usage != usage_bits);
            if needs_rebuild {
                let descriptor = wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes as u64,
                    usage,
                    mapped_at_creation: false,
                };
                let buffer = self.allocate_buffer(&descriptor);
                pool.entries.insert(
                    label.to_string(),
                    PreparedGeometryBufferEntry {
                        size: bytes as u64,
                        usage: usage_bits,
                        buffer,
                    },
                );
            }
            return Ok(pool
                .entries
                .get(label)
                .expect("prepared geometry buffer inserted above")
                .buffer
                .clone());
        }
        Ok(self.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes as u64,
            usage,
            mapped_at_creation: false,
        }))
    }

    fn encode_dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
    ) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_dispatch_with_cursor(encoder, kernel, bindings, workgroups, &mut cursor);
    }

    fn encode_dispatch_with_cursor(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(kernel.entry_point),
            ..Default::default()
        });
        self.encode_dispatch_in_pass_with_cursor(&mut pass, kernel, bindings, workgroups, cursor);
    }

    fn encode_dispatch_in_pass_with_cursor(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        check_workgroup_dimensions(kernel.entry_point, workgroups)
            .unwrap_or_else(|message| panic!("{message}"));
        if cursor.record_cycle_dispatch(self, pass, kernel, bindings, workgroups) {
            return;
        }
        let pipeline = self.pipeline(kernel);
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
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        cursor.dispatch(pass, workgroups);
        self.telemetry.record_dispatch();
    }

    #[inline]
    fn submit(&self, command_buffer: wgpu::CommandBuffer) -> wgpu::SubmissionIndex {
        self.telemetry.record_submission();
        self.queue.submit(Some(command_buffer))
    }

    #[inline]
    fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        self.telemetry.record_upload(bytes.len());
        self.queue.write_buffer(buffer, offset, bytes);
    }

    #[cfg(test)]
    pub(crate) fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    #[cfg(test)]
    pub(crate) fn telemetry_snapshot(&self) -> WebGpuTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub(crate) fn lifetime_telemetry(&self) -> Option<WebGpuTelemetrySnapshot> {
        self.telemetry.lifetime_snapshot()
    }

    #[cfg(test)]
    fn dispatch(
        &self,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
    ) -> wgpu::SubmissionIndex {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(kernel.entry_point),
            });
        self.encode_dispatch(&mut encoder, kernel, bindings, workgroups);
        self.submit(encoder.finish())
    }

    fn acquire_readback_staging(&self, total_bytes: usize, label: &str) -> ReadbackStaging {
        let mut pool = self
            .readback_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.reclaim_completed();
        if let Some(index) = pool
            .free
            .iter()
            .enumerate()
            .filter(|(_, staging)| staging.capacity >= total_bytes)
            .min_by_key(|(_, staging)| staging.capacity)
            .map(|(index, _)| index)
        {
            self.telemetry.record_staging_reuse();
            return pool.free.swap_remove(index);
        }
        drop(pool);
        self.telemetry.record_staging_allocation();
        ReadbackStaging {
            buffer: self.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: total_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity: total_bytes,
            signal: Arc::new(ReadbackSignal::new()),
        }
    }

    fn readback_layout<'a>(
        &self,
        sources: impl ExactSizeIterator<Item = (&'a wgpu::Buffer, u64, usize)>,
        label: &str,
    ) -> Result<([Range<usize>; MAX_READBACK_RANGES], usize, usize, usize)> {
        let count = sources.len();
        if count == 0 || count > MAX_READBACK_RANGES {
            return Err(Error::InvalidInput(format!(
                "WebGPU asynchronous readback {label} requires 1..={MAX_READBACK_RANGES} sources"
            )));
        }
        let alignment = wgpu::MAP_ALIGNMENT.max(wgpu::COPY_BUFFER_ALIGNMENT) as usize;
        let mut ranges = std::array::from_fn(|_| 0..0);
        let mut payload_bytes = 0usize;
        let mut total_bytes = 0usize;
        for (index, (source, offset, bytes)) in sources.enumerate() {
            if bytes == 0 || bytes % wgpu::COPY_BUFFER_ALIGNMENT as usize != 0 {
                return Err(Error::InvalidInput(format!(
                    "WebGPU batched readback {label} has invalid byte count {bytes}"
                )));
            }
            if offset % wgpu::COPY_BUFFER_ALIGNMENT != 0
                || offset.checked_add(bytes as u64).is_none_or(|end| end > source.size())
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU batched readback {label} has invalid source range {offset} + {bytes}"
                )));
            }
            payload_bytes = payload_bytes.checked_add(bytes).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "WebGPU batched readback {label} payload size overflows usize"
                ))
            })?;
            let start = align_up(total_bytes, alignment).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "WebGPU batched readback {label} offset overflows usize"
                ))
            })?;
            let end = start.checked_add(bytes).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "WebGPU batched readback {label} size overflows usize"
                ))
            })?;
            ranges[index] = start..end;
            total_bytes = end;
        }
        total_bytes = align_up(total_bytes, alignment).ok_or_else(|| {
            Error::InvalidInput(format!(
                "WebGPU batched readback {label} mapped size overflows usize"
            ))
        })?;
        Ok((ranges, count, payload_bytes, total_bytes))
    }

    fn begin_readback_many_after_submit(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: &str,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_ranges(
            None,
            sources.iter().map(|&(buffer, bytes)| (buffer, 0, bytes)),
            std::iter::empty(),
            Cow::Owned(label.to_string()),
        )
    }

    fn begin_readback_many_impl(
        &self,
        encoder: wgpu::CommandEncoder,
        sources: &[(&wgpu::Buffer, usize)],
        commands: Vec<wgpu::CommandBuffer>,
        label: Cow<'static, str>,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_ranges(
            Some(encoder),
            sources.iter().map(|&(buffer, bytes)| (buffer, 0, bytes)),
            commands,
            label,
        )
    }

    /// Each range specifies the source buffer, byte offset and byte count.
    /// A draining iterator lets repeated submissions reuse the command vector.
    fn begin_readback_ranges<'a>(
        &self,
        encoder: Option<wgpu::CommandEncoder>,
        sources: impl ExactSizeIterator<Item = (&'a wgpu::Buffer, u64, usize)> + Clone,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        label: Cow<'static, str>,
    ) -> Result<ReadbackTicket> {
        let (ranges, range_count, payload_bytes, total_bytes) =
            self.readback_layout(sources.clone(), &label)?;
        self.telemetry.record_readback(payload_bytes, total_bytes);
        let staging = self.acquire_readback_staging(total_bytes, &label);
        staging.signal.arm(&label)?;
        let encode_started = crate::time::Instant::now();
        let mut encoder = encoder.unwrap_or_else(|| {
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&label),
            })
        });
        for (index, (source, offset, bytes)) in sources.enumerate() {
            encoder.copy_buffer_to_buffer(
                source,
                offset,
                &staging.buffer,
                ranges[index].start as u64,
                bytes as u64,
            );
        }
        let command_buffer = encoder.finish();
        let signal = Arc::clone(&staging.signal);
        command_buffer.map_buffer_on_submit(
            &staging.buffer,
            wgpu::MapMode::Read,
            0..total_bytes as u64,
            move |result| signal.complete(result),
        );
        self.telemetry.record_submission();
        let submission = self
            .queue
            .submit(commands.into_iter().chain(std::iter::once(command_buffer)));
        self.telemetry.record_encode_time(encode_started.elapsed());
        Ok(ReadbackTicket {
            shared: Arc::clone(&self.shared),
            telemetry: Arc::clone(&self.telemetry),
            pool: Arc::clone(&self.readback_pool),
            staging: Some(staging),
            ranges,
            range_count,
            total_bytes,
            submission,
            label,
            mapped: false,
        })
    }

    fn begin_readback_many(
        &self,
        encoder: wgpu::CommandEncoder,
        sources: &[(&wgpu::Buffer, usize)],
        label: &str,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_many_impl(encoder, sources, Vec::new(), Cow::Owned(label.to_string()))
    }

    fn readback_many<R>(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: &str,
        decode: impl FnOnce(&[&[u8]]) -> Result<R>,
    ) -> Result<R> {
        if sources.is_empty() {
            return decode(&[]);
        }
        self.begin_readback_many_after_submit(sources, label)?
            .finish(decode)
    }

    fn readback<T: Pod>(&self, source: &wgpu::Buffer, len: usize, label: &str) -> Result<Vec<T>> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(|| {
            Error::InvalidInput(format!("WebGPU readback {label} size overflows usize"))
        })?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        self.readback_many(&[(source, bytes)], label, |slices| {
            pod_vec_from_bytes(slices[0], len, label)
        })
    }

    /// Keep the active scratch cursors until preparation needs scratch or commits.
    pub(crate) fn begin_gxtb_geometry_update(&self) {
        self.geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rewind_pending = true;
        let signature = *self
            .gxtb_geometry_signature
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pool = self
            .prepared_geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.previous_signature = signature;
        pool.pending = true;
    }

    /// A staged coordinate update has not changed the active graph or its scratch.
    pub(crate) fn abort_gxtb_geometry_update(&self) {
        let previous = {
            let mut pool = self
                .prepared_geometry_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.pending = false;
            pool.finite_update = None;
            pool.previous_signature.take()
        };
        let untouched = {
            let mut scratch = self.geometry_buffers.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let untouched = std::mem::take(&mut scratch.rewind_pending);
            if !untouched {
                scratch.rewind();
            }
            untouched
        };
        let mut current = self.gxtb_geometry_signature.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = *current != previous;
        *current = previous;
        drop(current);
        if changed || !untouched {
            self.reset_gxtb_scf_resident();
        }
    }

    /// Publish new coordinates only after all fallible preparation succeeds.
    pub(crate) fn commit_gxtb_geometry_update(&self) {
        let mut pool = self
            .prepared_geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !pool.pending {
            return;
        }
        pool.pending = false;
        pool.previous_signature = None;
        let update = pool.finite_update.take();
        drop(pool);
        if let Some(update) = update {
            update.commit(self);
        }
        // A replay changes every geometry product without changing buffer identity.
        *self.gxtb_geometry_signature.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.reset_gxtb_scf_resident();
        let mut scratch = self.geometry_buffers.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if scratch.rewind_pending {
            scratch.rewind();
        }
    }

    /// Retain resident SCF resources for one authoritative prepared graph.
    /// A changed graph identity invalidates every geometry-dependent device buffer.
    pub(crate) fn ensure_gxtb_geometry_signature(&self, signature: u64) {
        let changed = {
            let mut current = self
                .gxtb_geometry_signature
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *current == Some(signature) {
                false
            } else {
                *current = Some(signature);
                true
            }
        };
        if changed {
            self.reset_gxtb_scf_resident();
        }
    }

    /// Invalidate geometry products while retaining compatible algebra work and pipelines.
    pub(crate) fn reset_gxtb_scf_resident(&self) {
        let previous = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(graph) = previous {
            *self
                .gxtb_restart_density
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((
                graph.density().clone(),
                graph.final_density_beta().cloned(),
            ));
            graph.retain_algebra(self);
        }
        *self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

}

mod block_jacobi;
pub(crate) use block_jacobi::resident_block_jacobi_sweep_budget;
mod diis;
mod eigensolver;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_kfock.rs"]
mod gxtb_kfock;
pub(crate) use gxtb_kfock::{GxtbKfockShellMetaF32, KfockPairBase};
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_mulliken.rs"]
mod gxtb_mulliken;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_pair.rs"]
mod gxtb_pair;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_periodic.rs"]
mod gxtb_periodic;
pub(crate) use gxtb_periodic::PeriodicTrialIntegrals;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_potential.rs"]
mod gxtb_potential;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_prepared.rs"]
mod gxtb_prepared;
#[cfg(feature = "webgpu")]
pub(crate) use gxtb_prepared::GxtbOneElectronResident;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_d4.rs"]
mod gxtb_resident_d4;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_fock.rs"]
mod gxtb_resident_fock;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_repulsion.rs"]
mod gxtb_resident_repulsion;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_response.rs"]
mod gxtb_resident_response;
pub(crate) use gxtb_resident_response::PeriodicD4;
pub(crate) use gxtb_resident_d4::ScfDispersion;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs"]
mod gxtb_resident_scf;
pub(crate) use gxtb_resident_scf::GxtbResidentScfExecutionInputF32;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_scf.rs"]
pub(crate) mod gxtb_scf;
mod resident_dispatch;
mod occupied;
mod stage_timing;

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    debug_assert!(alignment > 0);
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
}

fn pod_slice_from_bytes<'a, T: Pod>(bytes: &'a [u8], len: usize, label: &str) -> Result<&'a [T]> {
    let expected = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        Error::InvalidInput(format!("WebGPU readback {label} size overflows usize"))
    })?;
    if bytes.len() != expected {
        return Err(Error::InvalidInput(format!(
            "WebGPU readback {label} returned {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    bytemuck::try_cast_slice::<u8, T>(bytes)
        .map_err(|error| Error::External(format!("cast WebGPU readback {label}: {error}")))
}

fn pod_vec_from_bytes<T: Pod>(bytes: &[u8], len: usize, label: &str) -> Result<Vec<T>> {
    pod_slice_from_bytes::<T>(bytes, len, label).map(<[T]>::to_vec)
}

/// Cold molecular guesses read the constrained charge from the prepared EEQBC state.
#[derive(Clone, Copy)]
pub(crate) struct MolecularSeed<'a> {
    pub(crate) one: &'a GxtbOneElectronResident,
    pub(crate) eeqbc: bool,
    pub(crate) moments: Option<&'a [f64]>,
}

impl MolecularSeed<'_> {
    fn encode(
        self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        mulliken: &gxtb_mulliken::GxtbMullikenGraph,
    ) -> Result<()> {
        let geometry = self.one.periodic_geometry.as_ref()
            .filter(|g| g.finite_ranges.is_some())
            .ok_or_else(|| Error::InvalidInput("missing molecular seed geometry".into()))?;
        let retained = context.gxtb_potential.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let plan = retained.as_ref().and_then(|p| p.finite_plan.as_ref()).filter(|p| {
            std::ptr::eq(p.geometry.as_ptr(), geometry.as_ref())
        }).ok_or_else(|| Error::InvalidInput("molecular seed and potential geometry differ".into()))?;
        let n = to_u32(mulliken.atom_count, "molecular seed atom count")?;
        let moments = self.moments.map(|values| {
            let packed = values.iter().map(|&v| v as f32).collect::<Vec<_>>();
            if packed.len() != mulliken.atom_count || packed.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidInput("invalid molecular magnetic seed".into()));
            }
            context.create_storage("molecular magnetic seed", &packed)
        }).transpose()?;
        let params = context.create_uniform("molecular initial populations",
            &[n, u32::from(self.eeqbc), u32::from(moments.is_some()), 0]);
        context.encode_dispatch(encoder, find_kernel("gxtb_molecular_seed_main")?, &[
            (5, &mulliken.reference_shell), (6, &mulliken.reference_atom),
            (7, &mulliken.shell_output), (8, &mulliken.atom_output),
            (9, &params), (10, geometry.descriptors.eeqbc_states()), (11, &plan.laws),
            (12, moments.as_ref().unwrap_or(&mulliken.reference_atom)),
        ], [n.div_ceil(64), 1, 1]);
        Ok(())
    }
}

/// Average the f32 rounding asymmetry out of a downloaded symmetric matrix.
///
/// Host derivative kernels detect symmetric density, W, and overlap within
/// f64 roundoff and otherwise take their slower general-matrix branches.
pub(crate) fn symmetrize_device_matrix(matrix: &mut ndarray::Array2<f64>) {
    let n = matrix.nrows();
    debug_assert_eq!(n, matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            let value = 0.5 * (matrix[[row, col]] + matrix[[col, row]]);
            matrix[[row, col]] = value;
            matrix[[col, row]] = value;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn resident_pipeline_catalog() {
    let mut seen = std::collections::BTreeSet::new();
    for entry in RESIDENT_GXTB_KERNELS {
        let kernel = find_kernel(entry).unwrap();
        assert!(
            seen.insert((kernel.source_name, kernel.entry_point)),
            "{entry}"
        );
    }
}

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

const PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION: u32 = 65_535;

#[inline]
fn div_ceil(value: u32, divisor: u32) -> u32 {
    value.div_ceil(divisor)
}

/// Every dispatch dimension must fit the portable per-dimension limit; flat
/// element counts go through [`linear_workgroups_2d`] and a 2D-aware shader.
fn check_workgroup_dimensions(label: &str, workgroups: [u32; 3]) -> Result<()> {
    if workgroups
        .iter()
        .any(|&count| count > PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION)
    {
        return Err(Error::InvalidInput(format!(
            "{label} dispatch {workgroups:?} exceeds {PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION} workgroups per dimension"
        )));
    }
    Ok(())
}

/// Tile a logical one-workgroup-per-record domain across two portable WebGPU
/// dispatch dimensions. Matching shaders flatten `workgroup_id.xy` with the
/// same fixed X stride. WebGPU guarantees at least 65,535 workgroups per
/// dimension, so this avoids adapter-specific large-X dispatch failures.
#[inline]
fn linear_workgroups_2d(count: u32) -> [u32; 3] {
    if count == 0 {
        return [0, 1, 1];
    }
    let x = count.min(PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    [x, div_ceil(count, x), 1]
}
