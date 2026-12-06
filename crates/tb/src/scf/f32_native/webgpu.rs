use super::{wgsl_kernels, ConditionedMetricF32, PairGeometryF32, WgslKernelSource};
use crate::error::{Error, Result};
use crate::xtb::gxtb;
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::size_of;
use std::ops::{Deref, Range};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use wgpu::util::{DeviceExt, StagingBelt};
#[cfg(target_arch = "wasm32")]
use crate::browser::block_on;
#[cfg(not(target_arch = "wasm32"))]
use pollster::block_on;

const UPLOAD_BELT_CHUNK_SIZE: u64 = 1 << 20;
// Resident terminal state, parity/energy components, weighted density and timestamps.
const MAX_READBACK_RANGES: usize = 24;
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
}

impl<'a> ResidentDispatchCursor<'a> {
    pub(super) fn direct() -> Self {
        Self {
            mode: ResidentDispatchMode::Direct,
            count: 0,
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

    // Nested solver work is restored only by its parent-gated init dispatch.
    // Every terminal solver state clears it, so a stopped parent cannot revive it.
    pub(super) fn dispatch_subproblem(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        buffer: &wgpu::Buffer,
        offset: u64,
    ) {
        pass.dispatch_workgroups_indirect(buffer, offset);
        if let ResidentDispatchMode::Indirect { next_offset, .. } = &mut self.mode {
            *next_offset += DISPATCH_INDIRECT_ARGUMENT_BYTES;
        }
        self.count += 1;
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }
}

mod telemetry;
mod completion;
#[cfg(feature = "wgxtb")]
mod wgxtb;
#[cfg(feature = "wgxtb")]
pub(crate) use wgxtb::{WgxtbGpu, ResidentPhysicalInput, CcFragment, ResidentCcInput, ResidentCcOutput,
    ResidentMatched, ResidentMatchedInput, ResidentMatchedResult};
use telemetry::WebGpuTelemetry;
pub(crate) use telemetry::WebGpuTelemetrySnapshot;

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

struct ProjectorResident {
    n: usize,
    m: usize,
    channels: usize,
    params: wgpu::Buffer,
    q: Vec<wgpu::Buffer>,
    occupations: Vec<wgpu::Buffer>,
    output: Vec<wgpu::Buffer>,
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

pub(crate) struct WebGpuShared {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    lost_reason: Arc<Mutex<Option<String>>>,
    uncaptured_error: Arc<Mutex<Option<String>>>,
    #[cfg(not(feature = "precompiled-shaders"))]
    modules: Mutex<HashMap<&'static str, wgpu::ShaderModule>>,
    #[cfg(feature = "precompiled-shaders")]
    modules: Mutex<HashMap<(&'static str, &'static str), wgpu::ShaderModule>>,
    pipelines: Mutex<HashMap<(&'static str, &'static str), wgpu::ComputePipeline>>,
}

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
}

impl GeometryBufferPool {
    fn entry_mut(&mut self, label: &str, size: u64, usage: u32) -> &mut GeometryBufferEntry {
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

    pub(super) fn settle_decode<R>(
        &mut self,
        decode: impl FnOnce(&[&[u8]]) -> Result<R>,
    ) -> Result<R> {
        self.ensure_mapped()?;
        self.decode_mapped(decode)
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

    fn finish_discard(self) -> Result<()> {
        self.finish(|_| Ok(()))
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
pub(crate) struct WebGpuContext {
    shared: Arc<WebGpuShared>,
    // Immutable parameters survive geometry invalidation. Keys include every
    // byte and the length; equal payloads are safe across uniform layouts.
    uniforms: Mutex<HashMap<Box<[u8]>, wgpu::Buffer>>,
    geometry_buffers: Mutex<GeometryBufferPool>,
    geometry_static_buffers: Mutex<HashMap<String, GeometryStaticBufferEntry>>,
    prepared_geometry_buffers: Mutex<PreparedGeometryBufferPool>,
    projector_resident: Mutex<Option<ProjectorResident>>,
    spectral_resident: Mutex<Option<eigensolver::ScfSpectralResident>>,
    resident_fock_diis: Mutex<Option<diis::ResidentFockDiisGraph>>,
    gxtb_prepared_one_electron: Mutex<Option<gxtb_prepared::GxtbOneElectronResident>>,
    gxtb_scf_fock: Mutex<Option<gxtb_scf::GxtbScfFockResident>>,
    gxtb_potential: Mutex<Option<gxtb_potential::GxtbPotentialResident>>,
    gxtb_fused_potential_fock: Mutex<Option<gxtb_fused::GxtbFusedPotentialFockResident>>,
    gxtb_resident_density_fock: Mutex<Option<gxtb_resident_fock::GxtbResidentDensityFockGraph>>,
    gxtb_geometry_signature: Mutex<Option<u64>>,
    gxtb_resident_scf: Mutex<Option<gxtb_resident_scf::GxtbResidentCanonicalMacrocycle>>,
    gxtb_restart_density: Mutex<Option<(wgpu::Buffer, Option<wgpu::Buffer>)>>,
    gxtb_independent_density: Mutex<Option<crate::fields::ResidentDensity>>,
    gxtb_last_resident_cycles: Mutex<Option<usize>>,
    telemetry: Arc<WebGpuTelemetry>,
    readback_pool: Arc<Mutex<ReadbackPool>>,
    upload_belt: Mutex<StagingBelt>,
}

impl Deref for WebGpuContext {
    type Target = WebGpuShared;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl Drop for WebGpuContext {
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
            .projector_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_prepared_one_electron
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
            .gxtb_fused_potential_fock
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
        let required_features = if std::env::var_os("TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS").is_some()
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
        Ok(WebGpuShared {
            _instance: instance,
            adapter,
            device,
            queue,
            adapter_info,
            lost_reason,
            uncaptured_error,
            modules: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    fn from_shared(shared: Arc<WebGpuShared>, device_requests: u64) -> Self {
        let upload_belt = StagingBelt::new(shared.device.clone(), UPLOAD_BELT_CHUNK_SIZE);
        Self {
            shared,
            uniforms: Mutex::new(HashMap::new()),
            geometry_buffers: Mutex::new(GeometryBufferPool::default()),
            geometry_static_buffers: Mutex::new(HashMap::new()),
            prepared_geometry_buffers: Mutex::new(PreparedGeometryBufferPool::default()),
            projector_resident: Mutex::new(None),
            spectral_resident: Mutex::new(None),
            resident_fock_diis: Mutex::new(None),
            gxtb_prepared_one_electron: Mutex::new(None),
            gxtb_scf_fock: Mutex::new(None),
            gxtb_potential: Mutex::new(None),
            gxtb_fused_potential_fock: Mutex::new(None),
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
            upload_belt: Mutex::new(upload_belt),
        }
    }

    /// Request a high-performance WebGPU adapter and an independent device.
    ///
    /// Native production callers use [`Self::request_blocking`], which shares the
    /// device and compiled pipeline cache across calculation sessions.
    pub(crate) async fn request() -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let started = std::time::Instant::now();
        let context = Self::from_shared(
            Arc::new(Self::request_shared(&gxtb::scf::AdapterSelector::Default).await?),
            1,
        );
        #[cfg(not(target_arch = "wasm32"))]
        context
            .telemetry
            .record_device_initialization(started.elapsed());
        Ok(context)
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
    pub(crate) fn request_blocking() -> Result<Self> {
        Self::request_blocking_with_selector(&gxtb::scf::AdapterSelector::Default)
    }

    /// Request a native context pinned to one physical adapter.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn request_blocking_with_selector(
        selector: &gxtb::scf::AdapterSelector,
    ) -> Result<Self> {
        let mut shared = WEBGPU_SHARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = shared.get(selector) {
            if existing.check_health().is_ok() {
                return Ok(Self::from_shared(Arc::clone(existing), 0));
            }
        }
        shared.remove(selector);
        let started = std::time::Instant::now();
        let created = Arc::new(pollster::block_on(Self::request_shared(selector))?);
        shared.insert(selector.clone(), Arc::clone(&created));
        let context = Self::from_shared(created, 1);
        context
            .telemetry
            .record_device_initialization(started.elapsed());
        Ok(context)
    }

    pub(crate) fn shared_device_identity(&self) -> usize {
        Arc::as_ptr(&self.shared) as usize
    }

    /// Create a calculation session sharing the device and pipeline cache while
    /// owning independent resident graphs, staging storage, and telemetry.
    pub(crate) fn fork_session(&self) -> Self {
        Self::from_shared(Arc::clone(&self.shared), 0)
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

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn validate_all_pipelines_blocking(&self) -> Result<()> {
        pollster::block_on(self.validate_all_pipelines())
    }

    fn shader_module(&self, kernel: WgslKernelSource) -> wgpu::ShaderModule {
        // Direct WGSL contains every entry in the source. build.rs emits one
        // SPIR-V module per entry, so those modules require the complete identity.
        #[cfg(not(feature = "precompiled-shaders"))]
        let module_key = kernel.source_name;
        #[cfg(feature = "precompiled-shaders")]
        let module_key = (kernel.source_name, kernel.entry_point);
        let mut modules = self
            .modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(module) = modules.get(&module_key) {
            return module.clone();
        }
        #[cfg(not(feature = "precompiled-shaders"))]
        let source = wgpu::ShaderSource::Wgsl(Cow::Borrowed(kernel.source));
        #[cfg(feature = "precompiled-shaders")]
        let source = wgpu::ShaderSource::SpirV(Cow::Owned(
            kernel
                .spirv
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("SPIR-V word")))
                .collect(),
        ));
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kernel.source_name),
                source,
            });
        modules.insert(module_key, module.clone());
        module
    }

    fn compile_pipeline(&self, kernel: WgslKernelSource) -> wgpu::ComputePipeline {
        self.telemetry.record_pipeline_compilation();
        let module = self.shader_module(kernel);
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.entry_point),
                layout: None,
                module: &module,
                entry_point: Some(kernel.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    // These native kernels publish every shared value before its
                    // first read. KFOCK fills each consumed depth band on all lanes
                    // before its barrier; unused bands are never read. Clearing
                    // would duplicate those writes, including empty support work.
                    zero_initialize_workgroup_memory: cfg!(target_arch = "wasm32")
                        || !matches!(
                            kernel.entry_point,
                            "block_jacobi_rotation_main"
                                | "block_jacobi_right_main"
                                | "gxtb_kfock_sparse_right_main"
                                | "gxtb_kfock_sparse_transpose_right_main"
                                | "gxtb_kfock_sparse_source_main"
                        ),
                    ..Default::default()
                },
                cache: None,
            })
    }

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

    fn pipeline(&self, kernel: WgslKernelSource) -> wgpu::ComputePipeline {
        let key = (kernel.source_name, kernel.entry_point);
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pipeline) = pipelines.get(&key) {
            return pipeline.clone();
        }
        let pipeline = self.compile_pipeline(kernel);
        pipelines.insert(key, pipeline.clone());
        pipeline
    }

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

    fn encode_upload(
        &self,
        belt: &mut StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
        if !offset.is_multiple_of(alignment) || !(bytes.len() as u64).is_multiple_of(alignment) {
            return Err(Error::InvalidInput(format!(
                "WebGPU staged upload offset {offset} and size {} must be aligned to {alignment}",
                bytes.len()
            )));
        }
        let size = wgpu::BufferSize::new(bytes.len() as u64).ok_or_else(|| {
            Error::InvalidInput("WebGPU staged upload cannot be empty".to_string())
        })?;
        let mut destination = belt.write_buffer(encoder, buffer, offset, size);
        destination.copy_from_slice(bytes);
        drop(destination);
        self.telemetry.record_upload(bytes.len());
        Ok(())
    }

    #[inline]
    fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        self.telemetry.record_upload(bytes.len());
        self.queue.write_buffer(buffer, offset, bytes);
    }

    pub(crate) fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    pub(crate) fn telemetry_snapshot(&self) -> WebGpuTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub(crate) fn lifetime_telemetry(&self) -> Option<WebGpuTelemetrySnapshot> {
        self.telemetry.lifetime_snapshot()
    }

    pub(crate) fn emit_telemetry(&self, label: &str) {
        if !self.telemetry.enabled() {
            return;
        }
        let snapshot = self.telemetry.snapshot();
        eprintln!(
            "DBG_WEBGPU_TELEMETRY label={} device_requests={} pipeline_compilations={} submissions={} dispatches={} hard_waits={} upload_calls={} upload_bytes={} readback_calls={} readback_bytes={} staging_bytes={} staging_allocations={} staging_reuses={} encode_ms={:.3} wait_ms={:.3} decode_ms={:.3}",
            label,
            snapshot.device_requests,
            snapshot.pipeline_compilations,
            snapshot.submissions,
            snapshot.dispatches,
            snapshot.hard_waits,
            snapshot.upload_calls,
            snapshot.upload_bytes,
            snapshot.readback_calls,
            snapshot.readback_bytes,
            snapshot.staging_bytes,
            snapshot.staging_allocations,
            snapshot.staging_reuses,
            snapshot.encode_ns as f64 * 1.0e-6,
            snapshot.wait_ns as f64 * 1.0e-6,
            snapshot.decode_ns as f64 * 1.0e-6,
        );
        self.telemetry.clear_device_requests();
    }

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

    pub(super) fn ensure_readback_staging_capacity(&self, total_bytes: usize, label: &str) {
        let mut pool = self
            .readback_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.reclaim_completed();
        if pool
            .free
            .iter()
            .chain(&pool.pending)
            .any(|staging| staging.capacity >= total_bytes)
        {
            return;
        }
        self.telemetry.record_staging_allocation();
        let staging = ReadbackStaging {
            buffer: self.allocate_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: total_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity: total_bytes,
            signal: Arc::new(ReadbackSignal::new()),
        };
        if pool.free.len() < 8 {
            pool.free.push(staging);
        }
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

    fn readback_layout(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: &str,
    ) -> Result<([Range<usize>; MAX_READBACK_RANGES], usize, usize, usize)> {
        if sources.is_empty() || sources.len() > MAX_READBACK_RANGES {
            return Err(Error::InvalidInput(format!(
                "WebGPU asynchronous readback {label} requires 1..={MAX_READBACK_RANGES} sources"
            )));
        }
        let alignment = wgpu::MAP_ALIGNMENT.max(wgpu::COPY_BUFFER_ALIGNMENT) as usize;
        let mut ranges = std::array::from_fn(|_| 0..0);
        let mut payload_bytes = 0usize;
        let mut total_bytes = 0usize;
        for (index, &(_, bytes)) in sources.iter().enumerate() {
            if bytes == 0 || bytes % wgpu::COPY_BUFFER_ALIGNMENT as usize != 0 {
                return Err(Error::InvalidInput(format!(
                    "WebGPU batched readback {label} has invalid byte count {bytes}"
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
        Ok((ranges, sources.len(), payload_bytes, total_bytes))
    }

    fn begin_readback_many_after_submit_impl(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: Cow<'static, str>,
    ) -> Result<ReadbackTicket> {
        let (ranges, range_count, payload_bytes, total_bytes) =
            self.readback_layout(sources, &label)?;
        self.telemetry.record_readback(payload_bytes, total_bytes);
        let staging = self.acquire_readback_staging(total_bytes, &label);
        staging.signal.arm(&label)?;
        let encode_started = crate::time::Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&label),
            });
        for (index, (source, bytes)) in sources.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &staging.buffer,
                ranges[index].start as u64,
                *bytes as u64,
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
        let submission = self.submit(command_buffer);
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

    fn begin_readback_many_after_submit(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: &str,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_many_after_submit_impl(sources, Cow::Owned(label.to_string()))
    }

    fn begin_readback_many_after_submit_static(
        &self,
        sources: &[(&wgpu::Buffer, usize)],
        label: &'static str,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_many_after_submit_impl(sources, Cow::Borrowed(label))
    }

    fn begin_readback_many_impl(
        &self,
        mut encoder: wgpu::CommandEncoder,
        sources: &[(&wgpu::Buffer, usize)],
        commands: Vec<wgpu::CommandBuffer>,
        label: Cow<'static, str>,
    ) -> Result<ReadbackTicket> {
        let (ranges, range_count, payload_bytes, total_bytes) =
            self.readback_layout(sources, &label)?;
        self.telemetry.record_readback(payload_bytes, total_bytes);
        let staging = self.acquire_readback_staging(total_bytes, &label);
        staging.signal.arm(&label)?;
        let encode_started = crate::time::Instant::now();
        for (index, (source, bytes)) in sources.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &staging.buffer,
                ranges[index].start as u64,
                *bytes as u64,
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

    fn begin_readback_many_static(
        &self,
        encoder: wgpu::CommandEncoder,
        sources: &[(&wgpu::Buffer, usize)],
        label: &'static str,
    ) -> Result<ReadbackTicket> {
        self.begin_readback_many_impl(encoder, sources, Vec::new(), Cow::Borrowed(label))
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

    /// Start a same-topology geometry replacement. Temporary buffers rewind to
    /// their first occurrence and prepared outputs target the inactive slot.
    pub(crate) fn begin_gxtb_geometry_update(&self) {
        self.geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rewind();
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

    /// Restore the previous geometry identity after a fallible replacement step.
    /// Resident graphs are already invalidated by a changed signature and will be
    /// rebuilt from the active prepared-output slot on the next operation.
    pub(crate) fn abort_gxtb_geometry_update(&self) {
        self.geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rewind();
        let previous = {
            let mut pool = self
                .prepared_geometry_buffers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.pending = false;
            pool.previous_signature.take()
        };
        *self
            .gxtb_geometry_signature
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = previous;
        let retained_one_electron = self
            .gxtb_prepared_one_electron
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        self.reset_gxtb_scf_resident();
        *self
            .gxtb_prepared_one_electron
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = retained_one_electron;
    }

    /// Commit the prepared-output slot only after every fallible replacement
    /// check has succeeded. A failed preparation leaves the active slot intact.
    pub(crate) fn commit_gxtb_geometry_update(&self) {
        let mut pool = self
            .prepared_geometry_buffers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let committed = pool.pending;
        if committed {
            pool.pending = false;
            pool.previous_signature = None;
        }
        drop(pool);
        if committed {
            // A prepared Arc address can be recycled after the old runtime is
            // dropped. Transactional geometry replacement is itself sufficient
            // evidence of invalidation, independently of pointer identity.
            *self
                .gxtb_geometry_signature
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            self.reset_gxtb_scf_resident();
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
            .gxtb_prepared_one_electron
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
            .gxtb_fused_potential_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .projector_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Execute directed pair geometry on WebGPU and return packed f32 results.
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
        let (delta, direction) = self.readback_many(
            &[
                (&delta_buffer, pairs.len() * size_of::<[f32; 4]>()),
                (&direction_buffer, pairs.len() * size_of::<[f32; 4]>()),
            ],
            "pair geometry outputs",
            |slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 4]>(slices[0], pairs.len(), "pair delta-distance")?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[1],
                        pairs.len(),
                        "pair direction-inverse",
                    )?,
                ))
            },
        )?;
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
        let (matrix, scale) = self.readback_many(
            &[
                (&matrix_buffer, square * size_of::<f32>()),
                (&scale_buffer, n * size_of::<f32>()),
            ],
            "conditioned metric outputs",
            |slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], square, "conditioned metric")?,
                    pod_vec_from_bytes::<f32>(slices[1], n, "metric scale")?,
                ))
            },
        )?;
        Ok(ConditionedMetricF32 {
            matrix,
            scale,
            diagonal_floor,
        })
    }

    /// Construct `P = Q diag(f) Qᵀ` on WebGPU.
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

    /// Construct all logical-spin density channels in one command buffer and one readback.
    pub(crate) fn density_channels_from_subspace_f32(
        &self,
        channels: &[(&[f32], &[f32], usize)],
        n: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if n == 0 || channels.is_empty() || channels.len() > 2 {
            return Err(Error::InvalidInput(
                "WebGPU density batch requires one or two nonempty logical-spin channels"
                    .to_string(),
            ));
        }
        let density_len = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU density batch shape overflows usize".to_string())
        })?;
        let kernel = find_kernel("density_main")?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("density channels"),
            });
        let mut keepalive = Vec::with_capacity(channels.len());
        let mut outputs = Vec::with_capacity(channels.len());
        for (channel, &(q, occupations, m)) in channels.iter().enumerate() {
            let q_len = n.checked_mul(m).ok_or_else(|| {
                Error::InvalidInput("WebGPU density batch Q shape overflows usize".to_string())
            })?;
            if m == 0
                || q.len() != q_len
                || occupations.len() != m
                || !q.iter().chain(occupations).all(|value| value.is_finite())
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU density batch channel {channel} has inconsistent or non-finite inputs"
                )));
            }
            let params = MatrixParamsGpu {
                n: to_u32(n, "density batch AO dimension")?,
                m: to_u32(m, "density batch subspace dimension")?,
                inner: 0,
                cols: 0,
                diagonal_floor: 0.0,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            };
            let params_label = format!("density channel {channel} params");
            let q_label = format!("density channel {channel} Q");
            let occupation_label = format!("density channel {channel} occupations");
            let output_label = format!("density channel {channel} output");
            let params_buffer = self.create_uniform(&params_label, &params);
            let q_buffer = self.create_storage(&q_label, q)?;
            let occupation_buffer = self.create_storage(&occupation_label, occupations)?;
            let output = self.create_output::<f32>(&output_label, density_len)?;
            self.encode_dispatch(
                &mut encoder,
                kernel,
                &[
                    (0, &params_buffer),
                    (1, &q_buffer),
                    (4, &occupation_buffer),
                    (10, &output),
                ],
                [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
            );
            keepalive.push((params_buffer, q_buffer, occupation_buffer));
            outputs.push(output);
        }
        self.submit(encoder.finish());
        let sources = outputs
            .iter()
            .map(|output| (output, density_len * size_of::<f32>()))
            .collect::<Vec<_>>();
        let result = self.readback_many(&sources, "density channel outputs", |slices| {
            slices
                .iter()
                .enumerate()
                .map(|(channel, bytes)| {
                    pod_vec_from_bytes::<f32>(
                        bytes,
                        density_len,
                        &format!("density channel {channel}"),
                    )
                })
                .collect()
        });
        drop(keepalive);
        result
    }

    /// Construct one or two logical-spin density channels in one submission and one map.
    pub(crate) fn density_channels_from_subspaces_f32(
        &self,
        channels: &[(&[f32], &[f32])],
        n: usize,
        m: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if channels.is_empty() || channels.len() > 2 || n == 0 || m == 0 {
            return Err(Error::InvalidInput(
                "WebGPU density channels require one or two nonempty logical-spin channels"
                    .to_string(),
            ));
        }
        let q_len = n.checked_mul(m).ok_or_else(|| {
            Error::InvalidInput("WebGPU density Q shape overflows usize".to_string())
        })?;
        let output_len = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU density output shape overflows usize".to_string())
        })?;
        for (spin, &(q, occupations)) in channels.iter().enumerate() {
            if q.len() != q_len
                || occupations.len() != m
                || !q.iter().chain(occupations).all(|value| value.is_finite())
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU density channel {spin} has inconsistent shape or non-finite data"
                )));
            }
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
        let mut resident = self
            .projector_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = resident
            .as_ref()
            .map(|value| value.n != n || value.m != m || value.channels != channels.len())
            .unwrap_or(true);
        if rebuild {
            let mut q_buffers = Vec::with_capacity(channels.len());
            let mut occupation_buffers = Vec::with_capacity(channels.len());
            let mut outputs = Vec::with_capacity(channels.len());
            for (spin, &(q, occupations)) in channels.iter().enumerate() {
                q_buffers
                    .push(self.create_mutable_storage(&format!("density channel {spin} Q"), q)?);
                occupation_buffers.push(self.create_mutable_storage(
                    &format!("density channel {spin} occupations"),
                    occupations,
                )?);
                outputs.push(
                    self.create_output::<f32>(
                        &format!("density channel {spin} output"),
                        output_len,
                    )?,
                );
            }
            *resident = Some(ProjectorResident {
                n,
                m,
                channels: channels.len(),
                params: self.create_uniform("density channel params", &params),
                q: q_buffers,
                occupations: occupation_buffers,
                output: outputs,
            });
        }
        let resident = resident
            .as_ref()
            .expect("density resident was initialized above");
        for (spin, &(q, occupations)) in channels.iter().enumerate() {
            self.write_buffer(&resident.q[spin], 0, bytemuck::cast_slice(q));
            self.write_buffer(
                &resident.occupations[spin],
                0,
                bytemuck::cast_slice(occupations),
            );
        }
        let kernel = find_kernel("density_main")?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("density logical-spin channels"),
            });
        for spin in 0..channels.len() {
            self.encode_dispatch(
                &mut encoder,
                kernel,
                &[
                    (0, &resident.params),
                    (1, &resident.q[spin]),
                    (4, &resident.occupations[spin]),
                    (10, &resident.output[spin]),
                ],
                [div_ceil(params.n, 8), div_ceil(params.n, 8), 1],
            );
        }
        self.submit(encoder.finish());
        let sources = resident
            .output
            .iter()
            .map(|buffer| (buffer, output_len * size_of::<f32>()))
            .collect::<Vec<_>>();
        self.readback_many(&sources, "density logical-spin outputs", |slices| {
            slices
                .iter()
                .enumerate()
                .map(|(spin, bytes)| {
                    pod_vec_from_bytes::<f32>(bytes, output_len, &format!("density channel {spin}"))
                })
                .collect()
        })
    }

    /// Construct the analytical-gradient energy-weighted density
    /// `W = Q diag(f_i * epsilon_i) Qᵀ` on WebGPU.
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

mod block_jacobi;
pub(crate) use block_jacobi::resident_block_jacobi_sweep_budget;
mod diis;
mod eigensolver;
#[cfg(test)]
mod electronic;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_acp.rs"]
mod gxtb_acp;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_charge.rs"]
mod gxtb_charge;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_diatomic.rs"]
mod gxtb_diatomic;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_eht.rs"]
mod gxtb_eht;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_fused.rs"]
mod gxtb_fused;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h0.rs"]
mod gxtb_h0;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h1.rs"]
mod gxtb_h1;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_kfock.rs"]
mod gxtb_kfock;
pub(crate) use gxtb_kfock::{
    KfockPairBase,
    GxtbKfockDirectInputF32, GxtbKfockDirectOutputF32, GxtbKfockDynamicInputF32,
    GxtbKfockResidentCoefficientInputF32, GxtbKfockResidentCoefficientOutputF32,
    GxtbKfockShellMetaF32,
};
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_mulliken.rs"]
mod gxtb_mulliken;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_multipole.rs"]
mod gxtb_multipole;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_one_electron.rs"]
mod gxtb_one_electron;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_pair.rs"]
mod gxtb_pair;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_periodic.rs"]
mod gxtb_periodic;
pub(crate) use gxtb_periodic::PeriodicTrialIntegrals;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_bloch.rs"]
mod gxtb_bloch;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_potential.rs"]
mod gxtb_potential;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_prepared.rs"]
mod gxtb_prepared;
#[cfg(feature = "webgpu")]
pub(crate) use gxtb_prepared::GxtbOneElectronResident;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_qvszp.rs"]
mod gxtb_qvszp;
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
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_direct_resident_response.rs"]
mod gxtb_direct_resident_response;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs"]
mod gxtb_resident_scf;
pub(crate) use gxtb_resident_scf::{
    GxtbResidentScfExecutionInputF32, GxtbResidentScfExecutionOutputF32,
};
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_scf.rs"]
pub(crate) mod gxtb_scf;
pub(crate) use gxtb_scf::GxtbScfFockTicket;
#[path = "../../xtb/gxtb/backend/webgpu/gxtb_theory.rs"]
mod gxtb_theory;
#[cfg(test)]
mod linalg;
#[cfg(test)]
mod optimizer;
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod shared_lifetime_tests {
    use super::*;

    #[test]
    fn terminal_readback_ranges_preserve_alignment_and_order() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let buffers = (0..MAX_READBACK_RANGES)
            .map(|index| {
                context
                    .create_mutable_readback_storage(
                        "terminal range",
                        &[index as u32, 2 * index as u32, 3 * index as u32],
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let sources = buffers
            .iter()
            .map(|buffer| (buffer, 12))
            .collect::<Vec<_>>();
        let before = context.telemetry.snapshot();
        context
            .readback_many(&sources, "all terminal ranges", |slices| {
                assert_eq!(slices.len(), MAX_READBACK_RANGES);
                for (index, bytes) in slices.iter().enumerate() {
                    assert_eq!(
                        pod_slice_from_bytes::<u32>(bytes, 3, "terminal range")?,
                        &[index as u32, 2 * index as u32, 3 * index as u32]
                    );
                }
                Ok(())
            })
            .unwrap();
        let telemetry = context.telemetry.snapshot().delta_since(before);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.readback_bytes, (12 * MAX_READBACK_RANGES) as u64);
        assert_eq!(telemetry.hard_waits, 1);
        let too_many = vec![(&buffers[0], 12); MAX_READBACK_RANGES + 1];
        assert!(matches!(
            context.readback_layout(&too_many, "overflow"),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn immutable_uniform_reuse_is_exact_bounded_and_session_local() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let before = context.lifetime_telemetry().unwrap();
        let first = context.create_uniform("first", &[1_u32, 2, 3, 4]);
        let second = context.create_uniform("different label", &[1_u32, 2, 3, 4]);
        assert_eq!(first, second);
        let changed = context.create_uniform("changed payload", &[1_u32, 2, 3, 5]);
        assert_ne!(first, changed);
        let changed_length =
            context.create_uniform("changed length", &[1_u32, 2, 3, 4, 0, 0, 0, 0]);
        assert_ne!(first, changed_length);
        let delta = context.lifetime_telemetry().unwrap().delta_since(before);
        assert_eq!(delta.buffer_allocations, 3);
        assert_eq!(delta.buffer_bytes, 64);
        assert_eq!(delta.initialization_bytes, 64);
        context.reset_gxtb_scf_resident();
        context.reset_telemetry();
        assert_eq!(
            first,
            context.create_uniform("after geometry reset", &[1_u32, 2, 3, 4])
        );
        assert_eq!(
            context.lifetime_telemetry().unwrap().delta_since(before),
            delta
        );
        let independent = context.fork_session();
        let own = independent.create_uniform("other session", &[1_u32, 2, 3, 4]);
        assert_ne!(first, own);
        assert_eq!(
            context.lifetime_telemetry().unwrap().delta_since(before),
            delta
        );
        for index in 0..4096_u32 {
            context.create_uniform("bounded variants", &[index, 7, 11, 13]);
            assert!(context.uniforms.lock().unwrap().len() <= 4096);
        }
        assert_ne!(
            first,
            context.create_uniform("evicted original", &[1_u32, 2, 3, 4])
        );
        let oversized_a = context.create_uniform("oversized", &[17_u32; 128]);
        let oversized_b = context.create_uniform("oversized again", &[17_u32; 128]);
        assert_ne!(oversized_a, oversized_b);
    }

    #[test]
    fn blocking_contexts_share_device_and_pipeline_cache_only() {
        let first = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping shared WebGPU lifetime test: {error}");
                return;
            }
        };
        let second = WebGpuContext::request_blocking().unwrap();

        assert_eq!(
            first.shared_device_identity(),
            second.shared_device_identity(),
            "native calculation contexts must reuse the process-shared device"
        );
        assert!(
            !std::ptr::eq(&first.projector_resident, &second.projector_resident),
            "projector resident state must remain calculation-local"
        );
        assert!(
            !std::ptr::eq(&first.resident_fock_diis, &second.resident_fock_diis),
            "full-Fock DIIS resident state must remain calculation-local"
        );
        assert!(
            !std::ptr::eq(&first.gxtb_scf_fock, &second.gxtb_scf_fock),
            "Fock resident state must remain calculation-local"
        );
        assert!(
            !std::ptr::eq(&first.gxtb_potential, &second.gxtb_potential),
            "potential resident state must remain calculation-local"
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod resident_stage_composition_tests {
    use super::*;
    use crate::scf::f32_native::GxtbMullikenInputF32;
    use crate::scf::fock_diis::{FockDiisSettings, GxtbScfPolicy};

    fn assert_slice_close(label: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
        for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            let error = (value - reference).abs();
            assert!(
                error <= tolerance,
                "{label}[{index}]={value:.8e}, expected={reference:.8e}, error={error:.3e}"
            );
        }
    }

    #[test]
    fn encode_only_diis_spectral_and_mulliken_share_one_submission() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident stage composition test: {error}");
                return;
            }
        };
        let baseline = context.fork_session();
        let n = 4usize;
        let square = n * n;
        let fock = vec![
            -0.8_f32, 0.05, -0.01, 0.02, 0.05, -0.3, 0.04, -0.02, -0.01, 0.04, 0.2, 0.03, 0.02,
            -0.02, 0.03, 0.7,
        ];
        let orthogonalizer = vec![
            1.0_f32, 0.01, 0.0, 0.0, 0.01, 0.99, 0.01, 0.0, 0.0, 0.01, 1.01, 0.01, 0.0, 0.0, 0.01,
            1.0,
        ];
        let electron_counts = [2.0_f32, 2.0];
        let overlap = vec![
            1.0_f32, 0.02, 0.0, 0.0, 0.02, 1.0, 0.01, 0.0, 0.0, 0.01, 1.0, 0.03, 0.0, 0.0, 0.03,
            1.0,
        ];
        let dipole_integrals = vec![0.0_f32; 3 * square];
        let quadrupole_integrals = vec![0.0_f32; 6 * square];
        let ao_to_shell = [0_u32, 0, 1, 1];
        let ao_to_atom = [0_u32, 0, 1, 1];
        let reference_shell = [2.0_f32, 2.0];
        let reference_atom = [2.0_f32, 2.0];
        let mulliken_input = GxtbMullikenInputF32 {
            overlap: &overlap,
            dipole_integrals: &dipole_integrals,
            quadrupole_integrals: &quadrupole_integrals,
            ao_to_shell: &ao_to_shell,
            ao_to_atom: &ao_to_atom,
            reference_shell: &reference_shell,
            reference_atom: &reference_atom,
        };

        let expected_spectral = baseline
            .generalized_scf_spectral_step_f32(
                &[fock.as_slice()],
                &orthogonalizer,
                electron_counts,
                1,
                n,
                32,
                1.0e-6,
                None,
            )
            .expect("one-shot spectral baseline");
        let expected_mulliken = baseline
            .gxtb_mulliken_state_f32(
                &expected_spectral.densities[0],
                None,
                &overlap,
                &dipole_integrals,
                &quadrupole_integrals,
                &ao_to_shell,
                &ao_to_atom,
                &reference_shell,
                &reference_atom,
                n,
            )
            .expect("one-shot Mulliken baseline");

        let raw_fock = context
            .create_mutable_readback_storage("resident composition raw Fock", &fock)
            .expect("create resident composition Fock");
        let diis = diis::ResidentFockDiisGraph::new_with_current(
            &context,
            &raw_fock,
            square,
            FockDiisSettings::from_policy(&GxtbScfPolicy::production_defaults()),
        )
        .expect("prepare resident DIIS graph");
        let spectral = eigensolver::ScfSpectralResident::new_with_fock_buffers(
            &context,
            &[diis.current_fock()],
            &orthogonalizer,
            electron_counts,
            1,
            n,
            32,
            1.0e-6,
        )
        .expect("prepare resident spectral graph");
        let mulliken = context
            .prepare_gxtb_mulliken_graph(mulliken_input, 1, n)
            .expect("prepare resident Mulliken graph");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident encode-only stage composition"),
            });
        diis.encode(&context, &mut encoder);
        spectral
            .encode(&context, &mut encoder)
            .expect("encode resident spectral graph");
        let density = spectral.density(0).expect("restricted density buffer");
        mulliken
            .encode(&context, &mut encoder, density, density)
            .expect("encode resident Mulliken graph");

        let (actual_eigenvalues, actual_density, actual_shell_state) = context
            .begin_readback_many(
                encoder,
                &[
                    (
                        spectral
                            .eigenvalues(0)
                            .expect("restricted eigenvalue buffer"),
                        n * size_of::<f32>(),
                    ),
                    (density, square * size_of::<f32>()),
                    (
                        mulliken.shell_state(),
                        reference_shell.len() * size_of::<[f32; 4]>(),
                    ),
                ],
                "resident encode-only composition outputs",
            )
            .expect("begin composition readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], n, "composition eigenvalues")?,
                    pod_vec_from_bytes::<f32>(slices[1], square, "composition density")?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[2],
                        reference_shell.len(),
                        "composition shell state",
                    )?,
                ))
            })
            .expect("finish composition readback");

        assert_slice_close(
            "composition eigenvalues",
            &actual_eigenvalues,
            &expected_spectral.eigenvalues[0],
            2.0e-6,
        );
        assert_slice_close(
            "composition density",
            &actual_density,
            &expected_spectral.densities[0],
            2.0e-6,
        );
        for (index, (actual, expected)) in actual_shell_state
            .iter()
            .zip(&expected_mulliken.shell)
            .enumerate()
        {
            assert_slice_close(
                &format!("composition shell state {index}"),
                &actual[..2],
                expected,
                2.0e-6,
            );
        }

        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        let mut spectral_dispatches = Vec::new();
        spectral
            .append_dispatches(&mut spectral_dispatches)
            .expect("spectral dispatch schedule");
        assert_eq!(telemetry.dispatches, spectral_dispatches.len() as u64 + 2);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }
}

#[cfg(test)]
mod linear_workgroup_tests {
    use super::*;

    #[test]
    fn linear_workgroups_split_above_portable_x_limit() {
        assert_eq!(linear_workgroups_2d(65_535), [65_535, 1, 1]);
        assert_eq!(linear_workgroups_2d(65_536), [65_535, 2, 1]);
        assert_eq!(linear_workgroups_2d(131_328), [65_535, 3, 1]);
    }
}
