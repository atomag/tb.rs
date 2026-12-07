//! g-xTB-specific execution policy.
//!
//! Generic SCF settings select convergence and solver algorithms. This module
//! owns the product-specific choice of the g-xTB execution backend: the CPU f64
//! reference path or the calculation-resident WebGPU SCF.

/// Physical WebGPU adapter selection for one g-xTB calculation.
///
/// The public Atomli layer translates its process-global selector into this
/// backend-local type; ctb.rs retains ownership of its own WGPU device/queue.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum AdapterSelector {
    /// Let WGPU choose the high-performance adapter.
    #[default]
    Default,
    /// Select by the current native adapter enumeration index.
    Index(usize),
    /// Select by exact PCI bus identity when the backend exposes one.
    PciBusId(String),
    /// Select by a unique case-insensitive adapter-name substring.
    Name(String),
}

/// Per-calculation selection of the g-xTB one-electron and SCF backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IterationPolicy {
    /// CPU f64 one-electron preparation and SCF.
    #[default]
    CpuF64,
    /// Native-f32 WebGPU one-electron preparation and the restricted,
    /// calculation-resident WebGPU SCF executor.
    /// Bulk PBC uses an explicit f64 image/Ewald geometry bootstrap and keeps
    /// all density-dependent Gamma-point SCF operations resident on the GPU.
    ///
    /// The calculation owns a persistent resident session whose geometry-static
    /// Fock state and shared device buffers are prepared once and reused across
    /// SCF cycles and repeated runs.
    WebGpuF32ResidentScfRequired,
}

impl IterationPolicy {
    pub(crate) const fn uses_resident_scf(self) -> bool {
        matches!(self, Self::WebGpuF32ResidentScfRequired)
    }
}

/// g-xTB backend choice resolved during calculation preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecutionPolicy {
    pub scf: IterationPolicy,
}

impl ExecutionPolicy {
    /// Explicit CPU f64 reference configuration.
    pub const fn cpu_reference() -> Self {
        Self {
            scf: IterationPolicy::CpuF64,
        }
    }

    /// Require native-f32 WebGPU preparation and the calculation-resident SCF executor.
    pub const fn resident_webgpu_required() -> Self {
        Self {
            scf: IterationPolicy::WebGpuF32ResidentScfRequired,
        }
    }
}
