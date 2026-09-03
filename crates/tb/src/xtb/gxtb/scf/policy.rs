//! g-xTB-specific execution policy.
//!
//! Generic SCF settings select convergence and solver algorithms. This module
//! owns the product-specific choice of g-xTB one-electron and iterative
//! execution backends. The CPU variants remain available as reference and
//! compatibility paths while production GPU-only migration is validated.

/// Per-calculation selection of the g-xTB pre-SCF one-electron producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfGxtbOneElectronPolicy {
    /// Retain the maintained double-precision CPU reference preparation.
    #[default]
    CpuF64,
    /// Require the finite native-f32 WebGPU route and fail on unsupported use.
    WebGpuF32Required,
    /// Prefer finite native-f32 WebGPU and explicitly permit CPU f64 fallback.
    WebGpuF32WithCpuFallback,
}

/// Per-calculation selection of iterative g-xTB SCF kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfGxtbScfPolicy {
    /// Retain all iterative SCF kernels on the maintained CPU f64 reference path.
    #[default]
    CpuF64,
    /// Require the legacy finite native-f32 WebGPU potential, Fock, and density bridge.
    WebGpuF32Required,
    /// Prefer the legacy WebGPU bridge and explicitly permit per-calculation CPU f64 fallback.
    WebGpuF32WithCpuFallback,
    /// Require one fused WebGPU potential-to-base-Fock graph while retaining CPU density and xmat.
    WebGpuF32FusedHybridRequired,
    /// Require the fused graph and overlap it with cached CPU KFOCK replay for sufficiently large AO spaces.
    WebGpuF32FusedHybridOverlapRequired,
    /// Prefetch the next generation's fused base Fock while constructing the matching CPU KFOCK cache.
    WebGpuF32GenerationPipelineRequired,
    /// Require the finite, restricted, calculation-resident WebGPU SCF executor.
    ///
    /// The calculation owns a persistent resident session whose geometry-static
    /// Fock state and shared device buffers are prepared once and reused across
    /// SCF cycles and repeated runs.
    WebGpuF32ResidentScfRequired,
}

impl ScfGxtbScfPolicy {
    pub(crate) const fn uses_webgpu(self) -> bool {
        !matches!(self, Self::CpuF64)
    }

    pub(crate) const fn allows_cpu_fallback(self) -> bool {
        matches!(self, Self::WebGpuF32WithCpuFallback)
    }

    pub(crate) const fn uses_fused_hybrid(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32FusedHybridRequired
                | Self::WebGpuF32FusedHybridOverlapRequired
                | Self::WebGpuF32GenerationPipelineRequired
        )
    }

    pub(crate) const fn uses_async_fock_overlap(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32FusedHybridOverlapRequired | Self::WebGpuF32GenerationPipelineRequired
        )
    }

    pub(crate) const fn uses_generation_pipeline(self) -> bool {
        matches!(self, Self::WebGpuF32GenerationPipelineRequired)
    }

    pub(crate) const fn uses_resident_scf(self) -> bool {
        matches!(self, Self::WebGpuF32ResidentScfRequired)
    }

    pub(crate) const fn uses_gpu_density_and_xmat(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32Required | Self::WebGpuF32WithCpuFallback
        )
    }
}

/// g-xTB backend choices resolved during calculation preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GxtbExecutionPolicy {
    pub one_electron: ScfGxtbOneElectronPolicy,
    pub scf: ScfGxtbScfPolicy,
}

impl GxtbExecutionPolicy {
    /// Explicit reference configuration used for CPU parity and recovery tests.
    pub const fn cpu_reference() -> Self {
        Self {
            one_electron: ScfGxtbOneElectronPolicy::CpuF64,
            scf: ScfGxtbScfPolicy::CpuF64,
        }
    }

    /// Require WebGPU for both one-electron preparation and iterative SCF work.
    pub const fn webgpu_required() -> Self {
        Self {
            one_electron: ScfGxtbOneElectronPolicy::WebGpuF32Required,
            scf: ScfGxtbScfPolicy::WebGpuF32Required,
        }
    }
}
