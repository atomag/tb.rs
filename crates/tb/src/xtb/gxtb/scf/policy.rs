//! g-xTB-specific execution policy.
//!
//! Generic SCF settings select convergence and solver algorithms. This module
//! owns the product-specific choice of g-xTB one-electron and iterative
//! execution backends. The CPU variants remain available as reference and
//! compatibility paths while production GPU-only migration is validated.

/// Smallest AO dimension at which the measured g-xTB crossover policy selects
/// the native-f32 WebGPU one-electron producer and generation pipeline.
///
/// The value is pinned by the September 2, 2026 release-LTO crossover tournament
/// on 66, 132, 198, 264, 330, and 396 AO systems. Callers retain explicit CPU
/// and WebGPU policies when a platform-specific choice is required.
pub const WEBGPU_CROSSOVER_NAO: usize = 264;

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

/// Per-calculation selection of the g-xTB pre-SCF one-electron producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OneElectronPolicy {
    /// Retain the maintained double-precision CPU reference preparation.
    #[default]
    CpuF64,
    /// Require the finite native-f32 WebGPU one-electron route.
    /// When paired with [`IterationPolicy::WebGpuF32ResidentScfRequired`],
    /// bulk Gamma-point geometry uses the resident policy's explicit f64
    /// image-complete bootstrap followed by a single upload. It performs
    /// no CPU SCF fallback. Other unsupported uses remain errors.
    WebGpuF32Required,
    /// Prefer finite native-f32 WebGPU and explicitly permit CPU f64 fallback.
    WebGpuF32WithCpuFallback,
    /// Resolve to CPU f64 below [`WEBGPU_CROSSOVER_NAO`] and require the
    /// native-f32 WebGPU producer at or above the measured crossover.
    MeasuredCrossover,
}

impl OneElectronPolicy {
    /// Resolve capability before size. The measured finite generation pipeline
    /// has no periodic bootstrap; explicit resident PBC is selected separately.
    pub const fn resolve_for_geometry(
        self,
        nao: usize,
        periodic: mctc::io::PeriodicBoundary,
    ) -> Self {
        if matches!(self, Self::MeasuredCrossover) && !matches!(periodic, mctc::io::PeriodicBoundary::None) {
            Self::CpuF64
        } else { self.resolve_for_nao(nao) }
    }

    /// Resolve a dimension-dependent policy before any backend resource is acquired.
    pub const fn resolve_for_nao(self, nao: usize) -> Self {
        match self {
            Self::MeasuredCrossover if nao < WEBGPU_CROSSOVER_NAO => Self::CpuF64,
            Self::MeasuredCrossover => Self::WebGpuF32Required,
            resolved => resolved,
        }
    }

    pub(crate) const fn requires_dimension_resolution(self) -> bool {
        matches!(self, Self::MeasuredCrossover)
    }
}

/// Per-calculation selection of iterative g-xTB SCF kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IterationPolicy {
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
    /// Require the restricted, calculation-resident WebGPU SCF executor.
    /// Bulk PBC uses an explicit f64 image/Ewald geometry bootstrap and keeps
    /// all density-dependent Gamma-point SCF operations resident on the GPU.
    ///
    /// The calculation owns a persistent resident session whose geometry-static
    /// Fock state and shared device buffers are prepared once and reused across
    /// SCF cycles and repeated runs.
    WebGpuF32ResidentScfRequired,
    /// Resolve to CPU f64 below [`WEBGPU_CROSSOVER_NAO`] and require the
    /// native-f32 generation pipeline at or above the measured crossover.
    MeasuredCrossover,
}

impl IterationPolicy {
    /// The historical size threshold describes the finite generation pipeline.
    /// Periodic calculations require explicit resident selection until measured
    /// periodic crossover data are adopted as a separate policy.
    pub const fn resolve_for_geometry(self, nao: usize, periodic: mctc::io::PeriodicBoundary) -> Self {
        if matches!(self, Self::MeasuredCrossover) && !matches!(periodic, mctc::io::PeriodicBoundary::None) {
            Self::CpuF64
        } else { self.resolve_for_nao(nao) }
    }

    /// Resolve a dimension-dependent policy before any backend resource is acquired.
    pub const fn resolve_for_nao(self, nao: usize) -> Self {
        match self {
            Self::MeasuredCrossover if nao < WEBGPU_CROSSOVER_NAO => Self::CpuF64,
            Self::MeasuredCrossover => Self::WebGpuF32GenerationPipelineRequired,
            resolved => resolved,
        }
    }

    pub(crate) const fn requires_dimension_resolution(self) -> bool {
        matches!(self, Self::MeasuredCrossover)
    }

    pub(crate) const fn uses_webgpu(self) -> bool {
        !matches!(self, Self::CpuF64 | Self::MeasuredCrossover)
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
pub struct ExecutionPolicy {
    pub one_electron: OneElectronPolicy,
    pub scf: IterationPolicy,
}

impl ExecutionPolicy {
    /// Explicit reference configuration used for CPU parity and recovery tests.
    pub const fn cpu_reference() -> Self {
        Self {
            one_electron: OneElectronPolicy::CpuF64,
            scf: IterationPolicy::CpuF64,
        }
    }

    /// Require WebGPU for both one-electron preparation and iterative SCF work via the
    /// fused generation pipeline.
    pub const fn webgpu_required() -> Self {
        Self {
            one_electron: OneElectronPolicy::WebGpuF32Required,
            scf: IterationPolicy::WebGpuF32GenerationPipelineRequired,
        }
    }

    /// Require the legacy WebGPU potential/Fock/density bridge for explicit parity tests.
    pub const fn legacy_webgpu_bridge_required() -> Self {
        Self {
            one_electron: OneElectronPolicy::WebGpuF32Required,
            scf: IterationPolicy::WebGpuF32Required,
        }
    }

    /// Require native-f32 WebGPU preparation and the calculation-resident SCF executor.
    pub const fn resident_webgpu_required() -> Self {
        Self {
            one_electron: OneElectronPolicy::WebGpuF32Required,
            scf: IterationPolicy::WebGpuF32ResidentScfRequired,
        }
    }

    /// Use WebGPU compute on a CPU-class/software adapter without routing the
    /// canonical eigensolver or one-electron preparation through software WGSL.
    ///
    /// This keeps the fused potential/Fock graph on WGPU while retaining the
    /// maintained CPU paths for work that is substantially slower on software
    /// Vulkan implementations such as Mesa llvmpipe.
    pub const fn emulated_webgpu_required() -> Self {
        Self {
            one_electron: OneElectronPolicy::CpuF64,
            scf: IterationPolicy::WebGpuF32FusedHybridRequired,
        }
    }

    /// Select the fastest measured CPU or WebGPU path from the AO dimension.
    pub const fn measured_crossover() -> Self {
        Self {
            one_electron: OneElectronPolicy::MeasuredCrossover,
            scf: IterationPolicy::MeasuredCrossover,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_crossover_resolves_at_documented_boundary() {
        let one_electron = OneElectronPolicy::MeasuredCrossover;
        let scf = IterationPolicy::MeasuredCrossover;
        assert_eq!(
            one_electron.resolve_for_nao(WEBGPU_CROSSOVER_NAO - 1),
            OneElectronPolicy::CpuF64
        );
        assert_eq!(
            scf.resolve_for_nao(WEBGPU_CROSSOVER_NAO - 1),
            IterationPolicy::CpuF64
        );
        assert_eq!(
            one_electron.resolve_for_nao(WEBGPU_CROSSOVER_NAO),
            OneElectronPolicy::WebGpuF32Required
        );
        assert_eq!(
            scf.resolve_for_nao(WEBGPU_CROSSOVER_NAO),
            IterationPolicy::WebGpuF32GenerationPipelineRequired
        );
    }

    #[test]
    fn webgpu_required_constructor_selects_generation_pipeline() {
        let gpu = ExecutionPolicy::webgpu_required();
        assert_eq!(gpu.one_electron, OneElectronPolicy::WebGpuF32Required);
        assert_eq!(gpu.scf, IterationPolicy::WebGpuF32GenerationPipelineRequired);
    }

    #[test]
    fn resident_webgpu_constructor_selects_resident_scf() {
        let resident = ExecutionPolicy::resident_webgpu_required();
        assert_eq!(resident.one_electron, OneElectronPolicy::WebGpuF32Required);
        assert_eq!(resident.scf, IterationPolicy::WebGpuF32ResidentScfRequired);
    }

    #[test]
    fn emulated_webgpu_constructor_keeps_cpu_preparation_and_hybrid_scf() {
        let emulated = ExecutionPolicy::emulated_webgpu_required();
        assert_eq!(emulated.one_electron, OneElectronPolicy::CpuF64);
        assert_eq!(emulated.scf, IterationPolicy::WebGpuF32FusedHybridRequired);
    }

    #[test]
    fn measured_crossover_constructor_changes_both_gxtb_routes() {
        let measured = ExecutionPolicy::measured_crossover();
        assert_eq!(measured.one_electron, OneElectronPolicy::MeasuredCrossover);
        assert_eq!(measured.scf, IterationPolicy::MeasuredCrossover);
    }
}
