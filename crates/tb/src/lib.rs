#![doc = include_str!("overview.md")]
#![recursion_limit = "256"]
#![cfg_attr(not(feature = "runtime-diagnostics"), allow(unused))]
// Reference parameter tables are transcribed verbatim from the Fortran
// sources and published parametrisations; their digits must not be shortened.
#![allow(clippy::excessive_precision)]
//!
//! Reference: tblite library (Fortran)
//!
//! This crate implements the maintained GFN2-xTB and g-xTB
//! extended tight-binding Hamiltonians.

// Runtime diagnostics are routed through an explicit per-calculation sink.
// Minimal builds erase formatting at macro expansion time.
#[cfg(feature = "runtime-diagnostics")]
macro_rules! eprintln {
    () => {{
        crate::diagnostics::emit(format_args!(""));
    }};
    ($($arg:tt)+) => {{
        crate::diagnostics::emit(format_args!($($arg)+));
    }};
}

#[cfg(not(feature = "runtime-diagnostics"))]
macro_rules! eprintln {
    ($($arg:tt)*) => {};
}

#[cfg(not(feature = "runtime-diagnostics"))]
macro_rules! println {
    ($($arg:tt)*) => {};
}

macro_rules! diagnostic_env_var {
    ($name:expr) => {{
        #[cfg(feature = "runtime-diagnostics")]
        {
            crate::diagnostics::var($name)
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        {
            Err::<String, std::env::VarError>(std::env::VarError::NotPresent)
        }
    }};
}

macro_rules! diagnostic_env_var_os {
    ($name:expr) => {{
        #[cfg(feature = "runtime-diagnostics")]
        {
            crate::diagnostics::var_os($name)
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        {
            None::<std::ffi::OsString>
        }
    }};
}

mod diagnostics;
pub use diagnostics::{TraceSink, WebGpuTelemetrySnapshot};

#[cfg(feature = "gxtb-audit")]
pub mod audit;

// Core modules
pub mod context;
pub mod error;
pub mod properties;
#[doc(hidden)]
pub mod time;

// xTB Hamiltonian
// Translated numerical interfaces retain their upstream argument groupings and
// explicit workspace tuple contracts for line-by-line source parity.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod xtb;

// Basis set handling
#[doc(hidden)]
pub mod basis;

// Integral calculation
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[doc(hidden)]
pub mod integral;

// Coulomb interactions
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[doc(hidden)]
pub mod coulomb;

// Method-neutral electronic contracts
pub mod electronic;

// SCF procedures
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[doc(hidden)]
pub mod scf;

// Dispersion corrections
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[doc(hidden)]
pub mod disp;

// Coordination number
#[doc(hidden)]
pub mod ncoord;

// Repulsion energy
#[doc(hidden)]
pub mod repulsion;

// Classical corrections
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub mod blas;
#[doc(hidden)]
pub mod classical;

// Solvation models
#[allow(clippy::too_many_arguments)]
pub mod solvation;
#[doc(hidden)]
pub mod spin;

// Data constants
#[doc(hidden)]
pub mod data;

// Additional utilities
#[doc(hidden)]
pub mod adjlist;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod ceh;
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub mod container;
#[doc(hidden)]
pub mod external;
#[doc(hidden)]
pub mod fit;
pub mod io;
/// Real-space electronic fields evaluated from retained states.
pub mod fields;
#[doc(hidden)]
pub mod lapack;
#[doc(hidden)]
pub mod localization;
#[doc(hidden)]
pub mod mesh;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[doc(hidden)]
pub mod multicharge;
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub mod optimize;
#[doc(hidden)]
pub mod output;
#[doc(hidden)]
pub mod pairwise;
pub(crate) mod parallel;
#[cfg(feature = "param-io")]
pub mod param;
#[doc(hidden)]
pub mod periodic_pair;
#[cfg(feature = "post-processing")]
pub mod post_processing;
#[doc(hidden)]
pub mod wignerseitz;

// Canonical public API. Implementation namespaces above remain public for
// compatibility with existing translated and recovery-facing callers.
pub use context::Context;
pub use error::{Error, Result};
pub use properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use xtb::{
    AtomEnergyMode, AtomicEnergyResult, ConvergenceReport, ElectronicTemperature, EnergyResult,
    GradientResult, ScfOptions, ScfTemperatureAnneal, ScfTemperatureAnnealMode, SolvationEnergy,
    StateReuse,
};
pub use xtb::{
    Gfn2, Gfn2Calculation, Gfn2Dispersion, Gxtb, GxtbCalculation, GxtbDispersion,
    XtbCalculation, XtbModel,
};

#[cfg(all(feature = "webgpu", target_arch = "wasm32"))]
mod browser;

/// Override the external TB shader pack directory (takes precedence over env vars).
#[cfg(feature = "webgpu")]
pub fn set_shader_dir_override(path: std::path::PathBuf) {
    tb_shaders::set_shader_dir_override(path);
}

/// Compile resident g-xTB pipelines and return their device and queue for density setup.
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub fn prepare_gpu(
    backend: wgpu::Backend,
    selector: &xtb::gxtb::scf::AdapterSelector,
) -> Result<(usize, wgpu::Device, wgpu::Queue)> {
    scf::f32_native::WebGpuContext::prepare_resident(backend, selector)
}
