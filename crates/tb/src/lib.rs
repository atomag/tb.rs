//! tb - Light-weight tight-binding framework
//!
//! ## Supported public facade
//!
//! Stable calculation-facing callers should use [`calculation`] for requests,
//! results, calculators, and prepared calculations, and [`method`] for maintained
//! method types. Reverse-engineering and released-binary replay surfaces are
//! available only through the feature-gated [`audit`] module. Other public
//! implementation namespaces expose numerical building blocks and do not carry
//! the same facade-level stability guarantee.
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
pub use diagnostics::TraceSink;

#[cfg(feature = "gxtb-audit")]
pub mod audit;

// Canonical public facade.
pub mod calculation;
pub mod method;

// Core modules
mod calculator;
pub mod context;
pub mod error;
pub mod properties;
pub mod results;
pub mod time;

// xTB Hamiltonian
// Translated numerical interfaces retain their upstream argument groupings and
// explicit workspace tuple contracts for line-by-line source parity.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod xtb;

// Basis set handling
pub mod basis;

// Integral calculation
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod integral;

// Coulomb interactions
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod coulomb;

// SCF procedures
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod scf;

// Wavefunction
#[allow(clippy::type_complexity)]
pub mod wavefunction;

// Dispersion corrections
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod disp;

// Coordination number
pub mod ncoord;

// Repulsion energy
pub mod repulsion;

// Classical corrections
#[allow(clippy::too_many_arguments)]
pub mod blas;
pub mod classical;

// Solvation models
#[allow(clippy::too_many_arguments)]
pub mod solvation;
pub mod spin;

// Data constants
pub mod data;

// Additional utilities
pub mod adjlist;
#[cfg(feature = "api")]
pub mod api;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod ceh;
#[allow(clippy::too_many_arguments)]
pub mod container;
pub mod cutoff;
pub mod external;
pub mod fit;
pub mod io;
pub mod lapack;
pub mod localization;
pub mod mesh;
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod multicharge;
#[allow(clippy::too_many_arguments)]
pub mod optimize;
pub mod output;
pub mod pairwise;
pub(crate) mod parallel;
#[cfg(feature = "param-io")]
pub mod param;
pub mod periodic_pair;
#[cfg(feature = "post-processing")]
pub mod post_processing;
pub mod wignerseitz;

// Canonical public API. Implementation namespaces above remain public for
// compatibility with existing translated and recovery-facing callers.
pub use calculation::{
    AtomEnergyMode, CalculationOptions, CalculationResult, Calculator, CalculatorBuilder,
    ElectronicTemperature, PreparedCalculation, ScfTemperatureAnneal, ScfTemperatureAnnealMode,
};
pub use context::Context;
pub use error::{Error, Result};
pub use method::{XtbCalculator, XtbMethod};
pub use properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use results::Results;
