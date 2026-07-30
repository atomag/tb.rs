//! tb - Light-weight tight-binding framework
#![cfg_attr(not(feature = "runtime-diagnostics"), allow(unused))]
// Reference parameter tables are transcribed verbatim from the Fortran
// sources and published parametrisations; their digits must not be shortened.
#![allow(clippy::excessive_precision)]
//!
//! Reference: tblite library (Fortran)
//!
//! This crate implements the extended tight-binding Hamiltonians
//! for GFN1-xTB, GFN2-xTB, and IPEA1-xTB methods.

// Keep the native diagnostic surface available by default, but let minimal
// downstream builds erase every stderr formatting path at macro expansion
// time. This deliberately shadows the standard prelude macros for descendant
// modules only when `runtime-diagnostics` is disabled.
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
            std::env::var($name)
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
            std::env::var_os($name)
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        {
            None::<std::ffi::OsString>
        }
    }};
}

// Core modules
pub mod calculator;
pub mod context;
pub mod error;
pub mod properties;
pub mod results;
pub mod time;

// xTB Hamiltonian
pub mod xtb;

// Basis set handling
pub mod basis;

// Integral calculation
pub mod integral;

// Coulomb interactions
pub mod coulomb;

// SCF procedures
pub mod scf;

// Wavefunction
pub mod wavefunction;

// Dispersion corrections
pub mod disp;

// Coordination number
pub mod ncoord;

// Repulsion energy
pub mod repulsion;

// Classical corrections
pub mod blas;
pub mod classical;

// Solvation models
pub mod solvation;
pub mod spin;

// Data constants
pub mod data;

// Additional utilities
pub mod adjlist;
#[cfg(feature = "api")]
pub mod api;
pub mod ceh;
pub mod container;
pub mod cutoff;
pub mod external;
pub mod fit;
pub mod io;
pub mod lapack;
pub mod localization;
pub mod mesh;
pub mod multicharge;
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

// Public API
pub use calculator::Calculator;
pub use context::Context;
pub use error::{Error, Result};
pub use properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use results::Results;
