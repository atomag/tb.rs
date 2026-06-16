//! TBLite - Light-weight tight-binding framework
//!
//! Reference: tblite library (Fortran)
//!
//! This crate implements the extended tight-binding Hamiltonians
//! for GFN1-xTB, GFN2-xTB, and IPEA1-xTB methods.

// Core modules
pub mod calculator;
pub mod context;
pub mod error;
pub mod properties;
pub mod results;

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
pub mod stda;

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
#[cfg(feature = "post-processing")]
pub mod post_processing;
pub mod wignerseitz;

// Public API
pub use calculator::Calculator;
pub use context::Context;
pub use error::{Error, Result};
pub use properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use results::Results;
