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
pub mod classical;

// Additional utilities
pub mod container;
pub mod param;
pub mod output;
pub mod adjlist;
pub mod cutoff;
pub mod mesh;
pub mod post_process;

// Public API
pub use calculator::Calculator;
pub use context::Context;
pub use error::{Error, Result};
pub use results::Results;
