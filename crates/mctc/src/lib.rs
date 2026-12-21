// Reference parameter tables are transcribed verbatim from the Fortran
// sources and published parametrisations; their digits must not be shortened.
#![allow(clippy::excessive_precision)]
//! MCTC - Molecular Computation Toolkit Core
//!
//! Core utilities for molecular computations including:
//! - Environment and error handling
//! - I/O for molecular structures
//! - Coordination number calculations
//! - Atomic data (radii, electronegativity)

pub mod cutoff;
pub mod data;
pub mod env;
pub mod hyperdual;
pub mod io;
pub mod lattice;
pub mod ncoord;
pub mod sph;
pub mod table;

pub use env::{Error, Result};
pub use io::{Element, Structure};
