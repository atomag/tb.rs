//! MCTC - Molecular Computation Toolkit Core
//!
//! Core utilities for molecular computations including:
//! - Environment and error handling
//! - I/O for molecular structures
//! - Coordination number calculations
//! - Atomic data (radii, electronegativity)

pub mod env;
pub mod io;
pub mod ncoord;
pub mod data;
pub mod cutoff;

pub use env::{Error, Result};
pub use io::{Structure, Element};
