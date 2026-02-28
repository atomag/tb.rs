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
pub mod io;
pub mod ncoord;

pub use env::{Error, Result};
pub use io::{Element, Structure};
