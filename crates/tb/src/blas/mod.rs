//! BLAS module - Lightweight BLAS-style operations
//!
//! This module reorganizes the BLAS operations into level-based submodules:
//! - `level1`: Level 1 BLAS (vector-vector operations)
//! - `level2`: Level 2 BLAS (matrix-vector operations)
//! - `level3`: Level 3 BLAS (matrix-matrix operations)

pub mod level1;
pub mod level2;
pub mod level3;

pub(crate) use algebra::blas::{gemm_into, gemm_lower_into, gemm_update_into};

// Re-export all items from level modules for convenience
pub use level1::*;
pub use level2::*;
pub use level3::*;
