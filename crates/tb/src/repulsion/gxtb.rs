//! Integration adapters for the canonical g-xTB repulsion kernels.
pub use tb_gxtb::repulsion::*;

#[cfg(test)]
use ndarray::Array2;

#[cfg(test)]
#[path = "gxtb_self_image_tests.rs"]
mod self_image_tests;
#[cfg(test)]
#[path = "gxtb_periodic_pair_tests.rs"]
mod periodic_pair_tests;
