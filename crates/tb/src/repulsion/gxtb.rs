//! Integration adapters for the canonical g-xTB repulsion kernels.
pub use tb_gxtb::repulsion::*;

#[cfg(any(test, feature = "webgpu"))]
use mctc::env::Real;
#[cfg(any(test, feature = "webgpu"))]
use ndarray::{Array1, Array2, ArrayView2, ArrayView3};

#[cfg(test)]
#[path = "gxtb_self_image_tests.rs"]
mod self_image_tests;
#[cfg(test)]
#[path = "gxtb_periodic_pair_tests.rs"]
mod periodic_pair_tests;
#[cfg(feature = "webgpu")]
#[path = "gxtb_resident_response.rs"]
mod resident_response;
#[cfg(feature = "webgpu")]
pub(crate) use resident_response::add_periodic_resident_repulsion_response;
