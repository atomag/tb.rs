//! Integration adapters for the canonical g-xTB repulsion kernels.
pub use tb_gxtb::repulsion::*;

#[cfg(any(test, feature = "webgpu"))]
use mctc::env::Real;
#[cfg(test)]
use ndarray::{Array2, ArrayView2};
#[cfg(all(not(test), feature = "webgpu"))]
use ndarray::ArrayView2;

#[cfg(test)]
#[path = "gxtb_self_image_tests.rs"]
mod self_image_tests;
#[cfg(test)]
#[path = "gxtb_periodic_pair_tests.rs"]
mod periodic_pair_tests;
#[cfg(all(feature = "webgpu", test))]
#[path = "gxtb_resident_response.rs"]
mod resident_response;
#[cfg(all(feature = "webgpu", test))]
pub(crate) use resident_response::add_periodic_resident_repulsion_response;
