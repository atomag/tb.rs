#![allow(unused_imports)]
//! Released-binary exchange contracts, descriptors, and replay helpers.

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::integral::multipole_grad::multipole_grad_cgto;
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput, DenseFockStateGeneration};
use crate::xtb::gxtb::exchange::*;
use crate::xtb::gxtb_onecxints_data;
use crate::xtb::gxtb_param_data;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::ShapeBuilder;
use ndarray::{
    s, Array1, Array2, Array3, Array4, ArrayView1, ArrayView2, ArrayView3, ArrayView4,
    ArrayViewMut1, ArrayViewMut2,
};
use std::sync::Arc;

mod cache;
mod contracts;
mod get_gons;
mod hadamard;
mod handoff;
mod source_stage;
mod worker;

pub use cache::*;
pub use contracts::*;
pub use get_gons::*;
pub use hadamard::*;
pub use handoff::*;
pub use source_stage::*;
pub use worker::*;
