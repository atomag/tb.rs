// SPDX-License-Identifier: LGPL-3.0-or-later
#![allow(clippy::excessive_precision)]
#![deny(missing_docs)]
//! g-xTB DFT-revD4 reference-weight model.
//!
//! This crate owns the g-xTB-specific reference tables, pair-dependent coordination-number
//! weighting, and tanh charge scaling. Generic D4 kernels and the shared numerical model
//! contract remain in `dftd4`.

mod data;
pub mod model;

pub use model::{dzeta_tanh, zeta_tanh, RevD4Model};
