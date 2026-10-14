// SPDX-License-Identifier: LGPL-3.0-or-later
#![deny(missing_docs)]
//! Compatibility imports for the unified [`dftd4`] numerical library.
//!
//! The model, reference tables, and GPU kernels have one owner in `dftd4`.
//! Existing callers can keep using `revd4::RevD4Model` during migration.

pub use dftd4::model::rev as model;
pub use dftd4::{dzeta_tanh, zeta_tanh, RevD4Model};
