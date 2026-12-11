//! Dispersion model implementations.

mod common;
mod family;
mod packed;
pub use family::Model;
pub use packed::PackedReferenceData;
pub mod d4;
pub mod d4s;
pub mod rev;
mod rev_data;
pub mod r#type;

pub use common::precompute_reference_c6;
pub use d4::{dzeta, reference, trapzd, weight_cn, zeta, D4Model, D4QMod};
pub use d4s::D4SModel;
pub use rev::{dzeta_tanh, zeta_tanh, RevD4Model};
pub use r#type::DispersionModel;
