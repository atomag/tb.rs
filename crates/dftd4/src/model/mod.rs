//! Dispersion model implementations.

pub mod d4;
pub mod d4s;
pub mod r#type;

pub use d4::{dzeta, reference, trapzd, weight_cn, zeta, D4Model, D4QMod};
pub use d4s::D4SModel;
pub use r#type::DispersionModel;
