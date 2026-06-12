//! Dispersion model implementations.

pub mod d4;
pub mod d4s;
pub mod d4srev;
mod d4srev_data;
pub mod r#type;

pub use d4::{dzeta, reference, trapzd, weight_cn, zeta, D4Model, D4QMod};
pub use d4s::D4SModel;
pub use d4srev::{dzeta_tanh, zeta_tanh, GxtbD4SRevModel};
pub use r#type::DispersionModel;
