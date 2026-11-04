//! Shared contracts for the theory crates and the public `tb` integration layer.
//!
//! This crate has no SCF orchestration, theory dispatch, or GPU dependencies.
//! Existing public types are re-exported by `tb` to preserve type identity.
pub mod error;
pub mod lapack;
pub mod diagnostics;
pub mod ncoord;
pub mod param;
pub mod spec;
pub use error::{Error, Result, Warning};
