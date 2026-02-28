//! Shared algebra adapters for linear algebra backends.

pub mod blas;
pub mod lapack;

use thiserror::Error;

pub type Real = f64;
pub type Result<T> = std::result::Result<T, Error>;

/// Error type for algebra operations.
#[derive(Error, Debug)]
pub enum Error {
    /// Invalid input (shape mismatch, NaNs, etc.).
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Backend reported numerical problem.
    #[error("Numerical error: {0}")]
    Numerical(String),
}
