//! Shared algebra adapters for linear algebra backends.

pub mod blas;
pub mod lapack;
pub(crate) mod parallel;

use std::fmt;

pub type Real = f64;
pub type Result<T> = std::result::Result<T, Error>;

/// Error type for algebra operations.
#[derive(Debug)]
pub enum Error {
    /// Invalid input (shape mismatch, NaNs, etc.).
    InvalidInput(String),

    /// Backend reported numerical problem.
    Numerical(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidInput(msg) => write!(f, "Invalid input: {msg}"),
            Error::Numerical(msg) => write!(f, "Numerical error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
