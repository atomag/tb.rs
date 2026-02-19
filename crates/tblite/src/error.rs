//! Error types for tblite
//!
//! Reference: tblite/src/tblite/context.f90 (error handling)

use thiserror::Error;

/// Result type for tblite operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for tblite calculations
#[derive(Error, Debug)]
pub enum Error {
    /// Invalid input data
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Convergence failure
    #[error("SCF did not converge: {0}")]
    Convergence(String),

    /// Numerical error
    #[error("Numerical error: {0}")]
    Numerical(String),

    /// Basis set error
    #[error("Basis set error: {0}")]
    Basis(String),

    /// Integral error
    #[error("Integral error: {0}")]
    Integral(String),

    /// SCF solver error
    #[error("SCF solver error: {0}")]
    ScfSolver(String),

    /// Parameter not found
    #[error("Parameter not found: {0}")]
    Parameter(String),

    /// I/O error
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// External library error
    #[error("External library error: {0}")]
    External(String),
}

/// Warning type for non-fatal issues
#[derive(Debug, Clone)]
pub struct Warning {
    pub message: String,
}

impl Warning {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}
