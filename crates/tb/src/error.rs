//! Error types for tblite
//!
//! Reference: tblite/src/tblite/context.f90 (error handling)

#![deny(missing_docs)]

use std::fmt;

/// Result type for tblite operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for tblite calculations
#[derive(Debug)]
pub enum Error {
    /// Invalid input data
    InvalidInput(String),

    /// Convergence failure
    Convergence(String),

    /// Numerical error
    Numerical(String),

    /// Basis set error
    Basis(String),

    /// Integral error
    Integral(String),

    /// SCF solver error
    ScfSolver(String),

    /// Linalg error
    Linalg(String),

    /// Shape error (from ndarray operations)
    Shape(ndarray::ShapeError),

    /// Parameter not found
    Parameter(String),

    /// I/O error
    Io(std::io::Error),

    /// External library error
    External(String),

    /// Requested optional property is not supported by this calculator/backend.
    UnsupportedProperty(String),

    /// MCTC library error
    Mctc(mctc::Error),

    /// Independent D3 calculation failure.
    D3(dftd3::Error),

    /// General error message
    Message(String),
}

impl Error {
    /// Create a new error with a message
    pub fn new(msg: String) -> Self {
        Error::Message(msg)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidInput(msg) => write!(f, "Invalid input: {msg}"),
            Error::Convergence(msg) => write!(f, "SCF did not converge: {msg}"),
            Error::Numerical(msg) => write!(f, "Numerical error: {msg}"),
            Error::Basis(msg) => write!(f, "Basis set error: {msg}"),
            Error::Integral(msg) => write!(f, "Integral error: {msg}"),
            Error::ScfSolver(msg) => write!(f, "SCF solver error: {msg}"),
            Error::Linalg(msg) => write!(f, "Linalg error: {msg}"),
            Error::Shape(err) => write!(f, "Shape error: {err}"),
            Error::Parameter(msg) => write!(f, "Parameter not found: {msg}"),
            Error::Io(err) => write!(f, "I/O error: {err}"),
            Error::External(msg) => write!(f, "External library error: {msg}"),
            Error::UnsupportedProperty(msg) => write!(f, "Unsupported property: {msg}"),
            Error::Mctc(err) => write!(f, "MCTC error: {err}"),
            Error::D3(err) => write!(f, "{err}"),
            Error::Message(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Shape(err) => Some(err),
            Error::Io(err) => Some(err),
            Error::Mctc(err) => Some(err),
            Error::D3(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ndarray::ShapeError> for Error {
    fn from(err: ndarray::ShapeError) -> Self {
        Error::Shape(err)
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io(err)
    }
}

impl From<mctc::Error> for Error {
    fn from(err: mctc::Error) -> Self {
        Error::Mctc(err)
    }
}

impl From<dftd3::Error> for Error {
    fn from(error: dftd3::Error) -> Self {
        Self::D3(error)
    }
}

/// Warning type for non-fatal issues
#[derive(Debug, Clone)]
pub struct Warning {
    /// Human-readable warning message.
    pub message: String,
}

impl Warning {
    /// Create a non-fatal warning from a displayable message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}
