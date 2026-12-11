//! Errors at the D3 input and allocation boundaries.

use std::fmt;

/// Result returned by a D3 calculation.
pub type Result<T> = std::result::Result<T, Error>;

/// Invalid input or a failure constructing a numerical buffer.
#[derive(Debug)]
pub enum Error {
    /// Invalid damping parameters, cutoffs, or structure topology.
    InvalidInput(String),
    /// An array shape does not match its storage.
    Shape(ndarray::ShapeError),
    /// Invalid periodic geometry or another molecular-toolkit failure.
    Geometry(mctc::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "D3 input: {message}"),
            Self::Shape(error) => write!(f, "D3 array shape: {error}"),
            Self::Geometry(error) => write!(f, "D3 geometry: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Shape(error) => Some(error),
            Self::Geometry(error) => Some(error),
            Self::InvalidInput(_) => None,
        }
    }
}

impl From<ndarray::ShapeError> for Error {
    fn from(error: ndarray::ShapeError) -> Self {
        Self::Shape(error)
    }
}

impl From<mctc::Error> for Error {
    fn from(error: mctc::Error) -> Self {
        Self::Geometry(error)
    }
}
