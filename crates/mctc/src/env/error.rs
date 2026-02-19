//! Error handling for mctc library

use std::fmt;

/// Result type alias for mctc operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for mctc operations
#[derive(Debug, Clone)]
pub enum Error {
    /// I/O error
    Io(String),
    /// Invalid input data
    InvalidInput(String),
    /// Unknown element or symbol
    UnknownElement(String),
    /// File format error
    FileFormat(String),
    /// Numerical error
    Numerical(String),
    /// Geometry error
    Geometry(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(msg) => write!(f, "I/O error: {}", msg),
            Error::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            Error::UnknownElement(msg) => write!(f, "Unknown element: {}", msg),
            Error::FileFormat(msg) => write!(f, "File format error: {}", msg),
            Error::Numerical(msg) => write!(f, "Numerical error: {}", msg),
            Error::Geometry(msg) => write!(f, "Geometry error: {}", msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}
