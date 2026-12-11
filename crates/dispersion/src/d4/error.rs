// SPDX-License-Identifier: LGPL-3.0-or-later
//! Errors returned by D4/D4S/revD4 CPU calculations.

use std::fmt;

/// Result returned by a D4 calculation.
pub type Result<T> = std::result::Result<T, Error>;

/// Invalid input, numerical singularity, or geometry/shape failure.
#[derive(Debug)]
pub enum Error {
    /// Invalid damping parameters, cutoffs, charge vector, or topology.
    InvalidInput(String),
    /// Numerical singularity or non-finite intermediate value.
    Numerical(String),
    /// An array shape does not match its storage.
    Shape(ndarray::ShapeError),
    /// Invalid periodic geometry or another molecular-toolkit failure.
    Geometry(mctc::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "D4 input: {message}"),
            Self::Numerical(message) => write!(f, "D4 numerical: {message}"),
            Self::Shape(error) => write!(f, "D4 array shape: {error}"),
            Self::Geometry(error) => write!(f, "D4 geometry: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Shape(error) => Some(error),
            Self::Geometry(error) => Some(error),
            Self::InvalidInput(_) | Self::Numerical(_) => None,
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
