#![feature(portable_simd)]
// LAPACK reference constants are kept verbatim and must not be shortened.
#![allow(clippy::excessive_precision)]
#![cfg_attr(not(feature = "runtime-diagnostics"), allow(unused))]

//! Shared algebra adapters for linear algebra backends.

// Diagnostic output is useful in native development builds, but its format
// strings and environment-variable plumbing should not survive in minimal
// downstream artifacts.
#[cfg(not(feature = "runtime-diagnostics"))]
macro_rules! eprintln {
    ($($arg:tt)*) => {};
}

#[cfg(not(feature = "runtime-diagnostics"))]
macro_rules! println {
    ($($arg:tt)*) => {};
}

macro_rules! diagnostic_env_var {
    ($name:expr) => {{
        #[cfg(feature = "runtime-diagnostics")]
        {
            std::env::var($name)
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        {
            Err::<String, std::env::VarError>(std::env::VarError::NotPresent)
        }
    }};
}

macro_rules! diagnostic_env_var_os {
    ($name:expr) => {{
        #[cfg(feature = "runtime-diagnostics")]
        {
            std::env::var_os($name)
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        {
            None::<std::ffi::OsString>
        }
    }};
}

pub mod blas;
pub(crate) mod blas_backend;
// LAPACK entry points retain the translated Fortran call shapes and workspace
// tuple contracts so their source correspondence remains directly auditable.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod lapack;
pub(crate) mod parallel;
#[doc(hidden)]
pub mod threading;
pub(crate) mod timing;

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
