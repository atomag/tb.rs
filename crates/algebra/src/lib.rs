#![feature(portable_simd)]
// LAPACK reference constants are kept verbatim and must not be shortened.
#![allow(clippy::excessive_precision)]

//! Shared algebra adapters for linear algebra backends.

#[cfg(all(feature = "force-portable-math", feature = "system-openblas"))]
compile_error!(
    "features `force-portable-math` and `system-openblas` select different dense backends and cannot be enabled together"
);

/// Process controls for development tools and test targets.
#[doc(hidden)]
pub mod development {
    use std::ffi::{OsStr, OsString};

    pub fn var(name: impl AsRef<OsStr>) -> Result<String, std::env::VarError> {
        if cfg!(any(test, feature = "runtime-diagnostics")) {
            std::env::var(name)
        } else {
            Err(std::env::VarError::NotPresent)
        }
    }

    pub fn var_os(name: impl AsRef<OsStr>) -> Option<OsString> {
        if cfg!(any(test, feature = "runtime-diagnostics")) {
            std::env::var_os(name)
        } else {
            None
        }
    }
}

macro_rules! diagnostic_env_var {
    ($name:expr) => {{
        crate::development::var($name)
    }};
}

macro_rules! diagnostic_env_var_os {
    ($name:expr) => {{
        crate::development::var_os($name)
    }};
}

pub mod blas;
mod autodiff;
pub(crate) mod blas_backend;
pub mod float_float;
pub mod isa;
pub mod madd;
pub use madd::Madd;
// LAPACK entry points retain the translated Fortran call shapes and workspace
// tuple contracts so their source correspondence remains directly auditable.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub mod lapack;
pub(crate) mod parallel;
pub mod orbit;
pub mod spin;
#[cfg(feature = "system-openblas")]
pub(crate) mod system_openblas;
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
