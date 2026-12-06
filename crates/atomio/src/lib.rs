//! Shared file schemas use atomic units and contain no calculator dependencies.

pub mod archive;
pub mod console;
pub mod cube;
pub mod density;
pub mod electronic;
pub mod field;
#[cfg(feature = "input")]
pub mod input;
pub mod output;
pub mod results;
pub mod spin;
pub mod structure;
pub mod trajectory;
pub mod topology;
pub mod formats;
pub use hdf5_lite as hdf5;
pub use spin::{yamaguchi_exchange_coupling, yamaguchi_projected_energy, SpinContamination};
pub use structure::Structure;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}

pub(crate) fn string(file: &hdf5::File, path: &str) -> Result<String> {
    let dataset = file.dataset(path)?;
    if !dataset.shape()?.is_empty() {
        return Err(invalid(format!("{path} must be a scalar string")));
    }
    let values = dataset.read_string()?;
    if values.len() != 1 {
        return Err(invalid(format!("{path} must contain one string")));
    }
    Ok(values[0].clone())
}

pub(crate) fn f64_values(file: &hdf5::File, path: &str, shape: &[u64]) -> Result<Vec<f64>> {
    let dataset = file.dataset(path)?;
    if dataset.shape()? != shape {
        return Err(invalid(format!("{path} has an incompatible shape")));
    }
    let values = dataset.read_f64()?;
    let count = shape.iter().try_fold(1usize, |n, &m| {
        usize::try_from(m).ok().and_then(|m| n.checked_mul(m))
    });
    if count != Some(values.len()) || values.iter().any(|x| !x.is_finite()) {
        return Err(invalid(format!("{path} has invalid values")));
    }
    Ok(values)
}
