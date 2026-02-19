//! Environment module for error handling and system configuration

mod error;
mod accuracy;

pub use error::{Error, Result};
pub use accuracy::{Accuracy, Real};
