//! Environment module for error handling and system configuration

mod accuracy;
mod error;

pub use accuracy::{Accuracy, Real};
pub use error::{Error, Result};
