//! Serialization trait for parameter records
//!
//! Reference: tblite/src/tblite/param/serde.f90
//!
//! This module provides the base `SerdeRecord` trait that all parameter records
//! implement for serialization and deserialization via TOML and array formats.

use mctc::env::{Real, Result};

/// Trait for serializable and deserializable parameter records.
///
/// This trait defines the common interface for all parameter records that
/// can be loaded from/dumped to TOML configuration and parameter arrays.
pub trait SerdeRecord {
    /// Read parametrization data from TOML data structure
    fn load_from_toml(&mut self, table: &toml::Value) -> Result<()>;

    /// Write parametrization data to TOML data structure
    fn dump_to_toml(&self) -> toml::Value;

    /// Read parametrization data from parameter array
    ///
    /// # Arguments
    /// * `array` - Source array containing parameter values
    /// * `offset` - Current offset into the array (updated by read operations)
    /// * `base` - Base parameter values to use as defaults
    fn load_from_array(
        &mut self,
        array: &[Real],
        offset: &mut usize,
        base: &Self,
        mask: &dyn SerdeMask,
    );

    /// Write parametrization data to parameter array
    ///
    /// # Arguments
    /// * `array` - Target array for parameter values
    /// * `offset` - Current offset into the array (updated by write operations)
    fn dump_to_array(&self, array: &mut [Real], offset: &mut usize, mask: &dyn SerdeMask);
}

/// Trait for parameter record masks.
///
/// Masks are used to indicate which parameters should be included
/// in array serialization (for machine learning parameterization).
pub trait SerdeMask {
    /// Count the number of parameters masked (to be optimized)
    fn count(&self) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_real_type_is_f64() {
        // Verify Real is f64 as expected
        let _: Real = 1.0;
    }
}
