//! Halogen bonding parameter records
//!
//! Reference: tblite/src/tblite/param/halogen.f90
//!
//! This module provides records for halogen bonding parameters used in
//! extended tight-binding (xTB) calculations.

use mctc::env::{Error, Result};

/// TOML key for the classical halogen bonding correction section
const K_CLASSICAL: &str = "classical";
/// TOML key for damping parameter
const K_DAMPING: &str = "damping";
/// TOML key for radii scaling parameter
const K_RSCALE: &str = "rscale";

/// Halogen bonding parametrization record
#[derive(Debug, Clone)]
pub struct HalogenRecord {
    /// Damping parameter for halogen bonding
    pub damping: f64,
    /// Radii scaling parameter for halogen bonding
    pub rscale: f64,
}

impl Default for HalogenRecord {
    fn default() -> Self {
        Self {
            damping: 0.0,
            rscale: 0.0,
        }
    }
}

impl HalogenRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table
            .get(K_CLASSICAL)
            .and_then(|v| v.as_table())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "No entry for classical halogen bonding correction found".to_string(),
                )
            })?;

        self.damping = child
            .get(K_DAMPING)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for halogen bonding damping parameter".to_string(),
                )
            })?;

        self.rscale = child
            .get(K_RSCALE)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput("Invalid entry for halogen bonding radii scaling".to_string())
            })?;

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        let mut classical = toml::value::Table::new();

        classical.insert(K_DAMPING.to_string(), toml::Value::Float(self.damping));
        classical.insert(K_RSCALE.to_string(), toml::Value::Float(self.rscale));

        table.insert(K_CLASSICAL.to_string(), toml::Value::Table(classical));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[f64],
        _offset: &mut usize,
        base: &HalogenRecord,
        _mask: &HalogenMask,
    ) {
        // Copy all fields from base since HalogenMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [f64], _offset: &mut usize, _mask: &HalogenMask) {
        // HalogenMask is a marker type with no parameters to dump
    }
}

/// Masking for the halogen bonding parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct HalogenMask;

impl HalogenMask {
    /// Create a new HalogenMask
    pub fn new() -> Self {
        HalogenMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &HalogenMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_halogen_record_default() {
        let record = HalogenRecord::default();
        assert_eq!(record.damping, 0.0);
        assert_eq!(record.rscale, 0.0);
    }

    #[test]
    fn test_halogen_mask_new() {
        let mask = HalogenMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_halogen_record_load_from_toml() {
        let toml_str = r#"
[classical]
damping = 1.5
rscale = 0.8
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = HalogenRecord::default();

        record.load_from_toml(&value).unwrap();

        assert_eq!(record.damping, 1.5);
        assert_eq!(record.rscale, 0.8);
    }

    #[test]
    fn test_halogen_record_dump_to_toml() {
        let record = HalogenRecord {
            damping: 1.5,
            rscale: 0.8,
        };

        let value = record.dump_to_toml();

        let classical = value.get(K_CLASSICAL).and_then(|v| v.as_table()).unwrap();
        assert_eq!(
            classical.get(K_DAMPING).and_then(|v| v.as_float()),
            Some(1.5)
        );
        assert_eq!(
            classical.get(K_RSCALE).and_then(|v| v.as_float()),
            Some(0.8)
        );
    }

    #[test]
    fn test_load_from_array() {
        let base = HalogenRecord {
            damping: 1.5,
            rscale: 0.8,
        };

        let mut record = HalogenRecord::default();
        let mask = HalogenMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.damping, base.damping);
        assert_eq!(record.rscale, base.rscale);
    }

    #[test]
    fn test_dump_to_array() {
        let record = HalogenRecord {
            damping: 1.5,
            rscale: 0.8,
        };
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = HalogenMask::new();

        // Should not modify array since HalogenMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
