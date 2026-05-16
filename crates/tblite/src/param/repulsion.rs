//! Repulsion parameter records
//!
//! Reference: tblite/src/tblite/param/repulsion.f90
//!
//! This module provides records for repulsion interaction parameters used in
//! xTB calculations, including exponent scaling for effective core
//! repulsion and light-atom specific corrections.

use mctc::env::{Error, Real, Result};

/// TOML key for effective repulsion section
const K_EFFECTIVE: &str = "effective";
/// TOML key for repulsion exponent
const K_KEXP: &str = "kexp";
/// TOML key for light-atom repulsion exponent
const K_KLIGHT: &str = "klight";

/// Repulsion parametrization record
#[derive(Debug, Clone)]
pub struct RepulsionRecord {
    /// Repulsion exponent for effective core repulsion
    pub kexp: Real,
    /// Light-atom repulsion exponent
    pub klight: Real,
}

impl Default for RepulsionRecord {
    fn default() -> Self {
        Self {
            kexp: 0.0,
            klight: 0.0,
        }
    }
}

impl RepulsionRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table
            .get(K_EFFECTIVE)
            .and_then(|v| v.as_table())
            .ok_or_else(|| {
                Error::InvalidInput("No entry for effective repulsion found".to_string())
            })?;

        self.kexp = child
            .get(K_KEXP)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput("Invalid entry for repulsion exponent".to_string())
            })?;

        // klight defaults to kexp if not provided
        self.klight = child
            .get(K_KLIGHT)
            .and_then(|v| v.as_float())
            .unwrap_or(self.kexp);

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        let mut child = toml::value::Table::new();

        child.insert(K_KEXP.to_string(), toml::Value::Float(self.kexp));

        // Only dump klight if it differs from kexp
        if (self.kexp - self.klight).abs() > Real::EPSILON {
            child.insert(K_KLIGHT.to_string(), toml::Value::Float(self.klight));
        }

        table.insert(K_EFFECTIVE.to_string(), toml::Value::Table(child));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &RepulsionRecord,
        _mask: &RepulsionMask,
    ) {
        // Copy all fields from base since RepulsionMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &RepulsionMask) {
        // RepulsionMask is a marker type with no parameters to dump
    }
}

/// Masking for the repulsion parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct RepulsionMask;

impl RepulsionMask {
    /// Create a new RepulsionMask
    pub fn new() -> Self {
        RepulsionMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &RepulsionMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repulsion_record_default() {
        let record = RepulsionRecord::default();
        assert_eq!(record.kexp, 0.0);
        assert_eq!(record.klight, 0.0);
    }

    #[test]
    fn test_repulsion_mask_new() {
        let mask = RepulsionMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_repulsion_record_load_from_toml() {
        let toml_str = r#"
[effective]
kexp = 4.0
klight = 3.5
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = RepulsionRecord::default();
        record.load_from_toml(&value).unwrap();

        assert_eq!(record.kexp, 4.0);
        assert_eq!(record.klight, 3.5);
    }

    #[test]
    fn test_repulsion_record_load_from_toml_klight_defaults_to_kexp() {
        let toml_str = r#"
[effective]
kexp = 4.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = RepulsionRecord::default();
        record.load_from_toml(&value).unwrap();

        assert_eq!(record.kexp, 4.0);
        assert_eq!(record.klight, 4.0); // defaults to kexp
    }

    #[test]
    fn test_repulsion_record_load_from_toml_missing_effective() {
        let toml_str = r#"
[other]
kexp = 4.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = RepulsionRecord::default();
        let result = record.load_from_toml(&value);
        assert!(result.is_err());
    }

    #[test]
    fn test_repulsion_record_load_from_toml_missing_kexp() {
        let toml_str = r#"
[effective]
klight = 3.5
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = RepulsionRecord::default();
        let result = record.load_from_toml(&value);
        assert!(result.is_err());
    }

    #[test]
    fn test_repulsion_record_dump_to_toml() {
        let record = RepulsionRecord {
            kexp: 4.0,
            klight: 3.5,
        };

        let value = record.dump_to_toml();

        let effective = value.get(K_EFFECTIVE).and_then(|v| v.as_table()).unwrap();
        assert_eq!(effective.get(K_KEXP).and_then(|v| v.as_float()), Some(4.0));
        assert_eq!(
            effective.get(K_KLIGHT).and_then(|v| v.as_float()),
            Some(3.5)
        );
    }

    #[test]
    fn test_repulsion_record_dump_to_toml_klight_same_as_kexp() {
        let record = RepulsionRecord {
            kexp: 4.0,
            klight: 4.0,
        };

        let value = record.dump_to_toml();

        let effective = value.get(K_EFFECTIVE).and_then(|v| v.as_table()).unwrap();
        assert_eq!(effective.get(K_KEXP).and_then(|v| v.as_float()), Some(4.0));
        // klight should not be dumped when it equals kexp
        assert!(effective.get(K_KLIGHT).is_none());
    }

    #[test]
    fn test_load_from_array() {
        let base = RepulsionRecord {
            kexp: 4.0,
            klight: 3.5,
        };

        let mut record = RepulsionRecord::default();
        let mask = RepulsionMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.kexp, base.kexp);
        assert_eq!(record.klight, base.klight);
    }

    #[test]
    fn test_dump_to_array() {
        let record = RepulsionRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = RepulsionMask::new();

        // Should not modify array since RepulsionMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
