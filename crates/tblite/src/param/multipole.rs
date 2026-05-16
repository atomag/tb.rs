//! Multipole parameter records
//!
//! Reference: tblite/src/tblite/param/multipole.f90
//!
//! This module provides records for anisotropic second-order electrostatic
//! (multipole) parameters used in xTB calculations, including damping
//! exponents and radius parameters.

use mctc::env::{Error, Real, Result};

/// TOML key for damped multipole section
const K_DAMPED: &str = "damped";
/// TOML key for damping exponent for quadratic terms
const K_DMP3: &str = "dmp3";
/// TOML key for damping exponent for cubic terms
const K_DMP5: &str = "dmp5";
/// TOML key for exponent for multipole radii
const K_KEXP: &str = "kexp";
/// TOML key for shift for valence CN
const K_SHIFT: &str = "shift";
/// TOML key for maximum multipole radius
const K_RMAX: &str = "rmax";

/// Multipole parametrization record
#[derive(Debug, Clone)]
pub struct MultipoleRecord {
    /// Damping exponent for quadratic terms
    pub dmp3: Real,
    /// Damping exponent for cubic terms
    pub dmp5: Real,
    /// Exponent for multipole radii
    pub kexp: Real,
    /// Shift for valence CN
    pub shift: Real,
    /// Maximum multipole radius
    pub rmax: Real,
}

impl Default for MultipoleRecord {
    fn default() -> Self {
        Self {
            dmp3: 0.0,
            dmp5: 0.0,
            kexp: 0.0,
            shift: 0.0,
            rmax: 0.0,
        }
    }
}

impl MultipoleRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table
            .get(K_DAMPED)
            .and_then(|v| v.as_table())
            .ok_or_else(|| {
                Error::InvalidInput("No entry for damped multipole electrostatic found".to_string())
            })?;

        self.dmp3 = child
            .get(K_DMP3)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for multipole range separation parameter".to_string(),
                )
            })?;

        self.dmp5 = child
            .get(K_DMP5)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for multipole range separation parameter".to_string(),
                )
            })?;

        self.kexp = child
            .get(K_KEXP)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for multipole damping function exponent".to_string(),
                )
            })?;

        self.shift = child
            .get(K_SHIFT)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput("Invalid entry for CN multipole shift".to_string())
            })?;

        self.rmax = child
            .get(K_RMAX)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput("Invalid entry for maximum multipole radius".to_string())
            })?;

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        let mut child = toml::value::Table::new();

        child.insert(K_DMP3.to_string(), toml::Value::Float(self.dmp3));
        child.insert(K_DMP5.to_string(), toml::Value::Float(self.dmp5));
        child.insert(K_KEXP.to_string(), toml::Value::Float(self.kexp));
        child.insert(K_SHIFT.to_string(), toml::Value::Float(self.shift));
        child.insert(K_RMAX.to_string(), toml::Value::Float(self.rmax));

        table.insert(K_DAMPED.to_string(), toml::Value::Table(child));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &MultipoleRecord,
        _mask: &MultipoleMask,
    ) {
        // Copy all fields from base since MultipoleMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &MultipoleMask) {
        // MultipoleMask is a marker type with no parameters to dump
    }
}

/// Masking for the multipole parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct MultipoleMask;

impl MultipoleMask {
    /// Create a new MultipoleMask
    pub fn new() -> Self {
        MultipoleMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &MultipoleMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multipole_record_default() {
        let record = MultipoleRecord::default();
        assert_eq!(record.dmp3, 0.0);
        assert_eq!(record.dmp5, 0.0);
        assert_eq!(record.kexp, 0.0);
        assert_eq!(record.shift, 0.0);
        assert_eq!(record.rmax, 0.0);
    }

    #[test]
    fn test_multipole_mask_new() {
        let mask = MultipoleMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_multipole_record_load_from_toml() {
        let toml_str = r#"
[damped]
dmp3 = 0.4
dmp5 = 0.2
kexp = 4.0
shift = 0.5
rmax = 12.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = MultipoleRecord::default();
        record.load_from_toml(&value).unwrap();

        assert_eq!(record.dmp3, 0.4);
        assert_eq!(record.dmp5, 0.2);
        assert_eq!(record.kexp, 4.0);
        assert_eq!(record.shift, 0.5);
        assert_eq!(record.rmax, 12.0);
    }

    #[test]
    fn test_multipole_record_load_from_toml_missing_damped() {
        let toml_str = r#"
[other]
dmp3 = 0.4
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = MultipoleRecord::default();
        let result = record.load_from_toml(&value);
        assert!(result.is_err());
    }

    #[test]
    fn test_multipole_record_load_from_toml_missing_required_field() {
        let toml_str = r#"
[damped]
dmp3 = 0.4
dmp5 = 0.2
kexp = 4.0
shift = 0.5
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = MultipoleRecord::default();
        let result = record.load_from_toml(&value);
        assert!(result.is_err());
    }

    #[test]
    fn test_multipole_record_dump_to_toml() {
        let record = MultipoleRecord {
            dmp3: 0.4,
            dmp5: 0.2,
            kexp: 4.0,
            shift: 0.5,
            rmax: 12.0,
        };

        let value = record.dump_to_toml();

        let damped = value.get(K_DAMPED).and_then(|v| v.as_table()).unwrap();
        assert_eq!(damped.get(K_DMP3).and_then(|v| v.as_float()), Some(0.4));
        assert_eq!(damped.get(K_DMP5).and_then(|v| v.as_float()), Some(0.2));
        assert_eq!(damped.get(K_KEXP).and_then(|v| v.as_float()), Some(4.0));
        assert_eq!(damped.get(K_SHIFT).and_then(|v| v.as_float()), Some(0.5));
        assert_eq!(damped.get(K_RMAX).and_then(|v| v.as_float()), Some(12.0));
    }

    #[test]
    fn test_load_from_array() {
        let base = MultipoleRecord {
            dmp3: 0.4,
            dmp5: 0.2,
            kexp: 4.0,
            shift: 0.5,
            rmax: 12.0,
        };

        let mut record = MultipoleRecord::default();
        let mask = MultipoleMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.dmp3, base.dmp3);
        assert_eq!(record.dmp5, base.dmp5);
        assert_eq!(record.kexp, base.kexp);
        assert_eq!(record.shift, base.shift);
        assert_eq!(record.rmax, base.rmax);
    }

    #[test]
    fn test_dump_to_array() {
        let record = MultipoleRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = MultipoleMask::new();

        // Should not modify array since MultipoleMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
