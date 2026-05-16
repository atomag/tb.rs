//! Dispersion parameter records
//!
//! Reference: tblite/src/tblite/param/dispersion.f90
//!
//! This module provides records for dispersion correction parameters used in
//! xTB calculations, including D3 and D4 dispersion models with their
//! damping functions and scaling factors.

use mctc::env::{Error, Real, Result};

/// TOML key for D3 dispersion section
const K_D3: &str = "d3";
/// TOML key for D4 dispersion section
const K_D4: &str = "d4";
/// TOML key for self-consistency flag
const K_SC: &str = "sc";
/// TOML key for smoothing flag
const K_SMOOTH: &str = "smooth";
/// TOML key for s6 scaling factor
const K_S6: &str = "s6";
/// TOML key for s8 scaling factor
const K_S8: &str = "s8";
/// TOML key for s9 scaling factor
const K_S9: &str = "s9";
/// TOML key for a1 damping parameter
const K_A1: &str = "a1";
/// TOML key for a2 damping parameter
const K_A2: &str = "a2";

/// Default value for s6 scaling factor
const S6_DEFAULT: Real = 1.0;
/// Default value for s9 scaling factor
const S9_DEFAULT: Real = 0.0;

/// Dispersion parametrization record
#[derive(Debug, Clone)]
pub struct DispersionRecord {
    /// Scaling for dipole-dipole (C6) interactions
    pub s6: Real,
    /// Scaling for dipole-quadrupole (C8) interactions
    pub s8: Real,
    /// Scaling for critical radius in rational damping function
    pub a1: Real,
    /// Offset for critical radius in rational damping function
    pub a2: Real,
    /// Scaling for triple-dipole (C9) interactions
    pub s9: Real,
    /// Use DFT-D3 type dispersion
    pub d3: bool,
    /// Use self-consistent DFT-D4 type dispersion
    pub sc: bool,
    /// Use smoothed DFT-D4S type dispersion
    pub smooth: bool,
}

impl Default for DispersionRecord {
    fn default() -> Self {
        Self {
            s6: S6_DEFAULT,
            s8: 0.0,
            a1: 0.0,
            a2: 0.0,
            s9: S9_DEFAULT,
            d3: false,
            sc: false,
            smooth: false,
        }
    }
}

impl DispersionRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let has_d3 = table.get(K_D3).is_some();
        let has_d4 = table.get(K_D4).is_some();

        if !has_d3 && !has_d4 {
            return Err(Error::InvalidInput(
                "Dispersion model not provided in dispersion table".to_string(),
            ));
        }

        let child = if has_d3 {
            table.get(K_D3).and_then(|v| v.as_table())
        } else {
            table.get(K_D4).and_then(|v| v.as_table())
        };

        let child = child
            .ok_or_else(|| Error::InvalidInput("Cannot read D3/D4 dispersion table".to_string()))?;

        self.d3 = has_d3;

        if !self.d3 {
            // D4-specific fields
            self.sc = child.get(K_SC).and_then(|v| v.as_bool()).ok_or_else(|| {
                Error::InvalidInput("Cannot read self-consistency for D4 dispersion".to_string())
            })?;

            self.smooth = child
                .get(K_SMOOTH)
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        }

        // Common D3/D4 fields
        self.s6 = child
            .get(K_S6)
            .and_then(|v| v.as_float())
            .unwrap_or(S6_DEFAULT);

        self.s8 = child.get(K_S8).and_then(|v| v.as_float()).ok_or_else(|| {
            Error::InvalidInput("Cannot read s8 parameter for dispersion".to_string())
        })?;

        self.a1 = child.get(K_A1).and_then(|v| v.as_float()).ok_or_else(|| {
            Error::InvalidInput("Cannot read a1 parameter for dispersion".to_string())
        })?;

        self.a2 = child.get(K_A2).and_then(|v| v.as_float()).ok_or_else(|| {
            Error::InvalidInput("Cannot read a2 parameter for dispersion".to_string())
        })?;

        self.s9 = child
            .get(K_S9)
            .and_then(|v| v.as_float())
            .unwrap_or(S9_DEFAULT);

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        let section_key = if self.d3 { K_D3 } else { K_D4 };
        let mut child = toml::value::Table::new();

        if !self.d3 {
            child.insert(K_SC.to_string(), toml::Value::Boolean(self.sc));
            child.insert(K_SMOOTH.to_string(), toml::Value::Boolean(self.smooth));
        }

        child.insert(K_S6.to_string(), toml::Value::Float(self.s6));
        child.insert(K_S8.to_string(), toml::Value::Float(self.s8));
        child.insert(K_A1.to_string(), toml::Value::Float(self.a1));
        child.insert(K_A2.to_string(), toml::Value::Float(self.a2));
        child.insert(K_S9.to_string(), toml::Value::Float(self.s9));

        table.insert(section_key.to_string(), toml::Value::Table(child));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &DispersionRecord,
        _mask: &DispersionMask,
    ) {
        // Copy all fields from base since DispersionMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &DispersionMask) {
        // DispersionMask is a marker type with no parameters to dump
    }
}

/// Masking for the dispersion parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct DispersionMask;

impl DispersionMask {
    /// Create a new DispersionMask
    pub fn new() -> Self {
        DispersionMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &DispersionMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dispersion_record_default() {
        let record = DispersionRecord::default();
        assert_eq!(record.s6, S6_DEFAULT);
        assert_eq!(record.s9, S9_DEFAULT);
        assert!(!record.d3);
        assert!(!record.sc);
        assert!(!record.smooth);
    }

    #[test]
    fn test_dispersion_mask_new() {
        let mask = DispersionMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_dispersion_record_load_from_toml_d4() {
        let toml_str = r#"
[d4]
sc = true
smooth = false
s6 = 1.0
s8 = 0.5
a1 = 0.4
a2 = 5.0
s9 = 0.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = DispersionRecord::default();
        record.load_from_toml(&value).unwrap();

        assert!(!record.d3);
        assert!(record.sc);
        assert!(!record.smooth);
        assert_eq!(record.s6, 1.0);
        assert_eq!(record.s8, 0.5);
        assert_eq!(record.a1, 0.4);
        assert_eq!(record.a2, 5.0);
        assert_eq!(record.s9, 0.0);
    }

    #[test]
    fn test_dispersion_record_load_from_toml_d3() {
        let toml_str = r#"
[d3]
s6 = 1.0
s8 = 0.5
a1 = 0.4
a2 = 5.0
s9 = 1.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = DispersionRecord::default();
        record.load_from_toml(&value).unwrap();

        assert!(record.d3);
        assert!(!record.sc);
        assert_eq!(record.s6, 1.0);
        assert_eq!(record.s8, 0.5);
        assert_eq!(record.a1, 0.4);
        assert_eq!(record.a2, 5.0);
        assert_eq!(record.s9, 1.0);
    }

    #[test]
    fn test_dispersion_record_load_from_toml_missing_model() {
        let toml_str = r#"
[other]
s6 = 1.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = DispersionRecord::default();
        let result = record.load_from_toml(&value);
        assert!(result.is_err());
    }

    #[test]
    fn test_dispersion_record_dump_to_toml_d4() {
        let record = DispersionRecord {
            s6: 1.0,
            s8: 0.5,
            a1: 0.4,
            a2: 5.0,
            s9: 0.0,
            d3: false,
            sc: true,
            smooth: false,
        };

        let value = record.dump_to_toml();

        let d4 = value.get(K_D4).and_then(|v| v.as_table()).unwrap();
        assert_eq!(d4.get(K_SC).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(d4.get(K_SMOOTH).and_then(|v| v.as_bool()), Some(false));
        assert_eq!(d4.get(K_S6).and_then(|v| v.as_float()), Some(1.0));
        assert_eq!(d4.get(K_S8).and_then(|v| v.as_float()), Some(0.5));
        assert_eq!(d4.get(K_A1).and_then(|v| v.as_float()), Some(0.4));
        assert_eq!(d4.get(K_A2).and_then(|v| v.as_float()), Some(5.0));
    }

    #[test]
    fn test_dispersion_record_dump_to_toml_d3() {
        let record = DispersionRecord {
            s6: 1.0,
            s8: 0.5,
            a1: 0.4,
            a2: 5.0,
            s9: 1.0,
            d3: true,
            sc: false,
            smooth: false,
        };

        let value = record.dump_to_toml();

        let d3 = value.get(K_D3).and_then(|v| v.as_table()).unwrap();
        assert_eq!(d3.get(K_S6).and_then(|v| v.as_float()), Some(1.0));
        assert_eq!(d3.get(K_S8).and_then(|v| v.as_float()), Some(0.5));
        assert!(d3.get(K_SC).is_none());
    }

    #[test]
    fn test_load_from_array() {
        let base = DispersionRecord {
            s6: 1.0,
            s8: 0.5,
            a1: 0.4,
            a2: 5.0,
            s9: 0.0,
            d3: false,
            sc: true,
            smooth: false,
        };

        let mut record = DispersionRecord::default();
        let mask = DispersionMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.s6, base.s6);
        assert_eq!(record.s8, base.s8);
        assert_eq!(record.a1, base.a1);
        assert_eq!(record.d3, base.d3);
        assert_eq!(record.sc, base.sc);
    }

    #[test]
    fn test_dump_to_array() {
        let record = DispersionRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = DispersionMask::new();

        // Should not modify array since DispersionMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
