//! Molecular multipole moment parameters
//!
//! Reference: tblite/src/tblite/param/post_processing/molmom.f90
//!
//! This module provides records for molecular multipole moment calculations,
//! including dipole and quadrupole moment options.

use mctc::env::{Error, Real, Result};

use super::serde_trait::{SerdeMask, SerdeRecord};

/// TOML key for molecular multipole section
const K_KEY: &str = "molecular-multipole";
/// TOML key for dipole
const K_DIPM: &str = "dipole";
/// TOML key for quadrupole
const K_QP: &str = "quadrupole";

/// Molecular multipole parametrization record
#[derive(Debug, Clone)]
pub struct MolmomRecord {
    /// Compute density-based molecular dipole
    pub moldipm: bool,
    /// Return vectorial information additional to norm of the corresponding multipole moments
    pub molqp: bool,
}

impl Default for MolmomRecord {
    fn default() -> Self {
        Self {
            moldipm: false,
            molqp: false,
        }
    }
}

impl MolmomRecord {
    /// Populate with default parameters
    pub fn populate_default_param() -> Self {
        Self {
            moldipm: true,
            molqp: true,
        }
    }

    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table.get(K_KEY).and_then(|v| v.as_table());

        let child = match child {
            Some(c) => c,
            None => return Ok(()),
        };

        self.moldipm = child.get(K_DIPM).and_then(|v| v.as_bool()).ok_or_else(|| {
            Error::InvalidInput(
                "Cannot read entry for molecular dipole, boolean expected".to_string(),
            )
        })?;

        self.molqp = child.get(K_QP).and_then(|v| v.as_bool()).ok_or_else(|| {
            Error::InvalidInput(
                "Cannot read entry for molecular quadrupole, boolean expected".to_string(),
            )
        })?;

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        let mut child = toml::value::Table::new();

        child.insert(K_DIPM.to_string(), toml::Value::Boolean(self.moldipm));
        child.insert(K_QP.to_string(), toml::Value::Boolean(self.molqp));

        table.insert(K_KEY.to_string(), toml::Value::Table(child));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    ///
    /// Since MolmomMask is a marker type with no parameters, this copies from base.
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &MolmomRecord,
        _mask: &MolmomMask,
    ) {
        // Copy all fields from base since MolmomMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    ///
    /// Since MolmomMask is a marker type with no parameters, this is a no-op.
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &MolmomMask) {
        // MolmomMask is a marker type with no parameters to dump
    }
}

impl SerdeRecord for MolmomRecord {
    fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        self.load_from_toml(table)
    }

    fn dump_to_toml(&self) -> toml::Value {
        self.dump_to_toml()
    }

    fn load_from_array(
        &mut self,
        array: &[Real],
        offset: &mut usize,
        base: &Self,
        _mask: &dyn SerdeMask,
    ) {
        let m = MolmomMask::new();
        self.load_from_array(array, offset, base, &m);
    }

    fn dump_to_array(&self, array: &mut [Real], offset: &mut usize, _mask: &dyn SerdeMask) {
        let m = MolmomMask::new();
        self.dump_to_array(array, offset, &m);
    }
}

/// Masking for the molecular multipole model (marker type)
#[derive(Debug, Clone, Default)]
pub struct MolmomMask;

impl SerdeMask for MolmomMask {
    fn count(&self) -> i32 {
        0
    }
}

impl MolmomMask {
    /// Create a new MolmomMask
    pub fn new() -> Self {
        MolmomMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &MolmomMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_molmom_record_default() {
        let record = MolmomRecord::default();
        assert!(!record.moldipm);
        assert!(!record.molqp);
    }

    #[test]
    fn test_molmom_record_populate_default() {
        let record = MolmomRecord::populate_default_param();
        assert!(record.moldipm);
        assert!(record.molqp);
    }

    #[test]
    fn test_molmom_mask_new() {
        let mask = MolmomMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_molmom_record_load_from_toml() {
        let toml_str = r#"
[molecular-multipole]
dipole = true
quadrupole = false
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = MolmomRecord::default();
        record.load_from_toml(&value).unwrap();

        assert!(record.moldipm);
        assert!(!record.molqp);
    }

    #[test]
    fn test_molmom_record_load_from_toml_missing_section() {
        let toml_str = r#"
[other]
value = 1.0
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = MolmomRecord::default();
        // Should return Ok(()) since section is optional
        record.load_from_toml(&value).unwrap();

        // Values should remain at default (false)
        assert!(!record.moldipm);
        assert!(!record.molqp);
    }

    #[test]
    fn test_molmom_record_dump_to_toml() {
        let record = MolmomRecord {
            moldipm: true,
            molqp: true,
        };

        let value = record.dump_to_toml();

        let molmom = value.get(K_KEY).and_then(|v| v.as_table()).unwrap();
        assert_eq!(molmom.get(K_DIPM).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(molmom.get(K_QP).and_then(|v| v.as_bool()), Some(true));
    }

    #[test]
    fn test_molmom_record_dump_to_toml_false() {
        let record = MolmomRecord {
            moldipm: false,
            molqp: false,
        };

        let value = record.dump_to_toml();

        let molmom = value.get(K_KEY).and_then(|v| v.as_table()).unwrap();
        assert_eq!(molmom.get(K_DIPM).and_then(|v| v.as_bool()), Some(false));
        assert_eq!(molmom.get(K_QP).and_then(|v| v.as_bool()), Some(false));
    }

    #[test]
    fn test_load_from_array() {
        let base = MolmomRecord {
            moldipm: true,
            molqp: true,
        };

        let mut record = MolmomRecord::default();
        let mask = MolmomMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.moldipm, base.moldipm);
        assert_eq!(record.molqp, base.molqp);
    }

    #[test]
    fn test_dump_to_array() {
        let record = MolmomRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = MolmomMask::new();

        // Should not modify array since MolmomMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }

    #[test]
    fn test_roundtrip() {
        let original = MolmomRecord {
            moldipm: true,
            molqp: false,
        };

        let value = original.dump_to_toml();
        let mut parsed = MolmomRecord::default();
        parsed.load_from_toml(&value).unwrap();

        assert_eq!(parsed.moldipm, original.moldipm);
        assert_eq!(parsed.molqp, original.molqp);
    }
}
