//! Third-order electrostatic parameter records
//!
//! Reference: tblite/src/tblite/param/thirdorder.f90
//!
//! This module provides records for isotropic third-order electrostatic
//! contributions used in extended tight-binding (xTB) calculations.

use mctc::env::{Error, Result};

/// TOML key for the shell section
const K_SHELL: &str = "shell";
/// TOML keys for angular momentum shell types
const K_ANG: &[&str] = &["s", "p", "d", "f", "g"];

/// Third-order parametrization record for isotropic third-order electrostatics
#[derive(Debug, Clone)]
pub struct ThirdorderRecord {
    /// Maximum angular momentum quantum number present
    pub lmax: i32,
    /// Whether shell-resolved third-order contributions are enabled
    pub shell: bool,
    /// Shell-resolved scaling parameters k_shell(l)
    pub ksh: [f64; 5],
}

impl Default for ThirdorderRecord {
    fn default() -> Self {
        Self {
            lmax: -1,
            shell: false,
            ksh: [0.0; 5],
        }
    }
}

impl ThirdorderRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table.get(K_SHELL).and_then(|v| v.as_table());

        self.shell = child.is_some();

        if let Some(child) = child {
            let mut last: f64 = 0.0;
            let mut lmax = -1;

            for l in 0..5 {
                let key = K_ANG[l];

                if !child.contains_key(key) {
                    if last != 0.0 {
                        self.ksh[l] = last;
                        continue;
                    } else {
                        return Err(Error::InvalidInput(format!(
                            "No entry for {}-shell Hubbard derivative",
                            key
                        )));
                    }
                }

                self.ksh[l] = child.get(key).and_then(|v| v.as_float()).ok_or_else(|| {
                    Error::InvalidInput(format!("Cannot read {}-shell Hubbard derivative", key))
                })?;

                last = self.ksh[l];
                lmax = l as i32;
            }

            self.lmax = lmax;
        }

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        if self.shell {
            let mut shell = toml::value::Table::new();
            for l in 0..=self.lmax as usize {
                shell.insert(K_ANG[l].to_string(), toml::Value::Float(self.ksh[l]));
            }
            table.insert(K_SHELL.to_string(), toml::Value::Table(shell));
        } else {
            table.insert(K_SHELL.to_string(), toml::Value::Boolean(false));
        }

        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[f64],
        _offset: &mut usize,
        base: &ThirdorderRecord,
        _mask: &ThirdorderMask,
    ) {
        // Copy all fields from base since ThirdorderMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [f64], _offset: &mut usize, _mask: &ThirdorderMask) {
        // ThirdorderMask is a marker type with no parameters to dump
    }
}

/// Masking for the third-order parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct ThirdorderMask;

impl ThirdorderMask {
    /// Create a new ThirdorderMask
    pub fn new() -> Self {
        ThirdorderMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &ThirdorderMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thirdorder_record_default() {
        let record = ThirdorderRecord::default();
        assert!(!record.shell);
        assert_eq!(record.lmax, -1);
        assert_eq!(record.ksh, [0.0; 5]);
    }

    #[test]
    fn test_thirdorder_mask_new() {
        let mask = ThirdorderMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_thirdorder_record_load_from_toml_shell() {
        let toml_str = r#"
[shell]
s = 0.5
p = 0.6
d = 0.7
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = ThirdorderRecord::default();

        record.load_from_toml(&value).unwrap();

        assert!(record.shell);
        assert_eq!(record.lmax, 2);
        assert_eq!(record.ksh[0], 0.5);
        assert_eq!(record.ksh[1], 0.6);
        assert_eq!(record.ksh[2], 0.7);
    }

    #[test]
    fn test_thirdorder_record_load_from_toml_no_shell() {
        let toml_str = r#"
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = ThirdorderRecord::default();

        record.load_from_toml(&value).unwrap();

        assert!(!record.shell);
        assert_eq!(record.lmax, -1);
    }

    #[test]
    fn test_thirdorder_record_dump_to_toml_shell() {
        let mut record = ThirdorderRecord::default();
        record.shell = true;
        record.lmax = 1;
        record.ksh[0] = 0.5;
        record.ksh[1] = 0.6;

        let value = record.dump_to_toml();

        let shell = value.get(K_SHELL).and_then(|v| v.as_table()).unwrap();
        assert_eq!(shell.get("s").and_then(|v| v.as_float()), Some(0.5));
        assert_eq!(shell.get("p").and_then(|v| v.as_float()), Some(0.6));
    }

    #[test]
    fn test_thirdorder_record_dump_to_toml_no_shell() {
        let record = ThirdorderRecord::default();

        let value = record.dump_to_toml();

        assert_eq!(value.get(K_SHELL).and_then(|v| v.as_bool()), Some(false));
    }

    #[test]
    fn test_load_from_array() {
        let base = ThirdorderRecord {
            shell: true,
            lmax: 2,
            ksh: [0.5, 0.6, 0.7, 0.0, 0.0],
        };

        let mut record = ThirdorderRecord::default();
        let mask = ThirdorderMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.shell, base.shell);
        assert_eq!(record.lmax, base.lmax);
        assert_eq!(record.ksh, base.ksh);
    }

    #[test]
    fn test_dump_to_array() {
        let record = ThirdorderRecord {
            shell: true,
            lmax: 1,
            ksh: [0.5, 0.6, 0.0, 0.0, 0.0],
        };
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = ThirdorderMask::new();

        // Should not modify array since ThirdorderMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
