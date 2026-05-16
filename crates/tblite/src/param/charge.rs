//! Charge parameter records
//!
//! Reference: tblite/src/tblite/param/charge.f90
//!
//! This module provides records for isotropic second-order electrostatic
//! parameters used in extended tight-binding (xTB) calculations.

use mctc::env::{Error, Result};

/// TOML key for the effective Coulomb section
const K_EFFECTIVE: &str = "effective";
/// TOML key for the gamma exponent
const K_GEXP: &str = "gexp";
/// TOML key for the averaging scheme
const K_AVERAGE: &str = "average";
/// TOML key for the gamma section
const K_GAMMA: &str = "gamma";

/// Coulomb interaction kernel types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoulombKernel {
    /// DFTB gamma style kernel
    DftbGamma,
    /// Effective Coulomb kernel
    Effective,
}

impl Default for CoulombKernel {
    fn default() -> Self {
        CoulombKernel::DftbGamma
    }
}

/// Charge parametrization record for isotropic second-order electrostatics
#[derive(Debug, Clone)]
pub struct ChargeRecord {
    /// Coulomb interaction kernel type
    pub kernel: CoulombKernel,
    /// Averaging scheme for the chemical hardness / Hubbard parameters
    pub average: Option<String>,
    /// Exponent manipulating the long range behaviour of the Coulombic kernel
    pub gexp: f64,
}

impl Default for ChargeRecord {
    fn default() -> Self {
        Self {
            kernel: CoulombKernel::DftbGamma,
            average: None,
            gexp: 0.0,
        }
    }
}

impl ChargeRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        // Default kernel
        self.kernel = CoulombKernel::DftbGamma;

        // Try to get gamma section first
        let child = if let Some(child) = table.get(K_GAMMA).and_then(|v| v.as_table()) {
            self.kernel = CoulombKernel::DftbGamma;
            Some(child)
        } else if let Some(child) = table.get(K_EFFECTIVE).and_then(|v| v.as_table()) {
            self.kernel = CoulombKernel::Effective;
            Some(child)
        } else {
            None
        };

        let child = child.ok_or_else(|| {
            Error::InvalidInput("No entry for Coulomb electrostatic found".to_string())
        })?;

        if self.kernel == CoulombKernel::Effective {
            self.gexp = child
                .get(K_GEXP)
                .and_then(|v| v.as_float())
                .ok_or_else(|| {
                    Error::InvalidInput("Invalid entry for effective Coulomb exponent".to_string())
                })?;

            self.average = child
                .get(K_AVERAGE)
                .and_then(|v| v.as_str())
                .map(String::from);

            if self.average.is_none() {
                return Err(Error::InvalidInput(
                    "Invalid entry for hardness averaging".to_string(),
                ));
            }

            // Validate averaging scheme
            match self.average.as_deref() {
                Some("harmonic") | Some("geometric") | Some("arithmetic") => {}
                _ => {
                    return Err(Error::InvalidInput(format!(
                        "Invalid '{}' averaging for hardness",
                        self.average.as_ref().unwrap()
                    )));
                }
            }
        }

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        if self.kernel == CoulombKernel::Effective {
            let mut effective = toml::value::Table::new();
            effective.insert(K_GEXP.to_string(), toml::Value::Float(self.gexp));
            if let Some(ref avg) = self.average {
                effective.insert(K_AVERAGE.to_string(), toml::Value::String(avg.clone()));
            }
            table.insert(K_EFFECTIVE.to_string(), toml::Value::Table(effective));
        } else {
            table.insert(K_GAMMA.to_string(), toml::Value::Table(Default::default()));
        }

        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[f64],
        _offset: &mut usize,
        base: &ChargeRecord,
        _mask: &ChargeMask,
    ) {
        // Copy all fields from base since ChargeMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [f64], _offset: &mut usize, _mask: &ChargeMask) {
        // ChargeMask is a marker type with no parameters to dump
    }
}

/// Masking for the charge parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct ChargeMask;

impl ChargeMask {
    /// Create a new ChargeMask
    pub fn new() -> Self {
        ChargeMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &ChargeMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_charge_record_default() {
        let record = ChargeRecord::default();
        assert_eq!(record.kernel, CoulombKernel::DftbGamma);
        assert!(record.average.is_none());
        assert_eq!(record.gexp, 0.0);
    }

    #[test]
    fn test_charge_mask_new() {
        let mask = ChargeMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_charge_record_load_from_toml_gamma() {
        let toml_str = r#"
[gamma]
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = ChargeRecord::default();

        record.load_from_toml(&value).unwrap();

        assert_eq!(record.kernel, CoulombKernel::DftbGamma);
    }

    #[test]
    fn test_charge_record_load_from_toml_effective() {
        let toml_str = r#"
[effective]
gexp = 2.5
average = "harmonic"
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = ChargeRecord::default();

        record.load_from_toml(&value).unwrap();

        assert_eq!(record.kernel, CoulombKernel::Effective);
        assert_eq!(record.gexp, 2.5);
        assert_eq!(record.average, Some("harmonic".to_string()));
    }

    #[test]
    fn test_charge_record_dump_to_toml_gamma() {
        let record = ChargeRecord {
            kernel: CoulombKernel::DftbGamma,
            average: None,
            gexp: 0.0,
        };

        let value = record.dump_to_toml();

        assert!(value.get(K_GAMMA).is_some());
        assert!(value.get(K_EFFECTIVE).is_none());
    }

    #[test]
    fn test_charge_record_dump_to_toml_effective() {
        let record = ChargeRecord {
            kernel: CoulombKernel::Effective,
            average: Some("geometric".to_string()),
            gexp: 2.5,
        };

        let value = record.dump_to_toml();

        let effective = value.get(K_EFFECTIVE).and_then(|v| v.as_table()).unwrap();
        assert_eq!(effective.get(K_GEXP).and_then(|v| v.as_float()), Some(2.5));
        assert_eq!(
            effective.get(K_AVERAGE).and_then(|v| v.as_str()),
            Some("geometric")
        );
    }

    #[test]
    fn test_load_from_array() {
        let base = ChargeRecord {
            kernel: CoulombKernel::Effective,
            average: Some("arithmetic".to_string()),
            gexp: 3.0,
        };

        let mut record = ChargeRecord::default();
        let mask = ChargeMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.kernel, base.kernel);
        assert_eq!(record.average, base.average);
        assert_eq!(record.gexp, base.gexp);
    }

    #[test]
    fn test_dump_to_array() {
        let record = ChargeRecord {
            kernel: CoulombKernel::Effective,
            average: Some("harmonic".to_string()),
            gexp: 1.5,
        };
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = ChargeMask::new();

        // Should not modify array since ChargeMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
