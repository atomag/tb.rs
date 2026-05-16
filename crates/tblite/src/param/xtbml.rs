//! xTB machine learning feature parameters
//!
//! Reference: tblite/src/tblite/param/post_processing/xtbml.f90
//!
//! This module provides records for machine learning features used in
//! extended tight-binding (xTB) calculations, including geometry-based,
//! density-based, orbital energy-based, and energy-based features.

use mctc::env::{Error, Real, Result};

use super::serde_trait::{SerdeMask, SerdeRecord};

/// TOML key for the xTB ML section
const K_XTBML: &str = "xtbml";
/// TOML key for geometry-based features
const K_GEOMETRY: &str = "geometry";
/// TOML key for density-based features
const K_DENSITY: &str = "density";
/// TOML key for orbital energy-based features
const K_ORBITAL: &str = "orbital";
/// TOML key for energy-based features
const K_ENERGY: &str = "energy";
/// TOML key for convolution features
const K_CONVOLUTION: &str = "convolution";
/// TOML key for scaling parameter
const K_A: &str = "a";
/// TOML key for tensor output
const K_TENSOR: &str = "tensorial-output";

/// xTB ML features parametrization record
#[derive(Debug, Clone)]
pub struct XtbmlRecord {
    /// Compute geometry-based xtbml features
    pub xtbml_geometry: bool,
    /// Compute density-based xtbml features
    pub xtbml_density: bool,
    /// Return vectorial information additional to norm of the corresponding multipole moments
    pub xtbml_tensor: bool,
    /// Compute orbital energy based xtbml features
    pub xtbml_orbital_energy: bool,
    /// Compute energy based features, necessary for partitioning weights
    pub xtbml_energy: bool,
    /// Compute extended feature i.e. do CN weighted real space convolution
    pub xtbml_convolution: bool,
    /// Scaling for logistic function, convolution over an array of values is supported
    pub xtbml_a: Vec<Real>,
}

impl Default for XtbmlRecord {
    fn default() -> Self {
        Self {
            xtbml_geometry: false,
            xtbml_density: false,
            xtbml_tensor: false,
            xtbml_orbital_energy: false,
            xtbml_energy: false,
            xtbml_convolution: false,
            xtbml_a: Vec::new(),
        }
    }
}

impl XtbmlRecord {
    /// Populate with default parameters
    pub fn populate_default_param(tensor: Option<bool>) -> Self {
        Self {
            xtbml_geometry: true,
            xtbml_density: true,
            xtbml_tensor: tensor.unwrap_or(false),
            xtbml_orbital_energy: true,
            xtbml_energy: true,
            xtbml_convolution: true,
            xtbml_a: vec![1.0],
        }
    }

    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table
            .get(K_XTBML)
            .and_then(|v| v.as_table())
            .ok_or_else(|| Error::InvalidInput("No entry for xtbml found".to_string()))?;

        self.xtbml_geometry = child
            .get(K_GEOMETRY)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        self.xtbml_density = child
            .get(K_DENSITY)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if self.xtbml_density {
            self.xtbml_tensor = child
                .get(K_TENSOR)
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        }

        self.xtbml_orbital_energy = child
            .get(K_ORBITAL)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        self.xtbml_energy = child
            .get(K_ENERGY)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        self.xtbml_convolution = child
            .get(K_CONVOLUTION)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if self.xtbml_convolution {
            if let Some(arr) = child.get(K_A).and_then(|v| v.as_array()) {
                self.xtbml_a = Vec::with_capacity(arr.len());
                for val in arr.iter() {
                    let f = val.as_float().ok_or_else(|| {
                        Error::InvalidInput("Invalid xtbml a value, float expected".to_string())
                    })?;
                    self.xtbml_a.push(f);
                }
            } else if let Some(f) = child.get(K_A).and_then(|v| v.as_float()) {
                self.xtbml_a = vec![f];
            } else {
                self.xtbml_a = vec![1.0];
            }
        }

        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        let mut child = toml::value::Table::new();

        child.insert(
            K_GEOMETRY.to_string(),
            toml::Value::Boolean(self.xtbml_geometry),
        );
        child.insert(
            K_DENSITY.to_string(),
            toml::Value::Boolean(self.xtbml_density),
        );
        child.insert(
            K_TENSOR.to_string(),
            toml::Value::Boolean(self.xtbml_tensor),
        );
        child.insert(
            K_ORBITAL.to_string(),
            toml::Value::Boolean(self.xtbml_orbital_energy),
        );
        child.insert(
            K_ENERGY.to_string(),
            toml::Value::Boolean(self.xtbml_energy),
        );
        child.insert(
            K_CONVOLUTION.to_string(),
            toml::Value::Boolean(self.xtbml_convolution),
        );

        let a_array: toml::value::Array = self
            .xtbml_a
            .iter()
            .map(|&v| toml::Value::Float(v))
            .collect();
        child.insert(K_A.to_string(), toml::Value::Array(a_array));

        table.insert(K_XTBML.to_string(), toml::Value::Table(child));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &XtbmlRecord,
        _mask: &XtbmlMask,
    ) {
        // Copy all fields from base since XtbmlMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &XtbmlMask) {
        // XtbmlMask is a marker type with no parameters to dump
    }
}

impl SerdeRecord for XtbmlRecord {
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
        let m = XtbmlMask::new();
        self.load_from_array(array, offset, base, &m);
    }

    fn dump_to_array(&self, array: &mut [Real], offset: &mut usize, _mask: &dyn SerdeMask) {
        let m = XtbmlMask::new();
        self.dump_to_array(array, offset, &m);
    }
}

/// Masking for the xTB ML features (marker type)
#[derive(Debug, Clone, Default)]
pub struct XtbmlMask;

impl SerdeMask for XtbmlMask {
    fn count(&self) -> i32 {
        0
    }
}

impl XtbmlMask {
    /// Create a new XtbmlMask
    pub fn new() -> Self {
        XtbmlMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &XtbmlMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xtbml_record_default() {
        let record = XtbmlRecord::default();
        assert!(!record.xtbml_geometry);
        assert!(!record.xtbml_density);
        assert!(!record.xtbml_tensor);
        assert!(!record.xtbml_orbital_energy);
        assert!(!record.xtbml_energy);
        assert!(!record.xtbml_convolution);
        assert!(record.xtbml_a.is_empty());
    }

    #[test]
    fn test_xtbml_record_populate_default() {
        let record = XtbmlRecord::populate_default_param(None);
        assert!(record.xtbml_geometry);
        assert!(record.xtbml_density);
        assert!(!record.xtbml_tensor);
        assert!(record.xtbml_orbital_energy);
        assert!(record.xtbml_energy);
        assert!(record.xtbml_convolution);
        assert_eq!(record.xtbml_a, vec![1.0]);

        let record_with_tensor = XtbmlRecord::populate_default_param(Some(true));
        assert!(record_with_tensor.xtbml_tensor);
    }

    #[test]
    fn test_xtbml_mask_new() {
        let mask = XtbmlMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_xtbml_record_load_from_toml() {
        let toml_str = r#"
[xtbml]
geometry = true
density = true
tensorial-output = false
orbital = true
energy = true
convolution = true
a = [1.0, 2.0, 3.0]
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = XtbmlRecord::default();
        record.load_from_toml(&value).unwrap();

        assert!(record.xtbml_geometry);
        assert!(record.xtbml_density);
        assert!(!record.xtbml_tensor);
        assert!(record.xtbml_orbital_energy);
        assert!(record.xtbml_energy);
        assert!(record.xtbml_convolution);
        assert_eq!(record.xtbml_a, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_xtbml_record_load_from_toml_single_a() {
        let toml_str = r#"
[xtbml]
geometry = true
density = false
orbital = false
energy = false
convolution = true
a = 2.5
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = XtbmlRecord::default();
        record.load_from_toml(&value).unwrap();

        assert!(record.xtbml_geometry);
        assert!(!record.xtbml_density);
        assert!(!record.xtbml_orbital_energy);
        assert!(!record.xtbml_energy);
        assert!(record.xtbml_convolution);
        assert_eq!(record.xtbml_a, vec![2.5]);
    }

    #[test]
    fn test_xtbml_record_dump_to_toml() {
        let record = XtbmlRecord {
            xtbml_geometry: true,
            xtbml_density: true,
            xtbml_tensor: false,
            xtbml_orbital_energy: true,
            xtbml_energy: true,
            xtbml_convolution: true,
            xtbml_a: vec![1.0, 2.0],
        };

        let value = record.dump_to_toml();

        let xtbml = value.get(K_XTBML).and_then(|v| v.as_table()).unwrap();
        assert_eq!(xtbml.get(K_GEOMETRY).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(xtbml.get(K_DENSITY).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(xtbml.get(K_TENSOR).and_then(|v| v.as_bool()), Some(false));
        assert_eq!(xtbml.get(K_ORBITAL).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(xtbml.get(K_ENERGY).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            xtbml.get(K_CONVOLUTION).and_then(|v| v.as_bool()),
            Some(true)
        );
    }

    #[test]
    fn test_load_from_array() {
        let base = XtbmlRecord {
            xtbml_geometry: true,
            xtbml_density: true,
            xtbml_tensor: false,
            xtbml_orbital_energy: true,
            xtbml_energy: true,
            xtbml_convolution: true,
            xtbml_a: vec![1.0],
        };

        let mut record = XtbmlRecord::default();
        let mask = XtbmlMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.xtbml_geometry, base.xtbml_geometry);
        assert_eq!(record.xtbml_density, base.xtbml_density);
    }

    #[test]
    fn test_dump_to_array() {
        let record = XtbmlRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = XtbmlMask::new();

        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
