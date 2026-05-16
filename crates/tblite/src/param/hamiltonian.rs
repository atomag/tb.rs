//! Hamiltonian parameter records
//!
//! Reference: tblite/src/tblite/param/hamiltonian.f90
//!
//! This module provides records for Hamiltonian-specific parameters used in
//! extended tight-binding (xTB) calculations, including shell-resolved
//! compression parameters, pair-wise interaction scaling, and electronic
//! structure parameters.

use mctc::env::{Error, Real, Result};
use std::collections::HashMap;

/// Default value for the scaling of non-valence Hamiltonian elements
const KPOL_DEFAULT: Real = 2.0;

/// TOML key for the xTB Hamiltonian section
const K_XTB: &str = "xtb";
/// TOML key for angular momentum shell types
const K_ANG: &[&str] = &["s", "p", "d", "f", "g"];
/// TOML key for electron-nuclear scaling
const K_ENSCA: &str = "enscale";
/// TOML key for shell section
const K_SHELL: &str = "shell";
/// TOML key for Slater exponent weighting
const K_WEXP: &str = "wexp";
/// TOML key for coordination number type
const K_CN: &str = "cn";
/// TOML key for polarization scaling
const K_KPOL: &str = "kpol";
/// TOML key for pair-wise interaction scaling
const K_KPAIR: &str = "kpair";

/// Hamiltonian parametrization record
#[derive(Debug, Clone)]
pub struct HamiltonianRecord {
    /// Element symbols in the record
    pub sym: Vec<String>,
    /// Type of coordination number
    pub cn: Option<String>,
    /// Pair-wise interaction scaling parameters
    pub kpair: Option<HashMap<(String, String), Real>>,
    /// Shell-resolved scaling parameters k_shell(l, l')
    pub ksh: [[Real; 5]; 5],
    /// Scaling of non-valence Hamiltonian elements
    pub kpol: Real,
    /// Electron-nuclear scaling parameter
    pub enscale: Real,
    /// Slater exponent weighting
    pub wexp: Real,
    /// Maximum angular momentum quantum number present
    pub lmax: i32,
}

impl Default for HamiltonianRecord {
    fn default() -> Self {
        Self {
            sym: Vec::new(),
            cn: None,
            kpair: None,
            ksh: [[0.0; 5]; 5],
            kpol: KPOL_DEFAULT,
            enscale: 0.0,
            wexp: 0.0,
            lmax: -1,
        }
    }
}

impl HamiltonianRecord {
    /// Read parametrization data from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let child = table
            .get(K_XTB)
            .and_then(|v| v.as_table())
            .ok_or_else(|| Error::InvalidInput("No entry for xTB Hamiltonian found".to_string()))?;

        // Parse CN type
        self.cn = child.get(K_CN).and_then(|v| v.as_str()).map(String::from);

        // Parse Slater exponent weighting
        self.wexp = child
            .get(K_WEXP)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for Slater exponent weighting of Hamiltonian".to_string(),
                )
            })?;

        // Parse polarization scaling (optional, defaults to KPOL_DEFAULT)
        self.kpol = child
            .get(K_KPOL)
            .and_then(|v| v.as_float())
            .unwrap_or(KPOL_DEFAULT);

        // Parse shell-resolved scaling parameters
        self.load_ksh(child)?;

        // Parse electron-nuclear scaling
        self.enscale = child
            .get(K_ENSCA)
            .and_then(|v| v.as_float())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "Invalid entry for EN scaling parameter in Hamiltonian".to_string(),
                )
            })?;

        // Parse pair-wise interaction scaling
        self.load_kpair(child)?;

        Ok(())
    }

    /// Load shell-resolved scaling parameters from TOML
    fn load_ksh(&mut self, table: &toml::Table) -> Result<()> {
        let child = table.get(K_SHELL).and_then(|v| v.as_table());

        let child = match child {
            Some(c) => c,
            None => return Ok(()),
        };

        let mut last: Real = 0.0;
        let mut lmax = -1;

        // First pass: load diagonal elements (ss, pp, dd, ff, gg)
        for l in 0..5 {
            let key = format!("{}{}", K_ANG[l], K_ANG[l]);
            if let Some(val) = child.get(&key).and_then(|v| v.as_float()) {
                self.ksh[l][l] = val;
                last = val;
                lmax = l as i32;
            } else if lmax >= 0 {
                // Use previous value if available
                self.ksh[l][l] = last;
            } else {
                return Err(Error::InvalidInput(format!(
                    "No entry for {}-shell pair scaling parameter",
                    key
                )));
            }
        }

        // Second pass: load off-diagonal elements
        for l in 0..5 {
            for k in 0..l {
                let key = format!("{}{}", K_ANG[k], K_ANG[l]);
                let kav = 0.5 * (self.ksh[k][k] + self.ksh[l][l]);
                if let Some(val) = child.get(&key).and_then(|v| v.as_float()) {
                    self.ksh[k][l] = val;
                    self.ksh[l][k] = val;
                } else {
                    // Use average of diagonal elements
                    self.ksh[k][l] = kav;
                    self.ksh[l][k] = kav;
                }
            }
        }

        self.lmax = lmax;
        Ok(())
    }

    /// Load pair-wise interaction scaling parameters from TOML
    fn load_kpair(&mut self, table: &toml::Table) -> Result<()> {
        let child = table.get(K_KPAIR).and_then(|v| v.as_table());

        let child = match child {
            Some(c) => c,
            None => return Ok(()),
        };

        if self.sym.is_empty() {
            return Ok(());
        }

        let mut kpair = HashMap::new();

        // Initialize all pairs with default value of 1.0
        for ir in 0..self.sym.len() {
            for jr in 0..self.sym.len() {
                let key1 = format!("{}-{}", self.sym[jr], self.sym[ir]);
                let key2 = format!("{}-{}", self.sym[ir], self.sym[jr]);
                if !kpair.contains_key(&(key1.clone(), key2.clone())) {
                    kpair.insert((key1, key2), 1.0);
                }
            }
        }

        // Update with values from TOML
        for ir in 0..self.sym.len() {
            for jr in 0..ir {
                let key1 = format!("{}-{}", self.sym[jr], self.sym[ir]);
                let key2 = format!("{}-{}", self.sym[ir], self.sym[jr]);

                if child.contains_key(&key1) {
                    if let Some(val) = child.get(&key1).and_then(|v| v.as_float()) {
                        kpair.insert((key1.clone(), key2.clone()), val);
                    }
                } else if child.contains_key(&key2) {
                    if let Some(val) = child.get(&key2).and_then(|v| v.as_float()) {
                        kpair.insert((key1, key2), val);
                    }
                }
            }
        }

        self.kpair = Some(kpair);
        Ok(())
    }

    /// Write parametrization data to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        // Create the xtb section
        let mut xtb = toml::value::Table::new();
        xtb.insert(K_WEXP.to_string(), toml::Value::Float(self.wexp));
        xtb.insert(K_KPOL.to_string(), toml::Value::Float(self.kpol));
        xtb.insert(K_ENSCA.to_string(), toml::Value::Float(self.enscale));

        if let Some(ref cn) = self.cn {
            xtb.insert(K_CN.to_string(), toml::Value::String(cn.clone()));
        }

        // Dump shell-resolved parameters
        let mut shell = toml::value::Table::new();
        for l in 0..=(self.lmax as usize) {
            let key = format!("{}{}", K_ANG[l], K_ANG[l]);
            shell.insert(key, toml::Value::Float(self.ksh[l][l]));
        }
        for l in 0..=(self.lmax as usize) {
            for k in 0..l {
                let key = format!("{}{}", K_ANG[k], K_ANG[l]);
                let kav = 0.5 * (self.ksh[l][l] + self.ksh[k][k]);
                // Only dump if different from average
                if (self.ksh[k][l] - kav).abs() > Real::EPSILON {
                    shell.insert(key, toml::Value::Float(self.ksh[k][l]));
                }
            }
        }
        xtb.insert(K_SHELL.to_string(), toml::Value::Table(shell));

        // Dump pair-wise interaction scaling if different from defaults
        if let Some(ref kpair) = self.kpair {
            let mut has_non_default = false;
            for ir in 0..self.sym.len() {
                for jr in 0..ir {
                    let key = format!("{}-{}", self.sym[ir], self.sym[jr]);
                    if let Some(&val) =
                        kpair.get(&(key.clone(), format!("{}-{}", self.sym[jr], self.sym[ir])))
                    {
                        if (val - 1.0).abs() > Real::EPSILON {
                            has_non_default = true;
                            break;
                        }
                    }
                }
                if has_non_default {
                    break;
                }
            }

            if has_non_default {
                let mut kpair_table = toml::value::Table::new();
                for ir in 0..self.sym.len() {
                    for jr in 0..ir {
                        let key = format!("{}-{}", self.sym[ir], self.sym[jr]);
                        if let Some(&val) =
                            kpair.get(&(key.clone(), format!("{}-{}", self.sym[jr], self.sym[ir])))
                        {
                            if (val - 1.0).abs() > Real::EPSILON {
                                kpair_table.insert(key, toml::Value::Float(val));
                            }
                        }
                    }
                }
                xtb.insert(K_KPAIR.to_string(), toml::Value::Table(kpair_table));
            }
        }

        table.insert(K_XTB.to_string(), toml::Value::Table(xtb));
        toml::Value::Table(table)
    }

    /// Read parametrization data from parameter array
    pub fn load_from_array(
        &mut self,
        _array: &[Real],
        _offset: &mut usize,
        base: &HamiltonianRecord,
        _mask: &HamiltonianMask,
    ) {
        // Copy all fields from base since HamiltonianMask is a marker type
        *self = base.clone();
    }

    /// Write parametrization data to parameter array
    pub fn dump_to_array(&self, _array: &mut [Real], _offset: &mut usize, _mask: &HamiltonianMask) {
        // HamiltonianMask is a marker type with no parameters to dump
    }

    /// Check if a pair-wise scaling factor exists for given elements
    pub fn get_kpair(&self, elem1: &str, elem2: &str) -> Real {
        if let Some(ref kpair) = self.kpair {
            let key1 = format!("{}-{}", elem1, elem2);
            let key2 = format!("{}-{}", elem2, elem1);
            kpair.get(&(key1, key2)).copied().unwrap_or(1.0)
        } else {
            1.0
        }
    }

    /// Get shell scaling factor for given angular momenta
    pub fn get_ksh(&self, l1: usize, l2: usize) -> Real {
        if l1 < 5 && l2 < 5 {
            self.ksh[l1][l2]
        } else {
            0.5 * (self.ksh[l1.min(4)][l1.min(4)] + self.ksh[l2.min(4)][l2.min(4)])
        }
    }
}

/// Masking for the Hamiltonian parameter record (marker type)
#[derive(Debug, Clone, Default)]
pub struct HamiltonianMask;

impl HamiltonianMask {
    /// Create a new HamiltonianMask
    pub fn new() -> Self {
        HamiltonianMask
    }
}

/// Count the number of masked parameters (always zero for marker type)
pub fn count_mask(_mask: &HamiltonianMask) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hamiltonian_record_default() {
        let record = HamiltonianRecord::default();
        assert!(record.sym.is_empty());
        assert!(record.cn.is_none());
        assert!(record.kpair.is_none());
        assert_eq!(record.kpol, KPOL_DEFAULT);
        assert_eq!(record.lmax, -1);
    }

    #[test]
    fn test_hamiltonian_mask_new() {
        let mask = HamiltonianMask::new();
        assert_eq!(count_mask(&mask), 0);
    }

    #[test]
    fn test_hamiltonian_record_load_from_toml() {
        let toml_str = r#"
[xtb]
wexp = 4.0
kpol = 2.5
enscale = 0.3
cn = "erf"

[xtb.shell]
ss = 0.5
pp = 0.5
dd = 0.5
"#;

        let value: toml::Value = toml_str.parse().unwrap();
        let mut record = HamiltonianRecord::default();
        record.sym = vec!["H".to_string(), "C".to_string()];

        record.load_from_toml(&value).unwrap();

        assert_eq!(record.wexp, 4.0);
        assert_eq!(record.kpol, 2.5);
        assert_eq!(record.enscale, 0.3);
        assert_eq!(record.cn, Some("erf".to_string()));
        assert_eq!(record.lmax, 2); // ss=0, pp=1, dd=2
        assert_eq!(record.ksh[0][0], 0.5); // ss
        assert_eq!(record.ksh[1][1], 0.5); // pp
        assert_eq!(record.ksh[2][2], 0.5); // dd
    }

    #[test]
    fn test_hamiltonian_record_dump_to_toml() {
        let mut record = HamiltonianRecord::default();
        record.sym = vec!["H".to_string(), "C".to_string()];
        record.wexp = 4.0;
        record.kpol = 2.5;
        record.enscale = 0.3;
        record.cn = Some("erf".to_string());
        record.lmax = 1;
        record.ksh[0][0] = 0.5;
        record.ksh[1][1] = 0.5;

        let value = record.dump_to_toml();

        let xtb = value.get(K_XTB).and_then(|v| v.as_table()).unwrap();
        assert_eq!(xtb.get(K_WEXP).and_then(|v| v.as_float()), Some(4.0));
        assert_eq!(xtb.get(K_KPOL).and_then(|v| v.as_float()), Some(2.5));
        assert_eq!(xtb.get(K_ENSCA).and_then(|v| v.as_float()), Some(0.3));
        assert_eq!(xtb.get(K_CN).and_then(|v| v.as_str()), Some("erf"));

        let shell = xtb.get(K_SHELL).and_then(|v| v.as_table()).unwrap();
        assert_eq!(shell.get("ss").and_then(|v| v.as_float()), Some(0.5));
        assert_eq!(shell.get("pp").and_then(|v| v.as_float()), Some(0.5));
    }

    #[test]
    fn test_get_ksh() {
        let mut record = HamiltonianRecord::default();
        record.ksh[0][0] = 0.5;
        record.ksh[1][1] = 0.6;
        record.ksh[0][1] = 0.55;
        record.ksh[1][0] = 0.55;

        assert_eq!(record.get_ksh(0, 0), 0.5);
        assert_eq!(record.get_ksh(1, 1), 0.6);
        assert_eq!(record.get_ksh(0, 1), 0.55);
        assert_eq!(record.get_ksh(1, 0), 0.55);
    }

    #[test]
    fn test_load_from_array() {
        let base = HamiltonianRecord {
            sym: vec!["H".to_string()],
            cn: Some("erf".to_string()),
            kpair: None,
            ksh: [[0.5; 5]; 5],
            kpol: 2.0,
            enscale: 0.3,
            wexp: 4.0,
            lmax: 0,
        };

        let mut record = HamiltonianRecord::default();
        let mask = HamiltonianMask::new();

        record.load_from_array(&[], &mut 0, &base, &mask);

        assert_eq!(record.sym, base.sym);
        assert_eq!(record.cn, base.cn);
        assert_eq!(record.kpol, base.kpol);
    }

    #[test]
    fn test_dump_to_array() {
        let record = HamiltonianRecord::default();
        let mut array = [0.0; 10];
        let mut offset = 0;
        let mask = HamiltonianMask::new();

        // Should not modify array since HamiltonianMask is a marker type
        record.dump_to_array(&mut array, &mut offset, &mask);
        assert_eq!(offset, 0);
    }
}
