//! Master mask aggregating all submasks for parameter loading
//!
//! Reference: tblite/src/tblite/param/mask.f90
//!
//! This module provides the main parameter mask that aggregates all submasks
//! (hamiltonian, dispersion, repulsion, charge, multipole, halogen, thirdorder)
//! and element-specific masks for selective parameter loading.

use mctc::env::{Error, Result};
use mctc::io::symbol_to_number;

use super::element::{count_mask as count_element_mask, ElementMask, ElementRecord};

/// Allowed records helper to track which record types are permitted
#[derive(Debug, Clone, Default)]
pub struct AllowedRecords {
    /// Hamiltonian parameters are allowed
    pub hamiltonian: bool,
    /// Dispersion parameters are allowed
    pub dispersion: bool,
    /// Repulsion parameters are allowed
    pub repulsion: bool,
    /// Charge parameters are allowed
    pub charge: bool,
    /// Multipole parameters are allowed
    pub multipole: bool,
    /// Halogen parameters are allowed
    pub halogen: bool,
    /// Third-order parameters are allowed
    pub thirdorder: bool,
}

/// Masking for Hamiltonian parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct HamiltonianMask;

/// Masking for dispersion parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct DispersionMask;

/// Masking for repulsion parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct RepulsionMask;

/// Masking for charge parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct ChargeMask;

/// Masking for multipole parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct MultipoleMask;

/// Masking for halogen parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct HalogenMask;

/// Masking for third-order parameters (marker type)
#[derive(Debug, Clone, Default)]
pub struct ThirdorderMask;

/// Definition of the complete parameter mask
#[derive(Debug, Clone)]
pub struct ParamMask {
    /// Definition of the Hamiltonian, always required
    pub hamiltonian: Option<HamiltonianMask>,
    /// Definition of the dispersion correction
    pub dispersion: Option<DispersionMask>,
    /// Definition of the repulsion contribution
    pub repulsion: Option<RepulsionMask>,
    /// Definition of the isotropic second-order charge interactions
    pub charge: Option<ChargeMask>,
    /// Definition of the anisotropic second-order multipolar interactions
    pub multipole: Option<MultipoleMask>,
    /// Definition of the halogen bonding correction
    pub halogen: Option<HalogenMask>,
    /// Definition of the isotropic third-order charge interactions
    pub thirdorder: Option<ThirdorderMask>,
    /// Element specific parameter masks
    pub record: Vec<ElementMask>,
    /// Reference to base parametrization
    pub reference: Option<Vec<ElementRecord>>,
}

impl Default for ParamMask {
    fn default() -> Self {
        Self {
            hamiltonian: None,
            dispersion: None,
            repulsion: None,
            charge: None,
            multipole: None,
            halogen: None,
            thirdorder: None,
            record: Vec::new(),
            reference: None,
        }
    }
}

impl ParamMask {
    /// Read parametrization mask from TOML data structure
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        let allowed = AllowedRecords {
            hamiltonian: table.get("hamiltonian").is_some(),
            dispersion: table.get("dispersion").is_some(),
            repulsion: table.get("repulsion").is_some(),
            charge: table.get("charge").is_some(),
            multipole: table.get("multipole").is_some(),
            halogen: table.get("halogen").is_some(),
            thirdorder: table.get("thirdorder").is_some(),
        };

        if allowed.hamiltonian {
            self.hamiltonian = Some(HamiltonianMask);
        }
        if allowed.dispersion {
            self.dispersion = Some(DispersionMask);
        }
        if allowed.repulsion {
            self.repulsion = Some(RepulsionMask);
        }
        if allowed.charge {
            self.charge = Some(ChargeMask);
        }
        if allowed.multipole {
            self.multipole = Some(MultipoleMask);
        }
        if allowed.halogen {
            self.halogen = Some(HalogenMask);
        }
        if allowed.thirdorder {
            self.thirdorder = Some(ThirdorderMask);
        }

        if let Some(element_table) = table.get("element") {
            self.record = records_from_table(element_table, self.reference.as_deref(), &allowed)?;
        }

        Ok(())
    }

    /// Write parametrization mask to TOML data structure
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();

        if self.hamiltonian.is_some() {
            table.insert(
                "hamiltonian".to_string(),
                toml::Value::Table(Default::default()),
            );
        }
        if self.dispersion.is_some() {
            table.insert(
                "dispersion".to_string(),
                toml::Value::Table(Default::default()),
            );
        }
        if self.repulsion.is_some() {
            table.insert(
                "repulsion".to_string(),
                toml::Value::Table(Default::default()),
            );
        }
        if self.halogen.is_some() {
            table.insert(
                "halogen".to_string(),
                toml::Value::Table(Default::default()),
            );
        }
        if self.charge.is_some() {
            table.insert("charge".to_string(), toml::Value::Table(Default::default()));
        }
        if self.multipole.is_some() {
            table.insert(
                "multipole".to_string(),
                toml::Value::Table(Default::default()),
            );
        }
        if self.thirdorder.is_some() {
            table.insert(
                "thirdorder".to_string(),
                toml::Value::Table(Default::default()),
            );
        }

        if !self.record.is_empty() {
            table.insert("element".to_string(), records_to_toml(&self.record));
        }

        toml::Value::Table(table)
    }

    /// Count the total number of masked parameters
    ///
    /// Note: Submask types (HamiltonianMask, etc.) are marker types that contribute 0.
    /// Only ElementMask entries contribute to the count.
    pub fn count(&self) -> usize {
        let mut n = 0;
        // All submask types are marker types that contribute 0
        if self.hamiltonian.is_some() {
            n += 0;
        }
        if self.dispersion.is_some() {
            n += 0;
        }
        if self.repulsion.is_some() {
            n += 0;
        }
        if self.halogen.is_some() {
            n += 0;
        }
        if self.charge.is_some() {
            n += 0;
        }
        if self.multipole.is_some() {
            n += 0;
        }
        if self.thirdorder.is_some() {
            n += 0;
        }
        if !self.record.is_empty() {
            n += self
                .record
                .iter()
                .map(|r| count_element_mask(r))
                .sum::<usize>();
        }
        n
    }
}

/// Deserialize records from a TOML table by iterating over all entries
fn records_from_table(
    table: &toml::Value,
    reference: Option<&[ElementRecord]>,
    allowed: &AllowedRecords,
) -> Result<Vec<ElementMask>> {
    let table = table
        .as_table()
        .ok_or_else(|| Error::InvalidInput("Element table must be a TOML table".to_string()))?;

    let mut records = Vec::new();

    for (key, value) in table.iter() {
        let nsh = if let Some(ref recs) = reference {
            let ir = find_in_records(recs, key);
            if ir == 0 {
                continue;
            }
            recs[ir - 1].nsh
        } else {
            match value.get("nsh").and_then(|v| v.as_integer()) {
                Some(n) => n as usize,
                None => continue, // Skip elements without nsh when no reference is provided
            }
        };

        if nsh == 0 {
            continue;
        }

        let record = record_from_table(value, nsh, allowed)?;
        records.push(record);
    }

    Ok(records)
}

/// Get the position of an element in the parameter records
fn find_in_records(record: &[ElementRecord], sym: &str) -> usize {
    let num = symbol_to_number(sym).unwrap_or(0);

    for (ii, rec) in record.iter().enumerate() {
        if rec.sym == sym {
            return ii + 1;
        }
    }

    for (ii, rec) in record.iter().enumerate() {
        if rec.num == num {
            return ii + 1;
        }
    }

    0
}

/// Deserialize a single element record from a TOML table
fn record_from_table(
    table: &toml::Value,
    nsh: usize,
    allowed: &AllowedRecords,
) -> Result<ElementMask> {
    let table = table
        .as_table()
        .ok_or_else(|| Error::InvalidInput("Record must be a TOML table".to_string()))?;

    let sym = table
        .get("symbol")
        .and_then(|v| v.as_str())
        .map(|s| mctc::io::normalize_symbol(s))
        .unwrap_or_else(|| "".to_string());

    let _num = symbol_to_number(&sym).unwrap_or(0);

    let mut record = ElementMask::default();
    record.sym = true;
    record.num = true;

    record.levels = vec![false; nsh];
    record.slater = vec![false; nsh];
    record.kcn = vec![false; nsh];
    record.shpoly = vec![false; nsh];
    record.lgam = vec![false; nsh];

    read_shell_mask(table, "levels", &mut record.levels, allowed.hamiltonian)?;
    read_shell_mask(table, "slater", &mut record.slater, allowed.hamiltonian)?;
    read_shell_mask(table, "shpoly", &mut record.shpoly, allowed.hamiltonian)?;
    read_shell_mask(table, "kcn", &mut record.kcn, allowed.hamiltonian)?;

    record.gam = read_atom_mask(table, "gam", allowed.charge)?;
    read_shell_mask(table, "lgam", &mut record.lgam, allowed.charge)?;

    record.dkernel = read_atom_mask(table, "dkernel", allowed.multipole)?;
    record.qkernel = read_atom_mask(table, "qkernel", allowed.multipole)?;

    record.gam3 = read_atom_mask(table, "gam3", allowed.thirdorder)?;

    record.zeff = read_atom_mask(table, "zeff", allowed.repulsion)?;
    record.alpha = read_atom_mask(table, "arep", allowed.repulsion)?;

    record.xbond = read_atom_mask(table, "xbond", allowed.halogen)?;

    Ok(record)
}

fn read_atom_mask(table: &toml::Table, key: &str, default: bool) -> Result<bool> {
    Ok(table.get(key).map(|_| true).unwrap_or(default))
}

fn read_shell_mask(table: &toml::Table, key: &str, mask: &mut [bool], default: bool) -> Result<()> {
    if let Some(arr) = table.get(key).and_then(|v| v.as_array()) {
        for (i, val) in arr.iter().enumerate() {
            if i < mask.len() {
                mask[i] = val.as_bool().unwrap_or(default);
            }
        }
    } else if let Some(val) = table.get(key) {
        let value = val.as_bool().unwrap_or(default);
        for m in mask.iter_mut() {
            *m = value;
        }
    } else {
        for m in mask.iter_mut() {
            *m = default;
        }
    }
    Ok(())
}

/// Serialize records to a TOML table
fn records_to_toml(records: &[ElementMask]) -> toml::Value {
    let mut table = toml::value::Table::new();

    for record in records {
        table.insert(
            "H".to_string(), // Placeholder - symbol would come from associated ElementRecord
            record_to_toml(record),
        );
    }

    toml::Value::Table(table)
}

/// Serialize a single record to a TOML table
fn record_to_toml(record: &ElementMask) -> toml::Value {
    let mut table = toml::value::Table::new();

    let _nsh = record.levels.len();

    table.insert(
        "levels".to_string(),
        toml::Value::Array(
            record
                .levels
                .iter()
                .map(|&v| toml::Value::Boolean(v))
                .collect(),
        ),
    );

    table.insert(
        "slater".to_string(),
        toml::Value::Array(
            record
                .slater
                .iter()
                .map(|&v| toml::Value::Boolean(v))
                .collect(),
        ),
    );

    table.insert(
        "shpoly".to_string(),
        toml::Value::Array(
            record
                .shpoly
                .iter()
                .map(|&v| toml::Value::Boolean(v))
                .collect(),
        ),
    );

    table.insert(
        "kcn".to_string(),
        toml::Value::Array(
            record
                .kcn
                .iter()
                .map(|&v| toml::Value::Boolean(v))
                .collect(),
        ),
    );

    table.insert("gam".to_string(), toml::Value::Boolean(record.gam));

    table.insert(
        "lgam".to_string(),
        toml::Value::Array(
            record
                .lgam
                .iter()
                .map(|&v| toml::Value::Boolean(v))
                .collect(),
        ),
    );

    table.insert("gam3".to_string(), toml::Value::Boolean(record.gam3));

    table.insert("zeff".to_string(), toml::Value::Boolean(record.zeff));
    table.insert("arep".to_string(), toml::Value::Boolean(record.alpha));
    table.insert("xbond".to_string(), toml::Value::Boolean(record.xbond));

    table.insert("dkernel".to_string(), toml::Value::Boolean(record.dkernel));
    table.insert("qkernel".to_string(), toml::Value::Boolean(record.qkernel));

    toml::Value::Table(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allowed_records_default() {
        let allowed = AllowedRecords::default();
        assert!(!allowed.hamiltonian);
        assert!(!allowed.dispersion);
        assert!(!allowed.repulsion);
        assert!(!allowed.charge);
    }

    #[test]
    fn test_param_mask_default() {
        let mask = ParamMask::default();
        assert!(mask.hamiltonian.is_none());
        assert!(mask.dispersion.is_none());
        assert!(mask.record.is_empty());
        assert!(mask.reference.is_none());
    }

    #[test]
    fn test_param_mask_count_empty() {
        let mask = ParamMask::default();
        assert_eq!(mask.count(), 0);
    }

    #[test]
    fn test_param_mask_count_with_records() {
        let mut mask = ParamMask::default();
        mask.hamiltonian = Some(HamiltonianMask);

        let mut elem_mask = ElementMask::default();
        elem_mask.levels = vec![true, true];
        elem_mask.slater = vec![true, true];
        elem_mask.kcn = vec![false, false];
        elem_mask.shpoly = vec![false, false];
        elem_mask.lgam = vec![false, false];
        elem_mask.gam = true;
        elem_mask.gam3 = false;
        elem_mask.zeff = true;
        elem_mask.alpha = true;
        elem_mask.dkernel = false;
        elem_mask.qkernel = false;
        elem_mask.xbond = false;

        mask.record.push(elem_mask);

        // Hamiltonian adds 0, element_mask adds:
        // 2 (levels) + 2 (slater) + 1 (gam) + 1 (zeff) + 1 (alpha) = 7
        assert_eq!(mask.count(), 7);
    }

    #[test]
    fn test_load_from_toml_empty() {
        let mut mask = ParamMask::default();
        let toml_str = "";
        let value: toml::Value = toml_str.parse().unwrap();
        mask.load_from_toml(&value).unwrap();

        assert!(mask.hamiltonian.is_none());
        assert!(mask.dispersion.is_none());
        assert!(mask.record.is_empty());
    }

    #[test]
    fn test_load_from_toml_with_hamiltonian() {
        let mut mask = ParamMask::default();
        let toml_str = r#"
hamiltonian = {}
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        mask.load_from_toml(&value).unwrap();

        assert!(mask.hamiltonian.is_some());
        assert!(mask.dispersion.is_none());
    }

    #[test]
    fn test_load_from_toml_with_element() {
        let mut mask = ParamMask::default();
        let toml_str = r#"
[hamiltonian]
[element.H]
nsh = 1
levels = [true]
slater = [true]
kcn = [false]
shpoly = [false]
gam = true
lgam = [false]
gam3 = false
zeff = true
arep = true
xbond = false
dkernel = false
qkernel = false
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        mask.load_from_toml(&value).unwrap();

        assert!(mask.hamiltonian.is_some());
        assert!(!mask.record.is_empty());
        assert_eq!(mask.record[0].levels.len(), 1);
    }

    #[test]
    fn test_dump_to_toml_empty() {
        let mask = ParamMask::default();
        let value = mask.dump_to_toml();
        assert!(value.as_table().unwrap().is_empty());
    }

    #[test]
    fn test_dump_to_toml_with_masks() {
        let mut mask = ParamMask::default();
        mask.hamiltonian = Some(HamiltonianMask);
        mask.dispersion = Some(DispersionMask);

        let value = mask.dump_to_toml();
        let table = value.as_table().unwrap();

        assert!(table.contains_key("hamiltonian"));
        assert!(table.contains_key("dispersion"));
    }

    #[test]
    fn test_find_in_records() {
        use super::super::element::ElementRecord;

        let records = vec![
            ElementRecord {
                sym: "H".to_string(),
                num: 1,
                ..Default::default()
            },
            ElementRecord {
                sym: "He".to_string(),
                num: 2,
                ..Default::default()
            },
        ];

        assert_eq!(find_in_records(&records, "H"), 1);
        assert_eq!(find_in_records(&records, "He"), 2);
        assert_eq!(find_in_records(&records, "Li"), 0);
    }

    #[test]
    fn test_roundtrip_hamiltonian() {
        let mut mask = ParamMask::default();
        mask.hamiltonian = Some(HamiltonianMask);
        mask.charge = Some(ChargeMask);

        let value = mask.dump_to_toml();
        let mut mask2 = ParamMask::default();
        mask2.load_from_toml(&value).unwrap();

        assert!(mask2.hamiltonian.is_some());
        assert!(mask2.charge.is_some());
        assert!(mask2.dispersion.is_none());
    }
}
