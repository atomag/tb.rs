//! Post-processing parameter list container
//!
//! Reference: tblite/src/tblite/param/post_processing.f90
//!
//! This module provides a list-type container for storing various post-processing
//! parameter records (molecular multipole moments, xtbml features).

use mctc::env::Result;

use super::molmom::{MolmomMask, MolmomRecord};
use super::serde_trait::{SerdeMask, SerdeRecord};
use super::xtbml::{XtbmlMask, XtbmlRecord};

/// A tagged union of supported post-processing records
#[derive(Debug, Clone)]
pub enum PostProcessingRecord {
    /// Molecular multipole moments record
    MolecularMultipole(MolmomRecord),
    /// xTB ML features record
    Xtbml(XtbmlRecord),
}

impl SerdeRecord for PostProcessingRecord {
    fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        match self {
            PostProcessingRecord::MolecularMultipole(rec) => rec.load_from_toml(table),
            PostProcessingRecord::Xtbml(rec) => rec.load_from_toml(table),
        }
    }

    fn dump_to_toml(&self) -> toml::Value {
        match self {
            PostProcessingRecord::MolecularMultipole(rec) => rec.dump_to_toml(),
            PostProcessingRecord::Xtbml(rec) => rec.dump_to_toml(),
        }
    }

    fn load_from_array(
        &mut self,
        array: &[f64],
        offset: &mut usize,
        base: &Self,
        _mask: &dyn SerdeMask,
    ) {
        match (self, base) {
            (
                PostProcessingRecord::MolecularMultipole(rec),
                PostProcessingRecord::MolecularMultipole(base_rec),
            ) => {
                let m = MolmomMask::new();
                rec.load_from_array(array, offset, base_rec, &m);
            }
            (PostProcessingRecord::Xtbml(rec), PostProcessingRecord::Xtbml(base_rec)) => {
                let m = XtbmlMask::new();
                rec.load_from_array(array, offset, base_rec, &m);
            }
            _ => {}
        }
    }

    fn dump_to_array(&self, array: &mut [f64], offset: &mut usize, _mask: &dyn SerdeMask) {
        match self {
            PostProcessingRecord::MolecularMultipole(rec) => {
                let m = MolmomMask::new();
                rec.dump_to_array(array, offset, &m);
            }
            PostProcessingRecord::Xtbml(rec) => {
                let m = XtbmlMask::new();
                rec.dump_to_array(array, offset, &m);
            }
        }
    }
}

/// A list of post-processing parameter records
#[derive(Debug, Clone, Default)]
pub struct PostProcessingParamList {
    list: Vec<PostProcessingRecord>,
}

impl PostProcessingParamList {
    /// Create a new empty post-processing parameter list
    pub fn new() -> Self {
        Self { list: Vec::new() }
    }

    /// Get the number of records in the list
    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// Check if the list is empty
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Push a record onto the list
    pub fn push(&mut self, record: PostProcessingRecord) {
        self.list.push(record);
    }

    /// Get a reference to a record at index
    pub fn get(&self, idx: usize) -> Option<&PostProcessingRecord> {
        self.list.get(idx)
    }

    /// Get a mutable reference to a record at index
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut PostProcessingRecord> {
        self.list.get_mut(idx)
    }

    /// Iterate over the records
    pub fn iter(&self) -> std::slice::Iter<'_, PostProcessingRecord> {
        self.list.iter()
    }

    /// Iterate over the records mutably
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, PostProcessingRecord> {
        self.list.iter_mut()
    }
}

impl PostProcessingParamList {
    /// Deserialize records from a TOML table
    pub fn load_from_toml(&mut self, table: &toml::Value) -> Result<()> {
        // Try molecular-multipole section
        if let Some(molmom_val) = table.get("molecular-multipole") {
            let mut record = MolmomRecord::default();
            record.load_from_toml(molmom_val)?;
            self.push(PostProcessingRecord::MolecularMultipole(record));
        }

        // Try xtbml section
        if let Some(xtbml_val) = table.get("xtbml") {
            let mut record = XtbmlRecord::default();
            record.load_from_toml(xtbml_val)?;
            self.push(PostProcessingRecord::Xtbml(record));
        }

        Ok(())
    }

    /// Serialize records to a TOML value
    pub fn dump_to_toml(&self) -> toml::Value {
        let mut table = toml::value::Table::new();
        for record in &self.list {
            let sub = record.dump_to_toml();
            // Merge sub-table into main table
            if let toml::Value::Table(sub_table) = sub {
                for (k, v) in sub_table {
                    table.insert(k, v);
                }
            }
        }
        toml::Value::Table(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_list() {
        let list = PostProcessingParamList::new();
        assert_eq!(list.len(), 0);
        assert!(list.is_empty());
    }

    #[test]
    fn test_push_and_get() {
        let mut list = PostProcessingParamList::new();
        list.push(PostProcessingRecord::MolecularMultipole(
            MolmomRecord::populate_default_param(),
        ));
        assert_eq!(list.len(), 1);
        assert!(matches!(
            list.get(0),
            Some(PostProcessingRecord::MolecularMultipole(_))
        ));
    }

    #[test]
    fn test_load_molmom_from_toml() {
        let toml_str = r#"
[molecular-multipole]
dipole = true
quadrupole = false
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        let mut list = PostProcessingParamList::new();
        list.load_from_toml(&value).unwrap();
        assert_eq!(list.len(), 1);
        match list.get(0) {
            Some(PostProcessingRecord::MolecularMultipole(rec)) => {
                assert!(rec.moldipm);
                assert!(!rec.molqp);
            }
            _ => panic!("Expected MolecularMultipole record"),
        }
    }

    #[test]
    fn test_load_xtbml_from_toml() {
        let toml_str = r#"
[xtbml]
geometry = true
density = false
orbital = false
energy = false
convolution = true
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        let mut list = PostProcessingParamList::new();
        list.load_from_toml(&value).unwrap();
        assert_eq!(list.len(), 1);
        match list.get(0) {
            Some(PostProcessingRecord::Xtbml(rec)) => {
                assert!(rec.xtbml_geometry);
                assert!(!rec.xtbml_density);
            }
            _ => panic!("Expected Xtbml record"),
        }
    }

    #[test]
    fn test_load_both_from_toml() {
        let toml_str = r#"
[molecular-multipole]
dipole = true
quadrupole = true

[xtbml]
geometry = true
density = true
orbital = true
energy = true
convolution = false
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        let mut list = PostProcessingParamList::new();
        list.load_from_toml(&value).unwrap();
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_dump_to_toml() {
        let mut list = PostProcessingParamList::new();
        list.push(PostProcessingRecord::MolecularMultipole(
            MolmomRecord::populate_default_param(),
        ));
        let value = list.dump_to_toml();
        let table = value.as_table().unwrap();
        assert!(table.contains_key("molecular-multipole"));
    }

    #[test]
    fn test_roundtrip() {
        let toml_str = r#"
[molecular-multipole]
dipole = true
quadrupole = false

[xtbml]
geometry = true
density = false
orbital = true
energy = true
convolution = true
a = [1.0, 2.0]
"#;
        let value: toml::Value = toml_str.parse().unwrap();
        let mut list = PostProcessingParamList::new();
        list.load_from_toml(&value).unwrap();

        let dumped = list.dump_to_toml();
        let mut list2 = PostProcessingParamList::new();
        list2.load_from_toml(&dumped).unwrap();
        assert_eq!(list.len(), list2.len());
    }
}
