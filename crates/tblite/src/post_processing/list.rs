//! Post-processing list container
//!
//! Reference: tblite/src/tblite/post_processing/list.f90

use mctc::env::Error;
use mctc::io::Structure;

use std::any::Any;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::post_processing::r#type::PostProcessingType;
use crate::wavefunction::Wavefunction;

/// Post-processing record storing boxed post-processing type
struct PostProcessingRecord {
    pproc: Box<dyn PostProcessingType>,
}

/// Post-processing list container collecting post-processing methods
#[derive(Default)]
pub struct PostProcessingList {
    list: Vec<PostProcessingRecord>,
    n: usize,
    dict: DoubleDictionary,
}

impl PostProcessingList {
    /// Create a new empty post-processing list
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a post-processing item to the list
    pub fn push(&mut self, pproc: Box<dyn PostProcessingType>) {
        // Check for duplicates
        if self.is_duplicate(pproc.label()) {
            return;
        }

        // Grow the list if needed
        if self.n >= self.list.len() {
            self.list.push(PostProcessingRecord { pproc });
        } else {
            self.list[self.n] = PostProcessingRecord { pproc };
        }
        self.n += 1;
    }

    /// Check if a label already exists in the list
    fn is_duplicate(&self, label: &str) -> bool {
        self.list[..self.n].iter().any(|r| r.pproc.label() == label)
    }

    /// Get number of items in the list
    pub fn len(&self) -> usize {
        self.n
    }

    /// Check if the list is empty
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Get the dictionary with results
    pub fn dict(&self) -> &DoubleDictionary {
        &self.dict
    }

    /// Get mutable dictionary with results
    pub fn dict_mut(&mut self) -> &mut DoubleDictionary {
        &mut self.dict
    }

    /// Compute all post-processing items
    pub fn compute(
        &mut self,
        mol: &Structure,
        wfn: &Wavefunction,
        cache_list: &mut [ContainerCache],
        ctx: &mut Context,
        prlevel: i32,
    ) -> crate::error::Result<()> {
        for i in 0..self.n {
            self.list[i]
                .pproc
                .compute(mol, wfn, cache_list, ctx, prlevel, &mut self.dict)?;
        }
        Ok(())
    }

    /// Print timing information for all post-processing items
    pub fn print_timer(&mut self, prlevel: i32, ctx: &mut Context) {
        for i in 0..self.n {
            self.list[i].pproc.print_timer(prlevel, ctx);
        }
    }

    /// Get information string for all post-processing items
    pub fn info(&self, verbosity: i32, indent: &str) -> String {
        let mut s = format!("{}Post processing:\n", indent);
        for i in 0..self.n {
            s.push_str(&self.list[i].pproc.info(verbosity, indent));
            s.push('\n');
        }
        s
    }

    /// Pack results into the results dictionary
    pub fn pack_res(&mut self) {
        // Transfer dictionary contents to results - the dict is already populated
        // during compute() calls
    }
}

/// Add post-processing items from parameter list
pub fn add_post_processing(
    list: &mut PostProcessingList,
    param: &[Box<dyn SerdeRecord>],
) -> crate::error::Result<()> {
    for par in param {
        if let Some(molmom) = par.downcast_ref::<MolmomRecord>() {
            let pp = MolecularMoments::new(molmom);
            list.push(Box::new(pp));
        } else if let Some(xtbml) = par.downcast_ref::<XtbmlRecord>() {
            let pp = XtbmlFeatures::new(xtbml);
            list.push(Box::new(pp));
        }
    }
    Ok(())
}

/// Trait for serialization records (similar to serde_record in Fortran)
pub trait SerdeRecord: Any + Send + Sync {
    /// Get the record type name
    fn name(&self) -> &str;

    /// Convert to `Any` for downcasting
    fn as_any(&self) -> &dyn Any;
}

/// Extension trait for downcasting from SerdeRecord
pub trait SerdeRecordDowncast {
    fn downcast_ref<T: 'static>(&self) -> Option<&T>;
}

impl SerdeRecordDowncast for dyn SerdeRecord {
    fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref::<T>()
    }
}

/// Molecular multipole moment record
#[derive(Debug, Clone)]
pub struct MolmomRecord {
    /// Compute molecular dipole
    pub moldipm: bool,
    /// Compute molecular quadrupole
    pub molqp: bool,
}

impl SerdeRecord for MolmomRecord {
    fn name(&self) -> &str {
        "molecular_multipole_record"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// XTB-ML features record
#[derive(Debug, Clone)]
pub struct XtbmlRecord {
    /// Use XYZ format for geometry
    pub use_xyz: bool,
}

impl SerdeRecord for XtbmlRecord {
    fn name(&self) -> &str {
        "xtbml_features_record"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Molecular moments post-processing (placeholder for actual implementation)
#[derive(Debug, Clone)]
pub struct MolecularMoments {
    pub label: String,
    pub comp_dipm: bool,
    pub comp_qm: bool,
}

impl MolecularMoments {
    /// Create new molecular moments post-processing from record
    pub fn new(record: &MolmomRecord) -> Self {
        Self {
            label: "Molecular Multipole Moments".to_string(),
            comp_dipm: record.moldipm,
            comp_qm: record.molqp,
        }
    }
}

impl PostProcessingType for MolecularMoments {
    fn label(&self) -> &str {
        &self.label
    }

    fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label)
    }
}

/// XTB-ML features post-processing (placeholder for actual implementation)
#[derive(Debug, Clone)]
pub struct XtbmlFeatures {
    pub label: String,
}

impl XtbmlFeatures {
    /// Create new XTB-ML features post-processing from record
    pub fn new(_record: &XtbmlRecord) -> Self {
        Self {
            label: "xTB ML Features".to_string(),
        }
    }
}

impl PostProcessingType for XtbmlFeatures {
    fn label(&self) -> &str {
        &self.label
    }

    fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label)
    }
}

/// Wiberg bond orders post-processing (placeholder for actual implementation)
#[derive(Debug, Clone)]
pub struct WibergBondOrders {
    pub label: String,
}

impl WibergBondOrders {
    /// Create new Wiberg bond orders post-processing
    pub fn new() -> Self {
        Self {
            label: "Mayer-Wiberg bond orders".to_string(),
        }
    }
}

impl PostProcessingType for WibergBondOrders {
    fn label(&self) -> &str {
        &self.label
    }

    fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label)
    }
}

/// Add post-processing from CLI config string
pub fn add_post_processing_cli(
    list: &mut PostProcessingList,
    config: &str,
    _error: &mut Option<Error>,
) -> crate::error::Result<()> {
    match config {
        "bond-orders" => {
            let wbo = WibergBondOrders::new();
            list.push(Box::new(wbo));
            Ok(())
        }
        "molmom" => {
            let record = MolmomRecord {
                moldipm: true,
                molqp: true,
            };
            let pp = MolecularMoments::new(&record);
            list.push(Box::new(pp));
            Ok(())
        }
        "xtbml" => {
            let record = XtbmlRecord { use_xyz: false };
            let pp = XtbmlFeatures::new(&record);
            list.push(Box::new(pp));
            Ok(())
        }
        "xtbml-xyz" | "xtbml_xyz" => {
            let record = XtbmlRecord { use_xyz: true };
            let pp = XtbmlFeatures::new(&record);
            list.push(Box::new(pp));
            Ok(())
        }
        _ => {
            // Try to parse as TOML file path
            if config.ends_with(".toml") || config.contains('/') {
                return Err(crate::error::Error::new(format!(
                    "TOML file loading not yet implemented: {}",
                    config
                )));
            }
            Err(crate::error::Error::new(format!(
                "Unknown post-processing config: {}",
                config
            )))
        }
    }
}

/// Add bond orders post-processing directly
pub fn add_bond_orders(list: &mut PostProcessingList) {
    let wbo = WibergBondOrders::new();
    list.push(Box::new(wbo));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_post_processing_list_new() {
        let list = PostProcessingList::new();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
    }

    #[test]
    fn test_post_processing_list_push() {
        let mut list = PostProcessingList::new();
        let wbo = WibergBondOrders::new();
        list.push(Box::new(wbo));

        assert!(!list.is_empty());
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn test_post_processing_list_duplicate() {
        let mut list = PostProcessingList::new();
        let wbo1 = WibergBondOrders::new();
        let wbo2 = WibergBondOrders::new();
        list.push(Box::new(wbo1));
        list.push(Box::new(wbo2));

        // Should only have one since duplicate is detected
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn test_post_processing_list_info() {
        let mut list = PostProcessingList::new();
        let wbo = WibergBondOrders::new();
        list.push(Box::new(wbo));

        let info = list.info(0, "");
        assert!(info.contains("Mayer-Wiberg bond orders"));
    }

    #[test]
    fn test_add_bond_orders() {
        let mut list = PostProcessingList::new();
        add_bond_orders(&mut list);

        assert_eq!(list.len(), 1);
        assert_eq!(list.info(0, "").lines().count(), 2); // "Post processing:\n" + item
    }

    #[test]
    fn test_add_post_processing_cli_bond_orders() {
        let mut list = PostProcessingList::new();
        let mut error = None;
        add_post_processing_cli(&mut list, "bond-orders", &mut error).unwrap();

        assert_eq!(list.len(), 1);
    }

    #[test]
    fn test_add_post_processing_cli_molmom() {
        let mut list = PostProcessingList::new();
        let mut error = None;
        add_post_processing_cli(&mut list, "molmom", &mut error).unwrap();

        assert_eq!(list.len(), 1);
        let info = list.info(0, "");
        assert!(info.contains("Molecular Multipole Moments"));
    }
}
