//! Post-processing list container
//!
//! Reference: tblite/src/tblite/post_processing/list.f90

use mctc::env::Error;
use mctc::io::Structure;

use std::any::Any;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::param::post_processing::PostProcessingRecord as PostProcessingParamRecord;
use crate::post_processing::r#type::PostProcessingType;
use crate::wavefunction::Wavefunction;

pub use crate::param::molmom::MolmomRecord;
pub use crate::param::xtbml::XtbmlRecord;
pub use crate::post_processing::molmom::MolecularMoments;
pub use crate::post_processing::wbo::WibergBondOrders;
pub use crate::post_processing::xtb_ml::xtbml::XtbmlType;
pub use crate::post_processing::xtb_ml::xtbml::XtbmlType as XtbmlFeatures;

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

/// Trait for post-processing parameter records accepted by legacy callers.
pub trait SerdeRecord: Any + Send + Sync {
    /// Get the record type name.
    fn name(&self) -> &str;

    /// Convert to `Any` for downcasting.
    fn as_any(&self) -> &dyn Any;
}

impl SerdeRecord for MolmomRecord {
    fn name(&self) -> &str {
        "molecular_multipole_record"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SerdeRecord for XtbmlRecord {
    fn name(&self) -> &str {
        "xtbml_features_record"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Extension trait for downcasting from legacy `SerdeRecord` values.
pub trait SerdeRecordDowncast {
    fn downcast_ref<T: 'static>(&self) -> Option<&T>;
}

impl SerdeRecordDowncast for dyn SerdeRecord {
    fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }
}

/// Source of post-processing parameters.
pub trait PostProcessingParamSource {
    /// Add the represented post-processing item to the list.
    fn add_to_post_processing(&self, list: &mut PostProcessingList);
}

impl PostProcessingParamSource for PostProcessingParamRecord {
    fn add_to_post_processing(&self, list: &mut PostProcessingList) {
        match self {
            PostProcessingParamRecord::MolecularMultipole(molmom) => {
                list.push(Box::new(MolecularMoments::new(molmom)));
            }
            PostProcessingParamRecord::Xtbml(xtbml) => {
                list.push(Box::new(XtbmlType::new(xtbml)));
            }
        }
    }
}

impl PostProcessingParamSource for Box<dyn SerdeRecord> {
    fn add_to_post_processing(&self, list: &mut PostProcessingList) {
        if let Some(molmom) = self.as_ref().as_any().downcast_ref::<MolmomRecord>() {
            list.push(Box::new(MolecularMoments::new(molmom)));
        } else if let Some(xtbml) = self.as_ref().as_any().downcast_ref::<XtbmlRecord>() {
            list.push(Box::new(XtbmlType::new(xtbml)));
        }
    }
}

/// Add post-processing items from parameter list
pub fn add_post_processing<T: PostProcessingParamSource>(
    list: &mut PostProcessingList,
    param: &[T],
) -> crate::error::Result<()> {
    for par in param {
        par.add_to_post_processing(list);
    }
    Ok(())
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
            let record = MolmomRecord::populate_default_param();
            let pp = MolecularMoments::new(&record);
            list.push(Box::new(pp));
            Ok(())
        }
        "xtbml" => {
            let record = XtbmlRecord::populate_default_param(Some(false));
            let pp = XtbmlType::new(&record);
            list.push(Box::new(pp));
            Ok(())
        }
        "xtbml-xyz" | "xtbml_xyz" => {
            let record = XtbmlRecord::populate_default_param(Some(true));
            let pp = XtbmlType::new(&record);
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

    #[test]
    fn test_add_post_processing_from_param_records_uses_real_types() {
        let mut list = PostProcessingList::new();
        let params = vec![
            PostProcessingParamRecord::MolecularMultipole(MolmomRecord::populate_default_param()),
            PostProcessingParamRecord::Xtbml(XtbmlRecord::default()),
        ];

        add_post_processing(&mut list, &params).unwrap();

        assert_eq!(list.len(), 2);
        let info = list.info(0, "");
        assert!(info.contains("Molecular Multipole Moments"));
        assert!(info.contains("xTB ML features post-processing"));
    }

    #[test]
    fn test_add_post_processing_accepts_legacy_boxed_records() {
        let mut list = PostProcessingList::new();
        let params: Vec<Box<dyn SerdeRecord>> = vec![
            Box::new(MolmomRecord::populate_default_param()),
            Box::new(XtbmlRecord::default()),
        ];

        add_post_processing(&mut list, &params).unwrap();

        assert_eq!(list.len(), 2);
        assert!(params[0].downcast_ref::<MolmomRecord>().is_some());
        assert!(params[1].downcast_ref::<XtbmlRecord>().is_some());
    }
}
