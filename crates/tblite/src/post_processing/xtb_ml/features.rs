//! Abstract base class for xtb-based features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/features.f90

use crate::api::double_dictionary::DoubleDictionary;
use std::fmt::Debug;

/// Abstract base trait for xTB ML features
pub trait XtbmlFeatureType {
    /// Get the label
    fn label(&self) -> &str;

    /// Setup the feature container
    fn setup(&mut self);

    /// Get number of features
    fn get_n_features(&self) -> usize;

    /// Get information string
    fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label())
    }
}

/// Base implementation for xtbml feature type
#[derive(Default, Clone, Debug)]
pub struct XtbmlFeature {
    /// Number of features
    pub n_features: usize,
    /// Label
    pub label: String,
    /// Dictionary for features
    pub dict: DoubleDictionary,
    /// Dictionary for extended features
    pub dict_ext: DoubleDictionary,
}

impl XtbmlFeature {
    /// Create a new xtbml feature
    pub fn new(label: &str) -> Self {
        Self {
            n_features: 0,
            label: label.to_string(),
            dict: DoubleDictionary::new(),
            dict_ext: DoubleDictionary::new(),
        }
    }
}

impl XtbmlFeatureType for XtbmlFeature {
    fn label(&self) -> &str {
        &self.label
    }

    fn setup(&mut self) {
        self.label = "General feature class".to_string();
        self.dict = DoubleDictionary::new();
        self.dict_ext = DoubleDictionary::new();
    }

    fn get_n_features(&self) -> usize {
        self.dict.len() + self.dict_ext.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xtbml_feature_new() {
        let feature = XtbmlFeature::new("test");
        assert_eq!(feature.label, "test");
        assert_eq!(feature.n_features, 0);
    }

    #[test]
    fn test_xtbml_feature_setup() {
        let mut feature = XtbmlFeature::new("test");
        feature.setup();
        assert_eq!(feature.label, "General feature class");
        assert!(feature.dict.is_empty());
        assert!(feature.dict_ext.is_empty());
    }

    #[test]
    fn test_xtbml_feature_get_n_features() {
        let mut feature = XtbmlFeature::new("test");
        feature.dict.insert("test1", 1.0);
        feature.dict.insert("test2", 2.0);
        assert_eq!(feature.get_n_features(), 2);
    }
}
