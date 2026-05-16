//! Geometry-based xtbml features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/geometry.f90

use mctc::env::Real;
use mctc::io::Structure;

use crate::container::ContainerCache;
use crate::post_processing::xtb_ml::convolution::XtbmlConvolution;
use crate::post_processing::xtb_ml::features::XtbmlFeature;
use crate::post_processing::xtb_ml::features::XtbmlFeatureType;
use crate::wavefunction::Wavefunction;
use crate::xtb::XtbCalculator;

/// Geometry-based features type
#[derive(Default, Clone, Debug)]
pub struct XtbmlGeometryFeatures {
    /// Base feature
    pub base: XtbmlFeature,
    /// Coordination numbers per atom
    pub cn_atom: Vec<Real>,
}

impl XtbmlGeometryFeatures {
    /// Create new geometry-based features
    pub fn new() -> Self {
        Self {
            base: XtbmlFeature::new("geometry-based features"),
            cn_atom: Vec::new(),
        }
    }

    /// Setup the feature container
    pub fn setup(&mut self) {
        self.base.label = "geometry-based features".to_string();
        self.base.dict = crate::api::double_dictionary::DoubleDictionary::new();
        self.base.dict_ext = crate::api::double_dictionary::DoubleDictionary::new();
        self.cn_atom.clear();
    }

    /// Compute geometry features (stub implementation)
    pub fn compute_features(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
    ) -> crate::error::Result<()> {
        // Stub implementation
        Ok(())
    }

    /// Compute extended geometry features (stub implementation)
    pub fn compute_extended(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
        _convolution: &XtbmlConvolution,
    ) -> crate::error::Result<()> {
        // Stub implementation
        Ok(())
    }
}

impl XtbmlFeatureType for XtbmlGeometryFeatures {
    fn label(&self) -> &str {
        self.base.label()
    }

    fn setup(&mut self) {
        self.setup();
    }

    fn get_n_features(&self) -> usize {
        self.base.get_n_features()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xtbml_geometry_features_new() {
        let geom = XtbmlGeometryFeatures::new();
        assert_eq!(geom.base.label, "geometry-based features");
    }

    #[test]
    fn test_xtbml_geometry_features_setup() {
        let mut geom = XtbmlGeometryFeatures::new();
        geom.setup();
        assert_eq!(geom.base.label, "geometry-based features");
        assert!(geom.cn_atom.is_empty());
    }
}
