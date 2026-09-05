//! Geometry-based xtbml features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/geometry.f90

use mctc::env::Real;
use mctc::io::Structure;

use crate::container::ContainerCache;
use crate::post_processing::xtb_ml::convolution::XtbmlConvolution;
use crate::post_processing::xtb_ml::features::XtbmlFeature;
use crate::post_processing::xtb_ml::features::XtbmlFeatureType;
use crate::electronic::ElectronicState;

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
        self.base.dict = crate::post_processing::dictionary::DoubleDictionary::new();
        self.base.dict_ext = crate::post_processing::dictionary::DoubleDictionary::new();
        self.cn_atom.clear();
    }

    /// Compute geometry features (stub implementation)
    pub fn compute_features(
        &mut self,
        _mol: &Structure,
        _wfn: &ElectronicState,
        _integrals: &(),
        _cache_list: &mut [ContainerCache],
    ) -> crate::error::Result<()> {
        // Stub implementation
        Ok(())
    }

    /// Compute extended geometry features (stub implementation)
    pub fn compute_extended(
        &mut self,
        _mol: &Structure,
        _wfn: &ElectronicState,
        _integrals: &(),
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
