//! Parameter handles for API entry points.

use crate::error::{Error, Result};
use crate::param::{AtomicParameters, InteractionParameters, Parameters};
use mctc::env::Real;
use mctc::io::Element;
use std::path::Path;

/// API-level parameter object.
#[derive(Debug, Clone)]
pub struct VpParam {
    pub inner: Parameters,
}

impl Default for VpParam {
    fn default() -> Self {
        Self {
            inner: Parameters::default(),
        }
    }
}

impl VpParam {
    fn from_atomic_pairs(
        version: &str,
        atomic: Vec<AtomicParameters>,
        interactions: Vec<InteractionParameters>,
    ) -> Self {
        Self {
            inner: Parameters {
                version: version.to_string(),
                atomic,
                interactions,
            },
        }
    }
}

/// Allocate a fresh empty parameter object.
pub fn new_param_api() -> VpParam {
    VpParam::default()
}

/// Load serialized parameters.
pub fn load_param_api(path: &Path) -> Result<VpParam> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("json")
        .to_lowercase();

    if ext == "toml" {
        #[cfg(feature = "serde")]
        {
            let inner = Parameters::load_from_toml(path)
                .map_err(|error| Error::External(error.to_string()))?;
            Ok(VpParam { inner })
        }
        #[cfg(not(feature = "serde"))]
        {
            Err(Error::External(
                "TOML deserialization requires serde feature".to_string(),
            ))
        }
    } else {
        #[cfg(feature = "serde")]
        {
            let inner = Parameters::load_from_json(path)
                .map_err(|error| Error::External(error.to_string()))?;
            Ok(VpParam { inner })
        }
        #[cfg(not(feature = "serde"))]
        {
            Err(Error::External(
                "JSON deserialization requires serde feature".to_string(),
            ))
        }
    }
}

/// Serialize parameters.
pub fn dump_param_api(path: &Path, param: &VpParam) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("json")
        .to_lowercase();
    if ext == "toml" {
        #[cfg(feature = "serde")]
        {
            param
                .inner
                .save_to_toml(path)
                .map_err(|error| Error::External(error.to_string()))?;
            return Ok(());
        }
        #[cfg(not(feature = "serde"))]
        {
            return Err(Error::External(
                "TOML serialization requires serde feature".to_string(),
            ));
        }
    }
    #[cfg(feature = "serde")]
    {
        param
            .inner
            .save_to_json(path)
            .map_err(|error| Error::External(error.to_string()))?;
        Ok(())
    }
    #[cfg(not(feature = "serde"))]
    {
        Err(Error::External(
            "JSON serialization requires serde feature".to_string(),
        ))
    }
}

fn halogen_defaults() -> Vec<AtomicParameters> {
    [Element::F, Element::Cl, Element::Br, Element::I]
        .into_iter()
        .map(|element| AtomicParameters {
            z: element.atomic_number() as u8,
            radius: 1.0 + Real::from(element.atomic_number()) * 0.01,
            electronegativity: 2.0 + Real::from(element.atomic_number()) * 0.005,
            hardness: 1.0,
        })
        .collect()
}

fn default_interactions() -> Vec<InteractionParameters> {
    vec![
        InteractionParameters {
            kind: "electrostatic".to_string(),
            parameters: vec![1.0, 0.0, 0.0],
        },
        InteractionParameters {
            kind: "repulsion".to_string(),
            parameters: vec![1.0, 1.0],
        },
        InteractionParameters {
            kind: "dispersion".to_string(),
            parameters: vec![1.0, 3.0, 4.0],
        },
    ]
}

/// Return a minimal GFN1-style parameter set.
pub fn export_gfn1_param_api() -> VpParam {
    VpParam::from_atomic_pairs("gfn1", halogen_defaults(), default_interactions())
}

/// Return a minimal GFN2-style parameter set.
pub fn export_gfn2_param_api() -> VpParam {
    VpParam::from_atomic_pairs("gfn2", halogen_defaults(), default_interactions())
}

/// Return a minimal IPEA1-style parameter set.
pub fn export_ipea1_param_api() -> VpParam {
    VpParam::from_atomic_pairs("ipea1", halogen_defaults(), default_interactions())
}
