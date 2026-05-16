//! Parameter handling and serialization for tblite
//!
//! Reference: tblite/src/tblite/param/

pub mod charge;
pub mod dispersion;
pub mod element;
pub mod halogen;
pub mod hamiltonian;
pub mod mask;
pub mod molmom;
pub mod multipole;
pub mod post_processing;
pub mod repulsion;
pub mod serde_trait;
pub mod thirdorder;
pub mod xtbml;

pub use charge::{count_mask as count_charge_mask, ChargeMask, ChargeRecord, CoulombKernel};
pub use dispersion::{count_mask as count_dispersion_mask, DispersionMask, DispersionRecord};
pub use element::{count_mask, ElementMask, ElementRecord};
pub use halogen::{count_mask as count_halogen_mask, HalogenMask, HalogenRecord};
pub use hamiltonian::{count_mask as count_hamiltonian_mask, HamiltonianMask, HamiltonianRecord};
pub use mask::{
    AllowedRecords, ChargeMask as MaskChargeMask, HalogenMask as MaskHalogenMask, ParamMask,
    ThirdorderMask as MaskThirdorderMask,
};
pub use molmom::{count_mask as count_molmom_mask, MolmomMask, MolmomRecord};
pub use multipole::{count_mask as count_multipole_mask, MultipoleMask, MultipoleRecord};
pub use repulsion::{count_mask as count_repulsion_mask, RepulsionMask, RepulsionRecord};
pub use serde_trait::{SerdeMask, SerdeRecord};
pub use thirdorder::{count_mask as count_thirdorder_mask, ThirdorderMask, ThirdorderRecord};
pub use xtbml::{count_mask as count_xtbml_mask, XtbmlMask, XtbmlRecord};

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::path::Path;

/// Parameter set struct
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Parameters {
    /// Version information
    pub version: String,
    /// Atomic parameters
    pub atomic: Vec<AtomicParameters>,
    /// Interaction parameters
    pub interactions: Vec<InteractionParameters>,
}

/// Atomic parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicParameters {
    /// Atomic number
    pub z: u8,
    /// Atomic radius
    pub radius: f64,
    /// Electronegativity
    pub electronegativity: f64,
    /// Hardness
    pub hardness: f64,
}

/// Interaction parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InteractionParameters {
    /// Type of interaction
    pub kind: String,
    /// Parameters for interaction
    pub parameters: Vec<f64>,
}

impl Parameters {
    /// Load parameters from a JSON file
    #[cfg(feature = "serde")]
    pub fn load_from_json<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let params = serde_json::from_str(&contents)?;
        Ok(params)
    }

    /// Save parameters to a JSON file
    #[cfg(feature = "serde")]
    pub fn save_to_json<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let file = File::create(path)?;
        serde_json::to_writer_pretty(file, self)?;
        Ok(())
    }

    /// Load parameters from a TOML file
    #[cfg(feature = "serde")]
    pub fn load_from_toml<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let params = toml::from_str(&contents)?;
        Ok(params)
    }

    /// Save parameters to a TOML file
    #[cfg(feature = "serde")]
    pub fn save_to_toml<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = File::create(path)?;
        let toml_str = toml::to_string_pretty(self)?;
        file.write_all(toml_str.as_bytes())?;
        Ok(())
    }
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            version: "1.0".to_string(),
            atomic: Vec::new(),
            interactions: Vec::new(),
        }
    }
}
