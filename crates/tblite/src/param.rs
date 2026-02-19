//! Parameter handling and serialization
//!
//! Provides parameter serialization/deserialization and file loading functionality.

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

#[cfg(all(test, feature = "tempfile"))]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_parameters_default() {
        let params = Parameters::default();
        assert_eq!(params.version, "1.0");
        assert!(params.atomic.is_empty());
        assert!(params.interactions.is_empty());
    }

    #[test]
    fn test_parameters_json_serialization() {
        let mut params = Parameters::default();
        params.atomic.push(AtomicParameters {
            z: 1,
            radius: 0.37,
            electronegativity: 2.20,
            hardness: 0.5,
        });
        params.interactions.push(InteractionParameters {
            kind: "dispersion".to_string(),
            parameters: vec![1.0, 2.0, 3.0],
        });

        let temp_file = NamedTempFile::new().unwrap();
        params.save_to_json(temp_file.path()).unwrap();

        let loaded = Parameters::load_from_json(temp_file.path()).unwrap();
        assert_eq!(loaded.version, params.version);
        assert_eq!(loaded.atomic.len(), params.atomic.len());
        assert_eq!(loaded.atomic[0].z, params.atomic[0].z);
        assert_eq!(loaded.interactions.len(), params.interactions.len());
        assert_eq!(loaded.interactions[0].kind, params.interactions[0].kind);
    }

    #[test]
    fn test_parameters_toml_serialization() {
        let mut params = Parameters::default();
        params.atomic.push(AtomicParameters {
            z: 1,
            radius: 0.37,
            electronegativity: 2.20,
            hardness: 0.5,
        });

        let temp_file = NamedTempFile::new().unwrap();
        params.save_to_toml(temp_file.path()).unwrap();

        let loaded = Parameters::load_from_toml(temp_file.path()).unwrap();
        assert_eq!(loaded.version, params.version);
        assert_eq!(loaded.atomic.len(), params.atomic.len());
        assert_eq!(loaded.atomic[0].z, params.atomic[0].z);
    }
}
