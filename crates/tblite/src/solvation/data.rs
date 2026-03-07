//! Solvent properties and data for implicit solvation models
//!
//! This module contains:
//! - Solvent property definitions
//! - Solvent data lookup tables
//! - Methods to access solvent properties

use mctc::env::{Error, Real, Result};

/// Solvent properties for implicit solvation calculations
#[derive(Debug, Clone, PartialEq)]
pub struct Solvent {
    /// Solvent name (IUPAC or common name)
    pub name: &'static str,
    /// Dielectric constant (ε)
    pub epsilon: Real,
    /// Refractive index (n)
    pub n: Real,
    /// Density (g/cm³)
    pub density: Real,
    /// Temperature (K)
    pub temperature: Real,
    /// Surface tension (J/m²)
    pub surface_tension: Real,
    /// Acidity (pKa)
    pub pka: Real,
    /// Basicity (pKb)
    pub pkb: Real,
}

/// Detailed solvent properties
#[derive(Debug, Clone, PartialEq)]
pub struct SolventProperties {
    /// Solvent name
    pub name: &'static str,
    /// Dielectric constant (ε)
    pub epsilon: Real,
    /// Refractive index (n)
    pub n: Real,
    /// Density (g/cm³)
    pub density: Real,
    /// Temperature (K)
    pub temperature: Real,
    /// Surface tension (J/m²)
    pub surface_tension: Real,
    /// Acidity (pKa)
    pub pka: Real,
    /// Basicity (pKb)
    pub pkb: Real,
    /// Solvent radius parameter (Å)
    pub radius: Real,
    /// Solvent molar volume (cm³/mol)
    pub molar_volume: Real,
    /// Solvent polarizability (Å³)
    pub polarizability: Real,
}

impl Solvent {
    /// Create a new solvent instance
    pub fn new(
        name: &'static str,
        epsilon: Real,
        n: Real,
        density: Real,
        temperature: Real,
        surface_tension: Real,
        pka: Real,
        pkb: Real,
    ) -> Self {
        Self {
            name,
            epsilon,
            n,
            density,
            temperature,
            surface_tension,
            pka,
            pkb,
        }
    }

    /// Get water solvent properties at 298 K
    pub fn water() -> Self {
        Self::new(
            "Water", 78.36,  // Dielectric constant
            1.3330, // Refractive index
            0.9970, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0728, // Surface tension (J/m²)
            15.74,  // pKa
            15.74,  // pKb (for water, pKa = pKb)
        )
    }

    /// Get methanol solvent properties at 298 K
    pub fn methanol() -> Self {
        Self::new(
            "Methanol", 32.63,  // Dielectric constant
            1.3284, // Refractive index
            0.7914, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0225, // Surface tension (J/m²)
            15.5,   // pKa
            15.5,   // pKb
        )
    }

    /// Get ethanol solvent properties at 298 K
    pub fn ethanol() -> Self {
        Self::new(
            "Ethanol", 24.55,  // Dielectric constant
            1.3611, // Refractive index
            0.7893, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0228, // Surface tension (J/m²)
            16.0,   // pKa
            16.0,   // pKb
        )
    }

    /// Get acetonitrile solvent properties at 298 K
    pub fn acetonitrile() -> Self {
        Self::new(
            "Acetonitrile",
            35.69,  // Dielectric constant
            1.3441, // Refractive index
            0.7768, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0191, // Surface tension (J/m²)
            25.0,   // pKa
            25.0,   // pKb
        )
    }

    /// Get dimethyl sulfoxide (DMSO) solvent properties at 298 K
    pub fn dmso() -> Self {
        Self::new(
            "DMSO", 46.70,  // Dielectric constant
            1.4795, // Refractive index
            1.1004, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0436, // Surface tension (J/m²)
            35.1,   // pKa
            35.1,   // pKb
        )
    }

    /// Get acetone solvent properties at 298 K
    pub fn acetone() -> Self {
        Self::new(
            "Acetone", 20.70,  // Dielectric constant
            1.3590, // Refractive index
            0.7840, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0233, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
    }

    /// Get dichloromethane solvent properties at 298 K
    pub fn dichloromethane() -> Self {
        Self::new(
            "Dichloromethane",
            8.93,   // Dielectric constant
            1.4240, // Refractive index
            1.3260, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0281, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
    }

    /// Get chloroform solvent properties at 298 K
    pub fn chloroform() -> Self {
        Self::new(
            "Chloroform",
            4.81,   // Dielectric constant
            1.4450, // Refractive index
            1.4890, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0271, // Surface tension (J/m²)
            25.0,   // pKa
            25.0,   // pKb
        )
    }

    /// Get tetrahydrofuran solvent properties at 298 K
    pub fn tetrahydrofuran() -> Self {
        Self::new(
            "Tetrahydrofuran",
            7.43,   // Dielectric constant
            1.4070, // Refractive index
            0.8890, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0264, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
    }

    /// Get benzene solvent properties at 298 K
    pub fn benzene() -> Self {
        Self::new(
            "Benzene", 2.27,   // Dielectric constant
            1.4980, // Refractive index
            0.8760, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0289, // Surface tension (J/m²)
            43.0,   // pKa
            43.0,   // pKb
        )
    }

    /// Get toluene solvent properties at 298 K
    pub fn toluene() -> Self {
        Self::new(
            "Toluene", 2.38,   // Dielectric constant
            1.4960, // Refractive index
            0.8660, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0284, // Surface tension (J/m²)
            41.0,   // pKa
            41.0,   // pKb
        )
    }

    /// Get hexane solvent properties at 298 K
    pub fn hexane() -> Self {
        Self::new(
            "Hexane", 1.89,   // Dielectric constant
            1.3720, // Refractive index
            0.6590, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0184, // Surface tension (J/m²)
            50.0,   // pKa
            50.0,   // pKb
        )
    }

    /// Get cyclohexane solvent properties at 298 K
    pub fn cyclohexane() -> Self {
        Self::new(
            "Cyclohexane",
            2.02,   // Dielectric constant
            1.4260, // Refractive index
            0.7780, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0249, // Surface tension (J/m²)
            52.0,   // pKa
            52.0,   // pKb
        )
    }

    /// Get ethyl ether solvent properties at 298 K
    pub fn ethyl_ether() -> Self {
        Self::new(
            "Diethyl ether",
            4.24,   // Dielectric constant
            1.3520, // Refractive index
            0.7130, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0170, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
    }

    /// Get carbon tetrachloride solvent properties at 298 K
    pub fn carbon_tetrachloride() -> Self {
        Self::new(
            "Carbon tetrachloride",
            2.24,   // Dielectric constant
            1.4610, // Refractive index
            1.5940, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0269, // Surface tension (J/m²)
            44.0,   // pKa
            44.0,   // pKb
        )
    }

    /// Get nitromethane solvent properties at 298 K
    pub fn nitromethane() -> Self {
        Self::new(
            "Nitromethane",
            35.87,  // Dielectric constant
            1.3810, // Refractive index
            1.1370, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0367, // Surface tension (J/m²)
            10.2,   // pKa
            10.2,   // pKb
        )
    }

    /// Get propylene carbonate solvent properties at 298 K
    pub fn propylene_carbonate() -> Self {
        Self::new(
            "Propylene carbonate",
            64.92,  // Dielectric constant
            1.4780, // Refractive index
            1.2040, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0408, // Surface tension (J/m²)
            16.0,   // pKa
            16.0,   // pKb
        )
    }

    /// Get N,N-dimethylformamide solvent properties at 298 K
    pub fn n_n_dimethylformamide() -> Self {
        Self::new(
            "N,N-Dimethylformamide",
            36.70,  // Dielectric constant
            1.4280, // Refractive index
            0.9440, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0352, // Surface tension (J/m²)
            38.0,   // pKa
            38.0,   // pKb
        )
    }
}

/// Get solvent data from a predefined solvent name
///
/// # Arguments
/// * `name` - Solvent name (case-insensitive)
///
/// # Returns
/// Solvent properties if found, otherwise Error
pub fn get_solvent_data(name: &str) -> Result<Solvent> {
    let name = name.trim().to_lowercase();

    match name.as_str() {
        "water" | "h2o" => Ok(Solvent::water()),
        "methanol" => Ok(Solvent::methanol()),
        "ethanol" => Ok(Solvent::ethanol()),
        "acetonitrile" => Ok(Solvent::acetonitrile()),
        "dmso" | "dimethylsulfoxide" => Ok(Solvent::dmso()),
        "acetone" => Ok(Solvent::acetone()),
        "dichloromethane" => Ok(Solvent::dichloromethane()),
        "chloroform" => Ok(Solvent::chloroform()),
        "tetrahydrofuran" | "thf" => Ok(Solvent::tetrahydrofuran()),
        "benzene" => Ok(Solvent::benzene()),
        "toluene" => Ok(Solvent::toluene()),
        "hexane" => Ok(Solvent::hexane()),
        "cyclohexane" => Ok(Solvent::cyclohexane()),
        "diethylether" | "ethylether" | "ether" => Ok(Solvent::ethyl_ether()),
        "carbontetrachloride" | "carbon tetrachloride" => Ok(Solvent::carbon_tetrachloride()),
        "nitromethane" => Ok(Solvent::nitromethane()),
        "propylencarbonate" | "propylene carbonate" => Ok(Solvent::propylene_carbonate()),
        "dmf" | "dimethylformamide" | "n,n-dimethylformamide" => {
            Ok(Solvent::n_n_dimethylformamide())
        }
        _ => Err(Error::InvalidInput(format!("Unknown solvent: {}", name))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solvent_creation() {
        let water = Solvent::water();
        assert_eq!(water.name, "Water");
        assert!((water.epsilon - 78.36).abs() < 1e-4);
        assert!((water.n - 1.3330).abs() < 1e-4);
        assert!((water.density - 0.9970).abs() < 1e-4);
    }

    #[test]
    fn test_solvent_lookup() {
        let water = get_solvent_data("water").unwrap();
        assert_eq!(water.name, "Water");

        let water2 = get_solvent_data("H2O").unwrap();
        assert_eq!(water2.name, "Water");

        let meoh = get_solvent_data("methanol").unwrap();
        assert_eq!(meoh.name, "Methanol");
    }

    #[test]
    #[should_panic(expected = "Unknown solvent")]
    fn test_unknown_solvent() {
        get_solvent_data("nonexistent").unwrap();
    }
}
