//! Solvent properties and data for implicit solvation models
//!
//! This module contains:
//! - Solvent property definitions
//! - Solvent data lookup tables
//! - Methods to access solvent properties

use mctc::env::{Error, Real, Result};

pub mod alpb;
pub mod cds;
pub mod shift;

const MISSING_VDW: Real = -1.0;

const VDW_RADII_D3: &[Real] = &[
    1.09155, 0.86735, 1.74780, 1.54910, 1.60800, 1.45515, 1.31125, 1.24085, 1.14980, 1.06870,
    1.85410, 1.74195, 2.00530, 1.89585, 1.75085, 1.65535, 1.55230, 1.45740, 2.12055, 2.05175,
    1.94515, 1.88210, 1.86055, 1.72070, 1.77310, 1.72105, 1.71635, 1.67310, 1.65040, 1.61545,
    1.97895, 1.93095, 1.83125, 1.76340, 1.68310, 1.60480, 2.30880, 2.23820, 2.10980, 2.02985,
    1.92980, 1.87715, 1.78450, 1.73115, 1.69875, 1.67625, 1.66540, 1.73100, 2.13115, 2.09370,
    2.00750, 1.94505, 1.86900, 1.79445, 2.52835, 2.59070, 2.31305, 2.31005, 2.28510, 2.26355,
    2.24480, 2.22575, 2.21170, 2.06215, 2.12135, 2.07705, 2.13970, 2.12250, 2.11040, 2.09930,
    2.00650, 2.12250, 2.04900, 1.99275, 1.94775, 1.87450, 1.72280, 1.67625, 1.62820, 1.67995,
    2.15635, 2.13820, 2.05875, 2.00270, 1.93220, 1.86080, 2.53980, 2.46470, 2.35215, 2.21260,
    2.22970, 2.19785, 2.17695, 2.21705,
];

const COSMO_STUB: Real = 2.223;
const VDW_RADII_COSMO: &[Real] = &[
    1.3000, 1.6380, 1.5700, 1.0530, 2.0480, 2.0000, 1.8300, 1.7200, 1.7200, 1.8018, 1.8000, 1.6380,
    2.1530, 2.2000, 2.1060, 2.1600, 2.0500, 2.2000, 2.2230, COSMO_STUB, COSMO_STUB, 2.2930,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, 1.6260,
    COSMO_STUB, 2.7000, 2.3500, 2.2000, 2.1600, 2.3630, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, 2.2580, 2.5500, 2.4100, 2.4100, 2.3200, 2.5270, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, 2.3600, 2.4220, 2.3050, 2.3630, 2.5740, COSMO_STUB, COSMO_STUB,
    COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB, COSMO_STUB,
];

const VDW_RADII_BONDI: &[Real] = &[
    1.10,
    1.40,
    1.81,
    1.53,
    1.92,
    1.70,
    1.55,
    1.52,
    1.47,
    1.54,
    2.27,
    1.73,
    1.84,
    2.10,
    1.80,
    1.80,
    1.75,
    1.88,
    2.75,
    2.31,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.87,
    2.11,
    1.85,
    1.90,
    1.83,
    2.02,
    3.03,
    2.49,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.93,
    2.17,
    2.06,
    2.06,
    1.98,
    2.16,
    3.43,
    2.68,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    MISSING_VDW,
    1.96,
    2.02,
    2.07,
    1.97,
    2.02,
    2.20,
    3.48,
    2.83,
];

const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;

fn vdw_lookup(table: &[Real], atomic_number: usize) -> Real {
    if atomic_number == 0 || atomic_number > table.len() {
        MISSING_VDW
    } else {
        table[atomic_number - 1]
    }
}

pub fn get_vdw_rad_d3(atomic_number: usize) -> Real {
    let r = vdw_lookup(&VDW_RADII_D3, atomic_number);
    if r > 0.0 {
        r * ANGSTROM_TO_BOHR
    } else {
        r
    }
}

pub fn get_vdw_rad_cosmo(atomic_number: usize) -> Real {
    let r = vdw_lookup(&VDW_RADII_COSMO, atomic_number);
    if r > 0.0 {
        r * ANGSTROM_TO_BOHR
    } else {
        r
    }
}

pub fn get_vdw_rad_bondi(atomic_number: usize) -> Real {
    let r = vdw_lookup(&VDW_RADII_BONDI, atomic_number);
    if r > 0.0 {
        r * ANGSTROM_TO_BOHR
    } else {
        r
    }
}

/// Solvent properties for implicit solvation calculations
#[derive(Debug, Clone, PartialEq)]
pub struct Solvent {
    /// Solvent name (IUPAC or common name)
    pub name: &'static str,
    /// Dielectric constant (ε)
    pub epsilon: Real,
    /// Refractive index (n)
    pub n: Real,
    /// Hydrogen-bond acidity descriptor
    pub alpha: Real,
    /// Hydrogen-bond basicity descriptor
    pub beta: Real,
    /// Surface tension like descriptor from upstream tblite tables
    pub gamma: Real,
    /// Aromaticity / pi interaction descriptor from upstream tables
    pub phi2: Real,
    /// Halogen-bond / polar correction descriptor from upstream tables
    pub psi2: Real,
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
    fn reference_only(name: &'static str, epsilon: Real, n: Real) -> Self {
        Self::new(name, epsilon, n, 0.0, 298.15, 0.0, 0.0, 0.0)
    }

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
            alpha: 0.0,
            beta: 0.0,
            gamma: 0.0,
            phi2: 0.0,
            psi2: 0.0,
            density,
            temperature,
            surface_tension,
            pka,
            pkb,
        }
    }

    fn with_schema(mut self, alpha: Real, beta: Real, gamma: Real, phi2: Real, psi2: Real) -> Self {
        self.alpha = alpha;
        self.beta = beta;
        self.gamma = gamma;
        self.phi2 = phi2;
        self.psi2 = psi2;
        self
    }

    fn reference_with_schema(
        name: &'static str,
        epsilon: Real,
        n: Real,
        alpha: Real,
        beta: Real,
        gamma: Real,
        phi2: Real,
        psi2: Real,
    ) -> Self {
        Self::reference_only(name, epsilon, n).with_schema(alpha, beta, gamma, phi2, psi2)
    }

    /// Get water solvent properties at 298 K
    pub fn water() -> Self {
        Self::new(
            "Water", 78.36,  // Dielectric constant
            1.3328, // Refractive index
            0.9970, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0728, // Surface tension (J/m²)
            15.74,  // pKa
            15.74,  // pKb (for water, pKa = pKb)
        )
        .with_schema(0.82, 0.35, 103.62, 0.0, 0.0)
    }

    /// Get methanol solvent properties at 298 K
    pub fn methanol() -> Self {
        Self::new(
            "Methanol", 32.613, // Dielectric constant
            1.3288, // Refractive index
            0.7914, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0225, // Surface tension (J/m²)
            15.5,   // pKa
            15.5,   // pKb
        )
        .with_schema(0.43, 0.47, 31.77, 0.0, 0.0)
    }

    /// Get ethanol solvent properties at 298 K
    pub fn ethanol() -> Self {
        Self::new(
            "Ethanol", 24.852, // Dielectric constant
            1.3611, // Refractive index
            0.7893, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0228, // Surface tension (J/m²)
            16.0,   // pKa
            16.0,   // pKb
        )
        .with_schema(0.37, 0.48, 31.62, 0.0, 0.0)
    }

    /// Get acetonitrile solvent properties at 298 K
    pub fn acetonitrile() -> Self {
        Self::new(
            "Acetonitrile",
            35.6881, // Dielectric constant
            1.3442,  // Refractive index
            0.7768,  // Density (g/cm³)
            298.15,  // Temperature (K)
            0.0191,  // Surface tension (J/m²)
            25.0,    // pKa
            25.0,    // pKb
        )
        .with_schema(0.07, 0.32, 41.25, 0.0, 0.0)
    }

    /// Get dimethyl sulfoxide (DMSO) solvent properties at 298 K
    pub fn dmso() -> Self {
        Self::new(
            "DMSO", 46.826, // Dielectric constant
            1.4170, // Refractive index
            1.1004, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0436, // Surface tension (J/m²)
            35.1,   // pKa
            35.1,   // pKb
        )
        .with_schema(0.0, 0.88, 61.78, 0.0, 0.0)
    }

    /// Get acetone solvent properties at 298 K
    pub fn acetone() -> Self {
        Self::new(
            "Acetone", 20.493, // Dielectric constant
            1.3588, // Refractive index
            0.7840, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0233, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
        .with_schema(0.04, 0.49, 33.77, 0.0, 0.0)
    }

    /// Get dichloromethane solvent properties at 298 K
    pub fn dichloromethane() -> Self {
        Self::new(
            "Dichloromethane",
            8.93,   // Dielectric constant
            1.4242, // Refractive index
            1.3260, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0281, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
        .with_schema(0.10, 0.05, 39.15, 0.0, 0.444_889)
    }

    /// Get chloroform solvent properties at 298 K
    pub fn chloroform() -> Self {
        Self::new(
            "Chloroform",
            4.7113, // Dielectric constant
            1.4459, // Refractive index
            1.4890, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0271, // Surface tension (J/m²)
            25.0,   // pKa
            25.0,   // pKb
        )
        .with_schema(0.15, 0.02, 38.39, 0.0, 0.5625)
    }

    /// Get tetrahydrofuran solvent properties at 298 K
    pub fn tetrahydrofuran() -> Self {
        Self::new(
            "Tetrahydrofuran",
            7.4257, // Dielectric constant
            1.4050, // Refractive index
            0.8890, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0264, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
        .with_schema(0.0, 0.48, 39.44, 0.0, 0.0)
    }

    /// Get benzene solvent properties at 298 K
    pub fn benzene() -> Self {
        Self::new(
            "Benzene", 2.2706, // Dielectric constant
            1.5011, // Refractive index
            0.8760, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0289, // Surface tension (J/m²)
            43.0,   // pKa
            43.0,   // pKb
        )
        .with_schema(0.0, 0.14, 40.62, 1.0, 0.0)
    }

    /// Get toluene solvent properties at 298 K
    pub fn toluene() -> Self {
        Self::new(
            "Toluene", 2.3741, // Dielectric constant
            1.4961, // Refractive index
            0.8660, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0284, // Surface tension (J/m²)
            41.0,   // pKa
            41.0,   // pKb
        )
        .with_schema(0.0, 0.14, 40.2, 0.734_449, 0.0)
    }

    /// Get hexane solvent properties at 298 K
    pub fn hexane() -> Self {
        Self::new(
            "Hexane", 1.8819, // Dielectric constant
            1.3749, // Refractive index
            0.6590, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0184, // Surface tension (J/m²)
            50.0,   // pKa
            50.0,   // pKb
        )
        .with_schema(0.0, 0.0, 25.7495, 0.0, 0.0)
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
        .with_schema(0.0, 0.0, 35.48, 0.0, 0.0)
    }

    /// Get ethyl ether solvent properties at 298 K
    pub fn ethyl_ether() -> Self {
        Self::new(
            "Diethyl ether",
            4.24,   // Dielectric constant
            1.3526, // Refractive index
            0.7130, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0170, // Surface tension (J/m²)
            20.0,   // pKa
            20.0,   // pKb
        )
        .with_schema(0.0, 0.41, 23.96, 0.0, 0.0)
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
            36.5623, // Dielectric constant
            1.3817,  // Refractive index
            1.1370,  // Density (g/cm³)
            298.15,  // Temperature (K)
            0.0367,  // Surface tension (J/m²)
            10.2,    // pKa
            10.2,    // pKb
        )
        .with_schema(0.06, 0.31, 52.58, 0.0, 0.0)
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
            "Dimethylformamide",
            37.219, // Dielectric constant
            1.4305, // Refractive index
            0.9440, // Density (g/cm³)
            298.15, // Temperature (K)
            0.0352, // Surface tension (J/m²)
            38.0,   // pKa
            38.0,   // pKb
        )
        .with_schema(0.0, 0.74, 49.56, 0.0, 0.0)
    }

    /// Get aniline solvent properties with electrostatic data from upstream tblite tables
    pub fn aniline() -> Self {
        Self::reference_with_schema("Aniline", 6.8882, 1.5863, 0.26, 0.41, 60.62, 0.734_449, 0.0)
    }

    /// Get benzaldehyde solvent properties with electrostatic data from upstream tblite tables
    pub fn benzaldehyde() -> Self {
        Self::reference_only("Benzaldehyde", 17.85, 1.5456)
    }

    /// Get carbon disulfide solvent properties with electrostatic data from upstream tblite tables
    pub fn carbon_disulfide() -> Self {
        Self::reference_with_schema(
            "Carbondisulfide",
            2.6105,
            1.6319,
            0.0,
            0.07,
            45.45,
            0.0,
            0.0,
        )
    }

    /// Get dioxane solvent properties with electrostatic data from upstream tblite tables
    pub fn dioxane() -> Self {
        Self::reference_only("Dioxane", 2.2099, 1.4224)
    }

    /// Get ethyl acetate solvent properties with electrostatic data from upstream tblite tables
    pub fn ethyl_acetate() -> Self {
        Self::reference_with_schema("EthylAcetate", 5.9867, 1.3723, 0.0, 0.45, 33.67, 0.0, 0.0)
    }

    /// Get furan solvent properties with electrostatic data from upstream tblite tables
    pub fn furane() -> Self {
        Self::reference_only("Furane", 2.953, 1.4214)
    }

    /// Get hexadecane solvent properties with electrostatic data from upstream tblite tables
    pub fn hexadecane() -> Self {
        Self::reference_with_schema("Hexadecane", 2.0402, 1.4345, 0.0, 0.0, 38.93, 0.0, 0.0)
    }

    /// Get octanol solvent properties with electrostatic data from upstream tblite tables
    pub fn octanol() -> Self {
        Self::reference_with_schema("Octanol", 9.8629, 1.4295, 0.37, 0.48, 39.01, 0.0, 0.0)
    }

    /// Get phenol solvent properties with electrostatic data from upstream tblite tables
    pub fn phenol() -> Self {
        Self::reference_only("Phenol", 12.4, 1.5408)
    }

    /// Get water-saturated octanol solvent properties with electrostatic data from upstream tblite tables
    pub fn woctanol() -> Self {
        Self::reference_only("Woctanol", 9.8629, 1.0)
    }

    /// Get ideal conductor limit used by upstream `inf` solvent alias
    pub fn ideal_conductor() -> Self {
        Self::reference_only("inf", Real::MAX, 1.0)
    }
}

fn normalize_solvent_name(name: &str) -> String {
    name.chars()
        .filter(|ch| !matches!(ch, '-' | ',' | ' '))
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

pub(crate) fn canonical_solvent_key(name: &str) -> String {
    get_solvent_data(name)
        .map(|solvent| {
            solvent
                .name
                .chars()
                .filter(|ch| ch.is_ascii_alphanumeric())
                .collect::<String>()
                .to_ascii_lowercase()
        })
        .unwrap_or_else(|_| normalize_solvent_name(name))
}

/// Get solvent data from a predefined solvent name
///
/// # Arguments
/// * `name` - Solvent name (case-insensitive)
///
/// # Returns
/// Solvent properties if found, otherwise Error
pub fn get_solvent_data(name: &str) -> Result<Solvent> {
    let name = normalize_solvent_name(name);

    match name.as_str() {
        "2methylpyridine" => Ok(Solvent::reference_with_schema(
            "2MethylPyridine",
            9.9533,
            1.4957,
            0.0,
            0.58,
            47.5,
            0.509_796,
            0.0,
        )),
        "4methyl2pentanone" => Ok(Solvent::reference_with_schema(
            "4Methyl2Pentanone",
            12.8871,
            1.3962,
            0.0,
            0.51,
            33.83,
            0.0,
            0.0,
        )),
        "aceticacid" => Ok(Solvent::reference_with_schema(
            "AceticAcid",
            6.2528,
            1.3720,
            0.61,
            0.44,
            39.01,
            0.0,
            0.0,
        )),
        "inf" => Ok(Solvent::ideal_conductor()),
        "water" | "h2o" => Ok(Solvent::water()),
        "methanol" => Ok(Solvent::methanol()),
        "ethanol" => Ok(Solvent::ethanol()),
        "acetonitrile" | "mecn" => Ok(Solvent::acetonitrile()),
        "acetophenone" => Ok(Solvent::reference_with_schema(
            "Acetophenone",
            17.44,
            1.5372,
            0.0,
            0.48,
            56.19,
            0.444_889,
            0.0,
        )),
        "aniline" => Ok(Solvent::reference_with_schema(
            "Aniline", 6.8882, 1.5863, 0.26, 0.41, 60.62, 0.734_449, 0.0,
        )),
        "anisole" => Ok(Solvent::reference_with_schema(
            "Anisole", 4.2247, 1.5174, 0.0, 0.29, 50.52, 0.5625, 0.0,
        )),
        "benzaldehyde" => Ok(Solvent::benzaldehyde()),
        "benzonitrile" => Ok(Solvent::reference_with_schema(
            "Benzonitrile",
            25.592,
            1.5289,
            0.0,
            0.33,
            55.83,
            0.5625,
            0.0,
        )),
        "benzylalcohol" => Ok(Solvent::reference_with_schema(
            "BenzylAlcohol",
            12.4569,
            1.5396,
            0.33,
            0.56,
            52.96,
            0.5625,
            0.0,
        )),
        "bromobenzene" => Ok(Solvent::reference_with_schema(
            "Bromobenzene",
            5.3954,
            1.5597,
            0.0,
            0.09,
            50.72,
            0.734_449,
            0.020_449,
        )),
        "bromoethane" => Ok(Solvent::reference_with_schema(
            "BromoEthane",
            9.01,
            1.4239,
            0.0,
            0.12,
            34.0,
            0.0,
            0.110_889,
        )),
        "bromoform" => Ok(Solvent::reference_with_schema(
            "Bromoform",
            4.2488,
            1.6005,
            0.15,
            0.06,
            64.58,
            0.0,
            0.5625,
        )),
        "bromooctane" => Ok(Solvent::reference_with_schema(
            "BromoOctane",
            5.0244,
            1.4524,
            0.0,
            0.12,
            41.28,
            0.0,
            0.0121,
        )),
        "butanol" => Ok(Solvent::reference_with_schema(
            "Butanol", 17.3323, 1.3993, 0.37, 0.48, 35.88, 0.0, 0.0,
        )),
        "butanone" => Ok(Solvent::reference_with_schema(
            "Butanone", 18.2457, 1.3788, 0.0, 0.51, 34.5, 0.0, 0.0,
        )),
        "butylacetate" => Ok(Solvent::reference_with_schema(
            "ButylAcetate",
            4.9941,
            1.3941,
            0.0,
            0.45,
            35.81,
            0.0,
            0.0,
        )),
        "butylbenzene" => Ok(Solvent::reference_with_schema(
            "ButylBenzene",
            2.36,
            1.4898,
            0.0,
            0.15,
            41.33,
            0.36,
            0.0,
        )),
        "dmso" | "dimethylsulfoxide" => Ok(Solvent::dmso()),
        "acetone" => Ok(Solvent::acetone()),
        "ch2cl2" | "dichloromethane" | "dichlormethane" | "methylenechloride" => {
            Ok(Solvent::dichloromethane())
        }
        "chlorobenzene" => Ok(Solvent::reference_with_schema(
            "Chlorobenzene",
            5.6968,
            1.5241,
            0.0,
            0.07,
            47.48,
            0.734_449,
            0.020_449,
        )),
        "chcl3" | "chloroform" => Ok(Solvent::chloroform()),
        "chlorohexane" => Ok(Solvent::reference_with_schema(
            "ChloroHexane",
            5.9491,
            1.4199,
            0.0,
            0.10,
            37.03,
            0.0,
            0.020_449,
        )),
        "cs2" | "carbondisulfide" => Ok(Solvent::carbon_disulfide()),
        "cyclohexanone" => Ok(Solvent::reference_with_schema(
            "Cyclohexanone",
            15.6186,
            1.4507,
            0.0,
            0.56,
            49.76,
            0.0,
            0.0,
        )),
        "decalin" => Ok(Solvent::reference_with_schema(
            "Decalin", 2.196, 1.4528, 0.0, 0.0, 43.82, 0.0, 0.0,
        )),
        "decane" => Ok(Solvent::reference_with_schema(
            "Decane", 1.9846, 1.4102, 0.0, 0.0, 33.64, 0.0, 0.0,
        )),
        "decanol" => Ok(Solvent::reference_with_schema(
            "Decanol", 7.5305, 1.4372, 0.37, 0.48, 41.04, 0.0, 0.0,
        )),
        "dibromoethane" => Ok(Solvent::reference_with_schema(
            "DibromoEthane",
            4.9313,
            1.5387,
            0.10,
            0.17,
            56.93,
            0.0,
            0.25,
        )),
        "dibutylether" => Ok(Solvent::reference_with_schema(
            "DibutylEther",
            3.0473,
            1.3992,
            0.0,
            0.45,
            35.98,
            0.0,
            0.0,
        )),
        "dichloroethane" => Ok(Solvent::reference_with_schema(
            "DichloroEthane",
            10.125,
            1.4448,
            0.10,
            0.11,
            45.86,
            0.0,
            0.25,
        )),
        "dodecane" => Ok(Solvent::reference_with_schema(
            "Dodecane", 2.006, 1.4216, 0.0, 0.0, 35.85, 0.0, 0.0,
        )),
        "diisopropylether" => Ok(Solvent::reference_with_schema(
            "DiisopropylEther",
            3.38,
            1.3679,
            0.0,
            0.41,
            24.86,
            0.0,
            0.0,
        )),
        "dimethylacetamide" => Ok(Solvent::reference_with_schema(
            "DimethylAcetamide",
            37.7807,
            1.4380,
            0.0,
            0.78,
            47.62,
            0.0,
            0.0,
        )),
        "dimethylpyridine" => Ok(Solvent::reference_with_schema(
            "DimethylPyridine",
            7.1735,
            1.4953,
            0.0,
            0.63,
            44.64,
            0.390_625,
            0.0,
        )),
        "dioxane" => Ok(Solvent::dioxane()),
        "tetrahydrofuran" | "thf" => Ok(Solvent::tetrahydrofuran()),
        "benzene" => Ok(Solvent::benzene()),
        "toluene" => Ok(Solvent::toluene()),
        "ethylbenzene" => Ok(Solvent::reference_with_schema(
            "EthylBenzene",
            2.4339,
            1.4959,
            0.0,
            0.15,
            41.38,
            0.5625,
            0.0,
        )),
        "ethylacetate" => Ok(Solvent::ethyl_acetate()),
        "ethoxybenzene" => Ok(Solvent::reference_with_schema(
            "EthoxyBenzene",
            4.1797,
            1.5076,
            0.0,
            0.32,
            46.65,
            0.444_889,
            0.0,
        )),
        "fluorobenzene" => Ok(Solvent::reference_with_schema(
            "FluoroBenzene",
            5.42,
            1.4684,
            0.0,
            0.10,
            38.37,
            0.734_449,
            0.020_449,
        )),
        "fluoroctane" => Ok(Solvent::reference_with_schema(
            "Fluoroctane",
            3.89,
            1.3935,
            0.0,
            0.10,
            33.92,
            0.0,
            0.012_321,
        )),
        "furan" | "furane" => Ok(Solvent::furane()),
        "heptane" => Ok(Solvent::reference_with_schema(
            "Heptane", 1.9113, 1.3878, 0.0, 0.0, 28.28, 0.0, 0.0,
        )),
        "heptanol" => Ok(Solvent::reference_with_schema(
            "Heptanol", 11.321, 1.4249, 0.37, 0.48, 38.5, 0.0, 0.0,
        )),
        "hexadecane" => Ok(Solvent::hexadecane()),
        "hexadecyliodide" => Ok(Solvent::reference_with_schema(
            "HexadecylIodide",
            3.5338,
            1.4806,
            0.0,
            0.15,
            46.48,
            0.0,
            0.0,
        )),
        "hexane" | "nhexan" | "nhexane" => Ok(Solvent::hexane()),
        "hexanol" => Ok(Solvent::reference_with_schema(
            "Hexanol", 12.5102, 1.4178, 0.37, 0.48, 37.15, 0.0, 0.0,
        )),
        "iodobenzene" => Ok(Solvent::reference_with_schema(
            "IodoBenzene",
            4.547,
            1.62,
            0.0,
            0.12,
            55.72,
            0.734_449,
            0.0,
        )),
        "isobutanol" => Ok(Solvent::reference_with_schema(
            "Isobutanol",
            16.7766,
            1.3955,
            0.37,
            0.48,
            32.38,
            0.0,
            0.0,
        )),
        "isooctane" => Ok(Solvent::reference_with_schema(
            "Isooctane",
            1.9358,
            1.3915,
            0.0,
            0.0,
            26.38,
            0.0,
            0.0,
        )),
        "isopropanol" => Ok(Solvent::reference_with_schema(
            "Isopropanol",
            19.2645,
            1.3776,
            0.33,
            0.56,
            30.13,
            0.0,
            0.0,
        )),
        "isopropylbenzene" => Ok(Solvent::reference_with_schema(
            "IsopropylBenzene",
            2.3712,
            1.4915,
            0.0,
            0.16,
            39.85,
            0.444_889,
            0.0,
        )),
        "mcresol" => Ok(Solvent::reference_with_schema(
            "MCresol", 12.44, 1.5438, 0.57, 0.34, 51.37, 0.5625, 0.0,
        )),
        "mesitylene" => Ok(Solvent::reference_with_schema(
            "Mesitylene",
            2.265,
            1.4994,
            0.0,
            0.19,
            39.65,
            0.444_889,
            0.0,
        )),
        "methoxyethanol" => Ok(Solvent::reference_with_schema(
            "MethoxyEthanol",
            17.2,
            1.4024,
            0.30,
            0.84,
            44.39,
            0.0,
            0.0,
        )),
        "methylformamide" => Ok(Solvent::reference_with_schema(
            "MethylFormamide",
            181.5619,
            1.4319,
            0.40,
            0.55,
            55.4372,
            0.0,
            0.0,
        )),
        "nitrobenzene" => Ok(Solvent::reference_with_schema(
            "NitroBenzene",
            34.8091,
            1.5562,
            0.0,
            0.28,
            57.54,
            0.444_889,
            0.0,
        )),
        "nitroethane" => Ok(Solvent::reference_with_schema(
            "NitroEthane",
            28.2896,
            1.3917,
            0.02,
            0.33,
            46.25,
            0.0,
            0.0,
        )),
        "nonane" => Ok(Solvent::reference_with_schema(
            "Nonane", 1.9605, 1.4054, 0.0, 0.0, 32.21, 0.0, 0.0,
        )),
        "nonanol" => Ok(Solvent::reference_with_schema(
            "Nonanol", 8.5991, 1.4333, 0.37, 0.48, 40.14, 0.0, 0.0,
        )),
        "octanol" => Ok(Solvent::octanol()),
        "octane" => Ok(Solvent::reference_with_schema(
            "Octane", 1.9406, 1.3974, 0.0, 0.0, 30.4273, 0.0, 0.0,
        )),
        "odichlorobenzene" => Ok(Solvent::reference_with_schema(
            "ODichloroBenzene",
            9.9949,
            1.5515,
            0.0,
            0.04,
            52.72,
            0.5625,
            0.0625,
        )),
        "onitrotoluene" => Ok(Solvent::reference_with_schema(
            "ONitroToluene",
            25.6692,
            1.5450,
            0.0,
            0.27,
            59.12,
            0.36,
            0.0,
        )),
        "pentadecane" => Ok(Solvent::reference_with_schema(
            "Pentadecane",
            2.0333,
            1.4315,
            0.0,
            0.0,
            38.34,
            0.0,
            0.0,
        )),
        "pentane" => Ok(Solvent::reference_with_schema(
            "Pentane", 1.8371, 1.3575, 0.0, 0.0, 22.3, 0.0, 0.0,
        )),
        "pentanol" => Ok(Solvent::reference_with_schema(
            "Pentanol", 15.13, 1.4101, 0.37, 0.48, 36.5, 0.0, 0.0,
        )),
        "perfluorobenzene" => Ok(Solvent::reference_with_schema(
            "PerfluoroBenzene",
            2.029,
            1.3777,
            0.0,
            0.0,
            31.74,
            0.25,
            0.25,
        )),
        "phenol" => Ok(Solvent::phenol()),
        "phenylether" => Ok(Solvent::reference_with_schema(
            "PhenylEther",
            3.73,
            1.5787,
            0.0,
            0.20,
            38.5,
            0.851_929,
            0.0,
        )),
        "propanol" => Ok(Solvent::reference_with_schema(
            "Propanol", 20.5237, 1.385, 0.37, 0.48, 33.57, 0.0, 0.0,
        )),
        "pyridine" => Ok(Solvent::reference_with_schema(
            "Pyridine", 12.9776, 1.5095, 0.0, 0.52, 52.62, 0.693_889, 0.0,
        )),
        "secbutanol" => Ok(Solvent::reference_with_schema(
            "SecButanol",
            15.9436,
            1.3978,
            0.33,
            0.56,
            32.44,
            0.0,
            0.0,
        )),
        "secbutylbenzene" => Ok(Solvent::reference_with_schema(
            "SecButylBenzene",
            2.3446,
            1.4895,
            0.0,
            0.16,
            40.35,
            0.36,
            0.0,
        )),
        "tbutylbenzene" | "tertbutylbenzene" => Ok(Solvent::reference_with_schema(
            "TButylBenzene",
            2.3447,
            1.4927,
            0.0,
            0.16,
            39.78,
            0.36,
            0.0,
        )),
        "tetrachloroethene" => Ok(Solvent::reference_with_schema(
            "TetrachloroEthene",
            2.268,
            1.5053,
            0.0,
            0.0,
            45.19,
            0.0,
            0.444_889,
        )),
        "tetrahydrothiophenedioxide" => Ok(Solvent::reference_with_schema(
            "TetrahydrothiopheneDioxide",
            43.9622,
            1.4833,
            0.0,
            0.88,
            87.49,
            0.0,
            0.0,
        )),
        "tetralin" => Ok(Solvent::reference_with_schema(
            "Tetralin", 2.771, 1.5413, 0.0, 0.19, 47.74, 0.36, 0.0,
        )),
        "tributylphosphate" => Ok(Solvent::reference_with_schema(
            "TributylPhosphate",
            8.1781,
            1.4224,
            0.0,
            1.21,
            27.55,
            0.0,
            0.0,
        )),
        "triethylamine" => Ok(Solvent::reference_with_schema(
            "TriethylAmine",
            2.3832,
            1.401,
            0.0,
            0.79,
            29.1,
            0.0,
            0.0,
        )),
        "trimethylbenzene" => Ok(Solvent::reference_with_schema(
            "TrimethylBenzene",
            2.3653,
            1.5048,
            0.0,
            0.19,
            42.03,
            0.444_889,
            0.0,
        )),
        "undecane" => Ok(Solvent::reference_with_schema(
            "Undecane", 1.991, 1.4398, 0.0, 0.0, 34.85, 0.0, 0.0,
        )),
        "woctanol" => Ok(Solvent::woctanol()),
        "xylene" => Ok(Solvent::reference_with_schema(
            "Xylene", 2.3879, 1.4995, 0.0, 0.16, 41.38, 0.5625, 0.0,
        )),
        "cyclohexane" => Ok(Solvent::cyclohexane()),
        "diethylether" | "ethylether" | "ether" => Ok(Solvent::ethyl_ether()),
        "carbontet" | "carbontetrachloride" => Ok(Solvent::reference_with_schema(
            "CarbonTet",
            2.228,
            1.4601,
            0.0,
            0.0,
            38.04,
            0.0,
            0.64,
        )),
        "nitromethane" => Ok(Solvent::nitromethane()),
        "propylenecarbonate" | "propylencarbonate" => Ok(Solvent::propylene_carbonate()),
        "dmf" | "dimethylformamide" | "nndimethylformamide" => Ok(Solvent::n_n_dimethylformamide()),
        _ => Err(Error::InvalidInput(format!("Unknown solvent: {}", name))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical_key(name: &str) -> String {
        name.chars()
            .filter(|ch| ch.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase()
    }

    #[test]
    fn test_solvent_creation() {
        let water = Solvent::water();
        assert_eq!(water.name, "Water");
        assert!((water.epsilon - 78.36).abs() < 1e-4);
        assert!((water.n - 1.3328).abs() < 1e-4);
        assert!((water.alpha - 0.82).abs() < 1e-8);
        assert!((water.beta - 0.35).abs() < 1e-8);
        assert!((water.gamma - 103.62).abs() < 1e-8);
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
    fn test_upstream_style_alias_normalization() {
        assert_eq!(
            canonical_key(&get_solvent_data("N,N-Dimethylformamide").unwrap().name),
            "dimethylformamide"
        );
        assert_eq!(
            canonical_key(&get_solvent_data("CH2Cl2").unwrap().name),
            "dichloromethane"
        );
        assert_eq!(
            canonical_key(&get_solvent_data("n-hexane").unwrap().name),
            "hexane"
        );
        assert_eq!(
            canonical_key(&get_solvent_data("furan").unwrap().name),
            "furane"
        );
        assert_eq!(
            canonical_key(&get_solvent_data("mecn").unwrap().name),
            "acetonitrile"
        );
    }

    #[test]
    fn test_extended_shared_reference_solvents() {
        let dioxane = get_solvent_data("dioxane").unwrap();
        assert_eq!(canonical_key(dioxane.name), "dioxane");
        assert!((dioxane.epsilon - 2.2099).abs() < 1.0e-4);
        assert!((dioxane.n - 1.4224).abs() < 1.0e-4);

        let woctanol = get_solvent_data("woctanol").unwrap();
        assert_eq!(canonical_key(woctanol.name), "woctanol");
        assert!((woctanol.epsilon - 9.8629).abs() < 1.0e-4);
        assert!((woctanol.n - 1.0).abs() < 1.0e-4);
    }

    #[test]
    fn test_upstream_schema_fields_are_exposed() {
        let benzene = get_solvent_data("benzene").unwrap();
        assert!((benzene.beta - 0.14).abs() < 1.0e-8);
        assert!((benzene.gamma - 40.62).abs() < 1.0e-8);
        assert!((benzene.phi2 - 1.0).abs() < 1.0e-8);

        let chloroform = get_solvent_data("chloroform").unwrap();
        assert!((chloroform.alpha - 0.15).abs() < 1.0e-8);
        assert!((chloroform.psi2 - 0.5625).abs() < 1.0e-8);
    }

    #[test]
    fn test_upstream_extended_solvent_table_entries() {
        let cases = [
            ("2-methylpyridine", "2methylpyridine", 9.9533, 1.4957),
            ("anisole", "anisole", 4.2247, 1.5174),
            ("butanol", "butanol", 17.3323, 1.3993),
            ("ethylbenzene", "ethylbenzene", 2.4339, 1.4959),
            ("nitrobenzene", "nitrobenzene", 34.8091, 1.5562),
            ("o-dichlorobenzene", "odichlorobenzene", 9.9949, 1.5515),
            ("pentane", "pentane", 1.8371, 1.3575),
            ("propanol", "propanol", 20.5237, 1.3850),
            ("tert-butylbenzene", "tbutylbenzene", 2.3447, 1.4927),
            ("xylene", "xylene", 2.3879, 1.4995),
        ];

        for (alias, canonical, epsilon, refractive_index) in cases {
            let solvent = get_solvent_data(alias).unwrap();
            assert_eq!(canonical_key(solvent.name), canonical);
            assert!((solvent.epsilon - epsilon).abs() < 1.0e-4);
            assert!((solvent.n - refractive_index).abs() < 1.0e-4);
        }
    }

    #[test]
    fn test_remaining_upstream_solvent_data_entries() {
        let cases = [
            (
                "bromoethane",
                "bromoethane",
                9.01,
                1.4239,
                0.0,
                0.12,
                34.0,
                0.0,
                0.110_889,
            ),
            (
                "bromoform",
                "bromoform",
                4.2488,
                1.6005,
                0.15,
                0.06,
                64.58,
                0.0,
                0.5625,
            ),
            (
                "bromooctane",
                "bromooctane",
                5.0244,
                1.4524,
                0.0,
                0.12,
                41.28,
                0.0,
                0.0121,
            ),
            (
                "butylacetate",
                "butylacetate",
                4.9941,
                1.3941,
                0.0,
                0.45,
                35.81,
                0.0,
                0.0,
            ),
            (
                "butylbenzene",
                "butylbenzene",
                2.36,
                1.4898,
                0.0,
                0.15,
                41.33,
                0.36,
                0.0,
            ),
            (
                "chlorohexane",
                "chlorohexane",
                5.9491,
                1.4199,
                0.0,
                0.10,
                37.03,
                0.0,
                0.020_449,
            ),
            (
                "decanol", "decanol", 7.5305, 1.4372, 0.37, 0.48, 41.04, 0.0, 0.0,
            ),
            (
                "dibromoethane",
                "dibromoethane",
                4.9313,
                1.5387,
                0.10,
                0.17,
                56.93,
                0.0,
                0.25,
            ),
            (
                "dibutylether",
                "dibutylether",
                3.0473,
                1.3992,
                0.0,
                0.45,
                35.98,
                0.0,
                0.0,
            ),
            (
                "dichloroethane",
                "dichloroethane",
                10.125,
                1.4448,
                0.10,
                0.11,
                45.86,
                0.0,
                0.25,
            ),
            (
                "diisopropylether",
                "diisopropylether",
                3.38,
                1.3679,
                0.0,
                0.41,
                24.86,
                0.0,
                0.0,
            ),
            (
                "dimethylpyridine",
                "dimethylpyridine",
                7.1735,
                1.4953,
                0.0,
                0.63,
                44.64,
                0.390_625,
                0.0,
            ),
            (
                "fluoroctane",
                "fluoroctane",
                3.89,
                1.3935,
                0.0,
                0.10,
                33.92,
                0.0,
                0.012_321,
            ),
            (
                "hexadecyliodide",
                "hexadecyliodide",
                3.5338,
                1.4806,
                0.0,
                0.15,
                46.48,
                0.0,
                0.0,
            ),
            (
                "hexanol", "hexanol", 12.5102, 1.4178, 0.37, 0.48, 37.15, 0.0, 0.0,
            ),
            (
                "isobutanol",
                "isobutanol",
                16.7766,
                1.3955,
                0.37,
                0.48,
                32.38,
                0.0,
                0.0,
            ),
            (
                "isooctane",
                "isooctane",
                1.9358,
                1.3915,
                0.0,
                0.0,
                26.38,
                0.0,
                0.0,
            ),
            (
                "isopropylbenzene",
                "isopropylbenzene",
                2.3712,
                1.4915,
                0.0,
                0.16,
                39.85,
                0.444_889,
                0.0,
            ),
            (
                "mesitylene",
                "mesitylene",
                2.265,
                1.4994,
                0.0,
                0.19,
                39.65,
                0.444_889,
                0.0,
            ),
            (
                "methoxyethanol",
                "methoxyethanol",
                17.2,
                1.4024,
                0.30,
                0.84,
                44.39,
                0.0,
                0.0,
            ),
            (
                "methylformamide",
                "methylformamide",
                181.5619,
                1.4319,
                0.40,
                0.55,
                55.4372,
                0.0,
                0.0,
            ),
            (
                "nonane", "nonane", 1.9605, 1.4054, 0.0, 0.0, 32.21, 0.0, 0.0,
            ),
            (
                "nonanol", "nonanol", 8.5991, 1.4333, 0.37, 0.48, 40.14, 0.0, 0.0,
            ),
            (
                "pentadecane",
                "pentadecane",
                2.0333,
                1.4315,
                0.0,
                0.0,
                38.34,
                0.0,
                0.0,
            ),
            (
                "pentanol", "pentanol", 15.13, 1.4101, 0.37, 0.48, 36.5, 0.0, 0.0,
            ),
            (
                "perfluorobenzene",
                "perfluorobenzene",
                2.029,
                1.3777,
                0.0,
                0.0,
                31.74,
                0.25,
                0.25,
            ),
            (
                "secbutanol",
                "secbutanol",
                15.9436,
                1.3978,
                0.33,
                0.56,
                32.44,
                0.0,
                0.0,
            ),
            (
                "secbutylbenzene",
                "secbutylbenzene",
                2.3446,
                1.4895,
                0.0,
                0.16,
                40.35,
                0.36,
                0.0,
            ),
            (
                "tetrachloroethene",
                "tetrachloroethene",
                2.268,
                1.5053,
                0.0,
                0.0,
                45.19,
                0.0,
                0.444_889,
            ),
            (
                "tetrahydrothiophenedioxide",
                "tetrahydrothiophenedioxide",
                43.9622,
                1.4833,
                0.0,
                0.88,
                87.49,
                0.0,
                0.0,
            ),
            (
                "tributylphosphate",
                "tributylphosphate",
                8.1781,
                1.4224,
                0.0,
                1.21,
                27.55,
                0.0,
                0.0,
            ),
            (
                "triethylamine",
                "triethylamine",
                2.3832,
                1.401,
                0.0,
                0.79,
                29.1,
                0.0,
                0.0,
            ),
            (
                "trimethylbenzene",
                "trimethylbenzene",
                2.3653,
                1.5048,
                0.0,
                0.19,
                42.03,
                0.444_889,
                0.0,
            ),
            (
                "undecane", "undecane", 1.991, 1.4398, 0.0, 0.0, 34.85, 0.0, 0.0,
            ),
        ];

        for (alias, canonical, epsilon, n, alpha, beta, gamma, phi2, psi2) in cases {
            let solvent = get_solvent_data(alias).unwrap();
            assert_eq!(canonical_key(solvent.name), canonical);
            assert!((solvent.epsilon - epsilon).abs() < 1.0e-4, "{alias}");
            assert!((solvent.n - n).abs() < 1.0e-4, "{alias}");
            assert!((solvent.alpha - alpha).abs() < 1.0e-8, "{alias}");
            assert!((solvent.beta - beta).abs() < 1.0e-8, "{alias}");
            assert!((solvent.gamma - gamma).abs() < 1.0e-8, "{alias}");
            assert!((solvent.phi2 - phi2).abs() < 1.0e-8, "{alias}");
            assert!((solvent.psi2 - psi2).abs() < 1.0e-8, "{alias}");
        }
    }

    #[test]
    fn test_upstream_schema_fields_for_narrow_reference_group() {
        let two_methylpyridine = get_solvent_data("2-methylpyridine").unwrap();
        assert!((two_methylpyridine.beta - 0.58).abs() < 1.0e-8);
        assert!((two_methylpyridine.gamma - 47.5).abs() < 1.0e-8);
        assert!((two_methylpyridine.phi2 - 0.509_796).abs() < 1.0e-8);

        let acid = get_solvent_data("acetic acid").unwrap();
        assert!((acid.alpha - 0.61).abs() < 1.0e-8);
        assert!((acid.beta - 0.44).abs() < 1.0e-8);
        assert!((acid.gamma - 39.01).abs() < 1.0e-8);

        let chlorobenzene = get_solvent_data("chlorobenzene").unwrap();
        assert!((chlorobenzene.beta - 0.07).abs() < 1.0e-8);
        assert!((chlorobenzene.phi2 - 0.734_449).abs() < 1.0e-8);
        assert!((chlorobenzene.psi2 - 0.020_449).abs() < 1.0e-8);

        let cyclohexanone = get_solvent_data("cyclohexanone").unwrap();
        assert!((cyclohexanone.beta - 0.56).abs() < 1.0e-8);
        assert!((cyclohexanone.gamma - 49.76).abs() < 1.0e-8);
    }

    #[test]
    fn test_constructor_backed_entries_preserve_upstream_schema_fields() {
        let aniline = get_solvent_data("aniline").unwrap();
        assert!((aniline.alpha - 0.26).abs() < 1.0e-8);
        assert!((aniline.beta - 0.41).abs() < 1.0e-8);
        assert!((aniline.gamma - 60.62).abs() < 1.0e-8);
        assert!((aniline.phi2 - 0.734_449).abs() < 1.0e-8);

        let carbon_disulfide = get_solvent_data("cs2").unwrap();
        assert!((carbon_disulfide.beta - 0.07).abs() < 1.0e-8);
        assert!((carbon_disulfide.gamma - 45.45).abs() < 1.0e-8);

        let ethyl_acetate = get_solvent_data("ethylacetate").unwrap();
        assert!((ethyl_acetate.beta - 0.45).abs() < 1.0e-8);
        assert!((ethyl_acetate.gamma - 33.67).abs() < 1.0e-8);

        let hexadecane = get_solvent_data("hexadecane").unwrap();
        assert!((hexadecane.gamma - 38.93).abs() < 1.0e-8);
    }

    #[test]
    fn test_ideal_conductor_alias() {
        let inf = get_solvent_data("inf").unwrap();
        assert_eq!(inf.name, "inf");
        assert_eq!(inf.n, 1.0);
        assert_eq!(inf.epsilon, Real::MAX);
    }

    #[test]
    fn test_upstream_data_submodule_files_are_mirrored() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for path in [
            "src/solvation/data/alpb.rs",
            "src/solvation/data/cds.rs",
            "src/solvation/data/shift.rs",
        ] {
            assert!(
                manifest_dir.join(path).is_file(),
                "missing mirrored solvation data module: {path}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "Unknown solvent")]
    fn test_unknown_solvent() {
        get_solvent_data("nonexistent").unwrap();
    }

    #[test]
    fn test_vdw_radius_tables() {
        assert!((get_vdw_rad_d3(1) - 1.09155 * ANGSTROM_TO_BOHR).abs() < 1e-8);
        assert!((get_vdw_rad_cosmo(8) - 1.7200 * ANGSTROM_TO_BOHR).abs() < 1e-8);
        assert!((get_vdw_rad_bondi(6) - 1.70 * ANGSTROM_TO_BOHR).abs() < 1e-8);
        assert!(get_vdw_rad_d3(0) < 0.0);
    }
}
