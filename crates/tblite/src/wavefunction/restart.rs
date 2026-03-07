//! Wavefunction restart serialization helpers.
//!
//! Reference: tblite/src/tblite/wavefunction/restart.f90

use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;
use ndarray::Array2;
use std::fs;
use std::path::Path;

/// JSON restart payload compatible with the current SCF restart loader.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RestartData {
    pub mo_coefficients: Vec<Vec<f64>>,
    pub orbital_energies: Vec<f64>,
    pub occupation_numbers: Vec<f64>,
    pub n_electrons: usize,
    pub n_ao: usize,
    pub n_mo: usize,
    pub nat: usize,
    pub elements: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartFormat {
    Json,
    /// JSON payload using NPZ-compatible key names (`vec`, `emo`, `focc`, ...).
    NpzJson,
}

impl RestartFormat {
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref()
        {
            Some("npz") => Self::NpzJson,
            _ => Self::Json,
        }
    }
}

impl RestartData {
    /// Convert MO coefficients from an ndarray into the serialized column-major form.
    pub fn flatten_coefficients(coeffs: &Array2<f64>) -> Vec<Vec<f64>> {
        let (n_ao, n_mo) = (coeffs.nrows(), coeffs.ncols());
        (0..n_mo)
            .map(|j| (0..n_ao).map(|i| coeffs[[i, j]]).collect())
            .collect()
    }

    /// Convert serialized coefficients back to ndarray form.
    pub fn unflatten_coefficients(&self) -> Array2<f64> {
        Array2::from_shape_fn((self.n_ao, self.n_mo), |(i, j)| {
            if j < self.mo_coefficients.len() && i < self.mo_coefficients[j].len() {
                self.mo_coefficients[j][i]
            } else {
                0.0
            }
        })
    }
}

#[cfg(feature = "serde")]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RestartDataCompat {
    #[serde(
        default,
        alias = "vec",
        alias = "vec.npy",
        alias = "coeff",
        alias = "mo_coeff"
    )]
    mo_coefficients: Vec<Vec<f64>>,
    #[serde(default, alias = "emo", alias = "emo.npy", alias = "eps")]
    orbital_energies: Vec<f64>,
    #[serde(default, alias = "focc", alias = "focc.npy", alias = "occ")]
    occupation_numbers: Vec<f64>,
    #[serde(default, alias = "nel", alias = "nelec")]
    n_electrons: usize,
    #[serde(default, alias = "nao")]
    n_ao: usize,
    #[serde(default, alias = "nmo")]
    n_mo: usize,
    #[serde(default, alias = "num_atoms")]
    nat: usize,
    #[serde(default, alias = "at", alias = "atomic_numbers")]
    elements: Vec<u8>,
}

#[cfg(feature = "serde")]
impl From<RestartDataCompat> for RestartData {
    fn from(value: RestartDataCompat) -> Self {
        Self {
            mo_coefficients: value.mo_coefficients,
            orbital_energies: value.orbital_energies,
            occupation_numbers: value.occupation_numbers,
            n_electrons: value.n_electrons,
            n_ao: value.n_ao,
            n_mo: value.n_mo,
            nat: value.nat,
            elements: value.elements,
        }
    }
}

/// Build restart payload from current wavefunction state.
pub fn build_restart_data(wfn: &Wavefunction, structure: &Structure) -> Result<RestartData> {
    let coeff = wfn
        .coeff
        .first()
        .ok_or_else(|| Error::InvalidInput("Wavefunction has no MO coefficients".to_string()))?;
    let emo = wfn
        .emo
        .first()
        .ok_or_else(|| Error::InvalidInput("Wavefunction has no MO energies".to_string()))?;
    let focc = wfn
        .focc
        .first()
        .ok_or_else(|| Error::InvalidInput("Wavefunction has no occupations".to_string()))?;

    let n_ao = coeff.nrows();
    let n_mo = coeff.ncols();
    if emo.len() != n_mo || focc.len() != n_mo {
        return Err(Error::InvalidInput(format!(
            "Inconsistent MO dimensions: coeff {}x{}, emo {}, focc {}",
            n_ao,
            n_mo,
            emo.len(),
            focc.len()
        )));
    }

    Ok(RestartData {
        mo_coefficients: RestartData::flatten_coefficients(coeff),
        orbital_energies: emo.to_vec(),
        occupation_numbers: focc.to_vec(),
        n_electrons: structure.nelectrons(),
        n_ao,
        n_mo,
        nat: structure.natoms,
        elements: structure
            .elements
            .iter()
            .map(|el| el.atomic_number() as u8)
            .collect(),
    })
}

/// Save a wavefunction restart file.
///
/// Format is chosen from file extension:
/// - `.json`: canonical JSON keys.
/// - `.npz`: NPZ-compatible JSON keys for migration interoperability.
pub fn save_wavefunction(
    path: impl AsRef<Path>,
    wfn: &Wavefunction,
    structure: &Structure,
) -> Result<()> {
    #[cfg(feature = "serde")]
    {
        let path = path.as_ref();
        let restart = build_restart_data(wfn, structure)?;
        let payload = match RestartFormat::from_path(path) {
            RestartFormat::Json => serde_json::to_string_pretty(&restart)
                .map_err(|e| Error::External(format!("Failed to serialize restart JSON: {}", e)))?,
            RestartFormat::NpzJson => {
                let npz_compat = serde_json::json!({
                    "vec": restart.mo_coefficients,
                    "emo": restart.orbital_energies,
                    "focc": restart.occupation_numbers,
                    "nel": restart.n_electrons,
                    "nao": restart.n_ao,
                    "nmo": restart.n_mo,
                    "nat": restart.nat,
                    "at": restart.elements,
                });
                serde_json::to_string_pretty(&npz_compat).map_err(|e| {
                    Error::External(format!(
                        "Failed to serialize NPZ-compatible restart JSON: {}",
                        e
                    ))
                })?
            }
        };
        fs::write(path, payload.as_bytes())?;
        Ok(())
    }

    #[cfg(not(feature = "serde"))]
    {
        let _ = (path.as_ref(), wfn, structure);
        Err(Error::InvalidInput(
            "save_wavefunction requires the 'serde' feature".to_string(),
        ))
    }
}

/// Load restart payload from JSON or NPZ-compatible JSON keys.
pub fn load_restart_data(path: impl AsRef<Path>) -> Result<RestartData> {
    #[cfg(feature = "serde")]
    {
        let path = path.as_ref();
        let payload = fs::read_to_string(path).map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to read restart file '{}': {}", path.display(), e),
            ))
        })?;

        let data: RestartDataCompat = serde_json::from_str(&payload).map_err(|e| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to parse restart file '{}': {}", path.display(), e),
            ))
        })?;
        Ok(data.into())
    }

    #[cfg(not(feature = "serde"))]
    {
        let _ = path.as_ref();
        Err(Error::InvalidInput(
            "load_restart_data requires the 'serde' feature".to_string(),
        ))
    }
}
