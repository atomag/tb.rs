//! Wavefunction restart serialization helpers.
//!
//! Reference: tblite/src/tblite/wavefunction/restart.f90

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
#[cfg(feature = "restart-json")]
use std::fs;
use std::path::Path;

/// Full wavefunction restart payload.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RestartData {
    pub kt: f64,
    pub nel: Vec<f64>,
    pub n0at: Vec<f64>,
    pub n0sh: Vec<f64>,
    pub density: Vec<Vec<Vec<f64>>>,
    pub coeff: Vec<Vec<Vec<f64>>>,
    pub emo: Vec<Vec<f64>>,
    pub focc: Vec<Vec<f64>>,
    pub qat: Vec<Vec<f64>>,
    pub qsh: Vec<Vec<f64>>,
    pub dpat: Vec<Vec<Vec<f64>>>,
    pub qpat: Vec<Vec<Vec<f64>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartFormat {
    Json,
    /// JSON payload using upstream-like NPZ key names (`tblite0_kt`, `tblite0_nel`, ...).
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
    fn serialize_matrices(channels: &[Array2<f64>]) -> Vec<Vec<Vec<f64>>> {
        channels
            .iter()
            .map(|matrix| {
                (0..matrix.nrows())
                    .map(|row| {
                        (0..matrix.ncols())
                            .map(|col| matrix[[row, col]])
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn serialize_vectors(channels: &[Array1<f64>]) -> Vec<Vec<f64>> {
        channels.iter().map(|channel| channel.to_vec()).collect()
    }

    fn deserialize_matrices(channels: &[Vec<Vec<f64>>]) -> Result<Vec<Array2<f64>>> {
        channels
            .iter()
            .map(|channel| {
                let nrows = channel.len();
                let ncols = channel.first().map(|row| row.len()).unwrap_or(0);
                if channel.iter().any(|row| row.len() != ncols) {
                    return Err(Error::InvalidInput(
                        "Restart matrix payload has ragged rows".to_string(),
                    ));
                }
                let values = channel.iter().flat_map(|row| row.iter().copied()).collect();
                Array2::from_shape_vec((nrows, ncols), values).map_err(|e| {
                    Error::InvalidInput(format!("Failed to rebuild restart matrix payload: {}", e))
                })
            })
            .collect()
    }

    fn deserialize_vectors(channels: &[Vec<f64>]) -> Vec<Array1<f64>> {
        channels.iter().cloned().map(Array1::from).collect()
    }

    pub fn from_wavefunction(wfn: &Wavefunction) -> Self {
        Self {
            kt: wfn.kt,
            nel: wfn.nel.clone(),
            n0at: wfn.n0at.clone(),
            n0sh: wfn.n0sh.clone(),
            density: Self::serialize_matrices(&wfn.density),
            coeff: Self::serialize_matrices(&wfn.coeff),
            emo: Self::serialize_vectors(&wfn.emo),
            focc: Self::serialize_vectors(&wfn.focc),
            qat: Self::serialize_vectors(&wfn.qat),
            qsh: Self::serialize_vectors(&wfn.qsh),
            dpat: Self::serialize_matrices(&wfn.dpat),
            qpat: Self::serialize_matrices(&wfn.qpat),
        }
    }

    pub fn to_wavefunction(&self, basis: &BasisSet, structure: &Structure) -> Result<Wavefunction> {
        let mut wfn = Wavefunction::new(basis, structure)?;
        wfn.kt = self.kt;
        wfn.nel = self.nel.clone();
        wfn.nocc = self.nel.iter().sum();
        wfn.nspin = self.density.len();
        wfn.nuhf = if self.nel.len() >= 2 {
            self.nel[0] - self.nel[1]
        } else {
            0.0
        };
        wfn.n0at = self.n0at.clone();
        wfn.n0sh = self.n0sh.clone();
        wfn.density = Self::deserialize_matrices(&self.density)?;
        wfn.coeff = Self::deserialize_matrices(&self.coeff)?;
        wfn.emo = Self::deserialize_vectors(&self.emo);
        wfn.focc = Self::deserialize_vectors(&self.focc);
        wfn.qat = Self::deserialize_vectors(&self.qat);
        wfn.qsh = Self::deserialize_vectors(&self.qsh);
        wfn.dpat = Self::deserialize_matrices(&self.dpat)?;
        wfn.qpat = Self::deserialize_matrices(&self.qpat)?;
        wfn.xmat = vec![Array2::zeros((basis.nao(), basis.nao())); wfn.nspin.max(1)];
        Ok(wfn)
    }
}

/// Build restart payload from current wavefunction state.
pub fn build_restart_data(wfn: &Wavefunction, _structure: &Structure) -> Result<RestartData> {
    Ok(RestartData::from_wavefunction(wfn))
}

#[cfg(feature = "restart-json")]
fn extract_value<'a>(value: &'a serde_json::Value, keys: &[&str]) -> Option<&'a serde_json::Value> {
    keys.iter().find_map(|key| value.get(*key))
}

#[cfg(feature = "restart-json")]
fn parse_scalar(value: &serde_json::Value, field: &str) -> Result<f64> {
    if let Some(number) = value.as_f64() {
        return Ok(number);
    }
    if let Some(values) = value.as_array() {
        if values.len() == 1 {
            return values[0].as_f64().ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Restart field '{}' must contain numeric data", field),
                ))
            });
        }
    }
    Err(Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!(
            "Restart field '{}' must be a scalar or length-1 array",
            field
        ),
    )))
}

#[cfg(feature = "restart-json")]
fn parse_vec1(value: &serde_json::Value, field: &str) -> Result<Vec<f64>> {
    let Some(values) = value.as_array() else {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Restart field '{}' must be an array", field),
        )));
    };
    values
        .iter()
        .map(|entry| {
            entry.as_f64().ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Restart field '{}' must contain numeric data", field),
                ))
            })
        })
        .collect()
}

#[cfg(feature = "restart-json")]
fn parse_vec2(value: &serde_json::Value, field: &str) -> Result<Vec<Vec<f64>>> {
    let Some(values) = value.as_array() else {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Restart field '{}' must be a nested array", field),
        )));
    };
    values
        .iter()
        .map(|entry| parse_vec1(entry, field))
        .collect()
}

#[cfg(feature = "restart-json")]
fn parse_vec3(value: &serde_json::Value, field: &str) -> Result<Vec<Vec<Vec<f64>>>> {
    let Some(values) = value.as_array() else {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Restart field '{}' must be a rank-3 array", field),
        )));
    };
    values
        .iter()
        .map(|entry| parse_vec2(entry, field))
        .collect()
}

#[cfg(feature = "restart-json")]
fn required_field<'a>(
    value: &'a serde_json::Value,
    field: &str,
    aliases: &[&str],
) -> Result<&'a serde_json::Value> {
    extract_value(value, aliases).ok_or_else(|| {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Restart field '{}' is missing", field),
        ))
    })
}

#[cfg(feature = "restart-json")]
fn prefixed_key(name: &str) -> String {
    format!("tblite0_{}", name)
}

/// Save a wavefunction restart file.
///
/// Format is chosen from file extension:
/// - `.json`: canonical JSON keys.
/// - `.npz`: JSON using upstream-like `tblite0_*` keys.
pub fn save_wavefunction(
    path: impl AsRef<Path>,
    wfn: &Wavefunction,
    structure: &Structure,
) -> Result<()> {
    #[cfg(feature = "restart-json")]
    {
        let path = path.as_ref();
        let restart = build_restart_data(wfn, structure)?;
        let payload = match RestartFormat::from_path(path) {
            RestartFormat::Json => serde_json::to_string_pretty(&restart)
                .map_err(|e| Error::External(format!("Failed to serialize restart JSON: {}", e)))?,
            RestartFormat::NpzJson => {
                let npz_compat = serde_json::json!({
                    prefixed_key("kt"): [restart.kt],
                    prefixed_key("nel"): restart.nel,
                    prefixed_key("n0at"): restart.n0at,
                    prefixed_key("n0sh"): restart.n0sh,
                    prefixed_key("density"): restart.density,
                    prefixed_key("coeff"): restart.coeff,
                    prefixed_key("emo"): restart.emo,
                    prefixed_key("focc"): restart.focc,
                    prefixed_key("qat"): restart.qat,
                    prefixed_key("qsh"): restart.qsh,
                    prefixed_key("dpat"): restart.dpat,
                    prefixed_key("qpat"): restart.qpat,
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

    #[cfg(not(feature = "restart-json"))]
    {
        let _ = (path.as_ref(), wfn, structure);
        Err(Error::InvalidInput(
            "save_wavefunction requires the 'restart-json' feature".to_string(),
        ))
    }
}

/// Load restart payload from JSON or upstream-like NPZ-compatible JSON keys.
pub fn load_restart_data(path: impl AsRef<Path>) -> Result<RestartData> {
    #[cfg(feature = "restart-json")]
    {
        let path = path.as_ref();
        let payload = fs::read_to_string(path).map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("Failed to read restart file '{}': {}", path.display(), e),
            ))
        })?;
        let value: serde_json::Value = serde_json::from_str(&payload).map_err(|e| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to parse restart file '{}': {}", path.display(), e),
            ))
        })?;

        let kt = parse_scalar(
            required_field(&value, "kt", &["kt", "tblite0_kt", "tblite0_kt.npy"])?,
            "kt",
        )?;
        let nel = parse_vec1(
            required_field(&value, "nel", &["nel", "tblite0_nel", "tblite0_nel.npy"])?,
            "nel",
        )?;
        let n0at = parse_vec1(
            required_field(
                &value,
                "n0at",
                &["n0at", "tblite0_n0at", "tblite0_n0at.npy"],
            )?,
            "n0at",
        )?;
        let n0sh = parse_vec1(
            required_field(
                &value,
                "n0sh",
                &["n0sh", "tblite0_n0sh", "tblite0_n0sh.npy"],
            )?,
            "n0sh",
        )?;
        let density = parse_vec3(
            required_field(
                &value,
                "density",
                &["density", "tblite0_density", "tblite0_density.npy"],
            )?,
            "density",
        )?;
        let coeff = parse_vec3(
            required_field(
                &value,
                "coeff",
                &["coeff", "tblite0_coeff", "tblite0_coeff.npy"],
            )?,
            "coeff",
        )?;
        let emo = parse_vec2(
            required_field(&value, "emo", &["emo", "tblite0_emo", "tblite0_emo.npy"])?,
            "emo",
        )?;
        let focc = parse_vec2(
            required_field(
                &value,
                "focc",
                &["focc", "tblite0_focc", "tblite0_focc.npy"],
            )?,
            "focc",
        )?;
        let qat = parse_vec2(
            required_field(&value, "qat", &["qat", "tblite0_qat", "tblite0_qat.npy"])?,
            "qat",
        )?;
        let qsh = parse_vec2(
            required_field(&value, "qsh", &["qsh", "tblite0_qsh", "tblite0_qsh.npy"])?,
            "qsh",
        )?;
        let dpat = parse_vec3(
            required_field(
                &value,
                "dpat",
                &["dpat", "tblite0_dpat", "tblite0_dpat.npy"],
            )?,
            "dpat",
        )?;
        let qpat = parse_vec3(
            required_field(
                &value,
                "qpat",
                &["qpat", "tblite0_qpat", "tblite0_qpat.npy"],
            )?,
            "qpat",
        )?;

        Ok(RestartData {
            kt,
            nel,
            n0at,
            n0sh,
            density,
            coeff,
            emo,
            focc,
            qat,
            qsh,
            dpat,
            qpat,
        })
    }

    #[cfg(not(feature = "restart-json"))]
    {
        let _ = path.as_ref();
        Err(Error::InvalidInput(
            "load_restart_data requires the 'restart-json' feature".to_string(),
        ))
    }
}
