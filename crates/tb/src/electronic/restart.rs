//! Wavefunction restart serialization helpers.
//!
//! Reference: tblite/src/tblite/wavefunction/restart.f90

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::io::numpy::load::{
    load_npy_rdp_2d_from_reader, load_npy_rdp_3d_from_reader, load_npy_rdp_from_reader,
};
use crate::io::numpy::utils::Reader;
use crate::io::numpy::{load_npz_buffers, save_npz_archive, NpzArray};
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
    /// Native, restart-complete HDF5 archive.
    Hdf5,
    Json,
    /// Upstream-compatible NPZ archive with `tblite0_*` array names.
    Npz,
}

impl RestartFormat {
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref()
        {
            Some("npz") => Self::Npz,
            Some("json") => Self::Json,
            _ => Self::Hdf5,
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

    pub fn from_wavefunction(wfn: &ElectronicState) -> Self {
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

    pub fn to_wavefunction(
        &self,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Result<ElectronicState> {
        let nocc = self.nel.iter().sum();
        let nspin = self.density.len();
        let nuhf = if self.nel.len() >= 2 {
            self.nel[0] - self.nel[1]
        } else {
            0.0
        };
        Ok(ElectronicState::from_loaded_channels(
            basis,
            structure,
            self.kt,
            nocc,
            nuhf,
            nspin,
            self.nel.clone(),
            self.n0at.clone(),
            self.n0sh.clone(),
            Self::deserialize_matrices(&self.density)?,
            Self::deserialize_matrices(&self.coeff)?,
            Self::deserialize_vectors(&self.emo),
            Self::deserialize_vectors(&self.focc),
            Self::deserialize_vectors(&self.qat),
            Self::deserialize_vectors(&self.qsh),
            Self::deserialize_matrices(&self.dpat)?,
            Self::deserialize_matrices(&self.qpat)?,
        ))
    }
}

/// Build restart payload from current wavefunction state.
pub fn build_restart_data(wfn: &ElectronicState, _structure: &Structure) -> Result<RestartData> {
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

fn prefixed_key(name: &str) -> String {
    format!("tblite0_{}", name)
}

fn invalid_restart(message: impl Into<String>) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn npz_load_error(path: &Path, field: &str, err: impl std::fmt::Display) -> Error {
    invalid_restart(format!(
        "Failed to load restart field '{}' from '{}': {}",
        field,
        path.display(),
        err
    ))
}

const RESTART_NPZ_FIELDS: [&str; 12] = [
    "kt", "nel", "n0at", "n0sh", "density", "coeff", "emo", "focc", "qat", "qsh", "dpat", "qpat",
];

fn require_nonempty_channels<T>(channels: &[T], field: &str) -> Result<()> {
    if channels.is_empty() {
        return Err(Error::InvalidInput(format!(
            "Restart field '{field}' has no channels"
        )));
    }
    Ok(())
}

fn flatten_wavefunction_vectors_fortran(
    field: &str,
    channels: &[Array1<f64>],
) -> Result<(Vec<f64>, usize, usize)> {
    require_nonempty_channels(channels, field)?;
    let len = channels[0].len();
    if channels.iter().any(|channel| channel.len() != len) {
        return Err(Error::InvalidInput(format!(
            "Restart field '{field}' has inconsistent channel lengths"
        )));
    }

    let mut data = Vec::with_capacity(len * channels.len());
    for channel in channels {
        data.extend(channel.iter().copied());
    }
    Ok((data, len, channels.len()))
}

fn flatten_wavefunction_matrices_fortran(
    field: &str,
    channels: &[Array2<f64>],
) -> Result<(Vec<f64>, usize, usize, usize)> {
    require_nonempty_channels(channels, field)?;
    let (rows, cols) = channels[0].dim();
    for channel in channels {
        if channel.dim() != (rows, cols) {
            return Err(Error::InvalidInput(format!(
                "Restart field '{field}' has inconsistent matrix shape"
            )));
        }
    }

    let mut data = Vec::with_capacity(rows * cols * channels.len());
    for channel in channels {
        for col in 0..cols {
            for row in 0..rows {
                data.push(channel[[row, col]]);
            }
        }
    }
    Ok((data, rows, cols, channels.len()))
}

fn restart_vectors_from_fortran(
    field: &str,
    data: Vec<f64>,
    len: usize,
    channels: usize,
) -> Result<Vec<Vec<f64>>> {
    if data.len() != len * channels {
        return Err(invalid_restart(format!(
            "Restart field '{field}' has {} values but shape requires {}",
            data.len(),
            len * channels
        )));
    }

    let mut out = vec![vec![0.0; len]; channels];
    let mut index = 0;
    for channel in &mut out {
        for value in channel.iter_mut() {
            *value = data[index];
            index += 1;
        }
    }
    Ok(out)
}

fn restart_matrices_from_fortran(
    field: &str,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
    channels: usize,
) -> Result<Vec<Vec<Vec<f64>>>> {
    if data.len() != rows * cols * channels {
        return Err(invalid_restart(format!(
            "Restart field '{field}' has {} values but shape requires {}",
            data.len(),
            rows * cols * channels
        )));
    }

    let mut out = vec![vec![vec![0.0; cols]; rows]; channels];
    let mut index = 0;
    for channel in &mut out {
        for col in 0..cols {
            for row in channel.iter_mut().take(rows) {
                row[col] = data[index];
                index += 1;
            }
        }
    }
    Ok(out)
}

fn vector_arrays_from_fortran(
    field: &str,
    data: Vec<f64>,
    len: usize,
    channels: usize,
) -> Result<Vec<Array1<f64>>> {
    if data.len() != len * channels {
        return Err(invalid_restart(format!(
            "Restart field '{field}' has {} values but shape requires {}",
            data.len(),
            len * channels
        )));
    }

    Ok(data
        .chunks_exact(len)
        .map(|chunk| Array1::from(chunk.to_vec()))
        .collect())
}

fn matrix_arrays_from_fortran(
    field: &str,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
    channels: usize,
) -> Result<Vec<Array2<f64>>> {
    if data.len() != rows * cols * channels {
        return Err(invalid_restart(format!(
            "Restart field '{field}' has {} values but shape requires {}",
            data.len(),
            rows * cols * channels
        )));
    }

    let mut out = Vec::with_capacity(channels);
    let mut index = 0;
    for _ in 0..channels {
        let mut matrix = Array2::zeros((rows, cols));
        for col in 0..cols {
            for row in 0..rows {
                matrix[[row, col]] = data[index];
                index += 1;
            }
        }
        out.push(matrix);
    }
    Ok(out)
}

fn wavefunction_npz_entries(wfn: &ElectronicState) -> Result<Vec<NpzArray>> {
    let (density, density_rows, density_cols, density_spin) =
        flatten_wavefunction_matrices_fortran("density", &wfn.density)?;
    let (coeff, coeff_rows, coeff_cols, coeff_spin) =
        flatten_wavefunction_matrices_fortran("coeff", &wfn.coeff)?;
    let (emo, emo_len, emo_spin) = flatten_wavefunction_vectors_fortran("emo", &wfn.emo)?;
    let (focc, focc_len, focc_spin) = flatten_wavefunction_vectors_fortran("focc", &wfn.focc)?;
    let (qat, qat_len, qat_spin) = flatten_wavefunction_vectors_fortran("qat", &wfn.qat)?;
    let (qsh, qsh_len, qsh_spin) = flatten_wavefunction_vectors_fortran("qsh", &wfn.qsh)?;
    let (dpat, dpat_rows, dpat_cols, dpat_spin) =
        flatten_wavefunction_matrices_fortran("dpat", &wfn.dpat)?;
    let (qpat, qpat_rows, qpat_cols, qpat_spin) =
        flatten_wavefunction_matrices_fortran("qpat", &wfn.qpat)?;

    Ok(vec![
        NpzArray::f64(prefixed_key("kt"), vec![wfn.kt], vec![1]),
        NpzArray::f64(prefixed_key("nel"), wfn.nel.clone(), vec![wfn.nel.len()]),
        NpzArray::f64(prefixed_key("n0at"), wfn.n0at.clone(), vec![wfn.n0at.len()]),
        NpzArray::f64(prefixed_key("n0sh"), wfn.n0sh.clone(), vec![wfn.n0sh.len()]),
        NpzArray::f64(
            prefixed_key("density"),
            density,
            vec![density_rows, density_cols, density_spin],
        ),
        NpzArray::f64(
            prefixed_key("coeff"),
            coeff,
            vec![coeff_rows, coeff_cols, coeff_spin],
        ),
        NpzArray::f64(prefixed_key("emo"), emo, vec![emo_len, emo_spin]),
        NpzArray::f64(prefixed_key("focc"), focc, vec![focc_len, focc_spin]),
        NpzArray::f64(prefixed_key("qat"), qat, vec![qat_len, qat_spin]),
        NpzArray::f64(prefixed_key("qsh"), qsh, vec![qsh_len, qsh_spin]),
        NpzArray::f64(
            prefixed_key("dpat"),
            dpat,
            vec![dpat_rows, dpat_cols, dpat_spin],
        ),
        NpzArray::f64(
            prefixed_key("qpat"),
            qpat,
            vec![qpat_rows, qpat_cols, qpat_spin],
        ),
    ])
}

fn read_npz_vec_buffer(path: &Path, field: &str, buffer: Vec<u8>) -> Result<Vec<f64>> {
    let mut reader = Reader::from_buffer(buffer, &format!("{}::{}", path.display(), field));
    load_npy_rdp_from_reader(&mut reader).map_err(|err| npz_load_error(path, field, err))
}

fn read_npz_channel_vectors_buffer(
    path: &Path,
    field: &str,
    buffer: Vec<u8>,
) -> Result<Vec<Vec<f64>>> {
    let mut reader = Reader::from_buffer(buffer, &format!("{}::{}", path.display(), field));
    let (data, channels, len) =
        load_npy_rdp_2d_from_reader(&mut reader).map_err(|err| npz_load_error(path, field, err))?;
    restart_vectors_from_fortran(field, data, len, channels)
}

fn read_npz_channel_matrices_buffer(
    path: &Path,
    field: &str,
    buffer: Vec<u8>,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let mut reader = Reader::from_buffer(buffer, &format!("{}::{}", path.display(), field));
    let (data, channels, cols, rows) =
        load_npy_rdp_3d_from_reader(&mut reader).map_err(|err| npz_load_error(path, field, err))?;
    restart_matrices_from_fortran(field, data, rows, cols, channels)
}

fn read_npz_vector_arrays_buffer(
    path: &Path,
    field: &str,
    buffer: Vec<u8>,
) -> Result<Vec<Array1<f64>>> {
    let mut reader = Reader::from_buffer(buffer, &format!("{}::{}", path.display(), field));
    let (data, channels, len) =
        load_npy_rdp_2d_from_reader(&mut reader).map_err(|err| npz_load_error(path, field, err))?;
    vector_arrays_from_fortran(field, data, len, channels)
}

fn read_npz_matrix_arrays_buffer(
    path: &Path,
    field: &str,
    buffer: Vec<u8>,
) -> Result<Vec<Array2<f64>>> {
    let mut reader = Reader::from_buffer(buffer, &format!("{}::{}", path.display(), field));
    let (data, channels, cols, rows) =
        load_npy_rdp_3d_from_reader(&mut reader).map_err(|err| npz_load_error(path, field, err))?;
    matrix_arrays_from_fortran(field, data, rows, cols, channels)
}

fn load_restart_npz_buffers(path: &Path) -> Result<Vec<Vec<u8>>> {
    let keys = RESTART_NPZ_FIELDS
        .iter()
        .map(|field| prefixed_key(field))
        .collect::<Vec<_>>();
    let key_refs = keys.iter().map(String::as_str).collect::<Vec<_>>();
    load_npz_buffers(path, &key_refs).map_err(|err| npz_load_error(path, "archive", err))
}

fn next_buffer(buffers: &mut impl Iterator<Item = Vec<u8>>, field: &str) -> Vec<u8> {
    buffers.next().unwrap_or_else(|| {
        panic!("load_npz_buffers returned no buffer for restart field '{field}'")
    })
}

fn load_restart_npz(path: &Path) -> Result<RestartData> {
    let mut buffers = load_restart_npz_buffers(path)?.into_iter();

    let kt = read_npz_vec_buffer(path, "kt", next_buffer(&mut buffers, "kt"))?;
    if kt.len() != 1 {
        return Err(invalid_restart(format!(
            "Restart field 'kt' must contain exactly one value, got {}",
            kt.len()
        )));
    }

    Ok(RestartData {
        kt: kt[0],
        nel: read_npz_vec_buffer(path, "nel", next_buffer(&mut buffers, "nel"))?,
        n0at: read_npz_vec_buffer(path, "n0at", next_buffer(&mut buffers, "n0at"))?,
        n0sh: read_npz_vec_buffer(path, "n0sh", next_buffer(&mut buffers, "n0sh"))?,
        density: read_npz_channel_matrices_buffer(
            path,
            "density",
            next_buffer(&mut buffers, "density"),
        )?,
        coeff: read_npz_channel_matrices_buffer(path, "coeff", next_buffer(&mut buffers, "coeff"))?,
        emo: read_npz_channel_vectors_buffer(path, "emo", next_buffer(&mut buffers, "emo"))?,
        focc: read_npz_channel_vectors_buffer(path, "focc", next_buffer(&mut buffers, "focc"))?,
        qat: read_npz_channel_vectors_buffer(path, "qat", next_buffer(&mut buffers, "qat"))?,
        qsh: read_npz_channel_vectors_buffer(path, "qsh", next_buffer(&mut buffers, "qsh"))?,
        dpat: read_npz_channel_matrices_buffer(path, "dpat", next_buffer(&mut buffers, "dpat"))?,
        qpat: read_npz_channel_matrices_buffer(path, "qpat", next_buffer(&mut buffers, "qpat"))?,
    })
}

fn load_wavefunction_npz(
    path: &Path,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    let mut buffers = load_restart_npz_buffers(path)?.into_iter();

    let kt = read_npz_vec_buffer(path, "kt", next_buffer(&mut buffers, "kt"))?;
    if kt.len() != 1 {
        return Err(invalid_restart(format!(
            "Restart field 'kt' must contain exactly one value, got {}",
            kt.len()
        )));
    }

    let mut wfn = ElectronicState::new(basis, structure)?;
    wfn.kt = kt[0];
    wfn.nel = read_npz_vec_buffer(path, "nel", next_buffer(&mut buffers, "nel"))?;
    wfn.nocc = wfn.nel.iter().sum();
    wfn.nuhf = if wfn.nel.len() >= 2 {
        wfn.nel[0] - wfn.nel[1]
    } else {
        0.0
    };
    wfn.n0at = read_npz_vec_buffer(path, "n0at", next_buffer(&mut buffers, "n0at"))?;
    wfn.n0sh = read_npz_vec_buffer(path, "n0sh", next_buffer(&mut buffers, "n0sh"))?;
    wfn.density =
        read_npz_matrix_arrays_buffer(path, "density", next_buffer(&mut buffers, "density"))?;
    wfn.coeff = read_npz_matrix_arrays_buffer(path, "coeff", next_buffer(&mut buffers, "coeff"))?;
    wfn.emo = read_npz_vector_arrays_buffer(path, "emo", next_buffer(&mut buffers, "emo"))?;
    wfn.focc = read_npz_vector_arrays_buffer(path, "focc", next_buffer(&mut buffers, "focc"))?;
    wfn.qat = read_npz_vector_arrays_buffer(path, "qat", next_buffer(&mut buffers, "qat"))?;
    wfn.qsh = read_npz_vector_arrays_buffer(path, "qsh", next_buffer(&mut buffers, "qsh"))?;
    wfn.dpat = read_npz_matrix_arrays_buffer(path, "dpat", next_buffer(&mut buffers, "dpat"))?;
    wfn.qpat = read_npz_matrix_arrays_buffer(path, "qpat", next_buffer(&mut buffers, "qpat"))?;
    wfn.nspin = wfn.density.len();
    wfn.xmat = vec![Array2::zeros((basis.nao(), basis.nao())); wfn.nspin.max(1)];
    Ok(wfn)
}

/// Save a wavefunction restart file.
///
/// Format is chosen from file extension:
/// - `.h5`, `.hdf5`, `.hdf`, extensionless, or unknown: native HDF5.
/// - `.json`: canonical JSON keys.
/// - `.npz`: upstream-compatible NPZ arrays using `tblite0_*` keys.
pub fn save_wavefunction(
    path: impl AsRef<Path>,
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<()> {
    let path = path.as_ref();
    match RestartFormat::from_path(path) {
        RestartFormat::Hdf5 => super::hdf5::write_wavefunction(path, wfn, structure, basis),
        RestartFormat::Npz => {
            let entries = wavefunction_npz_entries(wfn)?;
            save_npz_archive(path, &entries)?;
            Ok(())
        }
        RestartFormat::Json => {
            let restart = build_restart_data(wfn, structure)?;
            save_restart_json(path, &restart)
        }
    }
}

/// Encode a native restart without an intermediate file.
pub fn wavefunction_to_bytes(
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Vec<u8>> {
    super::hdf5::wavefunction_to_bytes(wfn, structure, basis)
}

pub use super::hdf5::WavefunctionArchiveInfo;

pub fn wavefunction_with_info(
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
    info: &WavefunctionArchiveInfo<'_>,
) -> Result<Vec<u8>> {
    super::hdf5::wavefunction_with_info(wfn, structure, basis, info)
}

/// Decode a native restart before installing the replacement state.
pub fn wavefunction_from_bytes(
    bytes: Vec<u8>,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    super::hdf5::wavefunction_from_bytes(bytes, basis, structure)
}

/// Load a wavefunction restart file directly into the runtime wavefunction shape.
pub fn load_wavefunction(
    path: impl AsRef<Path>,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<ElectronicState> {
    let path = path.as_ref();
    match RestartFormat::from_path(path) {
        RestartFormat::Hdf5 => super::hdf5::load_wavefunction(path, basis, structure),
        RestartFormat::Npz => load_wavefunction_npz(path, basis, structure),
        RestartFormat::Json => load_restart_json(path)?.to_wavefunction(basis, structure),
    }
}

#[cfg(feature = "restart-json")]
fn save_restart_json(path: &Path, restart: &RestartData) -> Result<()> {
    let payload = serde_json::to_string_pretty(restart)
        .map_err(|e| Error::External(format!("Failed to serialize restart JSON: {}", e)))?;
    fs::write(path, payload.as_bytes())?;
    Ok(())
}

#[cfg(not(feature = "restart-json"))]
fn save_restart_json(path: &Path, _restart: &RestartData) -> Result<()> {
    let _ = path;
    Err(Error::InvalidInput(
        "JSON restart output requires the 'restart-json' feature; use .h5 for the native restart archive or .npz for compatibility".to_string(),
    ))
}

/// Load restart payload from native HDF5, JSON, or upstream-compatible NPZ.
pub fn load_restart_data(path: impl AsRef<Path>) -> Result<RestartData> {
    let path = path.as_ref();
    match RestartFormat::from_path(path) {
        RestartFormat::Hdf5 => super::hdf5::load_restart_data(path),
        RestartFormat::Npz => load_restart_npz(path),
        RestartFormat::Json => load_restart_json(path),
    }
}

#[cfg(feature = "restart-json")]
fn load_restart_json(path: &Path) -> Result<RestartData> {
    #[cfg(feature = "restart-json")]
    {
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
}

#[cfg(not(feature = "restart-json"))]
fn load_restart_json(path: &Path) -> Result<RestartData> {
    let _ = path;
    Err(Error::InvalidInput(
        "JSON restart input requires the 'restart-json' feature; use .npz for the native restart archive".to_string(),
    ))
}
