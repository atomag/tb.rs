//! Reference: tblite/src/tblite/io/numpy/loadz.f90
//!
//! Implementation of loading .npz files (ZIP archives of .npy).

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

use super::constants::ZIP_LOCAL_SIG;
use super::crc32::crc32_hash;
use super::load::{
    load_npy_i4_from_reader, load_npy_rdp_2d_from_reader, load_npy_rdp_3d_from_reader,
    load_npy_rdp_from_reader, NpyError,
};
use super::utils::Reader;

/// Load a 1-D i32 array from an npz file.
pub fn load_npz_i4<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
) -> Result<Vec<i32>, NpzError> {
    let buffer = load_npz_buffer(filename.as_ref(), varname)?;
    let mut r = Reader::from_buffer(
        buffer,
        &format!("{}::{}", filename.as_ref().display(), varname),
    );
    load_npy_i4_from_reader(&mut r).map_err(NpzError::NpyError)
}

/// Load a 1-D f64 array from an npz file.
pub fn load_npz_rdp<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
) -> Result<Vec<f64>, NpzError> {
    let buffer = load_npz_buffer(filename.as_ref(), varname)?;
    let mut r = Reader::from_buffer(
        buffer,
        &format!("{}::{}", filename.as_ref().display(), varname),
    );
    load_npy_rdp_from_reader(&mut r).map_err(NpzError::NpyError)
}

/// Load a 2-D f64 array from an npz file.
pub fn load_npz_rdp_2d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
) -> Result<(Vec<f64>, usize, usize), NpzError> {
    let buffer = load_npz_buffer(filename.as_ref(), varname)?;
    let mut r = Reader::from_buffer(
        buffer,
        &format!("{}::{}", filename.as_ref().display(), varname),
    );
    load_npy_rdp_2d_from_reader(&mut r).map_err(NpzError::NpyError)
}

/// Load a 3-D f64 array from an npz file.
pub fn load_npz_rdp_3d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
) -> Result<(Vec<f64>, usize, usize, usize), NpzError> {
    let buffer = load_npz_buffer(filename.as_ref(), varname)?;
    let mut r = Reader::from_buffer(
        buffer,
        &format!("{}::{}", filename.as_ref().display(), varname),
    );
    load_npy_rdp_3d_from_reader(&mut r).map_err(NpzError::NpyError)
}

/// Extract the raw npy file data for a named variable from an npz archive.
fn load_npz_buffer<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
) -> Result<Vec<u8>, NpzError> {
    let file = File::open(filename.as_ref())?;
    let mut reader = BufReader::new(file);
    let target_path = format!("{}.npy", varname);

    loop {
        // Read local header signature
        let mut sig_buf = [0u8; 4];
        match reader.read_exact(&mut sig_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(NpzError::IoError(e)),
        }

        let sig = u32::from_le_bytes(sig_buf);
        if sig != ZIP_LOCAL_SIG {
            break;
        }

        // Read the 26 bytes of fixed local header fields
        let mut header_bytes = [0u8; 26];
        reader.read_exact(&mut header_bytes)?;

        // Parse fixed fields
        // Bytes 0-1: version needed
        // Bytes 2-3: general purpose bit flag
        // Bytes 4-5: compression method
        // Bytes 6-7: file last mod time
        // Bytes 8-9: file last mod date
        // Bytes 10-13: CRC-32
        // Bytes 14-17: compressed size
        // Bytes 18-21: uncompressed size
        // Bytes 22-23: file name length
        // Bytes 24-25: extra field length

        let compressed_size = u32::from_le_bytes([
            header_bytes[14],
            header_bytes[15],
            header_bytes[16],
            header_bytes[17],
        ]);
        let _uncompressed_size = u32::from_le_bytes([
            header_bytes[18],
            header_bytes[19],
            header_bytes[20],
            header_bytes[21],
        ]);
        let file_name_len = u16::from_le_bytes([header_bytes[22], header_bytes[23]]);
        let extra_field_len = u16::from_le_bytes([header_bytes[24], header_bytes[25]]);
        let crc_expected = u32::from_le_bytes([
            header_bytes[10],
            header_bytes[11],
            header_bytes[12],
            header_bytes[13],
        ]);

        // Read file name
        let mut file_name_buf = vec![0u8; file_name_len as usize];
        reader.read_exact(&mut file_name_buf)?;
        let file_name = String::from_utf8_lossy(&file_name_buf).to_string();

        // Skip extra field
        if extra_field_len > 0 {
            reader.seek(SeekFrom::Current(extra_field_len as i64))?;
        }

        // Read data
        let mut data = vec![0u8; compressed_size as usize];
        reader.read_exact(&mut data)?;

        if file_name == target_path {
            // Verify CRC
            let actual_crc = crc32_hash(&data, 0);
            if actual_crc != crc_expected {
                return Err(NpzError::CrcMismatch {
                    filename: filename.as_ref().display().to_string(),
                    varname: varname.to_string(),
                    expected: crc_expected,
                    actual: actual_crc,
                });
            }
            return Ok(data);
        }
    }

    Err(NpzError::VariableNotFound {
        filename: filename.as_ref().display().to_string(),
        varname: varname.to_string(),
    })
}

#[derive(Debug)]
pub enum NpzError {
    IoError(std::io::Error),
    NpyError(NpyError),
    CrcMismatch {
        filename: String,
        varname: String,
        expected: u32,
        actual: u32,
    },
    VariableNotFound {
        filename: String,
        varname: String,
    },
}

impl fmt::Display for NpzError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NpzError::IoError(err) => write!(f, "I/O error: {err}"),
            NpzError::NpyError(err) => write!(f, "NPY error: {err}"),
            NpzError::CrcMismatch {
                filename,
                varname,
                expected,
                actual,
            } => write!(
                f,
                "CRC mismatch for {filename}::{varname}: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            NpzError::VariableNotFound { filename, varname } => {
                write!(f, "Variable '{varname}' not found in npz archive '{filename}'")
            }
        }
    }
}

impl std::error::Error for NpzError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NpzError::IoError(err) => Some(err),
            NpzError::NpyError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for NpzError {
    fn from(err: std::io::Error) -> Self {
        NpzError::IoError(err)
    }
}

impl From<NpyError> for NpzError {
    fn from(err: NpyError) -> Self {
        NpzError::NpyError(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_npz_variable_not_found() {
        // Creating a minimal valid npz with nothing useful is hard,
        // so we just test that VariableNotFound error works
        let err = NpzError::VariableNotFound {
            filename: "test.npz".to_string(),
            varname: "missing".to_string(),
        };
        assert!(err.to_string().contains("missing"));
    }
}
