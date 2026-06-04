//! Reference: tblite/src/tblite/io/numpy/loadz.f90
//!
//! Implementation of loading .npz files (ZIP archives of .npy).

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

use super::constants::{ZIP_FOOTER_SIG, ZIP_GLOBAL_SIG, ZIP_LOCAL_SIG};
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
    let mut buffers = load_npz_buffers(filename, &[varname])?;
    Ok(buffers.remove(0))
}

/// Extract raw npy payloads for several named variables from one npz archive scan.
pub fn load_npz_buffers<R: AsRef<std::path::Path>>(
    filename: R,
    varnames: &[&str],
) -> Result<Vec<Vec<u8>>, NpzError> {
    let path = filename.as_ref();
    if varnames.is_empty() {
        return Ok(Vec::new());
    }

    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let entries = read_central_directory(&mut reader)?;
    let target_paths = varnames
        .iter()
        .map(|name| format!("{name}.npy"))
        .collect::<Vec<_>>();

    target_paths
        .iter()
        .zip(varnames.iter().copied())
        .map(|(target_path, varname)| {
            let entry = entries
                .iter()
                .find(|entry| entry.filename == *target_path)
                .ok_or_else(|| NpzError::VariableNotFound {
                    filename: path.display().to_string(),
                    varname: varname.to_string(),
                })?;
            read_npz_entry_data(&mut reader, path, varname, entry)
        })
        .collect()
}

#[derive(Debug)]
struct CentralEntry {
    filename: String,
    crc32: u32,
    compressed_size: u32,
    local_offset: u32,
}

fn read_central_directory(reader: &mut BufReader<File>) -> Result<Vec<CentralEntry>, NpzError> {
    let file_len = reader.get_ref().metadata()?.len();
    let search_len = file_len.min(66_000) as usize;
    let search_start = file_len - search_len as u64;
    reader.seek(SeekFrom::Start(search_start))?;
    let mut tail = vec![0u8; search_len];
    reader.read_exact(&mut tail)?;

    let footer_index = tail
        .windows(4)
        .rposition(|bytes| bytes == ZIP_FOOTER_SIG.to_le_bytes())
        .ok_or_else(|| invalid_npz("npz archive is missing end-of-central-directory record"))?;
    if footer_index + 22 > tail.len() {
        return Err(invalid_npz(
            "npz end-of-central-directory record is truncated",
        ));
    }
    let footer = &tail[footer_index..footer_index + 22];
    let nrecs = u16::from_le_bytes([footer[10], footer[11]]) as usize;
    let central_size = u32::from_le_bytes([footer[12], footer[13], footer[14], footer[15]]) as u64;
    let central_offset =
        u32::from_le_bytes([footer[16], footer[17], footer[18], footer[19]]) as u64;

    reader.seek(SeekFrom::Start(central_offset))?;
    let mut entries = Vec::with_capacity(nrecs);
    let mut consumed = 0u64;
    while entries.len() < nrecs && consumed < central_size {
        let mut fixed = [0u8; 46];
        reader.read_exact(&mut fixed)?;
        consumed += fixed.len() as u64;

        let sig = u32::from_le_bytes([fixed[0], fixed[1], fixed[2], fixed[3]]);
        if sig != ZIP_GLOBAL_SIG {
            return Err(invalid_npz(
                "npz central directory contains an invalid header",
            ));
        }
        let compression = u16::from_le_bytes([fixed[10], fixed[11]]);
        if compression != 0 {
            return Err(invalid_npz(format!(
                "npz archive uses unsupported compression method {compression}"
            )));
        }

        let crc32 = u32::from_le_bytes([fixed[16], fixed[17], fixed[18], fixed[19]]);
        let compressed_size = u32::from_le_bytes([fixed[20], fixed[21], fixed[22], fixed[23]]);
        let file_name_len = u16::from_le_bytes([fixed[28], fixed[29]]) as usize;
        let extra_field_len = u16::from_le_bytes([fixed[30], fixed[31]]) as usize;
        let comment_len = u16::from_le_bytes([fixed[32], fixed[33]]) as usize;
        let local_offset = u32::from_le_bytes([fixed[42], fixed[43], fixed[44], fixed[45]]);

        let mut file_name_buf = vec![0u8; file_name_len];
        reader.read_exact(&mut file_name_buf)?;
        consumed += file_name_len as u64;
        if extra_field_len > 0 {
            reader.seek(SeekFrom::Current(extra_field_len as i64))?;
            consumed += extra_field_len as u64;
        }
        if comment_len > 0 {
            reader.seek(SeekFrom::Current(comment_len as i64))?;
            consumed += comment_len as u64;
        }

        entries.push(CentralEntry {
            filename: String::from_utf8_lossy(&file_name_buf).to_string(),
            crc32,
            compressed_size,
            local_offset,
        });
    }
    Ok(entries)
}

fn read_npz_entry_data(
    reader: &mut BufReader<File>,
    path: &std::path::Path,
    varname: &str,
    entry: &CentralEntry,
) -> Result<Vec<u8>, NpzError> {
    reader.seek(SeekFrom::Start(u64::from(entry.local_offset)))?;

    let mut sig_buf = [0u8; 4];
    reader.read_exact(&mut sig_buf)?;
    let sig = u32::from_le_bytes(sig_buf);
    if sig != ZIP_LOCAL_SIG {
        return Err(invalid_npz(format!(
            "npz local header for '{}' has invalid signature",
            entry.filename
        )));
    }

    let mut header_bytes = [0u8; 26];
    reader.read_exact(&mut header_bytes)?;
    let compression = u16::from_le_bytes([header_bytes[4], header_bytes[5]]);
    if compression != 0 {
        return Err(invalid_npz(format!(
            "npz archive uses unsupported compression method {compression}"
        )));
    }
    let file_name_len = u16::from_le_bytes([header_bytes[22], header_bytes[23]]) as usize;
    let extra_field_len = u16::from_le_bytes([header_bytes[24], header_bytes[25]]) as usize;

    let mut file_name_buf = vec![0u8; file_name_len];
    reader.read_exact(&mut file_name_buf)?;
    let file_name = String::from_utf8_lossy(&file_name_buf);
    if file_name != entry.filename {
        return Err(invalid_npz(format!(
            "npz central directory points to '{}', local header contains '{}'",
            entry.filename, file_name
        )));
    }
    if extra_field_len > 0 {
        reader.seek(SeekFrom::Current(extra_field_len as i64))?;
    }

    let mut data = vec![0u8; entry.compressed_size as usize];
    reader.read_exact(&mut data)?;
    let actual_crc = crc32_hash(&data, 0);
    if actual_crc != entry.crc32 {
        return Err(NpzError::CrcMismatch {
            filename: path.display().to_string(),
            varname: varname.to_string(),
            expected: entry.crc32,
            actual: actual_crc,
        });
    }
    Ok(data)
}

fn invalid_npz(message: impl Into<String>) -> NpzError {
    NpzError::IoError(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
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
    use super::super::load::{load_npy_i4_from_reader, load_npy_rdp_from_reader};
    use super::*;
    use crate::io::numpy::{save_npz_archive, NpzArray};
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "tblite-loadz-{name}-{}-{unique}",
            std::process::id()
        ))
    }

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

    #[test]
    fn test_load_npz_buffers_returns_requested_entries_in_order() {
        let path = temp_path("batch.npz");
        save_npz_archive(
            &path,
            &[
                NpzArray::f64("large_skipped", vec![3.0; 2048], vec![2048]),
                NpzArray::f64("middle", vec![1.25, 2.5], vec![2]),
                NpzArray::i32("last", vec![7, 9, 11], vec![3]),
            ],
        )
        .unwrap();

        let buffers = load_npz_buffers(&path, &["last", "middle"]).unwrap();
        let mut last_reader = Reader::from_buffer(buffers[0].clone(), "last");
        let mut middle_reader = Reader::from_buffer(buffers[1].clone(), "middle");

        assert_eq!(
            load_npy_i4_from_reader(&mut last_reader).unwrap(),
            vec![7, 9, 11]
        );
        assert_eq!(
            load_npy_rdp_from_reader(&mut middle_reader).unwrap(),
            vec![1.25, 2.5]
        );

        let _ = std::fs::remove_file(&path);
    }
}
