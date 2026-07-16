//! Reference: tblite/src/tblite/io/numpy/save.f90
//!
//! Implementation of saving multidimensional arrays to npy files.

use std::fs::File;
use std::io::{BufWriter, Write};

use super::constants::{MAGIC_NUMBER, MAGIC_STRING, TYPE_I4, TYPE_RDP};

const BLOCK_SIZE: usize = 64;

/// Generate the magic header bytes for npy format.
fn magic_header(major: u8, minor: u8) -> [u8; 8] {
    let mut bytes = [0u8; 8];
    bytes[0] = MAGIC_NUMBER;
    bytes[1..6].copy_from_slice(MAGIC_STRING.as_bytes());
    bytes[6] = major;
    bytes[7] = minor;
    bytes
}

/// Generate header for npy format, returning the full header bytes.
pub(crate) fn npy_header_bytes(vtype: &str, shape: &[usize]) -> Vec<u8> {
    let dict = format!(
        "{{'descr': '{}', 'fortran_order': True, 'shape': {}, }}",
        vtype,
        shape_tuple_str(shape)
    );

    let len_v10 = 8 + 2; // magic (8) + 2-byte header len
    let len_v20 = 8 + 4; // magic (8) + 4-byte header len

    let padded = if dict.len() + len_v10 >= 65535 {
        // Use version 2.0
        let padding = BLOCK_SIZE - ((dict.len() + len_v20 + 1) % BLOCK_SIZE);
        let padded_dict = dict.clone() + &" ".repeat(padding) + "\n";
        let header_len = padded_dict.len() as u32;
        let mut header = Vec::with_capacity(8 + 4 + padded_dict.len());
        header.extend_from_slice(&magic_header(2, 0));
        header.extend_from_slice(&header_len.to_le_bytes());
        header.extend_from_slice(padded_dict.as_bytes());
        header
    } else {
        // Use version 1.0
        let padding = BLOCK_SIZE - ((dict.len() + len_v10 + 1) % BLOCK_SIZE);
        let padded_dict = dict.clone() + &" ".repeat(padding) + "\n";
        let header_len = padded_dict.len() as u16;
        let mut header = Vec::with_capacity(8 + 2 + padded_dict.len());
        header.extend_from_slice(&magic_header(1, 0));
        header.extend_from_slice(&header_len.to_le_bytes());
        header.extend_from_slice(padded_dict.as_bytes());
        header
    };

    padded
}

/// Format shape as a Python tuple string.
fn shape_tuple_str(shape: &[usize]) -> String {
    if shape.is_empty() {
        "()".to_string()
    } else {
        let inner: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
        let tuple_body = inner.join(", ");
        // Python numpy requires trailing comma for 1D arrays: (n,) not (n)
        if shape.len() == 1 {
            format!("({tuple_body},)")
        } else {
            format!("({tuple_body})")
        }
    }
}

/// Save a 1-D array of i32 to an npy file.
pub fn save_npy_i4<R: AsRef<std::path::Path>>(
    filename: R,
    array: &[i32],
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    let header = npy_header_bytes(TYPE_I4, &[array.len()]);
    writer.write_all(&header)?;
    // Write data in little-endian
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Save a 1-D array of f64 to an npy file.
pub fn save_npy_rdp<R: AsRef<std::path::Path>>(
    filename: R,
    array: &[f64],
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    let header = npy_header_bytes(TYPE_RDP, &[array.len()]);
    writer.write_all(&header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Save a 2-D array of f64 to an npy file (row-major, fortran_order=True means columns are contiguous).
pub fn save_npy_rdp_2d<R: AsRef<std::path::Path>>(
    filename: R,
    array: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    let header = npy_header_bytes(TYPE_RDP, &[rows, cols]);
    writer.write_all(&header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Save a 3-D array of f64 to an npy file.
pub fn save_npy_rdp_3d<R: AsRef<std::path::Path>>(
    filename: R,
    array: &[f64],
    d1: usize,
    d2: usize,
    d3: usize,
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    let header = npy_header_bytes(TYPE_RDP, &[d1, d2, d3]);
    writer.write_all(&header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp").join(format!("tblite-npy-{name}-{unique}"))
        } else {
            std::env::temp_dir().join(format!("tblite-npy-{name}-{}-{unique}", std::process::id()))
        }
    }

    #[test]
    fn test_save_npy_rdp_1d() {
        let path = temp_path("rdp-1d.npy");
        let data = vec![1.0, 2.0, 3.0, 4.0];
        save_npy_rdp(&path, &data).unwrap();

        // Read back
        let mut buf = Vec::new();
        std::fs::File::open(&path)
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        // Check magic
        assert_eq!(buf[0], MAGIC_NUMBER);
        assert_eq!(&buf[1..6], MAGIC_STRING.as_bytes());
        // Version 1.0
        assert_eq!(buf[6], 1);
        assert_eq!(buf[7], 0);
    }

    #[test]
    fn test_shape_tuple_str() {
        assert_eq!(shape_tuple_str(&[3]), "(3,)");
        assert_eq!(shape_tuple_str(&[2, 3]), "(2, 3)");
        assert_eq!(shape_tuple_str(&[]), "()");
    }

    #[test]
    fn test_npy_header_bytes_v10() {
        // Short header should use version 1.0
        let header = npy_header_bytes("<f8", &[10]);
        assert_eq!(header[0], MAGIC_NUMBER);
        assert_eq!(&header[1..6], MAGIC_STRING.as_bytes());
        assert_eq!(header[6], 1); // major version
        assert_eq!(header[7], 0); // minor version
    }
}
