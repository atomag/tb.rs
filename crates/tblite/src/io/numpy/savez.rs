//! Reference: tblite/src/tblite/io/numpy/savez.f90
//!
//! Implementation of saving multidimensional arrays to npz files (ZIP archives of npy).

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};

use super::constants::{
    TYPE_I4, TYPE_RDP, ZIP_FOOTER_SIG, ZIP_GLOBAL_SIG, ZIP_LOCAL_SIG, ZIP_MIN_VERSION,
};
use super::crc32::{crc32_hash_i4, crc32_hash_rdp, crc32_hash_str};
use super::save::npy_header_bytes;
use super::zip::{list_zip_file, ZipFile};

const BLOCK_SIZE: usize = 64;

/// Save an i32 array to an npz file (ZIP archive of npy).
pub fn save_npz_i4<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[i32],
) -> Result<(), std::io::Error> {
    let path = format!("{}.npy", varname);
    let vtype = TYPE_I4;
    let vsize = 4;

    let _zip = ZipFile {
        records: Vec::new(),
        global_header: Vec::new(),
        global_header_offset: 0,
        nrecs: 0,
    };

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(filename.as_ref())?;
    let mut writer = BufWriter::new(file);

    // If file already existed, read existing entries
    // (For simplicity, we always overwrite in this basic implementation)
    let _ = list_zip_file(&mut std::io::Cursor::new([]), "dummy");

    // Build npy header
    let npy_header = npy_header_bytes(vtype, &[array.len()]);

    // CRC32 checksum of header + data
    let mut crc = crc32_hash_str(&npy_header, 0);
    crc = crc32_hash_i4(array, crc);

    let nbytes = (npy_header.len() + array.len() * vsize) as i32;

    let local_header = make_local_header(path.as_bytes(), crc as u32, nbytes);
    let local_header_len = local_header.len() as i32;
    let global_header = make_global_header(path.as_bytes(), &local_header[5..31], 0);
    let global_header_len = global_header.len() as i32;
    let footer = make_footer(1, global_header_len + local_header_len + nbytes);

    writer.write_all(&local_header)?;
    writer.write_all(&npy_header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.write_all(&global_header)?;
    writer.write_all(&footer)?;
    writer.flush()?;
    Ok(())
}

/// Save an f64 array (1-D) to an npz file.
pub fn save_npz_rdp_1d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[f64],
) -> Result<(), std::io::Error> {
    let path = format!("{}.npy", varname);
    let vtype = TYPE_RDP;
    let vsize = 8;

    // Build npy header
    let npy_header = npy_header_bytes(vtype, &[array.len()]);

    // CRC32 checksum
    let mut crc = crc32_hash_str(&npy_header, 0);
    crc = crc32_hash_rdp(array, crc);

    let nbytes = (npy_header.len() + array.len() * vsize) as i32;

    let local_header = make_local_header(path.as_bytes(), crc as u32, nbytes);
    let local_header_len = local_header.len() as i32;
    let global_header = make_global_header(path.as_bytes(), &local_header[5..31], 0);
    let global_header_len = global_header.len() as i32;
    let footer = make_footer(1, global_header_len + local_header_len + nbytes);

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&local_header)?;
    writer.write_all(&npy_header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.write_all(&global_header)?;
    writer.write_all(&footer)?;
    writer.flush()?;
    Ok(())
}

/// Save an f64 array (2-D) to an npz file.
pub fn save_npz_rdp_2d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(), std::io::Error> {
    let path = format!("{}.npy", varname);
    let vtype = TYPE_RDP;
    let vsize = 8;

    let npy_header = npy_header_bytes(vtype, &[rows, cols]);

    let mut crc = crc32_hash_str(&npy_header, 0);
    crc = crc32_hash_rdp(array, crc);

    let nbytes = (npy_header.len() + array.len() * vsize) as i32;

    let local_header = make_local_header(path.as_bytes(), crc as u32, nbytes);
    let local_header_len = local_header.len() as i32;
    let global_header = make_global_header(path.as_bytes(), &local_header[5..31], 0);
    let global_header_len = global_header.len() as i32;
    let footer = make_footer(1, global_header_len + local_header_len + nbytes);

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&local_header)?;
    writer.write_all(&npy_header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.write_all(&global_header)?;
    writer.write_all(&footer)?;
    writer.flush()?;
    Ok(())
}

/// Save an f64 array (3-D) to an npz file.
pub fn save_npz_rdp_3d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[f64],
    d1: usize,
    d2: usize,
    d3: usize,
) -> Result<(), std::io::Error> {
    let path = format!("{}.npy", varname);
    let vtype = TYPE_RDP;
    let vsize = 8;

    let npy_header = npy_header_bytes(vtype, &[d1, d2, d3]);

    let mut crc = crc32_hash_str(&npy_header, 0);
    crc = crc32_hash_rdp(array, crc);

    let nbytes = (npy_header.len() + array.len() * vsize) as i32;

    let local_header = make_local_header(path.as_bytes(), crc as u32, nbytes);
    let local_header_len = local_header.len() as i32;
    let global_header = make_global_header(path.as_bytes(), &local_header[5..31], 0);
    let global_header_len = global_header.len() as i32;
    let footer = make_footer(1, global_header_len + local_header_len + nbytes);

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(filename.as_ref())?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&local_header)?;
    writer.write_all(&npy_header)?;
    for &val in array {
        writer.write_all(&val.to_le_bytes())?;
    }
    writer.write_all(&global_header)?;
    writer.write_all(&footer)?;
    writer.flush()?;
    Ok(())
}

/// Create a local file header for a ZIP entry.
fn make_local_header(filename: &[u8], crc32: u32, nbytes: i32) -> Vec<u8> {
    let mut header = Vec::with_capacity(30 + filename.len());
    // Signature
    header.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
    // Version needed (2 bytes)
    header.extend_from_slice(&ZIP_MIN_VERSION.to_le_bytes());
    // General purpose bit flag (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // Compression method (2 bytes) = 0 (stored)
    header.extend_from_slice(&[0, 0]);
    // File last mod time (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // File last mod date (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // CRC-32 (4 bytes)
    header.extend_from_slice(&crc32.to_le_bytes());
    // Compressed size (4 bytes) = nbytes
    header.extend_from_slice(&nbytes.to_le_bytes());
    // Uncompressed size (4 bytes) = nbytes
    header.extend_from_slice(&nbytes.to_le_bytes());
    // File name length (2 bytes)
    header.extend_from_slice(&(filename.len() as u16).to_le_bytes());
    // Extra field length (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // File name
    header.extend_from_slice(filename);
    header
}

/// Create a global (central directory) file header for a ZIP entry.
fn make_global_header(filename: &[u8], local_header_fields: &[u8], offset: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(46 + filename.len());
    // Signature
    header.extend_from_slice(&ZIP_GLOBAL_SIG.to_le_bytes());
    // Version made by (2 bytes)
    header.extend_from_slice(&ZIP_MIN_VERSION.to_le_bytes());
    // Copy fields from local header: version (2), bit_flag (2), compression (2),
    // mod_time (2), mod_date (2), crc32 (4), compressed_size (4), uncompressed_size (4)
    header.extend_from_slice(&local_header_fields[0..20]);
    // File name length (2 bytes)
    header.extend_from_slice(&(filename.len() as u16).to_le_bytes());
    // Extra field length (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // File comment length (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // Disk number start (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // Internal file attributes (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // External file attributes (4 bytes) = 0
    header.extend_from_slice(&[0, 0, 0, 0]);
    // Relative offset of local header (4 bytes)
    header.extend_from_slice(&offset.to_le_bytes());
    // File name
    header.extend_from_slice(filename);
    header
}

/// Create the end-of-central-directory footer.
fn make_footer(nrecs: u16, total_size: i32) -> Vec<u8> {
    let mut footer = Vec::with_capacity(22);
    // Signature
    footer.extend_from_slice(&ZIP_FOOTER_SIG.to_le_bytes());
    // Disk number (2 bytes) = 0
    footer.extend_from_slice(&[0, 0]);
    // Disk with central directory (2 bytes) = 0
    footer.extend_from_slice(&[0, 0]);
    // Number of records on this disk (2 bytes)
    footer.extend_from_slice(&nrecs.to_le_bytes());
    // Total number of records (2 bytes)
    footer.extend_from_slice(&nrecs.to_le_bytes());
    // Size of central directory (4 bytes)
    footer.extend_from_slice(&total_size.to_le_bytes());
    // Offset of central directory (4 bytes) = 0 for single-file
    footer.extend_from_slice(&0u32.to_le_bytes());
    // Comment length (2 bytes) = 0
    footer.extend_from_slice(&[0, 0]);
    footer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_make_local_header() {
        let header = make_local_header(b"test.npy", 0x12345678, 100);
        assert_eq!(header.len(), 30 + 8); // 30 + "test.npy".len()
        assert_eq!(&header[0..4], &ZIP_LOCAL_SIG.to_le_bytes());
    }

    #[test]
    fn test_make_footer() {
        let footer = make_footer(1, 200);
        assert_eq!(footer.len(), 22);
        assert_eq!(&footer[0..4], &ZIP_FOOTER_SIG.to_le_bytes());
    }
}
