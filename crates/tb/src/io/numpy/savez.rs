//! Reference: tblite/src/tblite/io/numpy/savez.f90
//!
//! Implementation of saving multidimensional arrays to npz files (ZIP archives of npy).

use std::fs::OpenOptions;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use super::constants::{
    TYPE_I4, TYPE_RDP, ZIP_FOOTER_SIG, ZIP_GLOBAL_SIG, ZIP_LOCAL_SIG, ZIP_MIN_VERSION,
};
use super::crc32::crc32_hash;
use super::save::npy_header_bytes;

/// One array entry in an npz archive.
#[derive(Debug, Clone)]
pub enum NpzArray {
    F64 {
        name: String,
        data: Vec<f64>,
        shape: Vec<usize>,
    },
    I32 {
        name: String,
        data: Vec<i32>,
        shape: Vec<usize>,
    },
}

impl NpzArray {
    pub fn f64(name: impl Into<String>, data: Vec<f64>, shape: Vec<usize>) -> Self {
        Self::F64 {
            name: name.into(),
            data,
            shape,
        }
    }

    pub fn i32(name: impl Into<String>, data: Vec<i32>, shape: Vec<usize>) -> Self {
        Self::I32 {
            name: name.into(),
            data,
            shape,
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::F64 { name, .. } | Self::I32 { name, .. } => name,
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F64 { shape, .. } | Self::I32 { shape, .. } => shape,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F64 { data, .. } => data.len(),
            Self::I32 { data, .. } => data.len(),
        }
    }

    fn vtype(&self) -> &'static str {
        match self {
            Self::F64 { .. } => TYPE_RDP,
            Self::I32 { .. } => TYPE_I4,
        }
    }

    fn element_size(&self) -> usize {
        match self {
            Self::F64 { .. } => 8,
            Self::I32 { .. } => 4,
        }
    }

    fn write_data<W: Write>(&self, writer: &mut W, crc: u32) -> std::io::Result<u32> {
        match self {
            Self::F64 { data, .. } => write_f64_data(writer, data, crc),
            Self::I32 { data, .. } => write_i32_data(writer, data, crc),
        }
    }
}

fn write_f64_data<W: Write>(writer: &mut W, data: &[f64], mut crc: u32) -> std::io::Result<u32> {
    const CHUNK_VALUES: usize = 8192;
    let mut bytes = Vec::with_capacity(CHUNK_VALUES * std::mem::size_of::<f64>());
    for chunk in data.chunks(CHUNK_VALUES) {
        bytes.clear();
        for &value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        crc = crc32_hash(&bytes, crc);
        writer.write_all(&bytes)?;
    }
    Ok(crc)
}

fn write_i32_data<W: Write>(writer: &mut W, data: &[i32], mut crc: u32) -> std::io::Result<u32> {
    const CHUNK_VALUES: usize = 16384;
    let mut bytes = Vec::with_capacity(CHUNK_VALUES * std::mem::size_of::<i32>());
    for chunk in data.chunks(CHUNK_VALUES) {
        bytes.clear();
        for &value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        crc = crc32_hash(&bytes, crc);
        writer.write_all(&bytes)?;
    }
    Ok(crc)
}

struct WrittenEntry {
    global_header: Vec<u8>,
}

/// Save several arrays to one npz file.
pub fn save_npz_archive<R: AsRef<Path>>(
    filename: R,
    entries: &[NpzArray],
) -> Result<(), std::io::Error> {
    if entries.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz archive requires at least one entry",
        ));
    }

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(filename.as_ref())?;
    let mut writer = BufWriter::new(file);

    let mut written = Vec::with_capacity(entries.len());
    let mut offset: u32 = 0;
    for entry in entries {
        validate_npz_entry(entry)?;

        let zip_name = if entry.name().ends_with(".npy") {
            entry.name().as_bytes().to_vec()
        } else {
            format!("{}.npy", entry.name()).into_bytes()
        };
        let npy_header = npy_header_bytes(entry.vtype(), entry.shape());
        let nbytes = checked_zip_size(npy_header.len(), entry.len(), entry.element_size())?;
        let local_offset = offset;
        let local_header = make_local_header(&zip_name);

        writer.write_all(&local_header)?;
        writer.write_all(&npy_header)?;
        let crc = entry.write_data(&mut writer, crc32_hash(&npy_header, 0))?;
        patch_local_header(&mut writer, local_offset, crc, nbytes)?;

        offset = checked_u32_add(offset, local_header.len())?;
        offset = checked_u32_add_u32(offset, nbytes)?;

        let global_header = make_global_header(&zip_name, crc, nbytes, local_offset);
        written.push(WrittenEntry { global_header });
    }

    let central_directory_offset = offset;
    let central_directory_size = written.iter().try_fold(0u32, |sum, entry| {
        checked_u32_add(sum, entry.global_header.len())
    })?;
    let footer = make_footer(
        entries.len().try_into().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "npz archive contains too many entries for ZIP32",
            )
        })?,
        central_directory_size,
        central_directory_offset,
    );

    for entry in &written {
        writer.write_all(&entry.global_header)?;
    }
    writer.write_all(&footer)?;
    writer.flush()
}

fn validate_npz_entry(entry: &NpzArray) -> std::io::Result<()> {
    if entry.name().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz entry name cannot be empty",
        ));
    }
    let expected: usize = entry.shape().iter().product();
    if expected != entry.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "npz entry '{}' shape {:?} contains {expected} elements but data has {}",
                entry.name(),
                entry.shape(),
                entry.len()
            ),
        ));
    }
    Ok(())
}

fn checked_zip_size(header_len: usize, len: usize, element_size: usize) -> std::io::Result<u32> {
    let data_len = len.checked_mul(element_size).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "npz entry is too large")
    })?;
    let total = header_len.checked_add(data_len).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "npz entry is too large")
    })?;
    u32::try_from(total).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz entry exceeds ZIP32 size limit",
        )
    })
}

fn checked_u32_add_u32(base: u32, add: u32) -> std::io::Result<u32> {
    base.checked_add(add).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz archive exceeds ZIP32 size limit",
        )
    })
}

fn checked_u32_add(base: u32, add: usize) -> std::io::Result<u32> {
    let add = u32::try_from(add).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz archive exceeds ZIP32 size limit",
        )
    })?;
    base.checked_add(add).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "npz archive exceeds ZIP32 size limit",
        )
    })
}

/// Save an i32 array to an npz file (ZIP archive of npy).
pub fn save_npz_i4<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[i32],
) -> Result<(), std::io::Error> {
    save_npz_archive(
        filename,
        &[NpzArray::i32(varname, array.to_vec(), vec![array.len()])],
    )
}

/// Save an f64 array (1-D) to an npz file.
pub fn save_npz_rdp_1d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[f64],
) -> Result<(), std::io::Error> {
    save_npz_archive(
        filename,
        &[NpzArray::f64(varname, array.to_vec(), vec![array.len()])],
    )
}

/// Save an f64 array (2-D) to an npz file.
pub fn save_npz_rdp_2d<R: AsRef<std::path::Path>>(
    filename: R,
    varname: &str,
    array: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(), std::io::Error> {
    save_npz_archive(
        filename,
        &[NpzArray::f64(varname, array.to_vec(), vec![rows, cols])],
    )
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
    save_npz_archive(
        filename,
        &[NpzArray::f64(varname, array.to_vec(), vec![d1, d2, d3])],
    )
}

/// Create a local file header for a ZIP entry.
fn make_local_header(filename: &[u8]) -> Vec<u8> {
    let mut header = Vec::with_capacity(30 + filename.len());
    // Signature
    header.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
    // Version needed (2 bytes)
    header.extend_from_slice(&ZIP_MIN_VERSION.to_le_bytes());
    // General purpose bit flag (2 bytes)
    header.extend_from_slice(&[0, 0]);
    // Compression method (2 bytes) = 0 (stored)
    header.extend_from_slice(&[0, 0]);
    // File last mod time (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // File last mod date (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // CRC-32 (4 bytes), compressed size (4), uncompressed size (4):
    // patched after the payload is streamed.
    header.extend_from_slice(&[0; 12]);
    // File name length (2 bytes)
    header.extend_from_slice(&(filename.len() as u16).to_le_bytes());
    // Extra field length (2 bytes) = 0
    header.extend_from_slice(&[0, 0]);
    // File name
    header.extend_from_slice(filename);
    header
}

fn patch_local_header<W: Write + Seek>(
    writer: &mut W,
    local_offset: u32,
    crc32: u32,
    nbytes: u32,
) -> std::io::Result<()> {
    let payload_end = writer.stream_position()?;
    writer.seek(SeekFrom::Start(u64::from(local_offset) + 14))?;
    writer.write_all(&crc32.to_le_bytes())?;
    writer.write_all(&nbytes.to_le_bytes())?;
    writer.write_all(&nbytes.to_le_bytes())?;
    writer.seek(SeekFrom::Start(payload_end))?;
    Ok(())
}

/// Create a global (central directory) file header for a ZIP entry.
fn make_global_header(filename: &[u8], crc32: u32, nbytes: u32, offset: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(46 + filename.len());
    // Signature
    header.extend_from_slice(&ZIP_GLOBAL_SIG.to_le_bytes());
    // Version made by (2 bytes)
    header.extend_from_slice(&ZIP_MIN_VERSION.to_le_bytes());
    // Version needed (2 bytes)
    header.extend_from_slice(&ZIP_MIN_VERSION.to_le_bytes());
    // General purpose bit flag (2 bytes)
    header.extend_from_slice(&[0, 0]);
    // Compression method (2 bytes) = 0 (stored)
    header.extend_from_slice(&[0, 0]);
    // File last mod time/date (4 bytes) = 0
    header.extend_from_slice(&[0, 0, 0, 0]);
    // CRC-32 and sizes.
    header.extend_from_slice(&crc32.to_le_bytes());
    header.extend_from_slice(&nbytes.to_le_bytes());
    header.extend_from_slice(&nbytes.to_le_bytes());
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
fn make_footer(nrecs: u16, central_directory_size: u32, central_directory_offset: u32) -> Vec<u8> {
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
    footer.extend_from_slice(&central_directory_size.to_le_bytes());
    // Offset of central directory (4 bytes)
    footer.extend_from_slice(&central_directory_offset.to_le_bytes());
    // Comment length (2 bytes) = 0
    footer.extend_from_slice(&[0, 0]);
    footer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::numpy::{load_npz_i4, load_npz_rdp, load_npz_rdp_2d, load_npz_rdp_3d};
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("tblite-npz-{name}-{}-{unique}", std::process::id()))
    }

    #[test]
    fn test_make_local_header() {
        let header = make_local_header(b"test.npy");
        assert_eq!(header.len(), 30 + 8); // 30 + "test.npy".len()
        assert_eq!(&header[0..4], &ZIP_LOCAL_SIG.to_le_bytes());
        assert_eq!(u16::from_le_bytes([header[6], header[7]]), 0);
        assert_eq!(u32::from_le_bytes(header[14..18].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(header[18..22].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(header[22..26].try_into().unwrap()), 0);
    }

    #[test]
    fn test_make_footer() {
        let footer = make_footer(1, 200, 120);
        assert_eq!(footer.len(), 22);
        assert_eq!(&footer[0..4], &ZIP_FOOTER_SIG.to_le_bytes());
    }

    #[test]
    fn test_save_npz_archive_writes_multiple_entries() {
        let path = temp_path("multi-entry.npz");
        let entries = vec![
            NpzArray::f64("tblite0_kt", vec![0.01], vec![1]),
            NpzArray::f64("tblite0_emo", vec![-0.5, 0.2], vec![2, 1]),
            NpzArray::f64("tblite0_density", vec![2.0, 0.1, 0.1, 0.0], vec![2, 2, 1]),
            NpzArray::i32("atomic_numbers", vec![8, 1], vec![2]),
        ];

        save_npz_archive(&path, &entries).unwrap();

        assert_eq!(load_npz_rdp(&path, "tblite0_kt").unwrap(), vec![0.01]);
        let (emo, emo_rows, emo_cols) = load_npz_rdp_2d(&path, "tblite0_emo").unwrap();
        assert_eq!((emo_rows, emo_cols), (1, 2));
        assert_eq!(emo, vec![-0.5, 0.2]);
        let (density, d1, d2, d3) = load_npz_rdp_3d(&path, "tblite0_density").unwrap();
        assert_eq!((d1, d2, d3), (1, 2, 2));
        assert_eq!(density, vec![2.0, 0.1, 0.1, 0.0]);
        assert_eq!(load_npz_i4(&path, "atomic_numbers").unwrap(), vec![8, 1]);

        let archive = std::fs::read(&path).unwrap();
        let footer_offset = archive
            .windows(4)
            .rposition(|bytes| bytes == ZIP_FOOTER_SIG.to_le_bytes())
            .unwrap();
        let nrecs = u16::from_le_bytes([archive[footer_offset + 10], archive[footer_offset + 11]]);
        let central_size = u32::from_le_bytes([
            archive[footer_offset + 12],
            archive[footer_offset + 13],
            archive[footer_offset + 14],
            archive[footer_offset + 15],
        ]) as usize;
        let central_offset = u32::from_le_bytes([
            archive[footer_offset + 16],
            archive[footer_offset + 17],
            archive[footer_offset + 18],
            archive[footer_offset + 19],
        ]) as usize;
        assert_eq!(nrecs, entries.len() as u16);
        let expected_names = [
            b"tblite0_kt.npy".as_slice(),
            b"tblite0_emo.npy".as_slice(),
            b"tblite0_density.npy".as_slice(),
            b"atomic_numbers.npy".as_slice(),
        ];
        let mut offset = central_offset;
        for expected_name in expected_names {
            assert_eq!(&archive[offset..offset + 4], &ZIP_GLOBAL_SIG.to_le_bytes());
            let name_len =
                u16::from_le_bytes([archive[offset + 28], archive[offset + 29]]) as usize;
            let extra_len =
                u16::from_le_bytes([archive[offset + 30], archive[offset + 31]]) as usize;
            let comment_len =
                u16::from_le_bytes([archive[offset + 32], archive[offset + 33]]) as usize;
            assert_eq!(&archive[offset + 46..offset + 46 + name_len], expected_name);
            offset += 46 + name_len + extra_len + comment_len;
        }
        assert_eq!(offset, central_offset + central_size);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_save_npz_archive_streams_and_patches_local_header() {
        let path = temp_path("streaming-patched-header.npz");
        save_npz_archive(
            &path,
            &[NpzArray::f64("values", vec![1.0, 2.0, 3.0], vec![3])],
        )
        .unwrap();

        let archive = std::fs::read(&path).unwrap();
        assert_eq!(&archive[0..4], &ZIP_LOCAL_SIG.to_le_bytes());
        let bit_flag = u16::from_le_bytes([archive[6], archive[7]]);
        assert_eq!(bit_flag, 0);
        let local_crc = u32::from_le_bytes(archive[14..18].try_into().unwrap());
        let local_compressed = u32::from_le_bytes(archive[18..22].try_into().unwrap());
        let local_uncompressed = u32::from_le_bytes(archive[22..26].try_into().unwrap());
        assert_ne!(local_crc, 0);
        assert_eq!(local_compressed, local_uncompressed);
        assert!(local_uncompressed > 24);

        let footer_offset = archive
            .windows(4)
            .rposition(|bytes| bytes == ZIP_FOOTER_SIG.to_le_bytes())
            .unwrap();
        let central_offset = u32::from_le_bytes([
            archive[footer_offset + 16],
            archive[footer_offset + 17],
            archive[footer_offset + 18],
            archive[footer_offset + 19],
        ]) as usize;
        assert_eq!(
            &archive[central_offset..central_offset + 4],
            &ZIP_GLOBAL_SIG.to_le_bytes()
        );
        assert_eq!(
            u32::from_le_bytes(
                archive[central_offset + 16..central_offset + 20]
                    .try_into()
                    .unwrap()
            ),
            local_crc
        );
        assert_eq!(
            u32::from_le_bytes(
                archive[central_offset + 20..central_offset + 24]
                    .try_into()
                    .unwrap()
            ),
            local_compressed
        );
        assert_eq!(
            u32::from_le_bytes(
                archive[central_offset + 24..central_offset + 28]
                    .try_into()
                    .unwrap()
            ),
            local_uncompressed
        );
        assert_eq!(load_npz_rdp(&path, "values").unwrap(), vec![1.0, 2.0, 3.0]);

        let _ = std::fs::remove_file(&path);
    }
}
