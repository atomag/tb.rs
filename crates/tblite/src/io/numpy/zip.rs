//! Reference: tblite/src/tblite/io/numpy/zip.f90
//!
//! Provide routines for handling zip files (listing, reading local headers).

use super::constants::{ZIP_FOOTER_SIG, ZIP_GLOBAL_SIG, ZIP_LOCAL_SIG};

/// A record (file entry) in a ZIP archive.
#[derive(Debug, Clone)]
pub struct ZipRecord {
    pub path: String,
}

/// Information about a ZIP archive.
#[derive(Debug, Clone)]
pub struct ZipFile {
    pub records: Vec<ZipRecord>,
    pub global_header: Vec<u8>,
    pub global_header_offset: u32,
    pub nrecs: u16,
}

/// Read the central directory (global headers) of a ZIP file to list its contents.
pub fn list_zip_file<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    filename: &str,
) -> Result<ZipFile, ZipError> {
    let mut records = Vec::new();
    let mut pos: u64 = 0;

    // Scan local headers to find where global headers start
    loop {
        let mut header_buf = [0u8; 4];
        match reader.read_exact(&mut header_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(ZipError::IoError(e)),
        }

        let header_sig = u32::from_le_bytes(header_buf);
        if header_sig != ZIP_LOCAL_SIG {
            break;
        }

        // Seek to read local header fields
        reader.seek(std::io::SeekFrom::Current(14))?; // skip to nbytes_compressed (offset 18)
        let mut nbytes_buf = [0u8; 4];
        reader.read_exact(&mut nbytes_buf)?;
        let nbytes_compressed = u32::from_le_bytes(nbytes_buf);

        reader.seek(std::io::SeekFrom::Current(4))?; // skip to path_size (offset 26)
        let mut path_size_buf = [0u8; 2];
        reader.read_exact(&mut path_size_buf)?;
        let path_size = u16::from_le_bytes(path_size_buf) as usize;

        reader.seek(std::io::SeekFrom::Current(2))?; // skip to extra_field_size (offset 28)
        let mut extra_buf = [0u8; 2];
        reader.read_exact(&mut extra_buf)?;
        let extra_field_size = u16::from_le_bytes(extra_buf) as u64;

        // Read the filename
        let mut path_buf = vec![0u8; path_size];
        reader.read_exact(&mut path_buf)?;
        let _path = String::from_utf8_lossy(&path_buf).to_string();

        // Seek past extra field and data
        let skip_amount = extra_field_size as i64 + nbytes_compressed as i64;
        reader.seek(std::io::SeekFrom::Current(skip_amount as i64))?;
        pos = reader.stream_position()?;
    }

    // Now check for global header signature
    let header_sig = {
        let mut buf = [0u8; 4];
        reader.read_exact(&mut buf)?;
        u32::from_le_bytes(buf)
    };

    if header_sig != ZIP_GLOBAL_SIG {
        return Err(ZipError::ExpectedGlobalHeader(
            filename.to_string(),
            header_sig,
        ));
    }

    // Parse global headers
    let _global_data: Vec<u8> = Vec::new();
    loop {
        if header_sig == ZIP_GLOBAL_SIG {
            // Read path size, extra field size, comment size
            reader.seek(std::io::SeekFrom::Current(24))?; // to path_size at offset 28
            let mut path_size_buf = [0u8; 2];
            reader.read_exact(&mut path_size_buf)?;
            let path_size = u16::from_le_bytes(path_size_buf) as usize;

            reader.seek(std::io::SeekFrom::Current(2))?; // extra_field_size
            let mut extra_field_size_buf = [0u8; 2];
            reader.read_exact(&mut extra_field_size_buf)?;
            let extra_field_size = u16::from_le_bytes(extra_field_size_buf) as u64;

            reader.seek(std::io::SeekFrom::Current(2))?; // comment_size
            let mut comment_size_buf = [0u8; 2];
            reader.read_exact(&mut comment_size_buf)?;
            let comment_size = u16::from_le_bytes(comment_size_buf) as u64;

            // Read path
            let mut path_buf = vec![0u8; path_size];
            reader.read_exact(&mut path_buf)?;
            let path = String::from_utf8_lossy(&path_buf).to_string();
            records.push(ZipRecord { path });

            // Seek to next header
            let seek_past = 46u64 + path_size as u64 + extra_field_size + comment_size;
            reader.seek(std::io::SeekFrom::Current(seek_past as i64))?;
        }

        // Check next header
        let mut next_buf = [0u8; 4];
        match reader.read_exact(&mut next_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(ZipError::IoError(e)),
        }
        let next_sig = u32::from_le_bytes(next_buf);

        if next_sig == ZIP_FOOTER_SIG {
            break;
        }
        if next_sig != ZIP_GLOBAL_SIG {
            return Err(ZipError::ExpectedFooterOrGlobalHeader(
                filename.to_string(),
                next_sig,
            ));
        }

        // Seek back 4 bytes since we already read the signature
        reader.seek(std::io::SeekFrom::Current(-4))?;
    }

    // Read footer
    let mut footer_buf = [0u8; 4];
    reader.read_exact(&mut footer_buf)?;
    let footer_sig = u32::from_le_bytes(footer_buf);
    if footer_sig != ZIP_FOOTER_SIG {
        return Err(ZipError::ExpectedFooter(filename.to_string(), footer_sig));
    }

    let mut disk_buf = [0u8; 2];
    let mut disk_start_buf = [0u8; 2];
    let mut nrecs_disk_buf = [0u8; 2];
    let mut nrecs_buf = [0u8; 2];
    let mut global_size_buf = [0u8; 4];
    let mut global_offset_buf = [0u8; 4];
    let mut comment_len_buf = [0u8; 2];

    reader.read_exact(&mut disk_buf)?;
    reader.read_exact(&mut disk_start_buf)?;
    reader.read_exact(&mut nrecs_disk_buf)?;
    reader.read_exact(&mut nrecs_buf)?;
    reader.read_exact(&mut global_size_buf)?;
    reader.read_exact(&mut global_offset_buf)?;
    reader.read_exact(&mut comment_len_buf)?;

    let disk_no = u16::from_le_bytes(disk_buf);
    let disk_start = u16::from_le_bytes(disk_start_buf);
    let nrecs_on_disk = u16::from_le_bytes(nrecs_disk_buf);
    let nrecs = u16::from_le_bytes(nrecs_buf);
    let _global_header_size = u32::from_le_bytes(global_size_buf);
    let global_header_offset = u32::from_le_bytes(global_offset_buf);

    if disk_no != 0 {
        return Err(ZipError::UnsupportedZipFeature("disk_no != 0".to_string()));
    }
    if disk_start != 0 {
        return Err(ZipError::UnsupportedZipFeature(
            "disk_start != 0".to_string(),
        ));
    }
    if nrecs_on_disk != nrecs {
        return Err(ZipError::UnsupportedZipFeature(
            "nrecs_on_disk != nrecs".to_string(),
        ));
    }

    Ok(ZipFile {
        records,
        global_header: Vec::new(),
        global_header_offset,
        nrecs,
    })
}

/// Check if header signature is a local header.
pub fn is_local_header(sig: u32) -> bool {
    sig == ZIP_LOCAL_SIG
}

/// Check if header signature is a global header.
pub fn is_global_header(sig: u32) -> bool {
    sig == ZIP_GLOBAL_SIG
}

/// Check if header signature is a footer.
pub fn is_footer_header(sig: u32) -> bool {
    sig == ZIP_FOOTER_SIG
}

#[derive(Debug, thiserror::Error)]
pub enum ZipError {
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
    #[error("Expected global header signature in '{0}', got 0x{1:08x}")]
    ExpectedGlobalHeader(String, u32),
    #[error("Expected footer or global header in '{0}', got 0x{1:08x}")]
    ExpectedFooterOrGlobalHeader(String, u32),
    #[error("Expected footer signature in '{0}', got 0x{1:08x}")]
    ExpectedFooter(String, u32),
    #[error("Unsupported ZIP feature: {0}")]
    UnsupportedZipFeature(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_local_header() {
        assert!(is_local_header(ZIP_LOCAL_SIG));
        assert!(!is_local_header(ZIP_GLOBAL_SIG));
        assert!(!is_local_header(ZIP_FOOTER_SIG));
    }

    #[test]
    fn test_is_global_header() {
        assert!(is_global_header(ZIP_GLOBAL_SIG));
        assert!(!is_global_header(ZIP_LOCAL_SIG));
        assert!(!is_global_header(ZIP_FOOTER_SIG));
    }

    #[test]
    fn test_is_footer_header() {
        assert!(is_footer_header(ZIP_FOOTER_SIG));
        assert!(!is_footer_header(ZIP_LOCAL_SIG));
        assert!(!is_footer_header(ZIP_GLOBAL_SIG));
    }
}
