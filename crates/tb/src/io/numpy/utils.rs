//! Reference: tblite/src/tblite/io/numpy/utils.f90
//!
//! Provide helper routines for numpy file handling.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Reader that can work from a file or from an in-memory buffer.
pub struct Reader {
    pub filename: String,
    file: Option<File>,
    buffer: Vec<u8>,
    pos: usize,
}

impl Reader {
    /// Create a new reader from a file path.
    pub fn from_file(filename: &Path) -> Result<Self, std::io::Error> {
        let filename_str = filename.to_string_lossy().to_string();
        let file = File::open(filename)?;
        Ok(Reader {
            filename: filename_str,
            file: Some(file),
            buffer: Vec::new(),
            pos: 0,
        })
    }

    /// Create a new reader from an in-memory buffer.
    pub fn from_buffer(buffer: Vec<u8>, filename: &str) -> Self {
        Reader {
            filename: filename.to_string(),
            file: None,
            buffer,
            pos: 0,
        }
    }

    /// Read raw bytes into a buffer.
    pub fn read_bytes(&mut self, buf: &mut [u8]) -> Result<(), std::io::Error> {
        if let Some(ref mut file) = self.file {
            file.read_exact(buf)?;
        } else {
            let end = self.pos + buf.len();
            if end > self.buffer.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected end of buffer",
                ));
            }
            buf.copy_from_slice(&self.buffer[self.pos..end]);
            self.pos = end;
        }
        Ok(())
    }

    /// Read a single byte.
    pub fn read_byte(&mut self) -> Result<u8, std::io::Error> {
        let mut buf = [0u8; 1];
        self.read_bytes(&mut buf)?;
        Ok(buf[0])
    }

    /// Read a 4-byte little-endian integer.
    pub fn read_i32(&mut self) -> Result<i32, std::io::Error> {
        let mut buf = [0u8; 4];
        self.read_bytes(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    /// Read a 2-byte little-endian integer.
    pub fn read_i16(&mut self) -> Result<i16, std::io::Error> {
        let mut buf = [0u8; 2];
        self.read_bytes(&mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    /// Read a string of given length.
    pub fn read_string(&mut self, len: usize) -> Result<String, std::io::Error> {
        let mut buf = vec![0u8; len];
        self.read_bytes(&mut buf)?;
        // Trim null bytes that Fortran might add
        while let Some(&0) = buf.last() {
            buf.pop();
        }
        Ok(String::from_utf8_lossy(&buf).to_string())
    }

    /// Read an f64 array of given length.
    pub fn read_f64_slice(&mut self, len: usize) -> Result<Vec<f64>, std::io::Error> {
        let mut buf = vec![0u8; len * 8];
        self.read_bytes(&mut buf)?;
        let mut result = Vec::with_capacity(len);
        for chunk in buf.chunks(8) {
            result.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        Ok(result)
    }

    /// Read an i32 array of given length.
    pub fn read_i32_slice(&mut self, len: usize) -> Result<Vec<i32>, std::io::Error> {
        let mut buf = vec![0u8; len * 4];
        self.read_bytes(&mut buf)?;
        let mut result = Vec::with_capacity(len);
        for chunk in buf.chunks(4) {
            result.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(result)
    }

    /// Seek to an absolute position (for file-based reading).
    pub fn seek(&mut self, pos: u64) -> Result<(), std::io::Error> {
        if let Some(ref mut file) = self.file {
            file.seek(SeekFrom::Start(pos))?;
            self.pos = pos as usize;
        } else {
            self.pos = pos as usize;
        }
        Ok(())
    }

    /// Get current position.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Get total size (file size or buffer size).
    pub fn size(&self) -> usize {
        if let Some(ref file) = self.file {
            file.metadata().map(|m| m.len() as usize).unwrap_or(0)
        } else {
            self.buffer.len()
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // File is closed automatically when File is dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reader_from_buffer() {
        let data = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let mut reader = Reader::from_buffer(data, "test");
        assert_eq!(reader.position(), 0);
        assert_eq!(reader.size(), 8);

        let byte = reader.read_byte().unwrap();
        assert_eq!(byte, 0x01);
        assert_eq!(reader.position(), 1);
    }

    #[test]
    fn test_reader_i32() {
        let data = vec![0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00];
        let mut reader = Reader::from_buffer(data, "test");
        assert_eq!(reader.read_i32().unwrap(), 1);
        assert_eq!(reader.read_i32().unwrap(), 2);
    }

    #[test]
    fn test_reader_f64_slice() {
        let val: f64 = 1.5;
        let bytes = val.to_le_bytes();
        let mut data = bytes.to_vec();
        let val2: f64 = 2.5;
        data.extend_from_slice(&val2.to_le_bytes());

        let mut reader = Reader::from_buffer(data, "test");
        let slice = reader.read_f64_slice(2).unwrap();
        assert_eq!(slice, &[1.5, 2.5]);
    }
}
