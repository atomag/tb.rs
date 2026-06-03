//! Reference: tblite/src/tblite/io/numpy/load.f90
//!
//! Implementation of npy input routines (loading .npy files).

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};

use super::constants::{MAGIC_NUMBER, MAGIC_STRING, TYPE_I4, TYPE_RDP};
use crate::io::numpy::utils::Reader;

/// Load a 1-D i32 array from an npy file.
pub fn load_npy_i4<R: AsRef<std::path::Path>>(filename: R) -> Result<Vec<i32>, NpyError> {
    let file = File::open(filename.as_ref())?;
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    let mut r = Reader::from_buffer(bytes, filename.as_ref().to_str().unwrap());
    load_npy_i4_from_reader(&mut r)
}

/// Load a 1-D f64 array from an npy file.
pub fn load_npy_rdp<R: AsRef<std::path::Path>>(filename: R) -> Result<Vec<f64>, NpyError> {
    let file = File::open(filename.as_ref())?;
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    let mut r = Reader::from_buffer(bytes, filename.as_ref().to_str().unwrap());
    load_npy_rdp_from_reader(&mut r)
}

/// Load a 2-D f64 array from an npy file, returns flat vec with shape (rows, cols).
pub fn load_npy_rdp_2d<R: AsRef<std::path::Path>>(
    filename: R,
) -> Result<(Vec<f64>, usize, usize), NpyError> {
    let file = File::open(filename.as_ref())?;
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    let mut r = Reader::from_buffer(bytes, filename.as_ref().to_str().unwrap());
    load_npy_rdp_2d_from_reader(&mut r)
}

/// Load a 3-D f64 array from an npy file, returns flat vec with shape (d1, d2, d3).
pub fn load_npy_rdp_3d<R: AsRef<std::path::Path>>(
    filename: R,
) -> Result<(Vec<f64>, usize, usize, usize), NpyError> {
    let file = File::open(filename.as_ref())?;
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    let mut r = Reader::from_buffer(bytes, filename.as_ref().to_str().unwrap());
    load_npy_rdp_3d_from_reader(&mut r)
}

pub(crate) fn load_npy_i4_from_reader(r: &mut Reader) -> Result<Vec<i32>, NpyError> {
    let (vtype, shape, _fortran_order) = read_npy_header(r)?;
    if vtype != TYPE_I4 {
        return Err(NpyError::TypeMismatch(
            vtype.to_string(),
            TYPE_I4.to_string(),
        ));
    }
    if shape.len() != 1 {
        return Err(NpyError::RankMismatch(shape.len(), 1));
    }
    let total = shape.iter().product();
    let data = r.read_i32_slice(total)?;
    Ok(data)
}

pub(crate) fn load_npy_rdp_from_reader(r: &mut Reader) -> Result<Vec<f64>, NpyError> {
    let (vtype, shape, _fortran_order) = read_npy_header(r)?;
    if vtype != TYPE_RDP {
        return Err(NpyError::TypeMismatch(
            vtype.to_string(),
            TYPE_RDP.to_string(),
        ));
    }
    if shape.len() != 1 {
        return Err(NpyError::RankMismatch(shape.len(), 1));
    }
    let total = shape.iter().product();
    let data = r.read_f64_slice(total)?;
    Ok(data)
}

pub(crate) fn load_npy_rdp_2d_from_reader(
    r: &mut Reader,
) -> Result<(Vec<f64>, usize, usize), NpyError> {
    let (vtype, shape, fortran_order) = read_npy_header(r)?;
    if vtype != TYPE_RDP {
        return Err(NpyError::TypeMismatch(
            vtype.to_string(),
            TYPE_RDP.to_string(),
        ));
    }
    if shape.len() != 2 {
        return Err(NpyError::RankMismatch(shape.len(), 2));
    }
    let (rows, cols) = if fortran_order {
        (shape[1], shape[0]) // Fortran order: first dim is inner
    } else {
        (shape[0], shape[1])
    };
    let total = rows * cols;
    let data = r.read_f64_slice(total)?;
    Ok((data, rows, cols))
}

pub(crate) fn load_npy_rdp_3d_from_reader(
    r: &mut Reader,
) -> Result<(Vec<f64>, usize, usize, usize), NpyError> {
    let (vtype, shape, fortran_order) = read_npy_header(r)?;
    if vtype != TYPE_RDP {
        return Err(NpyError::TypeMismatch(
            vtype.to_string(),
            TYPE_RDP.to_string(),
        ));
    }
    if shape.len() != 3 {
        return Err(NpyError::RankMismatch(shape.len(), 3));
    }
    let (d1, d2, d3) = if fortran_order {
        (shape[2], shape[1], shape[0]) // Fortran order
    } else {
        (shape[0], shape[1], shape[2])
    };
    let total = d1 * d2 * d3;
    let data = r.read_f64_slice(total)?;
    Ok((data, d1, d2, d3))
}

/// Parse the npy header and return (type, shape, fortran_order).
fn read_npy_header(r: &mut Reader) -> Result<(String, Vec<usize>, bool), NpyError> {
    // Read 8-byte magic header
    let magic = r.read_string(8)?;
    parse_magic(&magic)?;

    let major = r.read_byte()?;
    let minor = r.read_byte()?;

    if major > 3 {
        return Err(NpyError::UnsupportedVersion(major, minor));
    }
    if minor != 0 {
        return Err(NpyError::UnsupportedVersion(major, minor));
    }

    // Read header length
    let header_len = if major >= 2 {
        let len = r.read_i32()? as usize;
        len
    } else {
        let len = r.read_i16()? as usize;
        len
    };

    // Read the dictionary
    let dict = r.read_string(header_len)?;

    // Verify dictionary ends with newline
    if !dict.ends_with('\n') {
        return Err(NpyError::DescriptorLengthMismatch);
    }

    // Check for null bytes
    if dict.contains('\0') {
        return Err(NpyError::NulByteInDescriptor);
    }

    parse_descriptor(&dict)
}

fn parse_magic(magic: &str) -> Result<(), NpyError> {
    if magic.is_empty() || magic.as_bytes()[0] != MAGIC_NUMBER {
        return Err(NpyError::InvalidMagic(
            MAGIC_NUMBER,
            magic.as_bytes().first().copied().unwrap_or(0),
        ));
    }
    if !magic.starts_with(MAGIC_STRING) {
        return Err(NpyError::InvalidMagicString(
            MAGIC_STRING.to_string(),
            magic[1..6].to_string(),
        ));
    }
    Ok(())
}

/// Parse the Python dictionary string from the npy header.
fn parse_descriptor(dict: &str) -> Result<(String, Vec<usize>, bool), NpyError> {
    // Remove trailing newline
    let dict = dict.trim_end_matches('\n');
    // Remove trailing padding spaces
    let dict = dict.trim_end();

    let mut vtype = String::new();
    let mut fortran_order = false;
    let mut shape = Vec::new();

    // Simple parser for the dictionary
    // Expected: {'descr': '<f8', 'fortran_order': True, 'shape': (3, 4), }

    // Extract descr field
    if let Some(start) = dict.find("'descr'") {
        let after = &dict[start + 7..];
        if let Some(_quote_pos) = find_quote(after) {
            let descr_start = after.find(|c| c == '\'' || c == '"').unwrap_or(0);
            if let Some(end_quote) = after[descr_start + 1..].find(|c| c == '\'' || c == '"') {
                vtype = after[descr_start + 1..descr_start + 1 + end_quote].to_string();
            }
        }
    }

    // Extract fortran_order field
    if dict.contains("'fortran_order'") || dict.contains("\"fortran_order\"") {
        if dict.contains("True") {
            fortran_order = true;
        }
    }

    // Extract shape field
    if let Some(shape_start) = dict.find("'shape'") {
        let after = &dict[shape_start + 7..];
        if let Some(lparen) = after.find('(') {
            if let Some(rparen) = after[lparen..].find(')') {
                let tuple_str = &after[lparen + 1..lparen + rparen];
                shape = parse_tuple(tuple_str)?;
            }
        }
    }

    if vtype.is_empty() {
        return Err(NpyError::MissingField("descr".to_string()));
    }
    if shape.is_empty() {
        return Err(NpyError::MissingField("shape".to_string()));
    }

    Ok((vtype, shape, fortran_order))
}

/// Find the position of a quote character.
fn find_quote(s: &str) -> Option<usize> {
    s.find(|c| c == '\'' || c == '"')
}

/// Parse a Python tuple of integers like "(3, 4, 5)" into a Vec<usize>.
fn parse_tuple(s: &str) -> Result<Vec<usize>, NpyError> {
    let mut result = Vec::new();
    let s = s.trim();
    let s = s.trim_matches(|c| c == '(' || c == ')' || c == ',');
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let val: usize = part
            .parse()
            .map_err(|_| NpyError::InvalidTupleValue(part.to_string()))?;
        result.push(val);
    }
    Ok(result)
}

#[derive(Debug)]
pub enum NpyError {
    IoError(std::io::Error),
    InvalidMagic(u8, u8),
    InvalidMagicString(String, String),
    UnsupportedVersion(u8, u8),
    DescriptorLengthMismatch,
    NulByteInDescriptor,
    TypeMismatch(String, String),
    RankMismatch(usize, usize),
    MissingField(String),
    InvalidTupleValue(String),
}

impl fmt::Display for NpyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NpyError::IoError(err) => write!(f, "I/O error: {err}"),
            NpyError::InvalidMagic(expected, actual) => {
                write!(
                    f,
                    "Invalid magic byte: expected 0x{expected:02x}, got 0x{actual:02x}"
                )
            }
            NpyError::InvalidMagicString(expected, actual) => {
                write!(
                    f,
                    "Invalid magic string: expected '{expected}', got '{actual}'"
                )
            }
            NpyError::UnsupportedVersion(major, minor) => {
                write!(f, "Unsupported numpy format version {major}.{minor}")
            }
            NpyError::DescriptorLengthMismatch => f.write_str("Descriptor length does not match"),
            NpyError::NulByteInDescriptor => {
                f.write_str("Nul byte not allowed in descriptor string")
            }
            NpyError::TypeMismatch(actual, expected) => {
                write!(
                    f,
                    "Type mismatch: file contains '{actual}', expected '{expected}'"
                )
            }
            NpyError::RankMismatch(actual, expected) => {
                write!(
                    f,
                    "Rank mismatch: file contains {actual} dimensions, expected {expected}"
                )
            }
            NpyError::MissingField(field) => write!(f, "Missing required field: {field}"),
            NpyError::InvalidTupleValue(value) => write!(f, "Invalid tuple value: {value}"),
        }
    }
}

impl std::error::Error for NpyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NpyError::IoError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for NpyError {
    fn from(err: std::io::Error) -> Self {
        NpyError::IoError(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_tuple() {
        assert_eq!(parse_tuple("(3,)").unwrap(), vec![3]);
        assert_eq!(parse_tuple("(3, 4)").unwrap(), vec![3, 4]);
        assert_eq!(parse_tuple("( 3 , 4 , 5 )").unwrap(), vec![3, 4, 5]);
    }

    #[test]
    fn test_parse_descriptor() {
        let dict = "{'descr': '<f8', 'fortran_order': True, 'shape': (3, 4), }";
        let (vtype, shape, fortran) = parse_descriptor(dict).unwrap();
        assert_eq!(vtype, "<f8");
        assert_eq!(shape, vec![3, 4]);
        assert!(fortran);
    }

    #[test]
    fn test_parse_descriptor_simple() {
        let dict = "{'descr': '<i4', 'fortran_order': False, 'shape': (10,), }";
        let (vtype, shape, fortran) = parse_descriptor(dict).unwrap();
        assert_eq!(vtype, "<i4");
        assert_eq!(shape, vec![10]);
        assert!(!fortran);
    }
}
