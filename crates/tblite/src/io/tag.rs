//! Reference: tblite/src/tblite/io/tag.f90
//!
//! Implementation of tagged input and output files.
//!
//! Format: each entry consists of a header line and a data section.
//! Header: `tag:type:rank:dim1,dim2,...`
//! Data: values in free-format, one per line or space-separated.

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// A single tagged entry with a tag name, raw data, and shape.
#[derive(Debug, Clone)]
pub struct TaggedEntry {
    pub tag: String,
    pub raw: Vec<f64>,
    pub shape: Vec<usize>,
}

/// Container for tagged data entries.
#[derive(Debug, Clone, Default)]
pub struct TaggedData {
    pub entries: Vec<TaggedEntry>,
}

/// Write a scalar f64 as a tagged entry.
pub fn write_tagged_scalar<P: AsRef<Path>>(
    filename: P,
    tag: &str,
    val: f64,
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "{}:real:0:", tag)?;
    writeln!(writer, "{:e}", val)?;
    writer.flush()?;
    Ok(())
}

/// Write a 1-D f64 array as a tagged entry.
pub fn write_tagged_1d<P: AsRef<Path>>(
    filename: P,
    tag: &str,
    val: &[f64],
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "{}:real:1:{}", tag, val.len())?;
    for &v in val {
        writeln!(writer, "{:e}", v)?;
    }
    writer.flush()?;
    Ok(())
}

/// Write a 2-D f64 array as a tagged entry.
pub fn write_tagged_2d<P: AsRef<Path>>(
    filename: P,
    tag: &str,
    val: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(), std::io::Error> {
    let file = File::create(filename.as_ref())?;
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "{}:real:2:{},{}", tag, rows, cols)?;
    for &v in val {
        writeln!(writer, "{:e}", v)?;
    }
    writer.flush()?;
    Ok(())
}

/// Load tagged data from a file.
pub fn load_tagged<P: AsRef<Path>>(filename: P) -> Result<TaggedData, TaggedError> {
    let file = File::open(filename.as_ref())?;
    let reader = BufReader::new(file);
    let mut data = TaggedData::default();
    let mut lines = reader.lines();
    let filename_str = filename.as_ref().to_string_lossy().to_string();

    while let Some(line) = lines.next() {
        let line = line.map_err(|e| TaggedError::IoError(e))?;

        // Parse header line: tag:type:rank:shape...
        let parts: Vec<&str> = line.split(':').collect();
        if parts.len() < 3 {
            continue; // skip empty/invalid lines
        }

        let tag = parts[0].to_string();
        let rank: usize = parts[2].parse().unwrap_or(0);
        let mut shape = Vec::new();

        if rank > 0 && parts.len() > 3 {
            let shape_str = parts[3];
            for dim_str in shape_str.split(',') {
                let dim_str = dim_str.trim();
                if !dim_str.is_empty() {
                    if let Ok(dim) = dim_str.parse() {
                        shape.push(dim);
                    }
                }
            }
        }

        // Read data: fortran writes 3 values per line (3es24.16 format)
        // but we use simple whitespace-separated values
        let n = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };

        let mut raw = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(data_line) = lines.next() {
                let data_line = data_line.map_err(|e| TaggedError::IoError(e))?;
                let val: f64 =
                    data_line
                        .trim()
                        .parse::<f64>()
                        .map_err(|e| TaggedError::ParseError {
                            filename: filename_str.clone(),
                            line: data_line.clone(),
                            error: e.to_string(),
                        })?;
                raw.push(val);
            }
        }

        data.entries.push(TaggedEntry { tag, raw, shape });
    }

    Ok(data)
}

impl TaggedData {
    /// Get an entry by tag name.
    pub fn get(&self, tag: &str) -> Option<&TaggedEntry> {
        self.entries.iter().find(|e| e.tag == tag)
    }

    /// Get all tags.
    pub fn tags(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.tag.as_str()).collect()
    }
}

#[derive(Debug)]
pub enum TaggedError {
    IoError(std::io::Error),
    ParseError {
        filename: String,
        line: String,
        error: String,
    },
}

impl fmt::Display for TaggedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TaggedError::IoError(err) => write!(f, "I/O error: {err}"),
            TaggedError::ParseError {
                filename,
                line,
                error,
            } => write!(f, "Parse error in {filename}: '{line}' - {error}"),
        }
    }
}

impl std::error::Error for TaggedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TaggedError::IoError(err) => Some(err),
            TaggedError::ParseError { .. } => None,
        }
    }
}

impl From<std::io::Error> for TaggedError {
    fn from(err: std::io::Error) -> Self {
        TaggedError::IoError(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp").join(format!("tblite-tag-{name}-{unique}"))
        } else {
            std::env::temp_dir().join(format!("tblite-tag-{name}-{}-{unique}", std::process::id()))
        }
    }

    #[test]
    fn test_write_and_load_scalar() {
        let path = temp_path("scalar.txt");
        write_tagged_scalar(&path, "energy", -42.5).unwrap();

        let data = load_tagged(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let entry = data.get("energy").unwrap();
        assert_eq!(entry.raw.len(), 1);
        assert!((entry.raw[0] - (-42.5)).abs() < 1e-10);
        assert!(entry.shape.is_empty());
    }

    #[test]
    fn test_write_and_load_1d() {
        let path = temp_path("1d.txt");
        let arr = vec![1.0, 2.0, 3.0, 4.0];
        write_tagged_1d(&path, "coords", &arr).unwrap();

        let data = load_tagged(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let entry = data.get("coords").unwrap();
        assert_eq!(entry.raw, arr);
        assert_eq!(entry.shape, vec![4]);
    }

    #[test]
    fn test_write_and_load_2d() {
        let path = temp_path("2d.txt");
        let arr = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        write_tagged_2d(&path, "matrix", &arr, 2, 3).unwrap();

        let data = load_tagged(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let entry = data.get("matrix").unwrap();
        assert_eq!(entry.raw, arr);
        assert_eq!(entry.shape, vec![2, 3]);
    }
}
