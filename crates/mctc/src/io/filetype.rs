//! File type detection and handling
//!
//! Reference: mctc-lib/src/mctc/io/filetype.f90

use crate::env::{Error, Result};
use std::path::Path;

/// Supported file formats
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    /// XYZ format
    Xyz,
    /// Turbomole coord format
    Turbomole,
    /// Gaussian input format
    Gaussian,
    /// PDB format
    Pdb,
    /// CIF format
    Cif,
    /// VASP POSCAR format
    Poscar,
    /// SDF/MOL format
    Sdf,
    /// QCSchema JSON format
    Qcschema,
    /// Q-Chem input format
    Qchem,
    /// Auto-detect from extension
    Auto,
}

impl FileType {
    /// Detect file type from extension
    pub fn from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());

        match ext.as_deref() {
            Some("xyz") => Ok(FileType::Xyz),
            Some("coord") => Ok(FileType::Turbomole),
            Some("gjf") | Some("com") => Ok(FileType::Gaussian),
            Some("pdb") => Ok(FileType::Pdb),
            Some("cif") => Ok(FileType::Cif),
            Some("poscar") | Some("contcar") => Ok(FileType::Poscar),
            Some("sdf") | Some("mol") => Ok(FileType::Sdf),
            Some("json") => Ok(FileType::Qcschema),
            Some("qchem") => Ok(FileType::Qchem),
            _ => Err(Error::FileFormat(format!(
                "Cannot determine file type for: {:?}",
                path
            ))),
        }
    }

    /// Get default file extension
    pub fn extension(&self) -> &'static str {
        match self {
            FileType::Xyz => "xyz",
            FileType::Turbomole => "coord",
            FileType::Gaussian => "com",
            FileType::Pdb => "pdb",
            FileType::Cif => "cif",
            FileType::Poscar => "poscar",
            FileType::Sdf => "sdf",
            FileType::Qcschema => "json",
            FileType::Qchem => "qchem",
            FileType::Auto => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_from_path_xyz() {
        let path = PathBuf::from("test.xyz");
        assert_eq!(FileType::from_path(&path).unwrap(), FileType::Xyz);
    }

    #[test]
    fn test_from_path_pdb() {
        let path = PathBuf::from("protein.pdb");
        assert_eq!(FileType::from_path(&path).unwrap(), FileType::Pdb);
    }

    #[test]
    fn test_from_path_qchem() {
        let path = PathBuf::from("molecule.qchem");
        assert_eq!(FileType::from_path(&path).unwrap(), FileType::Qchem);
    }
}
