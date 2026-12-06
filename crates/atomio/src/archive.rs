//! Atomic file replacement preserves the previous archive when validation fails.

use crate::{invalid, string, Result, Structure};
use hdf5_lite::{EditSession, File, FileBuilder};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const SCHEMA: &str = "atomio-archive-v2";
const HDF5_MAGIC: &[u8] = b"\x89HDF\r\n\x1a\n";
static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// One archive file: a structure, optionally with the engine wavefunction
/// that produced it and that wavefunction's results.
pub struct Archive<'a> {
    pub structure: &'a Structure,
    /// Native atoms transport (`ase::snapshot::atoms_to_bytes`).
    pub atoms_snapshot: Option<&'a [u8]>,
    /// Engine wavefunction in HDF5. The archive is written into this file, so
    /// the engine reads its own groups back unchanged. Empty for a structure.
    pub wavefunction: &'a [u8],
    pub results: Option<&'a crate::results::Results>,
    pub status: Option<ElectronicStatus>,
}

pub struct Loaded {
    pub structure: Structure,
    pub atoms_snapshot: Option<Vec<u8>>,
    /// The whole file when it carries a wavefunction, else empty.
    pub wavefunction: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct ElectronicStatus {
    pub converged: bool,
    pub cycles: usize,
}

/// The callback writes only a private temporary file in the destination directory.
pub fn atomic_update(path: &Path, operation: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let name = path
        .file_name()
        .ok_or_else(|| invalid("archive needs a filename"))?
        .to_string_lossy();
    let temporary = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let reservation = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    drop(reservation);
    let result = (|| {
        operation(&temporary)?;
        std::fs::File::open(&temporary)?.sync_all()?;
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

pub fn write(path: &Path, archive: &Archive<'_>) -> Result<()> {
    let Archive {
        structure,
        atoms_snapshot,
        wavefunction,
        results,
        status,
    } = *archive;
    if !wavefunction.is_empty() && !wavefunction.starts_with(HDF5_MAGIC) {
        return Err(invalid("archive wavefunctions are HDF5"));
    }
    if status.is_some_and(|value| !value.converged) && results.is_some_and(|r| !r.is_empty()) {
        return Err(invalid(
            "unconverged wavefunctions cannot publish final calculator results",
        ));
    }
    structure.validate()?;
    atomic_update(path, |temporary| {
        let mut edit = if wavefunction.is_empty() {
            EditSession::create_from_bytes(temporary, &FileBuilder::new().finish()?)?
        } else {
            EditSession::create_from_bytes(temporary, wavefunction)?
        };
        if edit.has_path("atomli") {
            edit.delete("atomli");
            edit.commit()?;
        }
        edit.create_group("atomli");
        edit.create_dataset("atomli/schema")
            .with_vlen_strings(&[SCHEMA])
            .with_shape(&[]);
        structure.stage(&mut edit)?;
        if !wavefunction.is_empty() {
            edit.create_group("atomli/wavefunction");
        }
        if let Some(status) = status {
            edit.create_group("atomli/electronic_state");
            edit.create_dataset("atomli/electronic_state/converged")
                .with_u8_data(&[u8::from(status.converged)])
                .with_shape(&[]);
            edit.create_dataset("atomli/electronic_state/cycles")
                .with_u64_data(&[status.cycles as u64])
                .with_shape(&[]);
        }
        if let Some(results) = results {
            if edit.has_path("results") {
                edit.delete("results");
                edit.commit()?;
            }
            crate::results::stage(&mut edit, results, structure.positions.len())?;
        }
        if let Some(snapshot) = atoms_snapshot {
            edit.create_dataset("atomli/atoms_snapshot")
                .with_u8_data(snapshot)
                .with_shape(&[snapshot.len() as u64]);
        }
        edit.commit()?;
        Ok(())
    })
}

pub fn read(path: &Path) -> Result<Loaded> {
    load(path, true)
}

pub fn read_metadata(path: &Path) -> Result<Loaded> {
    load(path, false)
}

fn load(path: &Path, include_payload: bool) -> Result<Loaded> {
    let (file, raw_bytes) = if include_payload {
        let bytes = std::fs::read(path)?;
        let file = File::from_bytes(bytes.clone())?;
        (file, Some(bytes))
    } else {
        (File::open_streaming(path)?, None)
    };
    if string(&file, "atomli/schema")? != SCHEMA {
        return Err(invalid("unsupported atomio archive schema"));
    }
    let structure = Structure::read(&file)?;
    let atoms_snapshot = file
        .dataset("atomli/atoms_snapshot")
        .ok()
        .map(|d| d.read_u8())
        .transpose()?;
    let wavefunction = if include_payload && file.group("atomli/wavefunction").is_ok() {
        raw_bytes.unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok(Loaded {
        structure,
        atoms_snapshot,
        wavefunction,
    })
}

pub fn write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    atomic_update(path, |temporary| {
        let mut file = std::fs::File::create(temporary)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })
}
