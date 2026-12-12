use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) struct TempDir(PathBuf);

pub(crate) fn tempdir() -> io::Result<TempDir> {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    let root = std::env::temp_dir();
    let pid = std::process::id();
    loop {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = root.join(format!("atomio-hdf5-lite-{pid}-{id}"));
        // A previous process with the same PID can leave a directory behind.
        match fs::create_dir(&path) {
            Ok(()) => return Ok(TempDir(path)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
}

impl TempDir {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("Failed to remove {}: {err}", self.0.display());
        }
    }
}
