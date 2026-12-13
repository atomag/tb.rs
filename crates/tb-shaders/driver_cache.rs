//! Device-local Vulkan caches for the native TB and dispersion contexts.
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::{fs, io, path::Path};

pub(crate) type Cache = Option<(wgpu::PipelineCache, PathBuf)>;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn open(device: &wgpu::Device, info: &wgpu::AdapterInfo, directory: &str) -> Cache {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    let key = wgpu::util::pipeline_cache_key(info)?;
    let absolute = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let root = absolute("XDG_CACHE_HOME").or_else(|| {
        if cfg!(windows) {
            absolute("LOCALAPPDATA")
        } else {
            absolute("HOME").map(|home| home.join(".cache"))
        }
    })?;
    // Reject redirects inside the user cache root, including the shared ctb parent.
    let mut path = root;
    for component in Path::new(directory) {
        path.push(component);
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_dir() && trusted(&meta).is_ok() => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            _ => return None,
        }
    }
    path.push(key);
    let data = read(&path).ok();
    // SAFETY: Only trusted regular files published from get_data are accepted.
    // wgpu discards incompatible driver data.
    let cache = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some(directory),
            data: data.as_deref(),
            fallback: true,
        })
    };
    Some((cache, path))
}

#[cfg(not(target_arch = "wasm32"))]
fn trusted(metadata: &fs::Metadata) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid takes no arguments and reads the process credentials.
        let user = unsafe { libc::geteuid() };
        if metadata.uid() != user || metadata.mode() & 0o022 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT includes junctions and symlinks.
        if metadata.file_attributes() & 0x400 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
    }
    if metadata.is_symlink() {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn read(path: &Path) -> io::Result<Vec<u8>> {
    use io::Read;
    trusted(&fs::symlink_metadata(
        path.parent().ok_or(io::ErrorKind::InvalidInput)?,
    )?)?;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    trusted(&metadata)?;
    if !metadata.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn publish<const DURABLE: bool>(path: &Path, data: &[u8]) -> io::Result<()> {
    use io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let directory = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let mut dirs = fs::DirBuilder::new();
    dirs.recursive(true);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        dirs.mode(0o700);
        options.mode(0o600);
    }
    dirs.create(directory)?;
    trusted(&fs::symlink_metadata(directory)?)?;
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staging = path.with_extension(format!("tmp.{}.{time}.{id}", std::process::id()));
    let mut file = options.open(&staging)?;
    let result = (|| {
        file.write_all(data)?;
        if DURABLE {
            file.sync_all()?;
        }
        drop(file);
        fs::rename(&staging, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result
}

// Only explicit installation requests a disk sync. Both paths publish atomically.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn save<const DURABLE: bool>(state: &Cache) -> io::Result<()> {
    if let Some((cache, path)) = state {
        let data = cache
            .get_data()
            .ok_or_else(|| io::Error::other("the driver returned no pipeline cache data"))?;
        publish::<DURABLE>(path, &data)?;
    }
    Ok(())
}

#[cfg(all(test, unix, not(target_arch = "wasm32")))]
#[test]
fn cache_file_safety() {
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};
    let dir = std::env::temp_dir().join(format!("ctb-cache-test-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let path = dir.join("cache");
    let link = dir.join("link");
    publish::<true>(&path, b"original").unwrap();
    assert_eq!(read(&path).unwrap(), b"original");
    symlink(&path, &link).unwrap();
    assert!(read(&link).is_err());
    publish::<false>(&link, b"replacement").unwrap();
    assert_eq!(read(&path).unwrap(), b"original");
    assert_eq!(read(&link).unwrap(), b"replacement");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o622)).unwrap();
    assert!(read(&path).is_err());
    fs::remove_dir_all(dir).unwrap();
}
