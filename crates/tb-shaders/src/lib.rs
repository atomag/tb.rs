//! Independently compiled shader catalog, with no device or theory dependencies.
//!
//! This catalog validates and registers the shaders from `tb/shaders` and
//! the D4 modules from `dispersion/src/d4/shaders`.

/// One compute entry and its canonical source identity.
#[derive(Debug, Clone, Copy)]
pub struct WgslKernelSource {
    /// Name used by the runtime module cache.
    pub source_name: &'static str,
    /// Canonical authored source name.
    pub canonical_source_name: &'static str,
    /// Compute entry point name.
    pub entry_point: &'static str,
    /// Expanded WGSL for direct-source builds.
    #[cfg(not(feature = "precompiled-shaders"))]
    pub source: &'static str,
    /// Entry-specific SPIR-V for embedded source-free builds.
    #[cfg(all(feature = "precompiled-shaders", not(feature = "external-shader-pack")))]
    pub spirv: &'static [u8],
    /// Entry index in the external `tb-shaders.spvpack` file.
    #[cfg(feature = "external-shader-pack")]
    pub spirv_index: usize,
    /// Validated workgroup dimensions.
    pub workgroup_size: [u32; 3],
}

impl WgslKernelSource {
    /// Resolve precompiled SPIR-V bytes (embedded or from `ATOMLI_TB_SHADER_DIR/tb-shaders.spvpack`).
    #[cfg(feature = "precompiled-shaders")]
    pub fn spirv_bytes(&self) -> Result<&'static [u8], String> {
        #[cfg(not(feature = "external-shader-pack"))]
        {
            Ok(self.spirv)
        }
        #[cfg(feature = "external-shader-pack")]
        {
            external_pack_entry(self.spirv_index)
        }
    }
}

#[cfg(feature = "external-shader-pack")]
fn external_pack_entry(index: usize) -> Result<&'static [u8], String> {
    use std::sync::OnceLock;
    struct ParsedPack {
        data: &'static [u8],
        ranges: Vec<(usize, usize)>,
    }
    static PACK: OnceLock<Result<ParsedPack, String>> = OnceLock::new();
    let parsed = PACK.get_or_init(|| {
        let dir = std::env::var_os("ATOMLI_TB_SHADER_DIR")
            .or_else(|| std::env::var_os("TB_SHADER_PACK_DIR"))
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                "TB GPU shader pack not configured; install `atomli-tb-gpu-vulkan` or `atomli-tb-gpu-metal` (or `pip install 'atomli-tb[vulkan]'` / `'atomli-tb[metal]'`), or set ATOMLI_TB_SHADER_DIR".to_owned()
            })?;
        let path = dir.join("tb-shaders.spvpack");
        let bytes = std::fs::read(&path).map_err(|err| {
            format!(
                "Failed to read TB GPU shader pack '{}': {err}. Install `atomli-tb-gpu-vulkan` or `atomli-tb-gpu-metal`.",
                path.display()
            )
        })?;
        let delim = bytes
            .windows(2)
            .position(|w| w == b"\n\n")
            .ok_or_else(|| format!("Malformed TB shader pack header in '{}'", path.display()))?;
        let data_offset = delim + 2;
        let header = std::str::from_utf8(&bytes[..delim])
            .map_err(|err| format!("Non-UTF-8 TB shader pack header: {err}"))?;
        let mut lines = header.lines();
        if lines.next() != Some("TBSPVPK1") {
            return Err(format!("Invalid TB shader pack magic in '{}'", path.display()));
        }
        let count: usize = lines
            .next()
            .and_then(|l| l.strip_prefix("count="))
            .ok_or_else(|| "Missing count in TB shader pack".to_owned())?
            .parse()
            .map_err(|err| format!("Invalid count in TB shader pack: {err}"))?;
        let mut ranges = Vec::with_capacity(count);
        for line in lines {
            let mut parts = line.split('\t');
            let rel: usize = parts
                .next()
                .ok_or_else(|| "Missing offset in TB shader pack".to_owned())?
                .parse()
                .map_err(|err| format!("Invalid offset in TB shader pack: {err}"))?;
            let len: usize = parts
                .next()
                .ok_or_else(|| "Missing length in TB shader pack".to_owned())?
                .parse()
                .map_err(|err| format!("Invalid length in TB shader pack: {err}"))?;
            let start = data_offset + rel;
            let end = start + len;
            if end > bytes.len() {
                return Err("Truncated TB shader pack payload".to_owned());
            }
            ranges.push((start, end));
        }
        if ranges.len() != count {
            return Err(format!(
                "TB shader pack entry count mismatch: declared {count}, found {}",
                ranges.len()
            ));
        }
        let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        Ok(ParsedPack { data: leaked, ranges })
    });
    let pack = parsed.as_ref().map_err(Clone::clone)?;
    let &(start, end) = pack
        .ranges
        .get(index)
        .ok_or_else(|| format!("TB shader pack missing kernel index {index}"))?;
    Ok(&pack.data[start..end])
}

include!(concat!(env!("OUT_DIR"), "/shader_catalog.rs"));

/// Iterate over the validated build-mode-specific kernel inventory.
pub fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    KERNELS.iter().copied()
}

#[test]
fn gxtb_slang_manifest_matches_runtime_catalog() {
    // A Slang module can provide several pipelines with different workgroup sizes.
    let manifest = include_str!("../../tb/shaders/native_f32/gxtb.txt");
    for line in manifest
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
    {
        let fields: Vec<_> = line.split_whitespace().collect();
        let [source, entry, output, x, y, z] = fields[..] else {
            panic!("invalid g-xTB manifest row: {line}");
        };
        let kernel = wgsl_kernels()
            .find(|kernel| kernel.entry_point == entry)
            .unwrap_or_else(|| panic!("missing g-xTB entry: {entry}"));
        assert_eq!(kernel.canonical_source_name, source, "{entry}");
        assert_eq!(kernel.source_name, output, "{entry}");
        assert_eq!(
            kernel.workgroup_size,
            [x, y, z].map(|n| n.parse::<u32>().unwrap()),
            "{entry}"
        );
    }
}
