//! Independently compiled shader catalog, with no device or theory dependencies.
//!
//! This catalog validates and registers the shaders from `tb/shaders` and
//! the D4 modules from `dispersion/src/d4/shaders`.

#[cfg(any(feature = "external-shader-pack", all(test, feature = "precompiled-shaders")))]
#[path = "../spirv_flow.rs"]
mod spirv_flow;
#[cfg(test)]
#[path = "../spirv_compat.rs"]
mod spirv_compat;

/// Input to the shared shader module API.
#[derive(Debug, Clone, Copy)]
pub enum ShaderSource {
    Wgsl(&'static str),
    SpirV(&'static [u8]),
}

/// One compute entry and its canonical source identity.
#[derive(Debug, Clone, Copy)]
pub struct WgslKernelSource {
    /// Stable WGSL filename used by pipeline labels and telemetry.
    pub source_name: &'static str,
    /// Canonical authored source name.
    pub canonical_source_name: &'static str,
    /// Compute entry point name.
    pub entry_point: &'static str,
    /// Entries that share one compiled module have the same index.
    pub module_index: usize,
    /// Native Slang output or expanded WGSL.
    #[cfg(not(feature = "precompiled-shaders"))]
    pub source: ShaderSource,
    /// Entry-specific SPIR-V for embedded source-free builds.
    #[cfg(all(feature = "precompiled-shaders", not(feature = "external-shader-pack")))]
    pub spirv: &'static [u8],
    /// Pipeline slot in this build. The external pack uses the same order.
    pub kernel_index: usize,
    /// Validated workgroup dimensions.
    pub workgroup_size: [u32; 3],
    /// The kernel initializes each shared value before its first read.
    pub initializes_workgroup_memory: bool,
}

impl WgslKernelSource {
    /// Resolve the module independently of Cargo feature unification.
    pub fn shader_source(self) -> Result<ShaderSource, String> {
        #[cfg(not(feature = "precompiled-shaders"))]
        {
            Ok(self.source)
        }
        #[cfg(feature = "precompiled-shaders")]
        {
            self.spirv_bytes().map(ShaderSource::SpirV)
        }
    }

    /// Resolve precompiled SPIR-V bytes (embedded or from `ATOMLI_TB_SHADER_DIR/tb-shaders.spvpack`).
    #[cfg(feature = "precompiled-shaders")]
    pub fn spirv_bytes(&self) -> Result<&'static [u8], String> {
        #[cfg(not(feature = "external-shader-pack"))]
        {
            Ok(self.spirv)
        }
        #[cfg(feature = "external-shader-pack")]
        {
            external_pack_entry(self.kernel_index)
        }
    }
}

static SHADER_DIR_OVERRIDE: std::sync::RwLock<Option<std::path::PathBuf>> =
    std::sync::RwLock::new(None);

/// Override the external TB shader pack directory (takes precedence over env vars).
pub fn set_shader_dir_override(path: std::path::PathBuf) {
    if let Ok(mut guard) = SHADER_DIR_OVERRIDE.write() {
        *guard = Some(path);
    }
}

#[cfg(feature = "external-shader-pack")]
fn external_shader_dir() -> Option<std::path::PathBuf> {
    if let Ok(guard) = SHADER_DIR_OVERRIDE.read() {
        if let Some(path) = guard.as_ref() {
            return Some(path.clone());
        }
    }
    std::env::var_os("ATOMLI_TB_SHADER_DIR")
        .or_else(|| std::env::var_os("TB_SHADER_PACK_DIR"))
        .map(std::path::PathBuf::from)
}

#[cfg(feature = "external-shader-pack")]
fn external_pack_entry(index: usize) -> Result<&'static [u8], String> {
    use std::sync::{Mutex, OnceLock};
    struct ParsedPack {
        data: Vec<u8>,
        ranges: Vec<(usize, usize)>,
    }
    static PACK: OnceLock<&'static ParsedPack> = OnceLock::new();
    static LOAD_LOCK: Mutex<()> = Mutex::new(());
    let pack = if let Some(pack) = PACK.get() {
        *pack
    } else {
        let _guard = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pack) = PACK.get() {
            *pack
        } else {
            let dir = external_shader_dir().ok_or_else(|| {
                "TB GPU shader pack not configured; run `python -m atomli.shaders download` or set ATOMLI_TB_SHADER_DIR".to_owned()
            })?;
            let path = dir.join("tb-shaders.spvpack");
            let bytes = std::fs::read(&path).map_err(|err| {
                format!(
                    "Failed to read TB GPU shader pack '{}': {err}. Install `atomli-tb-gpu-vulkan` or `atomli-tb-gpu-metal`.",
                    path.display()
                )
            })?;
            let ranges = pack_ranges(&bytes, KERNELS)
                .map_err(|error| format!("Invalid TB shader pack '{}': {error}", path.display()))?;
            let leaked: &'static ParsedPack = Box::leak(Box::new(ParsedPack { data: bytes, ranges }));
            let _ = PACK.set(leaked);
            leaked
        }
    };
    let &(start, end) = pack
        .ranges
        .get(index)
        .ok_or_else(|| format!("TB shader pack missing kernel index {index}"))?;
    Ok(&pack.data[start..end])
}

#[cfg(any(feature = "external-shader-pack", all(test, feature = "precompiled-shaders")))]
fn pack_ranges(bytes: &[u8], catalog: &[WgslKernelSource]) -> Result<Vec<(usize, usize)>, String> {
    let delim = bytes
        .windows(2)
        .position(|w| w == b"\n\n")
        .ok_or("missing header")?;
    let header = std::str::from_utf8(&bytes[..delim]).map_err(|_| "invalid header encoding")?;
    let mut lines = header.lines();
    if lines.next() != Some("TBSPVPK1") {
        return Err("invalid TBSPVPK1 magic".to_owned());
    }
    let count = lines
        .next()
        .and_then(|line| line.strip_prefix("count="))
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or("invalid count")?;
    if count != catalog.len() {
        return Err(format!("expected {} entries, found {count}", catalog.len()));
    }
    let mut ranges = Vec::with_capacity(count);
    for (index, kernel) in catalog.iter().enumerate() {
        let (offset, length) = lines
            .next()
            .and_then(|line| line.split_once('\t'))
            .ok_or_else(|| format!("missing range for slot {index}"))?;
        let offset = offset.parse::<usize>().map_err(|_| "invalid offset")?;
        let length = length.parse::<usize>().map_err(|_| "invalid length")?;
        let start = (delim + 2).checked_add(offset).ok_or("offset overflow")?;
        let end = start.checked_add(length).ok_or("length overflow")?;
        let module = bytes.get(start..end).ok_or("truncated SPIR-V")?;
        if !matches_compute_entry(module, kernel) {
            return Err(format!(
                "slot {index} requires {} with workgroup {:?}",
                kernel.entry_point, kernel.workgroup_size
            ));
        }
        spirv_flow::validate(module)
            .map_err(|error| format!("slot {index} ({}): {error}", kernel.entry_point))?;
        ranges.push((start, end));
    }
    if lines.next().is_some() {
        return Err("unexpected extra shader pack ranges".to_owned());
    }
    Ok(ranges)
}

// TBSPVPK1 stores offsets without names. Read the SPIR-V declarations before
// exposing any slot. The device validates the complete module when it loads the shader.
#[cfg(any(feature = "external-shader-pack", all(test, feature = "precompiled-shaders")))]
fn matches_compute_entry(bytes: &[u8], kernel: &WgslKernelSource) -> bool {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const GL_COMPUTE: u32 = 5;
    const LOCAL_SIZE: u32 = 17;
    if bytes.len() < 20
        || !bytes.len().is_multiple_of(4)
        || !bytes.starts_with(&0x0723_0203u32.to_le_bytes())
    {
        return false;
    }
    let mut data = &bytes[20..];
    let mut entry = None;
    let mut size = None;
    while !data.is_empty() {
        let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        let op = word(0) & 0xffff;
        let words = (word(0) >> 16) as usize;
        if words == 0 || words * 4 > data.len() {
            return false;
        }
        match op {
            OP_ENTRY_POINT => {
                if entry.is_some() || words < 4 || word(1) != GL_COMPUTE {
                    return false;
                }
                let name = &data[12..words * 4];
                let expected = kernel.entry_point.as_bytes();
                if !name.starts_with(expected) || name.get(expected.len()) != Some(&0) {
                    return false;
                }
                entry = Some(word(2));
            }
            OP_EXECUTION_MODE if words >= 3 && word(2) == LOCAL_SIZE => {
                if size.is_some() || words != 6 || entry != Some(word(1)) {
                    return false;
                }
                size = Some([word(3), word(4), word(5)]);
            }
            _ => {}
        }
        data = &data[words * 4..];
    }
    entry.is_some() && size == Some(kernel.workgroup_size)
}

include!(concat!(env!("ATOMLI_SHADER_DIR"), "/shader_catalog.rs"));

/// Number of pipeline slots for this build.
pub const KERNEL_COUNT: usize = KERNELS.len();

/// Resolve a name without changing the pack order.
pub fn kernel_by_name(name: &str) -> Option<WgslKernelSource> {
    let pos = ENTRY_ORDER
        .binary_search_by(|&slot| KERNELS[slot].entry_point.cmp(name))
        .ok()?;
    Some(KERNELS[ENTRY_ORDER[pos]])
}

#[test]
fn catalog_slots_preserve_first_match_and_module_sharing() {
    for (index, kernel) in KERNELS.iter().enumerate() {
        assert_eq!(kernel.kernel_index, index);
        assert!(kernel.module_index < MODULE_COUNT);
        let first = KERNELS.iter().position(|k| k.entry_point == kernel.entry_point);
        assert_eq!(kernel_by_name(kernel.entry_point).map(|k| k.kernel_index), first);
    }
    assert!(kernel_by_name("").is_none());
}

/// Iterate over the validated build-mode-specific kernel inventory.
pub fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    KERNELS.iter().copied()
}

#[cfg(feature = "precompiled-shaders")]
#[test]
fn pack_preserves_kernel_workgroup_initialization() {
    use std::collections::BTreeSet;

    // Naga's polyfill stores OpConstantNull directly into each workgroup
    // variable. The kernels write individual tile elements through pointers.
    fn has_workgroup_clear(bytes: &[u8]) -> bool {
        const OP_CONSTANT_NULL: u32 = 46;
        const OP_VARIABLE: u32 = 59;
        const OP_STORE: u32 = 62;
        const WORKGROUP: u32 = 4;
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let mut nulls = BTreeSet::new();
        let mut shared = BTreeSet::new();
        let mut rest = &words[5..];
        while !rest.is_empty() {
            let count = (rest[0] >> 16) as usize;
            assert!(count > 0);
            let (instruction, next) = rest.split_at(count);
            match instruction[0] & 0xffff {
                OP_CONSTANT_NULL => {
                    nulls.insert(instruction[2]);
                }
                OP_VARIABLE if instruction[3] == WORKGROUP => {
                    shared.insert(instruction[2]);
                }
                OP_STORE if shared.contains(&instruction[1]) && nulls.contains(&instruction[2]) => {
                    return true;
                }
                _ => {}
            }
            rest = next;
        }
        assert!(!shared.is_empty());
        false
    }

    let bytes = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/tb-shaders.spvpack"));
    let ranges = pack_ranges(bytes, KERNELS).unwrap();
    let mut expected = BTreeSet::from([
        "block_jacobi_rotation_main",
        "block_jacobi_right_main",
        "gxtb_kfock_sparse_right_main",
        "gxtb_kfock_sparse_transpose_right_main",
        "gxtb_kfock_sparse_source_main",
    ]);
    let mut control = false;
    for (kernel, (start, end)) in wgsl_kernels().zip(ranges) {
        assert_eq!(
            kernel.initializes_workgroup_memory,
            expected.remove(kernel.entry_point),
            "{}",
            kernel.entry_point
        );
        if kernel.initializes_workgroup_memory {
            assert!(!has_workgroup_clear(&bytes[start..end]), "{}", kernel.entry_point);
        } else if kernel.entry_point == "block_jacobi_norm_main" {
            control = has_workgroup_clear(&bytes[start..end]);
        }
    }
    assert!(expected.is_empty(), "missing optimized entries {expected:?}");
    assert!(control, "Jacobi norm must retain the default writer policy");
}

#[cfg(feature = "precompiled-shaders")]
#[test]
fn release_pack_rejects_previous_mulliken_binding_layout() {
    use std::fmt::Write as _;

    let bytes = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/tb-shaders.spvpack"));
    let ranges = pack_ranges(bytes, KERNELS).unwrap();
    let slot = KERNELS
        .iter()
        .position(|kernel| kernel.entry_point == "gxtb_resident_mulliken_indexed_main")
        .unwrap();
    let (start, end) = ranges[slot];
    let mut module = bytes[start..end].to_vec();

    // Remove the two words for "indexed_" from OpEntryPoint. Keep the
    // interface IDs, execution mode and all other instructions intact.
    let name = KERNELS[slot].entry_point.as_bytes();
    let pos = module.windows(name.len()).position(|s| s == name).unwrap();
    let op = u32::from_le_bytes(module[pos - 12..pos - 8].try_into().unwrap());
    assert_eq!(op & 0xffff, 15);
    module[pos - 12..pos - 8].copy_from_slice(&(op - (2 << 16)).to_le_bytes());
    let suffix = pos + b"gxtb_resident_mulliken_".len();
    drop(module.drain(suffix..suffix + b"indexed_".len()));

    let mut modules: Vec<_> = ranges.iter().map(|&(a, b)| &bytes[a..b]).collect();
    modules[slot] = &module;
    let mut header = format!("TBSPVPK1\ncount={}\n", modules.len());
    let mut offset = 0;
    for payload in &modules {
        writeln!(header, "{offset}\t{}", payload.len()).unwrap();
        offset += payload.len();
    }
    header.push('\n');
    let mut stale = header.into_bytes();
    stale.reserve(offset);
    for payload in modules {
        stale.extend_from_slice(payload);
    }

    let mut previous = KERNELS.to_vec();
    previous[slot].entry_point = "gxtb_resident_mulliken_main";
    pack_ranges(&stale, &previous).unwrap();
    let error = pack_ranges(&stale, KERNELS).unwrap_err();
    assert!(error.contains(&format!("slot {slot} requires {}", KERNELS[slot].entry_point)));
}

#[cfg(feature = "precompiled-shaders")]
#[test]
fn release_pack_requires_catalog_order_and_workgroups() {
    let bytes = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/tb-shaders.spvpack"));
    assert_eq!(pack_ranges(bytes, KERNELS).unwrap().len(), KERNELS.len());
    assert!(pack_ranges(b"TBSPVPK1\ncount=252\n\n", KERNELS)
        .unwrap_err()
        .contains("expected 253 entries, found 252"));
    assert!(pack_ranges(b"TBSPVPK1\ncount=258\n\n", KERNELS)
        .unwrap_err()
        .contains("expected 253 entries, found 258"));
    let mut catalog = KERNELS.to_vec();
    catalog.swap(0, 1);
    assert!(pack_ranges(bytes, &catalog).unwrap_err().contains("slot 0"));
    catalog.swap(0, 1);
    catalog[1].workgroup_size[0] += 1;
    assert!(pack_ranges(bytes, &catalog).unwrap_err().contains("slot 1"));
}

#[cfg(not(feature = "precompiled-shaders"))]
#[test]
fn direct_catalog_shares_native_modules_and_keeps_handwritten_wgsl() {
    let kernel = |name: &str| wgsl_kernels().find(|k| k.entry_point == name).unwrap();
    let geometry = kernel("pair_geometry_main");
    let charge = kernel("qvszp_effective_charge_main");
    assert_ne!(geometry.source_name, charge.source_name);
    assert_eq!(
        geometry.module_index == charge.module_index,
        cfg!(tb_native_shaders)
    );
    for k in wgsl_kernels() {
        let native = cfg!(tb_native_shaders) && k.canonical_source_name.ends_with(".slang");
        assert_eq!(
            matches!(k.shader_source().unwrap(), ShaderSource::SpirV(_)),
            native,
            "{}",
            k.entry_point
        );
    }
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

#[cfg(feature = "precompiled-shaders")]
#[test]
fn release_pack_has_no_workgroup_layout_decorations() {
    let bytes = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/tb-shaders.spvpack"));
    let ranges = pack_ranges(bytes, KERNELS).unwrap();
    for (kernel, (start, end)) in wgsl_kernels().zip(ranges) {
        spirv_compat::validate_workgroup_layouts(&bytes[start..end]).unwrap_or_else(|error| {
            panic!(
                "slot {} ({}::{}): {error}",
                kernel.kernel_index, kernel.source_name, kernel.entry_point
            )
        });
    }
}

#[cfg(not(feature = "precompiled-shaders"))]
#[test]
fn emitted_spirv_has_no_workgroup_layout_decorations() {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let mut checked_modules = std::collections::BTreeSet::new();
    for kernel in wgsl_kernels() {
        let (module, info) = match kernel.shader_source().unwrap() {
            ShaderSource::SpirV(bytes) => {
                if checked_modules.insert(kernel.module_index) {
                    spirv_compat::validate_workgroup_layouts(bytes).unwrap_or_else(|error| {
                        panic!("native {}::{}: {error}", kernel.source_name, kernel.entry_point)
                    });
                }
                let options = naga::front::spv::Options {
                    adjust_coordinate_space: false,
                    strict_capabilities: true,
                    block_ctx_dump_prefix: None,
                };
                let module = naga::front::spv::parse_u8_slice(bytes, &options).unwrap();
                let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                    .validate(&module)
                    .unwrap();
                (module, info)
            }
            ShaderSource::Wgsl(source) => {
                let module = naga::front::wgsl::parse_str(source).unwrap();
                let info = Validator::new(ValidationFlags::all(), Capabilities::all())
                    .validate(&module)
                    .unwrap();
                (module, info)
            }
        };
        let pipeline = naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: kernel.entry_point.to_owned(),
        };
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options::default(),
            Some(&pipeline),
        )
        .unwrap();
        let compat = spirv_compat::vulkan_module(&words).unwrap();
        let bytes: Vec<u8> = compat.into_iter().flat_map(u32::to_le_bytes).collect();
        spirv_compat::validate_workgroup_layouts(&bytes).unwrap_or_else(|error| {
            panic!("emitted {}::{}: {error}", kernel.source_name, kernel.entry_point)
        });
    }
}

#[test]
fn vulkan_module_strips_workgroup_only_layout_decorations() {
    // Minimal module with a Workgroup array carrying ArrayStride (must be stripped)
    // and a StorageBuffer array carrying ArrayStride (must be preserved).
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0300, 0, 16, 0,
        0x0002_0011, 1,             // OpCapability Shader
        0x0003_000e, 0, 1,          // OpMemoryModel Logical GLSL450
        0x0004_0047, 5, 6, 4,       // OpDecorate %5 ArrayStride 4 (workgroup-only)
        0x0004_0047, 10, 6, 4,      // OpDecorate %10 ArrayStride 4 (storage-only)
        0x0003_0047, 11, 2,         // OpDecorate %11 Block
        0x0005_0048, 11, 0, 35, 0,  // OpMemberDecorate %11 0 Offset 0
        0x0004_0015, 1, 32, 0,      // %1 = OpTypeInt 32 0
        0x0004_002b, 1, 2, 4,       // %2 = OpConstant %1 4
        0x0004_001c, 5, 1, 2,       // %5 = OpTypeArray %1 %2
        0x0004_0020, 6, 4, 5,       // %6 = OpTypePointer Workgroup %5
        0x0004_003b, 6, 7, 4,       // %7 = OpVariable %6 Workgroup
        0x0003_001d, 10, 1,         // %10 = OpTypeRuntimeArray %1
        0x0003_001e, 11, 10,        // %11 = OpTypeStruct %10
        0x0004_0020, 12, 12, 11,    // %12 = OpTypePointer StorageBuffer %11
        0x0004_003b, 12, 13, 12,    // %13 = OpVariable %12 StorageBuffer
    ];
    let raw_bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    assert!(spirv_compat::validate_workgroup_layouts(&raw_bytes).is_err());

    let stripped = spirv_compat::vulkan_module(words).unwrap();
    let stripped_bytes: Vec<u8> = stripped.iter().copied().flat_map(u32::to_le_bytes).collect();
    spirv_compat::validate_workgroup_layouts(&stripped_bytes).unwrap();
    assert!(stripped.windows(4).any(|w| w == [0x0004_0047, 10, 6, 4]));
    assert!(stripped.windows(5).any(|w| w == [0x0005_0048, 11, 0, 35, 0]));
    assert!(!stripped.windows(4).any(|w| w == [0x0004_0047, 5, 6, 4]));
}
