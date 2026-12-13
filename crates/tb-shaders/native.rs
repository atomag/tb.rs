//! Shared build support for tb-shaders and dispersion.

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "loop_exits.rs"]
mod loop_exits;

/// An immutable release shares the complete native pack and its Rust catalog.
/// Only the producer needs Slang. Cargo owns ordinary and browser builds.
pub fn build_pack(name: &str, generate: impl FnOnce(&Path)) {
    println!("cargo:rerun-if-env-changed=TB_SHADER_TARGET");
    println!("cargo:rustc-check-cfg=cfg(tb_native_shaders)");
    let native_pack = cfg!(feature = "external-shader-pack") && env::var_os("TB_SHADER_TARGET").is_none();
    if native_target() {
        println!("cargo:rustc-cfg=tb_native_shaders");
    }
    let out = atomli_shader_build::prepare(name, native_pack, |dir| {
        generate(dir);
        Ok(())
    }).expect("prepare shader outputs");
    if cfg!(feature = "precompiled-shaders") {
        let key = format!("{}_SHADER_PACK_EXPORT_DIR", name.to_ascii_uppercase());
        atomli_shader_build::export(&out, &key, &[&format!("{name}-shaders.spvpack")])
            .expect("export shader pack");
    }
}

fn native_target() -> bool {
    match env::var("TB_SHADER_TARGET") {
        Ok(target) if target == "wgsl" => false,
        Err(env::VarError::NotPresent) => !env::var("CARGO_CFG_TARGET_ARCH").unwrap().starts_with("wasm"),
        _ => panic!("Use TB_SHADER_TARGET=wgsl or unset TB_SHADER_TARGET"),
    }
}

pub struct Compiler {
    executable: OsString,
    out: PathBuf,
}

impl Compiler {
    pub fn from_env() -> Option<Self> {
        if !native_target() {
            return None;
        }
        println!("cargo:rerun-if-env-changed=SLANGC");
        let executable = env::var_os("SLANGC").unwrap_or_else(|| "slangc".into());
        let output = Command::new(&executable)
            .arg("-version")
            .output()
            .unwrap_or_else(|error| {
                panic!("Cannot run {executable:?}: {error}. Set SLANGC to Slang 2026.13 or use TB_SHADER_TARGET=wgsl")
            });
        let version = format!(
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let pinned = version.split_whitespace().any(|word| {
            let word = word.trim_start_matches('v');
            word == "2026.13" || word.starts_with("2026.13.") || word.starts_with("2026.13-")
        });
        assert!(output.status.success() && pinned, "Expected Slang 2026.13, got {version:?}");
        Some(Self {
            executable,
            out: PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory")),
        })
    }

    pub fn compile(&self, path: &Path, entries: &[(&str, [u32; 3])]) -> (Vec<u8>, naga::Module, naga::valid::ModuleInfo) {
        let name = path.display();
        let source = fs::read_to_string(path).unwrap_or_else(|error| panic!("read {name}: {error}"));
        let output = self.out.join("slang-output.spv");
        // Slang uses scalar OpSelect conditions with vector results. SPIR-V 1.4
        // permits this and retains LocalSize for the Naga reader.
        // At -O2 density_main shares the loaded orbital count across loops.
        // Naga cannot spill the uniform pointer that Slang otherwise shares.
        let result = Command::new(&self.executable)
            .arg(path)
            .args([
                "-target", "spirv", "-profile", "spirv_1_4", "-emit-spirv-directly",
                "-fvk-use-entrypoint-name", "-O2", "-fp-mode", "precise", "-o",
            ])
            .arg(&output)
            .output()
            .unwrap_or_else(|error| panic!("compile {name}: {error}"));
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            result.status.success() && diagnostics.trim().is_empty(),
            "Slang diagnostics for {name} ({}): {diagnostics}", result.status
        );
        let mut bytes = fs::read(&output).unwrap_or_else(|error| panic!("SPIR-V for {name}: {error}"));
        fs::remove_file(&output).expect("remove temporary Slang output");
        if source.contains("NUM_WORKGROUPS") {
            map_workgroup_count(path, &mut bytes);
        }
        loop_exits::normalize(path, &mut bytes);
        // Match the shared runtime parser on both native backends.
        let options = naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        };
        let module = naga::front::spv::parse_u8_slice(&bytes, &options)
            .unwrap_or_else(|error| panic!("parse SPIR-V for {name}: {error:?}"));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("validate SPIR-V for {name}: {error:?}"));
        let mut expected = entries.iter().copied().collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(expected.len(), entries.len(), "duplicate manifest entry for {name}");
        for (index, entry) in module.entry_points.iter().enumerate() {
            let id = entry.name.as_str();
            assert_eq!(entry.stage, naga::ShaderStage::Compute, "{name}::{id}");
            assert_eq!(expected.remove(id), Some(entry.workgroup_size), "{name}::{id}");
            let has_grid = entry.function.arguments.iter().any(|arg| {
                arg.binding == Some(naga::Binding::BuiltIn(naga::BuiltIn::NumWorkGroups))
            });
            let needs_grid = source.split_once(&format!("void {id}("))
                .and_then(|(_, tail)| tail.split_once(')'))
                .is_some_and(|(args, _)| args.contains("NUM_WORKGROUPS"));
            assert_eq!(has_grid, needs_grid, "{name}::{id} workgroup count input");
            // Naga checks binding collisions and access. Count only active buffers.
            let usage = info.get_entry_point(index);
            let mut storage = 0;
            for (handle, variable) in module.global_variables.iter() {
                if usage[handle].is_empty() {
                    continue;
                }
                if let Some(binding) = &variable.binding {
                    assert_eq!(binding.group, 0, "{name}::{id} unexpected bind group");
                    match variable.space {
                        naga::AddressSpace::Uniform => {}
                        naga::AddressSpace::Storage { .. } => storage += 1,
                        _ => panic!("{name}::{id} requires buffer bindings"),
                    }
                }
            }
            // Only the resident g-xTB modules request higher adapter limits.
            if !path.parent().is_some_and(|dir| dir.ends_with("gxtb")) {
                assert!(storage <= 8, "{name}::{id} uses {storage} storage buffers");
            }
        }
        assert!(expected.is_empty(), "{name} missing entries {expected:?}");
        (bytes, module, info)
    }
}

// Slang 2026.13 emits the custom NUM_WORKGROUPS semantic at location zero.
// Both decorations have four words. Change only OpDecorate on input variables.
// The per-entry validation above also checks modules with mixed signatures.
fn map_workgroup_count(path: &Path, bytes: &mut [u8]) {
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const INPUT: u32 = 1;
    const LOCATION: u32 = 30;
    const BUILT_IN: u32 = 11;
    const NUM_WORKGROUPS: u32 = 24;
    let word = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let mut inputs = BTreeSet::new();
    let mut locations = Vec::new();
    let mut offset = 5 * 4;
    while offset < bytes.len() {
        let instruction = word(offset);
        let size = (instruction >> 16) as usize * 4;
        assert!(size != 0 && size <= bytes.len() - offset, "invalid SPIR-V in {}", path.display());
        match instruction & 0xffff {
            OP_VARIABLE if size >= 16 && word(offset + 12) == INPUT => {
                inputs.insert(word(offset + 8));
            }
            OP_DECORATE if size == 16 && word(offset + 8) == LOCATION && word(offset + 12) == 0 => {
                locations.push((word(offset + 4), offset));
            }
            _ => {}
        }
        offset += size;
    }
    for (id, offset) in locations {
        assert!(inputs.contains(&id), "unexpected location in {}", path.display());
        bytes[offset + 8..offset + 12].copy_from_slice(&BUILT_IN.to_le_bytes());
        bytes[offset + 12..offset + 16].copy_from_slice(&NUM_WORKGROUPS.to_le_bytes());
    }
}
