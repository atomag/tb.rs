//! Deterministic Slang-to-WGSL generation and validation for first-party shaders.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::AddressSpace;
use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MANIFEST_PATH: &str = "crates/tb/shaders/native_f32/manifest.txt";
const SLANG_SOURCE_DIR: &str = "crates/tb/shaders/native_f32/slang";
const GENERATED_WGSL_DIR: &str = "crates/tb/shaders/native_f32/generated/wgsl";
const PINNED_SLANG_VERSION_PREFIX: &str = "2026.13";
const PORTABLE_STORAGE_BUFFER_LIMIT: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct KernelSpec {
    canonical_source: String,
    entry_point: String,
    generated_wgsl: String,
    workgroup_size: [u32; 3],
}

fn main() {
    if let Err(error) = run() {
        eprintln!("xtask: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [domain, command] if domain == "shaders" && command == "generate" => {
            generate_or_check(false)
        }
        [domain, command] if domain == "shaders" && command == "check" => generate_or_check(true),
        [domain, command] if domain == "shaders" && command == "validate" => validate_checked_in(),
        _ => Err("usage: cargo xtask shaders <generate|check|validate>\n\
             set SLANGC=/path/to/slangc for generate or check"
            .into()),
    }
}

fn workspace_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "xtask must live under workspace/tools".into())
}

fn read_manifest(root: &Path) -> Result<Vec<KernelSpec>, String> {
    let path = root.join(MANIFEST_PATH);
    let text =
        fs::read_to_string(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut entries = Vec::new();
    let mut source_entry_ids = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() != 6 {
            return Err(format!(
                "{}:{} requires six fields, found {}",
                path.display(),
                index + 1,
                fields.len()
            ));
        }
        let parse_size = |field: &str, axis: &str| -> Result<u32, String> {
            let value = field.parse::<u32>().map_err(|error| {
                format!(
                    "{}:{} invalid {axis} workgroup size: {error}",
                    path.display(),
                    index + 1
                )
            })?;
            if value == 0 {
                return Err(format!(
                    "{}:{} {axis} workgroup size is zero",
                    path.display(),
                    index + 1
                ));
            }
            Ok(value)
        };
        let spec = KernelSpec {
            canonical_source: fields[0].to_owned(),
            entry_point: fields[1].to_owned(),
            generated_wgsl: fields[2].to_owned(),
            workgroup_size: [
                parse_size(fields[3], "x")?,
                parse_size(fields[4], "y")?,
                parse_size(fields[5], "z")?,
            ],
        };
        if Path::new(&spec.canonical_source)
            .extension()
            .and_then(|value| value.to_str())
            != Some("slang")
        {
            return Err(format!(
                "canonical shader is not Slang: {}",
                spec.canonical_source
            ));
        }
        if Path::new(&spec.generated_wgsl)
            .extension()
            .and_then(|value| value.to_str())
            != Some("wgsl")
        {
            return Err(format!(
                "generated shader is not WGSL: {}",
                spec.generated_wgsl
            ));
        }
        if !source_entry_ids.insert((spec.canonical_source.clone(), spec.entry_point.clone())) {
            return Err(format!(
                "duplicate canonical shader entry: {}::{}",
                spec.canonical_source, spec.entry_point
            ));
        }
        if !outputs.insert(spec.generated_wgsl.clone()) {
            return Err(format!(
                "duplicate generated WGSL path: {}",
                spec.generated_wgsl
            ));
        }
        entries.push(spec);
    }
    if entries.len() != 31 {
        return Err(format!(
            "expected 31 native-f32 kernels, found {}",
            entries.len()
        ));
    }
    Ok(entries)
}

fn slang_compiler() -> OsString {
    env::var_os("SLANGC").unwrap_or_else(|| OsString::from("slangc"))
}

fn verify_slang_version(compiler: &OsString) -> Result<String, String> {
    let output = Command::new(compiler)
        .arg("-version")
        .output()
        .map_err(|error| format!("execute {:?} -version: {error}", compiler))?;
    if !output.status.success() {
        return Err(format!(
            "{:?} -version failed: {}",
            compiler,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let version = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let version = version.trim().to_owned();
    if !version.contains(PINNED_SLANG_VERSION_PREFIX) {
        return Err(format!(
            "Slang version {version:?} does not match pinned prefix {PINNED_SLANG_VERSION_PREFIX:?}"
        ));
    }
    Ok(version)
}

fn generate_or_check(check_only: bool) -> Result<(), String> {
    let root = workspace_root()?;
    let specs = read_manifest(&root)?;
    let compiler = slang_compiler();
    let version = verify_slang_version(&compiler)?;
    let temp = root
        .join("target")
        .join(format!("slang-wgsl-{}", std::process::id()));
    if temp.exists() {
        fs::remove_dir_all(&temp).map_err(|error| format!("remove {}: {error}", temp.display()))?;
    }
    fs::create_dir_all(&temp).map_err(|error| format!("create {}: {error}", temp.display()))?;

    let generated = compile_all(&root, &temp, &compiler, &specs);
    let cleanup =
        fs::remove_dir_all(&temp).map_err(|error| format!("remove {}: {error}", temp.display()));
    let generated = generated?;
    cleanup?;

    let output_dir = root.join(GENERATED_WGSL_DIR);
    if check_only {
        let mut stale = Vec::new();
        for (spec, source) in specs.iter().zip(&generated) {
            let path = output_dir.join(&spec.generated_wgsl);
            match fs::read_to_string(&path) {
                Ok(existing) if existing == *source => {}
                Ok(_) => stale.push(format!("{} differs", path.display())),
                Err(error) => stale.push(format!("{}: {error}", path.display())),
            }
        }
        let expected = specs
            .iter()
            .map(|spec| spec.generated_wgsl.as_str())
            .collect::<BTreeSet<_>>();
        if output_dir.exists() {
            for entry in fs::read_dir(&output_dir)
                .map_err(|error| format!("read {}: {error}", output_dir.display()))?
            {
                let path = entry
                    .map_err(|error| format!("read generated WGSL entry: {error}"))?
                    .path();
                if path.extension().and_then(|value| value.to_str()) == Some("wgsl") {
                    let name = path
                        .file_name()
                        .and_then(|value| value.to_str())
                        .unwrap_or("");
                    if !expected.contains(name) {
                        stale.push(format!("{} is unlisted", path.display()));
                    }
                }
            }
        }
        if !stale.is_empty() {
            return Err(format!(
                "generated WGSL is stale; run `cargo xtask shaders generate`:\n{}",
                stale.join("\n")
            ));
        }
        println!(
            "Slang {version}: all {} generated WGSL files are current",
            specs.len()
        );
    } else {
        fs::create_dir_all(&output_dir)
            .map_err(|error| format!("create {}: {error}", output_dir.display()))?;
        let expected = specs
            .iter()
            .map(|spec| spec.generated_wgsl.as_str())
            .collect::<BTreeSet<_>>();
        for entry in fs::read_dir(&output_dir)
            .map_err(|error| format!("read {}: {error}", output_dir.display()))?
        {
            let path = entry
                .map_err(|error| format!("read generated WGSL entry: {error}"))?
                .path();
            if path.extension().and_then(|value| value.to_str()) == Some("wgsl") {
                let name = path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("");
                if !expected.contains(name) {
                    fs::remove_file(&path)
                        .map_err(|error| format!("remove stale {}: {error}", path.display()))?;
                }
            }
        }
        let mut changed = 0usize;
        for (spec, source) in specs.iter().zip(&generated) {
            let path = output_dir.join(&spec.generated_wgsl);
            let unchanged = fs::read_to_string(&path).is_ok_and(|existing| existing == *source);
            if !unchanged {
                fs::write(&path, source)
                    .map_err(|error| format!("write {}: {error}", path.display()))?;
                changed += 1;
            }
        }
        println!(
            "Slang {version}: generated {} WGSL files ({changed} changed)",
            specs.len()
        );
    }
    Ok(())
}

fn compile_all(
    root: &Path,
    temp: &Path,
    compiler: &OsString,
    specs: &[KernelSpec],
) -> Result<Vec<String>, String> {
    let source_dir = root.join(SLANG_SOURCE_DIR);
    let mut generated = Vec::with_capacity(specs.len());
    for spec in specs {
        let source_path = source_dir.join(&spec.canonical_source);
        let output_path = temp.join(&spec.generated_wgsl);
        if !source_path.is_file() {
            return Err(format!(
                "missing canonical Slang source {}",
                source_path.display()
            ));
        }
        let output = Command::new(compiler)
            .arg(&source_path)
            .args(["-target", "wgsl", "-entry"])
            .arg(&spec.entry_point)
            .args(["-stage", "compute", "-o"])
            .arg(&output_path)
            .output()
            .map_err(|error| {
                format!(
                    "compile {}::{}: {error}",
                    spec.canonical_source, spec.entry_point
                )
            })?;
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        if !output.status.success() || !diagnostics.trim().is_empty() {
            return Err(format!(
                "Slang compilation failed or emitted diagnostics for {}::{} (status {}):\n{}",
                spec.canonical_source,
                spec.entry_point,
                output.status,
                diagnostics.trim()
            ));
        }
        let body = fs::read_to_string(&output_path)
            .map_err(|error| format!("read {}: {error}", output_path.display()))?;
        let normalized = format!(
            "// Generated from Slang source `{}`, entry `{}`.\n\
             // Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.\n\n{}\n",
            spec.canonical_source,
            spec.entry_point,
            body.replace("\r\n", "\n").trim_end()
        );
        validate_module(spec, &normalized)?;
        generated.push(normalized);
    }
    Ok(generated)
}

fn validate_checked_in() -> Result<(), String> {
    let root = workspace_root()?;
    let specs = read_manifest(&root)?;
    let output_dir = root.join(GENERATED_WGSL_DIR);
    for spec in &specs {
        let path = output_dir.join(&spec.generated_wgsl);
        let source = fs::read_to_string(&path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        validate_module(spec, &source)?;
    }
    println!(
        "validated {} checked-in Slang-generated WGSL modules",
        specs.len()
    );
    Ok(())
}

fn validate_module(spec: &KernelSpec, source: &str) -> Result<(), String> {
    let source_lower = source.to_ascii_lowercase();
    for forbidden in ["double", "float64", "f64", "enable f16", "spir-v"] {
        if source_lower.contains(forbidden) {
            return Err(format!(
                "{} contains forbidden shader token {forbidden}",
                spec.generated_wgsl
            ));
        }
    }
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| format!("parse {}: {error}", spec.generated_wgsl))?;
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .map_err(|error| format!("validate {}: {error}", spec.generated_wgsl))?;
    if module.entry_points.len() != 1 || module.entry_points[0].name != spec.entry_point {
        let names = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>();
        return Err(format!(
            "{} declares entries {names:?}, expected only {:?}",
            spec.generated_wgsl, spec.entry_point
        ));
    }
    let workgroup = module.entry_points[0].workgroup_size;
    if workgroup != spec.workgroup_size {
        return Err(format!(
            "{} workgroup {workgroup:?} differs from manifest {:?}",
            spec.generated_wgsl, spec.workgroup_size
        ));
    }
    let storage_buffers = module
        .global_variables
        .iter()
        .filter(|(_, variable)| matches!(variable.space, AddressSpace::Storage { .. }))
        .count();
    if storage_buffers > PORTABLE_STORAGE_BUFFER_LIMIT {
        return Err(format!(
            "{} uses {storage_buffers} storage buffers, portable limit is {PORTABLE_STORAGE_BUFFER_LIMIT}",
            spec.generated_wgsl
        ));
    }
    Ok(())
}
