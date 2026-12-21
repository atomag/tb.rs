//! Deterministic Slang-to-WGSL generation and validation for first-party shaders.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::AddressSpace;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MANIFEST_PATH: &str = "crates/tb/shaders/native_f32/manifest.txt";
const SLANG_SOURCE_DIR: &str = "crates/tb/shaders/native_f32/slang";
const GENERATED_WGSL_DIR: &str = "crates/tb/shaders/native_f32/generated/wgsl";
const GXTB_DIR: &str = "crates/tb/shaders/native_f32/wgsl";
const GXTB_MANIFEST: &str = "crates/tb/shaders/native_f32/gxtb.txt";
const DISPERSION_DIR: &str = "crates/dispersion/src";
const DISPERSION_MANIFEST: &str = "crates/dispersion/shaders.txt";
const PINNED_SLANG_VERSION_PREFIX: &str = "2026.13";
const PORTABLE_STORAGE_BUFFER_LIMIT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Catalog {
    SingleEntry,
    Gxtb,
    Dispersion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModuleSpec {
    canonical_source: String,
    generated_wgsl: String,
    entries: BTreeMap<String, [u32; 3]>,
    catalog: Catalog,
}

impl ModuleSpec {
    fn output(&self, root: &Path) -> PathBuf {
        root.join(match self.catalog {
            Catalog::SingleEntry => GENERATED_WGSL_DIR,
            Catalog::Gxtb => GXTB_DIR,
            Catalog::Dispersion => DISPERSION_DIR,
        })
        .join(&self.generated_wgsl)
    }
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

fn read_manifest(root: &Path) -> Result<Vec<ModuleSpec>, String> {
    let mut modules = read_modules(&root.join(MANIFEST_PATH), Catalog::SingleEntry, 32)?;
    modules.extend(read_modules(&root.join(GXTB_MANIFEST), Catalog::Gxtb, 134)?);
    modules.extend(read_modules(
        &root.join(DISPERSION_MANIFEST),
        Catalog::Dispersion,
        58,
    )?);
    Ok(modules)
}

fn read_modules(path: &Path, catalog: Catalog, expected: usize) -> Result<Vec<ModuleSpec>, String> {
    let text =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut modules = BTreeMap::<String, ModuleSpec>::new();
    let mut source_entry_ids = BTreeSet::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let [source, entry, output, x, y, z] = fields[..] else {
            return Err(format!(
                "{}:{} requires six fields, found {}",
                path.display(),
                index + 1,
                fields.len()
            ));
        };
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
        let dims = [
            parse_size(x, "x")?,
            parse_size(y, "y")?,
            parse_size(z, "z")?,
        ];
        if !source.ends_with(".slang")
            || !output.ends_with(".wgsl")
            || (catalog != Catalog::SingleEntry
                && Path::new(source).with_extension("wgsl") != Path::new(output))
        {
            return Err(format!(
                "{}:{} invalid shader paths",
                path.display(),
                index + 1
            ));
        }
        if !source_entry_ids.insert((source, entry)) {
            return Err(format!(
                "duplicate canonical shader entry: {source}::{entry}"
            ));
        }
        let spec = modules
            .entry(output.to_owned())
            .or_insert_with(|| ModuleSpec {
                canonical_source: source.to_owned(),
                generated_wgsl: output.to_owned(),
                entries: BTreeMap::new(),
                catalog,
            });
        if spec.canonical_source != source
            || (catalog == Catalog::SingleEntry && !spec.entries.is_empty())
        {
            return Err(format!("conflicting generated WGSL path: {output}"));
        }
        spec.entries.insert(entry.to_owned(), dims);
    }
    if source_entry_ids.len() != expected {
        return Err(format!(
            "{}: expected {expected} entries, found {}",
            path.display(),
            source_entry_ids.len()
        ));
    }
    Ok(modules.into_values().collect())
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

    let expected: BTreeSet<_> = specs.iter().map(|spec| spec.output(&root)).collect();
    let mut stale = Vec::new();
    for dir in expected
        .iter()
        .filter_map(|path| path.parent())
        .collect::<BTreeSet<_>>()
    {
        if !dir.exists() {
            continue;
        }
        for entry in
            fs::read_dir(dir).map_err(|error| format!("read {}: {error}", dir.display()))?
        {
            let path = entry
                .map_err(|error| format!("read generated WGSL entry: {error}"))?
                .path();
            if path.extension().is_some_and(|ext| ext == "wgsl") && !expected.contains(&path) {
                // The g-xTB directory also contains hand-written infrastructure shaders.
                if dir == root.join(GXTB_DIR)
                    && !fs::read_to_string(&path)
                        .map_err(|error| format!("read {}: {error}", path.display()))?
                        .starts_with("// Generated from Slang source")
                {
                    continue;
                }
                // Only the dedicated TB output directory permits automatic removal.
                if !check_only && dir == root.join(GENERATED_WGSL_DIR) {
                    fs::remove_file(&path)
                        .map_err(|error| format!("remove stale {}: {error}", path.display()))?;
                } else {
                    stale.push(format!("{} is unlisted", path.display()));
                }
            }
        }
    }
    let mut changed = 0;
    for (spec, source) in specs.iter().zip(&generated) {
        let path = spec.output(&root);
        match fs::read_to_string(&path) {
            Ok(existing) if existing == *source => continue,
            Ok(_) if check_only => stale.push(format!("{} differs", path.display())),
            Err(error) if check_only => stale.push(format!("{}: {error}", path.display())),
            _ => {
                let dir = path.parent().unwrap();
                fs::create_dir_all(dir)
                    .map_err(|error| format!("create {}: {error}", dir.display()))?;
                fs::write(&path, source)
                    .map_err(|error| format!("write {}: {error}", path.display()))?;
                changed += 1;
            }
        }
    }
    if !stale.is_empty() {
        return Err(format!(
            "check the shader manifests and run `cargo xtask shaders generate`:\n{}",
            stale.join("\n")
        ));
    }
    if check_only {
        println!(
            "Slang {version}: all {} generated WGSL files are current",
            specs.len()
        );
    } else {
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
    specs: &[ModuleSpec],
) -> Result<Vec<String>, String> {
    let mut generated = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        let source_dir = match spec.catalog {
            Catalog::SingleEntry => root.join(SLANG_SOURCE_DIR),
            Catalog::Gxtb => root.join(SLANG_SOURCE_DIR).join("gxtb"),
            Catalog::Dispersion => root.join(DISPERSION_DIR),
        };
        let source_path = source_dir.join(&spec.canonical_source);
        let output_path = temp.join(format!("{index}.wgsl"));
        let mut command = Command::new(compiler);
        command.arg(&source_path).args(["-target", "wgsl"]);
        // Slang 2026.13 folds single-use terms into larger expressions by default.
        // Preserve the separate f32 terms in the Fock matrix and EEQ response.
        // Line directives would embed local paths in the generated source.
        if matches!(
            spec.canonical_source.as_str(),
            "d4/shaders/eeq2019.slang"
                | "gxtb_kfock_finalize_complete_main.slang"
                | "gxtb_scf_kfock_combine_main.slang"
                | "gxtb_scf_atom_potential_resident_main.slang"
                | "gxtb_scf_fock_main.slang"
        ) {
            command.args(["-g3", "-line-directive-mode", "none"]);
        }
        let mut label = format!("Slang source `{}`", spec.canonical_source);
        if spec.catalog == Catalog::SingleEntry {
            let entry = spec.entries.keys().next().unwrap();
            command.args(["-entry", entry, "-stage", "compute"]);
            label.push_str(&format!(", entry `{entry}`"));
        }
        let output = command
            .arg("-o")
            .arg(&output_path)
            .output()
            .map_err(|error| format!("compile {label}: {error}"))?;
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        if !output.status.success() || !diagnostics.trim().is_empty() {
            return Err(format!(
                "Slang compilation failed or emitted diagnostics for {label} (status {}):\n{}",
                output.status,
                diagnostics.trim()
            ));
        }
        let body = fs::read_to_string(&output_path)
            .map_err(|error| format!("read {}: {error}", output_path.display()))?;
        // Slang 2026.13 only exposes WorkgroupCount() for GLSL and SPIR-V.
        // Map the NUM_WORKGROUPS input to the WGSL builtin for 2D dispatch.
        let body = if spec.catalog != Catalog::SingleEntry {
            body.replace("@location(0) grid_", "@builtin(num_workgroups) grid_")
        } else {
            body
        };
        let normalized = format!(
            "// Generated from {label}.\n\
             // Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.\n\n{}\n",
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
    for spec in &specs {
        let path = spec.output(&root);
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

fn validate_module(spec: &ModuleSpec, source: &str) -> Result<(), String> {
    let source_lower = source.to_ascii_lowercase();
    for forbidden in ["double", "float64", "f64", "enable f16", "spir-v"] {
        if source_lower.contains(forbidden) {
            return Err(format!(
                "{} contains forbidden shader token {forbidden}",
                spec.generated_wgsl
            ));
        }
    }
    let module = naga::front::wgsl::parse_str(source).map_err(|error| {
        format!(
            "parse {}: {}",
            spec.generated_wgsl,
            error.emit_to_string(source)
        )
    })?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .map_err(|error| {
            format!(
                "validate {}: {}",
                spec.generated_wgsl,
                error.emit_to_string(source)
            )
        })?;
    if module.entry_points.len() != spec.entries.len() {
        return Err(format!(
            "{}: expected {} entries, found {}",
            spec.generated_wgsl,
            spec.entries.len(),
            module.entry_points.len()
        ));
    }
    for (index, entry) in module.entry_points.iter().enumerate() {
        if entry.stage != naga::ShaderStage::Compute
            || spec.entries.get(&entry.name) != Some(&entry.workgroup_size)
        {
            return Err(format!(
                "{}: unexpected entry {} with workgroup {:?}",
                spec.generated_wgsl, entry.name, entry.workgroup_size
            ));
        }
        // The resident g-xTB runtime requests the adapter limits. Its Fock
        // kernels already bind more than eight storage buffers per entry.
        if spec.catalog == Catalog::Gxtb {
            continue;
        }
        // The portable limit applies to the buffers each entry uses.
        let usage = info.get_entry_point(index);
        let storage_buffers = module
            .global_variables
            .iter()
            .filter(|(handle, variable)| {
                matches!(variable.space, AddressSpace::Storage { .. }) && !usage[*handle].is_empty()
            })
            .count();
        if storage_buffers > PORTABLE_STORAGE_BUFFER_LIMIT {
            return Err(format!("{}::{} uses {storage_buffers} storage buffers, portable limit is {PORTABLE_STORAGE_BUFFER_LIMIT}", spec.generated_wgsl, entry.name));
        }
    }
    Ok(())
}
