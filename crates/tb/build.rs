use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const MANIFEST: &str = "shaders/native_f32/manifest.txt";
const SLANG_DIR: &str = "shaders/native_f32/slang";
const GENERATED_DIR: &str = "shaders/native_f32/generated/wgsl";
const DIRECT_DIR: &str = "shaders/native_f32/wgsl";

#[derive(Debug, Clone)]
struct KernelSpec {
    source: String,
    entry: String,
    generated: String,
    workgroup: [u32; 3],
}

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let manifest_path = manifest_dir.join(MANIFEST);
    println!("cargo:rerun-if-changed={MANIFEST}");
    let specs = read_manifest(&manifest_path);
    let mut watched_sources = BTreeSet::new();
    for spec in &specs {
        if watched_sources.insert(spec.source.as_str()) {
            println!("cargo:rerun-if-changed={SLANG_DIR}/{}", spec.source);
        }
        println!("cargo:rerun-if-changed={GENERATED_DIR}/{}", spec.generated);
    }
    println!("cargo:rerun-if-changed={DIRECT_DIR}");
    println!("cargo:rerun-if-changed=../dftd4/src/shaders");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    fs::write(
        out_dir.join("native_f32_shader_manifest.rs"),
        render_rust_manifest(&specs),
    )
    .expect("write native-f32 shader manifest");

    write_revgxtb_sources(&manifest_dir, &out_dir);

    if env::var_os("CARGO_FEATURE_PRECOMPILED_SHADERS").is_some() {
        let compiled = compile_catalog(&manifest_dir, &out_dir, &specs);
        fs::write(
            out_dir.join("native_f32_spirv_manifest.rs"),
            render_spirv_manifest(&compiled),
        )
        .expect("write native-f32 SPIR-V manifest");
        println!(
            "cargo:warning=compiled {} g-xTB compute entries to source-free SPIR-V",
            compiled.len()
        );
    }
}

// Resident kernels share arithmetic source instead of duplicating its rounding rules.
fn expand_wgsl(path: &Path) -> String {
    println!("cargo:rerun-if-changed={}", path.display());
    let source = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut expanded = String::new();
    for line in source.lines() {
        if let Some(include) = line.trim().strip_prefix("// @include ") {
            expanded.push_str(&expand_wgsl(&path.parent().expect("shader parent").join(include.trim())));
        } else {
            expanded.push_str(line);
            expanded.push('\n');
        }
    }
    expanded
}

fn write_revgxtb_sources(manifest_dir: &Path, out_dir: &Path) {
    let mut paths: Vec<_> = fs::read_dir(manifest_dir.join(DIRECT_DIR)).expect("WGSL directory")
        .map(|entry| entry.expect("WGSL entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wgsl")
            && (path.file_name().unwrap().to_string_lossy().starts_with("revgxtb_")
                || path.file_name().unwrap() == "gxtb_response_gamma_radial.wgsl"))
        .collect();
    paths.sort();
    let mut manifest = String::from("const REVGXTB_WGSL_KERNELS: &[WgslKernelSource] = &[\n");
    for path in paths {
        let name = path.file_name().unwrap().to_str().expect("shader filename");
        let source = expand_wgsl(&path);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}: {}", path.display(), error.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module).unwrap_or_else(|error| panic!("{}: {error:?}", path.display()));
        fs::write(out_dir.join(name), source).expect("expanded resident WGSL");
        for entry in module.entry_points.iter().filter(|entry| entry.stage == naga::ShaderStage::Compute) {
            writeln!(manifest,
                "WgslKernelSource {{ source_name: {name:?}, canonical_source_name: {name:?}, entry_point: {:?}, source: include_str!(concat!(env!(\"OUT_DIR\"), \"/{name}\")), workgroup_size: {:?} }},",
                entry.name, entry.workgroup_size).unwrap();
        }
    }
    manifest.push_str("];\n");
    fs::write(out_dir.join("revgxtb_shader_manifest.rs"), manifest).expect("resident WGSL manifest");
}

fn read_manifest(path: &Path) -> Vec<KernelSpec> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut specs = Vec::new();
    let mut identities = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    for (line_index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        assert_eq!(
            fields.len(),
            6,
            "{}:{} requires six fields",
            path.display(),
            line_index + 1
        );
        let parse = |axis: usize| {
            fields[3 + axis].parse::<u32>().unwrap_or_else(|error| {
                panic!(
                    "{}:{} invalid workgroup size: {error}",
                    path.display(),
                    line_index + 1
                )
            })
        };
        let spec = KernelSpec {
            source: fields[0].to_owned(),
            entry: fields[1].to_owned(),
            generated: fields[2].to_owned(),
            workgroup: [parse(0), parse(1), parse(2)],
        };
        assert!(spec.workgroup.iter().all(|&value| value > 0));
        assert!(
            identities.insert((spec.source.clone(), spec.entry.clone())),
            "duplicate shader entry"
        );
        assert!(
            outputs.insert(spec.generated.clone()),
            "duplicate generated WGSL"
        );
        specs.push(spec);
    }
    assert_eq!(
        specs.len(),
        32,
        "native-f32 shader inventory changed unexpectedly"
    );
    specs
}

fn render_rust_manifest(specs: &[KernelSpec]) -> String {
    let mut output =
        String::from("// @generated by crates/tb/build.rs from shaders/native_f32/manifest.txt.\n");
    output.push_str("pub(crate) const WGSL_KERNELS: &[WgslKernelSource] = &[\n");
    for spec in specs {
        writeln!(
            output,
            "    WgslKernelSource {{\n        source_name: {:?},\n        canonical_source_name: {:?},\n        entry_point: {:?},\n        source: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/{GENERATED_DIR}/{}\")),\n        workgroup_size: [{}, {}, {}],\n    }},",
            spec.generated,
            spec.source,
            spec.entry,
            spec.generated,
            spec.workgroup[0],
            spec.workgroup[1],
            spec.workgroup[2]
        )
        .expect("render shader registry");
    }
    output.push_str("];\n");
    output
}

#[derive(Debug)]
struct CompiledKernel {
    source_name: String,
    canonical_source_name: String,
    entry: String,
    workgroup: [u32; 3],
    file: String,
}

fn compile_catalog(
    manifest_dir: &Path,
    out_dir: &Path,
    specs: &[KernelSpec],
) -> Vec<CompiledKernel> {
    let spv_dir = out_dir.join("native_f32_spirv");
    fs::create_dir_all(&spv_dir).expect("create native-f32 SPIR-V directory");
    let mut compiled = Vec::new();

    for spec in specs {
        let path = manifest_dir.join(GENERATED_DIR).join(&spec.generated);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let file = write_spirv(&spv_dir, compiled.len(), &source, &spec.entry, &path);
        compiled.push(CompiledKernel {
            source_name: spec.generated.clone(),
            canonical_source_name: spec.source.clone(),
            entry: spec.entry.clone(),
            workgroup: spec.workgroup,
            file,
        });
    }

    let direct_dir = manifest_dir.join(DIRECT_DIR);
    let mut paths = fs::read_dir(&direct_dir)
        .expect("read direct WGSL directory")
        .map(|entry| entry.expect("direct WGSL entry").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "wgsl")
        })
        .collect::<Vec<_>>();
    for name in ["gxtb_response_d4_factors.wgsl", "gxtb_response_d4_geometry.wgsl", "gxtb_resident_d4_main.wgsl"] {
        paths.push(manifest_dir.join("../dftd4/src/shaders").join(name));
    }
    paths.sort();
    for path in paths {
        let mut source = expand_wgsl(&path);
        if path.parent() == Some(manifest_dir.join("../dftd4/src/shaders").as_path()) {
            source = format!("{}\n{source}", include_str!("../dftd4/src/shaders/precision.wgsl"));
        }
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
        let mut entries = module
            .entry_points
            .iter()
            .filter(|point| point.stage == naga::ShaderStage::Compute)
            .map(|point| (point.name.clone(), point.workgroup_size))
            .collect::<Vec<_>>();
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        assert!(
            !entries.is_empty(),
            "{} has no compute entry",
            path.display()
        );
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("UTF-8 shader filename")
            .to_owned();
        for (entry, workgroup) in entries {
            let file = write_spirv(&spv_dir, compiled.len(), &source, &entry, &path);
            compiled.push(CompiledKernel {
                source_name: name.clone(),
                canonical_source_name: name.clone(),
                entry,
                workgroup,
                file,
            });
        }
    }
    compiled
}

fn write_spirv(spv_dir: &Path, index: usize, source: &str, entry: &str, path: &Path) -> String {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("parse {}::{entry}: {error}", path.display()));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("validate {}::{entry}: {error:?}", path.display()));
    let options = naga::back::spv::Options::default();
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry.to_owned(),
    };
    let mut writer = naga::back::spv::Writer::new(&options)
        .unwrap_or_else(|error| panic!("SPIR-V writer {}::{entry}: {error}", path.display()));
    let mut words = Vec::new();
    // Backend panics otherwise lose the catalog entry that triggered them.
    // Report that identity and fail the build; never emit a partial module.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        writer.write(&module, &info, Some(&pipeline), &None, &mut words)
    }))
    .unwrap_or_else(|_| panic!("SPIR-V backend panicked for {}::{entry}", path.display()))
    .unwrap_or_else(|error| panic!("SPIR-V write {}::{entry}: {error}", path.display()));
    let file = format!("kernel_{index:04}.spv");
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    fs::write(spv_dir.join(&file), bytes).expect("write native-f32 SPIR-V module");
    file
}

fn render_spirv_manifest(kernels: &[CompiledKernel]) -> String {
    let mut output = String::from(
        "// @generated source-free SPIR-V catalog by crates/tb/build.rs.\n\
         pub(crate) const COMPILED_KERNELS: &[WgslKernelSource] = &[\n",
    );
    for kernel in kernels {
        writeln!(
            output,
            "    WgslKernelSource {{\n        source_name: {:?},\n        canonical_source_name: {:?},\n        entry_point: {:?},\n        spirv: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/native_f32_spirv/{}\")),\n        workgroup_size: [{}, {}, {}],\n    }},",
            kernel.source_name,
            kernel.canonical_source_name,
            kernel.entry,
            kernel.file,
            kernel.workgroup[0],
            kernel.workgroup[1],
            kernel.workgroup[2]
        )
        .expect("render SPIR-V registry");
    }
    output.push_str("];\n");
    output
}
