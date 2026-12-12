#[cfg(feature = "webgpu")]
#[path = "src/webgpu/manifest.rs"]
mod manifest;
#[cfg(feature = "webgpu")]
#[path = "../tb-shaders/native.rs"]
mod native;

#[cfg(feature = "webgpu")]
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[cfg(not(feature = "webgpu"))]
fn main() {}

#[cfg(feature = "webgpu")]
fn main() {
    let native = native::Compiler::from_env().map(|compiler| {
        println!("cargo:rerun-if-changed=shaders.txt");
        println!("cargo:rerun-if-changed=src/shader_math.slang");
        println!("cargo:rerun-if-changed=src/d3/webgpu/common.slang");
        println!("cargo:rerun-if-changed=src/d4/shaders/precision.slang");
        (compiler, manifest::entries())
    });
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    #[cfg(feature = "precompiled-shaders")]
    let mut packed = Vec::new();

    for (name, source) in manifest::MODULES {
        let path = Path::new("src").join(source);
        let bytes = match &native {
            Some((compiler, entries)) => {
                println!("cargo:rerun-if-changed={}", path.display());
                let entries = entries
                    .get(source)
                    .unwrap_or_else(|| panic!("missing {source} in shaders.txt"));
                compiler.compile(&path, entries).0
            }
            #[cfg(feature = "precompiled-shaders")]
            None => compile_wgsl(&path.with_extension("wgsl")),
            #[cfg(not(feature = "precompiled-shaders"))]
            None => return,
        };
        fs::write(out.join(format!("{name}.spv")), &bytes)
            .unwrap_or_else(|error| panic!("write {name}.spv: {error}"));
        #[cfg(feature = "precompiled-shaders")]
        packed.push((name, bytes));
    }
    #[cfg(feature = "precompiled-shaders")]
    write_pack(&out, &packed);
}

#[cfg(feature = "precompiled-shaders")]
fn compile_wgsl(path: &Path) -> Vec<u8> {
    let name = path.display();
    println!("cargo:rerun-if-changed={name}");
    let source = fs::read_to_string(path).unwrap_or_else(|error| panic!("{name}: {error}"));
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{name}: {error}"));
    let options = naga::back::spv::Options {
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[cfg(feature = "precompiled-shaders")]
fn write_pack(out: &Path, packed: &[(&str, Vec<u8>)]) {
    use std::fmt::Write as _;
    println!("cargo:rerun-if-env-changed=DISPERSION_SHADER_PACK_EXPORT_DIR");
    let mut header = format!("DSPVPK01\ncount={}\n", packed.len());
    let mut rel = 0usize;
    for (name, bytes) in packed {
        writeln!(header, "{name}\t{rel}\t{}", bytes.len()).unwrap();
        rel += bytes.len();
    }
    header.push('\n');
    let mut pack = Vec::with_capacity(header.len() + rel);
    pack.extend_from_slice(header.as_bytes());
    for (_, bytes) in packed {
        pack.extend_from_slice(bytes);
    }
    let pack_path = out.join("dispersion-shaders.spvpack");
    fs::write(&pack_path, &pack).expect("write dispersion-shaders.spvpack");
    if let Some(export_dir) = env::var_os("DISPERSION_SHADER_PACK_EXPORT_DIR") {
        let export_dir = Path::new(&export_dir);
        fs::create_dir_all(export_dir).expect("create dispersion shader export dir");
        fs::copy(&pack_path, export_dir.join("dispersion-shaders.spvpack"))
            .expect("export dispersion-shaders.spvpack");
    }
}
