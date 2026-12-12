fn main() {
    #[cfg(feature = "precompiled-shaders")]
    {
        use std::{env, fmt::Write as _, fs, path::PathBuf};
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
        let mut packed: Vec<(String, Vec<u8>)> = Vec::new();

        let mut compile = |name: &str, source: &str| {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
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
            let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            fs::write(out.join(format!("{name}.spv")), &bytes)
                .unwrap_or_else(|error| panic!("write {name}.spv: {error}"));
            packed.push((name.to_owned(), bytes));
        };

        // Slang resolves shared declarations before it emits each WGSL module.
        for (name, path) in [
            ("d3_molecular", "src/d3/webgpu/d3.wgsl"),
            ("d3_periodic", "src/d3/webgpu/periodic.wgsl"),
            ("d4_standalone", "src/d4/shaders/standalone.wgsl"),
            (
                "d4_reference",
                "src/d4/shaders/gxtb_response_d4_factors.wgsl",
            ),
            (
                "d4_geometry",
                "src/d4/shaders/gxtb_response_d4_geometry.wgsl",
            ),
            ("d4_periodic_fast", "src/d4/shaders/d4_periodic_fast.wgsl"),
            ("d4_eeq2019", "src/d4/shaders/eeq2019.wgsl"),
            ("d4_eeq_bulk", "src/d4/shaders/eeq_bulk.wgsl"),
        ] {
            println!("cargo:rerun-if-changed={path}");
            let source = fs::read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}"));
            compile(name, &source);
        }

        let mut header = format!("DSPVPK01\ncount={}\n", packed.len());
        let mut rel = 0usize;
        for (name, bytes) in &packed {
            writeln!(header, "{name}\t{rel}\t{}", bytes.len()).unwrap();
            rel += bytes.len();
        }
        header.push('\n');
        let mut pack = Vec::with_capacity(header.len() + rel);
        pack.extend_from_slice(header.as_bytes());
        for (_, bytes) in &packed {
            pack.extend_from_slice(bytes);
        }
        let pack_path = out.join("dispersion-shaders.spvpack");
        fs::write(&pack_path, &pack).expect("write dispersion-shaders.spvpack");
        if let Some(export_dir) = env::var_os("DISPERSION_SHADER_PACK_EXPORT_DIR") {
            let export_dir = PathBuf::from(export_dir);
            fs::create_dir_all(&export_dir).expect("create dispersion shader export dir");
            fs::copy(&pack_path, export_dir.join("dispersion-shaders.spvpack"))
                .expect("export dispersion-shaders.spvpack");
        }
    }
}
