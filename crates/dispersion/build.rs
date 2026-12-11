fn main() {
    #[cfg(feature = "precompiled-shaders")]
    {
        use std::{env, fs, path::PathBuf};
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));

        let compile = |name: &str, source: &str| {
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
            fs::write(out.join(format!("{name}.spv")), bytes)
                .unwrap_or_else(|error| panic!("write {name}.spv: {error}"));
        };

        // D3 shaders
        println!("cargo:rerun-if-changed=src/d3/webgpu/d3.wgsl");
        println!("cargo:rerun-if-changed=src/d3/webgpu/periodic.wgsl");
        let molecular = fs::read_to_string("src/d3/webgpu/d3.wgsl").expect("read D3 shader");
        let extension =
            fs::read_to_string("src/d3/webgpu/periodic.wgsl").expect("read periodic D3 shader");
        let periodic = format!("{molecular}\n{extension}");
        compile("d3_molecular", &molecular);
        compile("d3_periodic", &periodic);

        // D4 + EEQ shaders
        for path in [
            "src/d4/shaders/precision.wgsl",
            "src/d4/shaders/standalone.wgsl",
            "src/d4/shaders/gxtb_response_d4_factors.wgsl",
            "src/d4/shaders/gxtb_response_d4_geometry.wgsl",
            "src/d4/shaders/d4_periodic_fast.wgsl",
            "src/d4/shaders/eeq2019.wgsl",
            "src/d4/shaders/eeq_bulk.wgsl",
        ] {
            println!("cargo:rerun-if-changed={path}");
        }
        let prec =
            fs::read_to_string("src/d4/shaders/precision.wgsl").expect("read D4 precision.wgsl");
        let d4_standalone = format!(
            "{prec}\n{}",
            fs::read_to_string("src/d4/shaders/standalone.wgsl").expect("read D4 standalone.wgsl")
        );
        let d4_reference = format!(
            "{prec}\n{}",
            fs::read_to_string("src/d4/shaders/gxtb_response_d4_factors.wgsl")
                .expect("read D4 factors.wgsl")
        );
        let d4_geometry = format!(
            "{prec}\n{}",
            fs::read_to_string("src/d4/shaders/gxtb_response_d4_geometry.wgsl")
                .expect("read D4 geometry.wgsl")
        );
        let d4_periodic_fast = fs::read_to_string("src/d4/shaders/d4_periodic_fast.wgsl")
            .expect("read d4_periodic_fast.wgsl");
        let d4_eeq2019 =
            fs::read_to_string("src/d4/shaders/eeq2019.wgsl").expect("read eeq2019.wgsl");
        let d4_eeq_bulk =
            fs::read_to_string("src/d4/shaders/eeq_bulk.wgsl").expect("read eeq_bulk.wgsl");

        compile("d4_standalone", &d4_standalone);
        compile("d4_reference", &d4_reference);
        compile("d4_geometry", &d4_geometry);
        compile("d4_periodic_fast", &d4_periodic_fast);
        compile("d4_eeq2019", &d4_eeq2019);
        compile("d4_eeq_bulk", &d4_eeq_bulk);
    }
}
