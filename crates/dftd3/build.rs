fn main() {
    #[cfg(feature = "precompiled-shaders")]
    {
        use std::{env, fs, path::PathBuf};
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
        println!("cargo:rerun-if-changed=src/webgpu/d3.wgsl");
        println!("cargo:rerun-if-changed=src/webgpu/periodic.wgsl");
        let molecular = fs::read_to_string("src/webgpu/d3.wgsl").expect("read D3 shader");
        let extension = fs::read_to_string("src/webgpu/periodic.wgsl").expect("read periodic shader");
        let periodic = format!("{molecular}\n{extension}");
        for (name, source) in [("molecular", molecular), ("periodic", periodic)] {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|error| panic!("{name}: {error}"));
            let options = naga::back::spv::Options { flags: naga::back::spv::WriterFlags::empty(), ..Default::default() };
            let words = naga::back::spv::write_vec(&module, &info, &options, None).expect("compile D3 module");
            let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            fs::write(out.join(format!("{name}.spv")), bytes)
                .expect("write compiled D3 shader");
        }
    }
}
