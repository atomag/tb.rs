#[cfg(target_vendor = "apple")]
mod metal {
    use wgpu::naga;
    include!("metal.rs");
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) fn source(
    _: &wgpu::Device,
    _: &str,
    bytes: &'static [u8],
) -> wgpu::ShaderSource<'static> {
    wgpu::util::make_spirv(bytes)
}

// Pass the parsed module to wgpu so the device validates the exact IR
// that Naga will use for Metal. Keep SPIR-V for other Apple backends.
#[cfg(target_vendor = "apple")]
pub(crate) fn source(
    device: &wgpu::Device,
    label: &str,
    bytes: &'static [u8],
) -> wgpu::ShaderSource<'static> {
    use wgpu::naga::front::spv;

    if device.adapter_info().backend != wgpu::Backend::Metal {
        return wgpu::util::make_spirv(bytes);
    }
    let options = spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    let words = wgpu::util::make_spirv_raw(bytes);
    let mut module = spv::Frontend::new(words.iter().copied(), &options)
        .parse()
        .unwrap_or_else(|error| panic!("Cannot parse SPIR-V for {label}: {error}"));
    metal::normalize_metal_loops(&mut module);
    wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module))
}
