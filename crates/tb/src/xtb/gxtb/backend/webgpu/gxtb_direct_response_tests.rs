//! Shader-side acceptance. Every test requires a real native WebGPU device.
//! The f64 reference sees raw geometry/model inputs, never GPU output.
use super::*;
#[path = "gxtb_direct_integral_tests.rs"]
mod integral_tests;

fn shader_step(
    context: &WebGpuContext,
    entry: &'static str,
    buffers: &[(u32, &wgpu::Buffer)],
    groups: [u32; 3],
) -> Step {
    let kernel = find_kernel(entry).unwrap();
    let from_disk = std::env::var_os("CTB_WGSL_TEST_FROM_DISK").is_some();
    assert!(
        !from_disk || !cfg!(feature = "precompiled-shaders"),
        "Disk WGSL requires a direct build"
    );
    let pipeline = if from_disk {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/native_f32/wgsl")
            .join(kernel.source_name);
        // The disk override must not reuse or replace the cached catalog pipeline.
        let module = context.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(kernel.source_name),
            source: wgpu::ShaderSource::Wgsl(std::fs::read_to_string(path).unwrap().into()),
        });
        context.shared.compile_pipeline(kernel, &module)
    } else {
        context.pipeline(kernel)
    };
    let entries = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bind_group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    Step {
        pipeline,
        bind_group,
        groups,
    }
}
