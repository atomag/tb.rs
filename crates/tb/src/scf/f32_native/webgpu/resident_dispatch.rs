use super::*;
use crate::error::Result;

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentDispatch {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) workgroups: [u32; 3],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resident_dispatch(
    context: &WebGpuContext,
    label: &'static str,
    entry_point: &'static str,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> Result<ResidentDispatch> {
    let pipeline = context.pipeline(find_kernel(entry_point)?);
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bind_group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        });
    Ok(ResidentDispatch {
        pipeline,
        bind_group,
        workgroups,
    })
}
