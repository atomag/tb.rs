use super::*;
use crate::error::Result;

pub(super) struct ResidentDispatch {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) workgroups: [u32; 3],
}

// The molecular graph owns these bindings. Rebuilding the graph drops them
// even when the next graph reuses the algebra workspace.
#[derive(Default)]
pub(super) struct CycleBindings {
    stages: Vec<BoundStage>,
}

struct BoundStage {
    source: &'static str,
    entry: &'static str,
    bindings: Box<[(u32, wgpu::Buffer)]>,
    dispatch: ResidentDispatch,
}

pub(super) struct CycleRecording<'a> {
    bindings: &'a mut CycleBindings,
    first: bool,
}

impl<'a> ResidentDispatchCursor<'a> {
    pub(super) fn for_cycle(
        buffer: &'a wgpu::Buffer,
        bindings: Option<&'a mut CycleBindings>,
        cycle: usize,
    ) -> Self {
        let mut cursor = Self::indirect(buffer);
        cursor.cycle = bindings.map(|bindings| CycleRecording { bindings, first: cycle == 0 });
        cursor
    }

    pub(super) fn record_cycle_dispatch(
        &mut self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        workgroups: [u32; 3],
    ) -> bool {
        let Some(cycle) = &mut self.cycle else { return false };
        // The four occupation arrays depend only on the fixed electron counts
        // and spin layout. Consume their template slot on every later cycle.
        if !cycle.first && kernel.entry_point == "aufbau_occupation_main" {
            if let ResidentDispatchMode::Indirect { next_offset, .. } = &mut self.mode {
                *next_offset += DISPATCH_INDIRECT_ARGUMENT_BYTES;
                self.count += 1;
                return true;
            }
        }
        // The same kernel can use different bases or spin channels. Compare
        // every binding number and buffer handle before reusing a group.
        let stages = &mut cycle.bindings.stages;
        let index = stages.iter().position(|stage| {
            stage.entry == kernel.entry_point && stage.source == kernel.source_name
                && stage.bindings.len() == bindings.len()
                && stage.bindings.iter().zip(bindings).all(|((slot, buffer), &(key, input))| {
                    *slot == key && buffer == input
                })
        }).unwrap_or_else(|| {
            let index = stages.len();
            stages.push(BoundStage {
                source: kernel.source_name,
                entry: kernel.entry_point,
                bindings: bindings.iter().map(|&(key, buffer)| (key, buffer.clone())).collect(),
                dispatch: bind_dispatch(context, kernel.entry_point, kernel, bindings, workgroups),
            });
            index
        });
        let stage = &stages[index].dispatch;
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &stage.bind_group, &[]);
        self.dispatch(pass, workgroups);
        context.telemetry.record_dispatch();
        true
    }
}

pub(super) fn resident_dispatch(
    context: &WebGpuContext,
    label: &'static str,
    entry_point: &'static str,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> Result<ResidentDispatch> {
    check_workgroup_dimensions(entry_point, workgroups)?;
    Ok(bind_dispatch(context, label, find_kernel(entry_point)?, bindings, workgroups))
}

fn bind_dispatch(
    context: &WebGpuContext,
    label: &'static str,
    kernel: WgslKernelSource,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> ResidentDispatch {
    let pipeline = context.pipeline(kernel);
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
    ResidentDispatch {
        pipeline,
        bind_group,
        workgroups,
    }
}
