//! Reusable resident commands. Numerical kernels and their order are unchanged.
use super::*;

pub(super) trait CommandSink {
    fn submit(&mut self, context: &WebGpuContext);
    fn dispatch(
        &mut self,
        context: &WebGpuContext,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    );
    fn copy_buffer_to_buffer(
        &mut self,
        source: &wgpu::Buffer,
        source_offset: u64,
        destination: &wgpu::Buffer,
        destination_offset: u64,
        bytes: u64,
    );
    fn clear_buffer(&mut self, buffer: &wgpu::Buffer, offset: u64, size: Option<u64>);
}
impl CommandSink for wgpu::CommandEncoder {
    fn submit(&mut self, context: &WebGpuContext) {
        let next = context.device.create_command_encoder(&Default::default());
        context.queue.submit([std::mem::replace(self, next).finish()]);
        context.reclaim_resources();
    }
    fn dispatch(
        &mut self,
        context: &WebGpuContext,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) {
        context.encode_dispatch(self, kernel, bindings, groups);
    }
    fn copy_buffer_to_buffer(
        &mut self,
        source: &wgpu::Buffer,
        source_offset: u64,
        destination: &wgpu::Buffer,
        destination_offset: u64,
        bytes: u64,
    ) {
        wgpu::CommandEncoder::copy_buffer_to_buffer(
            self,
            source,
            source_offset,
            destination,
            destination_offset,
            bytes,
        );
    }
    fn clear_buffer(&mut self, buffer: &wgpu::Buffer, offset: u64, size: Option<u64>) {
        wgpu::CommandEncoder::clear_buffer(self, buffer, offset, size);
    }
}

enum Command {
    Dispatch {
        entry_point: &'static str,
        pipeline: wgpu::ComputePipeline,
        bindings: wgpu::BindGroup,
        groups: [u32; 3],
    },
    Copy {
        source: wgpu::Buffer,
        source_offset: u64,
        destination: wgpu::Buffer,
        destination_offset: u64,
        bytes: u64,
    },
    Clear {
        buffer: wgpu::Buffer,
        offset: u64,
        size: Option<u64>,
    },
}
#[derive(Default)]
pub(super) struct RecordedCommands {
    commands: Vec<Command>,
}
impl CommandSink for RecordedCommands {
    fn submit(&mut self, context: &WebGpuContext) {
        let mut encoder = context.device.create_command_encoder(&Default::default());
        self.encode(context, &mut encoder);
        context.queue.submit([encoder.finish()]);
        self.commands.clear();
        context.reclaim_resources();
    }
    fn dispatch(
        &mut self,
        context: &WebGpuContext,
        kernel: WgslKernelSource,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) {
        let pipeline = context.pipeline(kernel);
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(kernel.entry_point),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        self.commands.push(Command::Dispatch {
            entry_point: kernel.entry_point,
            pipeline,
            bindings,
            groups,
        });
    }
    fn copy_buffer_to_buffer(
        &mut self,
        source: &wgpu::Buffer,
        source_offset: u64,
        destination: &wgpu::Buffer,
        destination_offset: u64,
        bytes: u64,
    ) {
        self.commands.push(Command::Copy {
            source: source.clone(),
            source_offset,
            destination: destination.clone(),
            destination_offset,
            bytes,
        });
    }
    fn clear_buffer(&mut self, buffer: &wgpu::Buffer, offset: u64, size: Option<u64>) {
        self.commands.push(Command::Clear {
            buffer: buffer.clone(),
            offset,
            size,
        });
    }
}
impl RecordedCommands {
    pub(super) fn dispatch_sizes(&self) -> Vec<[u32; 3]> {
        self.commands
            .iter()
            .filter_map(|command| match command {
                Command::Dispatch { groups, .. } => Some(*groups),
                _ => None,
            })
            .collect()
    }
    pub(super) fn encode_indirect(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        args: &wgpu::Buffer,
    ) {
        self.encode_cursor(context, encoder, ResidentDispatchCursor::indirect(args));
    }
    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.encode_cursor(context, encoder, ResidentDispatchCursor::direct());
    }
    fn encode_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        mut cursor: ResidentDispatchCursor<'_>,
    ) {
        let mut index = 0;
        while index < self.commands.len() {
            match &self.commands[index] {
                Command::Dispatch { .. } => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wgxtb resident graph"),
                        ..Default::default()
                    });
                    let mut pass_dispatches = 0usize;
                    while let Some(Command::Dispatch {
                        entry_point,
                        pipeline,
                        bindings,
                        groups,
                    }) = self.commands.get(index)
                    {
                        let heavy = *entry_point == "wgxtb_vv10_res_main";
                        if heavy && pass_dispatches > 0 {
                            break;
                        }
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, bindings, &[]);
                        cursor.dispatch(&mut pass, *groups);
                        context.telemetry.record_dispatch();
                        index += 1;
                        pass_dispatches += 1;
                        if heavy || pass_dispatches >= 16 {
                            break;
                        }
                    }
                    drop(pass);
                    if index < self.commands.len() {
                        CommandSink::submit(encoder, context);
                    }
                }
                Command::Copy {
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    bytes,
                } => {
                    encoder.copy_buffer_to_buffer(
                        source,
                        *source_offset,
                        destination,
                        *destination_offset,
                        *bytes,
                    );
                    index += 1;
                }
                Command::Clear {
                    buffer,
                    offset,
                    size,
                } => {
                    encoder.clear_buffer(buffer, *offset, *size);
                    index += 1;
                }
            }
        }
    }
}
