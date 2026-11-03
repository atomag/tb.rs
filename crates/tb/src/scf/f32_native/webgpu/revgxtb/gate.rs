//! GPU scheduling of resident BFGS direction and line-search trial graphs.
use super::*;

pub(super) struct GatedCommands {
    commands: RecordedCommands,
    gate: RecordedCommands,
    indirect: wgpu::Buffer,
}
impl GatedCommands {
    pub(super) fn new(
        gpu: &RevgxtbGpu,
        commands: RecordedCommands,
        control: &wgpu::Buffer,
        mode: u32,
        max_iterations: usize,
        allow_budget_result: bool,
    ) -> Result<Self> {
        let sizes = commands.dispatch_sizes();
        if sizes.is_empty() {
            return Err(invalid("empty gated resident graph"));
        }
        let c = &gpu.context;
        let shape = c.create_uniform(
            "revgxtb dispatch gate shape",
            &[
                to_u32(sizes.len(), "gate dispatch count")?,
                mode,
                to_u32(max_iterations, "resident iteration budget")?,
                u32::from(allow_budget_result),
            ],
        );
        let sizes_buffer = c.create_storage("revgxtb resident dispatch sizes", &sizes)?;
        let indirect = c.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("revgxtb resident indirect dispatch"),
            contents: bytemuck::cast_slice(&sizes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let mut gate = RecordedCommands::default();
        gate.dispatch(
            c,
            find_kernel("revgxtb_dispatch_gate_main")?,
            &[
                (0, &shape),
                (1, control),
                (2, &sizes_buffer),
                (3, &indirect),
            ],
            [1, 1, 1],
        );
        Ok(Self {
            commands,
            gate,
            indirect,
        })
    }
    pub(super) fn encode(&self, gpu: &RevgxtbGpu, encoder: &mut wgpu::CommandEncoder) {
        self.gate.encode(&gpu.context, encoder);
        self.commands
            .encode_indirect(&gpu.context, encoder, &self.indirect);
    }
}
