//! Device-only electronic sources for geometry response programs.
//! Encoding neither submits nor maps buffers and performs no allocations.
use super::*;
use crate::xtb::gxtb::response::resident::Sources;

#[cfg(test)]
#[path = "gxtb_response_kernel_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "gxtb_direct_response_tests.rs"]
mod direct_tests;

#[derive(Debug)]
pub(crate) struct Step {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: [u32; 3],
}
impl Step {
    pub(crate) fn new(
        context: &WebGpuContext,
        entry: &'static str,
        buffers: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) -> Result<Self> {
        if groups
            .iter()
            .any(|&n| n == 0 || n > context.device.limits().max_compute_workgroups_per_dimension)
        {
            return Err(Error::InvalidInput(
                "resident response dispatch exceeds device limits".into(),
            ));
        }
        let pipeline = context.pipeline(find_kernel(entry)?);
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
        Ok(Self {
            pipeline,
            bind_group,
            groups,
        })
    }
    #[cfg(test)]
    pub(crate) fn workgroups(&self) -> [u32; 3] {
        self.groups
    }
    pub(crate) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident response electronic stage"),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.groups[0], self.groups[1], self.groups[2]);
        context.telemetry.record_dispatch();
    }
}

fn require_buffer<T>(context: &WebGpuContext, buffer: &wgpu::Buffer, count: usize) -> Result<()> {
    let bytes = count
        .checked_mul(size_of::<T>())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| Error::InvalidInput("resident response buffer extent overflow".into()))?;
    if count == 0
        || buffer.size() < bytes
        || buffer.size() > u64::from(context.device.limits().max_storage_buffer_binding_size)
        || !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
    {
        return Err(Error::InvalidInput(
            "resident response buffer has invalid extent or storage usage".into(),
        ));
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SourceParams {
    counts: [u32; 4],
    offsets0: [u32; 4],
    offsets1: [u32; 4],
    offsets2: [u32; 4],
    offsets3: [u32; 4],
    switch_values: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StaticRecord {
    owner: [u32; 4],
    repulsion: [f32; 4],
    d4: [f32; 4],
}

/// Device views of one accepted state and its final-Fock handoffs.
pub(crate) struct ResidentSourceInputs<'a> {
    pub density: &'a wgpu::Buffer,
    pub weighted_density: &'a wgpu::Buffer,
    pub overlap_adjoint: &'a wgpu::Buffer,
    pub shell_state: &'a wgpu::Buffer,
    pub atom_state: &'a wgpu::Buffer,
    pub shell_potential: &'a wgpu::Buffer,
    pub atom_potential: &'a wgpu::Buffer,
    pub exchange_scalar: &'a wgpu::Buffer,
}
pub(crate) struct ResidentSources {
    pub output: wgpu::Buffer,
    pub status: wgpu::Buffer,
    pub storage_bytes: u64,
    pub layout: Sources,
    _params: wgpu::Buffer,
    _constants: wgpu::Buffer,
    steps: [Step; 2],
}
impl ResidentSources {
    pub(crate) fn new(
        context: &WebGpuContext,
        layout: Sources,
        shell_owner: &[u32],
        repulsion: &[[f32; 4]],
        d4: &[[f32; 4]],
        switch_values: [f32; 4],
        input: ResidentSourceInputs<'_>,
    ) -> Result<Self> {
        let s = layout;
        let canonical = Sources::new(s.nao, s.nsh, s.nat, s.nref)?;
        let offsets = |x: Sources| {
            [
                x.density,
                x.weighted_density,
                x.scalar_potential,
                x.dipole_potential,
                x.quadrupole_potential,
                x.shell_charge,
                x.squared_shell_charge,
                x.switched_shell_charge,
                x.atom_charge,
                x.dipole,
                x.quadrupole,
                x.repulsion_scale,
                x.repulsion_cn_scale,
                x.d4_weight,
                x.d4_cn_weight,
                x.len,
            ]
        };
        if offsets(s) != offsets(canonical)
            || s.nref != s.nat
            || shell_owner.len() != s.nsh
            || shell_owner.iter().any(|&a| a as usize >= s.nat)
            || repulsion.len() != s.nat
            || d4.len() != s.nat
            || repulsion
                .iter()
                .chain(d4)
                .flatten()
                .chain(&switch_values)
                .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidInput(
                "invalid resident response source layout or static parameters".into(),
            ));
        }
        let square = s.nao * s.nao;
        require_buffer::<f32>(context, input.density, square)?;
        require_buffer::<f32>(context, input.weighted_density, square)?;
        require_buffer::<[f32; 2]>(context, input.overlap_adjoint, square)?;
        require_buffer::<[f32; 4]>(context, input.shell_state, s.nsh)?;
        require_buffer::<[[f32; 4]; 7]>(context, input.atom_state, s.nat)?;
        require_buffer::<[f32; 4]>(context, input.shell_potential, s.nsh)?;
        require_buffer::<[[f32; 4]; 6]>(context, input.atom_potential, s.nat)?;
        require_buffer::<f32>(context, input.exchange_scalar, s.nsh)?;
        let output = context.create_output::<[f32; 2]>("resident response sources", s.len)?;
        require_buffer::<[f32; 2]>(context, &output, s.len)?;
        let status = context.create_output::<u32>("resident response source status", 1)?;
        let params = context.create_uniform(
            "resident response source layout",
            &SourceParams {
                counts: [s.nao as u32, s.nsh as u32, s.nat as u32, s.len as u32],
                offsets0: [
                    s.density as u32,
                    s.weighted_density as u32,
                    s.scalar_potential as u32,
                    s.dipole_potential as u32,
                ],
                offsets1: [
                    s.quadrupole_potential as u32,
                    s.shell_charge as u32,
                    s.squared_shell_charge as u32,
                    s.switched_shell_charge as u32,
                ],
                offsets2: [
                    s.atom_charge as u32,
                    s.dipole as u32,
                    s.quadrupole as u32,
                    s.repulsion_scale as u32,
                ],
                offsets3: [
                    s.repulsion_cn_scale as u32,
                    s.d4_weight as u32,
                    s.d4_cn_weight as u32,
                    0,
                ],
                switch_values,
            },
        );
        let mut records = vec![StaticRecord::zeroed(); s.nsh.max(s.nat)];
        for (record, &owner) in records.iter_mut().zip(shell_owner) {
            record.owner[0] = owner;
        }
        for ((record, &rep), &disp) in records.iter_mut().zip(repulsion).zip(d4) {
            record.repulsion = rep;
            record.d4 = disp;
        }
        let constants = context.create_storage("resident response static charge laws", &records)?;
        let steps = [
            Step::new(
                context,
                "gxtb_response_matrix_sources_main",
                &[
                    (0, &params),
                    (1, input.density),
                    (2, input.weighted_density),
                    (3, input.overlap_adjoint),
                    (4, &output),
                    (5, &status),
                ],
                [square.div_ceil(64) as u32, 1, 1],
            )?,
            Step::new(
                context,
                "gxtb_response_state_sources_main",
                &[
                    (0, &params),
                    (1, input.shell_state),
                    (2, input.atom_state),
                    (3, input.shell_potential),
                    (4, input.atom_potential),
                    (5, input.exchange_scalar),
                    (6, &constants),
                    (7, &output),
                    (8, &status),
                ],
                [s.nsh.max(s.nat).div_ceil(64) as u32, 1, 1],
            )?,
        ];
        let storage_bytes = output.size() + status.size() + params.size() + constants.size();
        Ok(Self {
            output,
            status,
            storage_bytes,
            layout: s,
            _params: params,
            _constants: constants,
            steps,
        })
    }
    pub(crate) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        for step in &self.steps {
            step.encode(context, encoder);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExchangeParams {
    n: u32,
    rounding_mask: u32,
    scale: f32,
    shell_count: u32,
}

/// Periodic overlap and explicit Gamma-kernel adjoints. The radial owner
/// contracts the latter with the same fixed-radius kernel as the forward Fock.
/// Accepted P/S are symmetric. PS and the destinations retain their direction
/// until the final symmetric sum. Seven physical matrix planes are sufficient.
pub(crate) struct ResidentExchangeResponse {
    pub adjoint: wgpu::Buffer,
    pub gamma_adjoint: wgpu::Buffer,
    pub status: wgpu::Buffer,
    pub storage_bytes: u64,
    _scratch: Vec<wgpu::Buffer>,
    steps: Vec<Step>,
}
impl ResidentExchangeResponse {
    pub(crate) fn new(
        context: &WebGpuContext,
        n: usize,
        density: &wgpu::Buffer,
        overlap: &wgpu::Buffer,
        shell_scales: &wgpu::Buffer,
        shell_count: usize,
        ao_shell: &wgpu::Buffer,
        exchange_weight: f32,
    ) -> Result<Self> {
        let square = n
            .checked_mul(n)
            .filter(|&v| v != 0 && v <= u32::MAX as usize)
            .ok_or_else(|| {
                Error::InvalidInput("invalid resident exchange response AO extent".into())
            })?;
        if !exchange_weight.is_finite() {
            return Err(Error::InvalidInput(
                "nonfinite resident exchange response weight".into(),
            ));
        }
        require_buffer::<f32>(context, density, square)?;
        require_buffer::<f32>(context, overlap, square)?;
        if shell_count == 0 || shell_count > n {
            return Err(Error::InvalidInput("invalid exchange response shell count".into()));
        }
        require_buffer::<u32>(context, ao_shell, n)?;
        require_buffer::<[f32; 2]>(context, shell_scales, shell_count * shell_count)?;
        let params = context.create_uniform(
            "periodic exchange response parameters",
            &ExchangeParams {
                n: n as u32,
                rounding_mask: 0,
                scale: 0.125 * exchange_weight,
                shell_count: shell_count as u32,
            },
        );
        let allocate = |label| context.create_output::<[f32; 2]>(label, square);
        let p = allocate("periodic response accepted density")?;
        let s = allocate("periodic response overlap")?;
        let ps = allocate("periodic response density overlap")?;
        // D's last reader is S*D; its allocation subsequently owns P*A.
        let d_pa = allocate("periodic response local density and adjoint product")?;
        let c_a = allocate("periodic response cluster1 accumulator")?;
        let sd = allocate("periodic response overlap local density")?;
        let adjoint = allocate("periodic response exchange overlap adjoint")?;
        let onsite = context.create_output::<[f32; 4]>("periodic response onsite vectors", n)?;
        let status = context.create_output::<u32>("periodic response exchange status", 1)?;
        require_buffer::<[f32; 2]>(context, &adjoint, square)?;
        let linear = [square.div_ceil(64) as u32, 1, 1];
        let tiled = [n.div_ceil(8) as u32, n.div_ceil(8) as u32, 1];
        let mm = |a, b, out| {
            Step::new(
                context,
                "gxtb_response_matmul_main",
                &[(0, &params), (1, a), (2, b), (3, out)],
                tiled,
            )
        };
        let steps = vec![
            Step::new(
                context,
                "gxtb_response_exchange_copy_main",
                &[
                    (0, &params),
                    (1, density),
                    (2, overlap),
                    (3, &p),
                    (4, &s),
                    (5, &status),
                ],
                linear,
            )?,
            mm(&p, &s, &ps)?,
            Step::new(
                context,
                "gxtb_response_exchange_sources_main",
                &[
                    (0, &params),
                    (1, &p),
                    (2, &ps),
                    (3, shell_scales),
                    (5, &d_pa),
                    (6, &c_a),
                    (7, &onsite),
                    (8, ao_shell),
                ],
                linear,
            )?,
            mm(&s, &d_pa, &sd)?,
            Step::new(
                context,
                "gxtb_response_exchange_combine_main",
                &[(0, &params), (1, &sd), (2, &c_a)],
                linear,
            )?,
            mm(&p, &c_a, &d_pa)?,
            Step::new(
                context,
                "gxtb_response_exchange_finish_main",
                &[
                    (0, &params),
                    (1, &p),
                    (2, &ps),
                    (3, &d_pa),
                    (4, &onsite),
                    (5, &adjoint),
                    (6, &status),
                ],
                linear,
            )?,
        ];
        // These two planes are dead after the overlap-adjoint finish. Reuse
        // them for S*P*S and dE/dGamma, with no extra AO-square allocation.
        let mut steps = steps;
        steps.push(mm(&s, &ps, &d_pa)?);
        steps.push(Step::new(context, "gxtb_exchange_gamma_main",
            &[(0,&params),(1,&p),(2,&ps),(3,&d_pa),(5,&sd),(6,&status)],linear)?);
        let gamma_adjoint = sd.clone();
        let scratch = vec![params, p, s, ps, d_pa, c_a, sd, onsite];
        let storage_bytes =
            scratch.iter().map(wgpu::Buffer::size).sum::<u64>() + adjoint.size() + status.size();
        Ok(Self {
            adjoint,
            gamma_adjoint,
            status,
            storage_bytes,
            _scratch: scratch,
            steps,
        })
    }
    pub(crate) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        for step in &self.steps {
            step.encode(context, encoder);
        }
    }
}
