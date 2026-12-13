use super::gxtb_mulliken::AtomMullikenStateGpu;
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

pub(super) struct RepulsionLimits {
    pub(super) storage_bytes: usize,
    workgroups: u32,
}

impl RepulsionLimits {
    pub(super) fn new(limits: &wgpu::Limits) -> Self {
        let bytes = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
        Self {
            storage_bytes: usize::try_from(bytes).unwrap_or(usize::MAX),
            workgroups: limits
                .max_compute_workgroups_per_dimension
                .min(PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION),
        }
    }

    // Both the scatter and row product use a flat u32 matrix index.
    pub(super) fn matrix_len(&self, atoms: usize) -> Result<usize> {
        atoms
            .checked_mul(atoms)
            .filter(|&len| {
                len != 0 && len <= u32::MAX as usize && len <= self.storage_bytes / size_of::<f32>()
            })
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion matrix is empty or exceeds storage or indexing limits".into(),
                )
            })
    }

    pub(super) fn dispatch(&self, count: usize, width: u32) -> Result<[u32; 3]> {
        let groups = div_ceil(to_u32(count, "repulsion item count")?, width);
        if groups == 0 || groups > self.workgroups {
            return Err(Error::InvalidInput(
                "resident repulsion dispatch exceeds the one-dimensional limit".into(),
            ));
        }
        Ok([groups, 1, 1])
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentRepulsionParamsGpu {
    atom_count: u32,
    energy_slot: u32,
    reserved0: u32,
    stage: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentRepulsionInputF32<'a> {
    pub(super) kernel_matrix: &'a wgpu::Buffer,
    pub(super) charge_parameters: &'a [[f32; 4]],
    pub(super) atom_count: usize,
}

pub(super) struct GxtbResidentRepulsionGraph {
    stages: [ResidentDispatch; 3],
}

impl GxtbResidentRepulsionGraph {
    pub(super) fn new(
        context: &WebGpuContext,
        atom_state: &wgpu::Buffer,
        atom_output: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        energy_slot: usize,
        input: GxtbResidentRepulsionInputF32<'_>,
    ) -> Result<Self> {
        let limits = RepulsionLimits::new(&context.device.limits());
        let matrix_len = limits.matrix_len(input.atom_count)?;
        let rows = limits.dispatch(input.atom_count, 256)?;
        // The u32 square bounds the atom count by 65535. The state is the
        // largest per-atom binding and covers the parameter and scratch sizes.
        let atom_state_bytes = input.atom_count * size_of::<AtomMullikenStateGpu>();
        let atom_output_bytes = input.atom_count * size_of::<[f32; 2]>();
        let energy_bytes = energy_slot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(size_of::<[f32; 2]>()))
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion energy-slot bytes overflow usize".to_string(),
                )
            })? as u64;
        if input.kernel_matrix.size() != (matrix_len * size_of::<f32>()) as u64
            || input.charge_parameters.len() != input.atom_count
            || !input
                .charge_parameters
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || atom_state.size() < atom_state_bytes as u64
            || atom_output.size() < atom_output_bytes as u64
            || extra_energy.size() < energy_bytes
            || [input.kernel_matrix, atom_state, atom_output, extra_energy]
                .iter()
                .any(|buffer| {
                    buffer.size() > limits.storage_bytes as u64
                        || !buffer.usage().contains(wgpu::BufferUsages::STORAGE)
                })
        {
            return Err(Error::InvalidInput(
                "resident g-xTB repulsion inputs are inconsistent or non-finite".to_string(),
            ));
        }

        let atom_count = to_u32(input.atom_count, "resident repulsion atom count")?;
        let energy_slot = to_u32(energy_slot, "resident repulsion energy slot")?;
        let charge_parameters = context.create_storage(
            "resident g-xTB repulsion charge parameters",
            input.charge_parameters,
        )?;
        let charges = context.create_output::<[f32; 2]>(
            "resident g-xTB repulsion effective charges",
            input.atom_count,
        )?;
        let bind = |stage, workgroups| {
            let params = context.create_uniform(
                "resident g-xTB repulsion params",
                &GxtbResidentRepulsionParamsGpu {
                    atom_count,
                    energy_slot,
                    reserved0: 0,
                    stage,
                },
            );
            resident_dispatch(
                context,
                "resident g-xTB repulsion",
                "gxtb_resident_repulsion_main",
                &[
                    (0, &params),
                    (1, atom_state),
                    (2, input.kernel_matrix),
                    (3, &charge_parameters),
                    (4, atom_output),
                    (5, extra_energy),
                    (6, &charges),
                ],
                workgroups,
            )
        };
        // Bind groups retain all buffers. Each dispatch completes its writes
        // before the next stage reads charges or the two-word row sums.
        Ok(Self {
            stages: [bind(0, rows)?, bind(1, rows)?, bind(2, [1, 1, 1])?],
        })
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.extend(
            self.stages
                .iter()
                .map(|stage| ResidentDispatchIndirectArgs::from(stage.workgroups)),
        );
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        for stage in &self.stages {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            cursor.dispatch(pass, stage.workgroups);
            context.telemetry.record_dispatch();
        }
    }

    #[cfg(test)]
    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB repulsion"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    #[cfg(test)]
    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor);
    }
}

