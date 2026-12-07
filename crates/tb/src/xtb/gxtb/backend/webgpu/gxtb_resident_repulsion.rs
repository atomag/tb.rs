use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentRepulsionParamsGpu {
    atom_count: u32,
    energy_slot: u32,
    reserved0: u32,
    reserved1: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentRepulsionInputF32<'a> {
    pub(super) kernel_matrix: &'a wgpu::Buffer,
    pub(super) charge_parameters: &'a [[f32; 4]],
    pub(super) atom_count: usize,
}

pub(super) struct GxtbResidentRepulsionGraph {
    _params: wgpu::Buffer,
    _kernel_matrix: wgpu::Buffer,
    _charge_parameters: wgpu::Buffer,
    _atom_output: wgpu::Buffer,
    _extra_energy: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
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
        let matrix_len = input
            .atom_count
            .checked_mul(input.atom_count)
            .ok_or_else(|| {
                Error::InvalidInput("resident repulsion matrix extent overflows usize".to_string())
            })?;
        let atom_state_bytes = input
            .atom_count
            .checked_mul(7 * size_of::<[f32; 4]>())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion atom-state bytes overflow usize".to_string(),
                )
            })? as u64;
        let atom_output_bytes = input
            .atom_count
            .checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident repulsion output bytes overflow usize".to_string())
            })? as u64;
        let energy_bytes = energy_slot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(size_of::<[f32; 2]>()))
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion energy-slot bytes overflow usize".to_string(),
                )
            })? as u64;
        if input.atom_count == 0
            || input.atom_count > 1024
            || input.kernel_matrix.size() != (matrix_len * size_of::<f32>()) as u64
            || input.charge_parameters.len() != input.atom_count
            || !input
                .charge_parameters
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || atom_state.size() < atom_state_bytes
            || atom_output.size() < atom_output_bytes
            || extra_energy.size() < energy_bytes
        {
            return Err(Error::InvalidInput(
                "resident g-xTB repulsion inputs are inconsistent or non-finite".to_string(),
            ));
        }

        let params = context.create_uniform(
            "resident g-xTB repulsion params",
            &GxtbResidentRepulsionParamsGpu {
                atom_count: to_u32(input.atom_count, "resident repulsion atom count")?,
                energy_slot: to_u32(energy_slot, "resident repulsion energy slot")?,
                reserved0: 0,
                reserved1: 0,
            },
        );
        let kernel_matrix = input.kernel_matrix.clone();
        let charge_parameters = context.create_storage(
            "resident g-xTB repulsion charge parameters",
            input.charge_parameters,
        )?;
        let pipeline = context.pipeline(find_kernel("gxtb_resident_repulsion_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident g-xTB repulsion"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: atom_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_matrix.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: charge_parameters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atom_output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: extra_energy.as_entire_binding(),
                    },
                ],
            });
        Ok(Self {
            _params: params,
            _kernel_matrix: kernel_matrix,
            _charge_parameters: charge_parameters,
            _atom_output: atom_output.clone(),
            _extra_energy: extra_energy.clone(),
            pipeline,
            bind_group,
        })
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push([1, 1, 1].into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, [1, 1, 1]);
        context.telemetry.record_dispatch();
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

