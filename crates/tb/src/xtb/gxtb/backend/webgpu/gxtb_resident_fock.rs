use super::super::GxtbMullikenReferenceF32;
use super::gxtb_mulliken::GxtbMullikenGraph;
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_resident_d4::{GxtbResidentD4Graph, GxtbResidentD4InputF32};
use super::gxtb_resident_repulsion::{GxtbResidentRepulsionGraph, GxtbResidentRepulsionInputF32};
use super::gxtb_scf::{AtomPotentialGpu, GxtbScfFockResident};
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentShellParamsGpu {
    counts: [u32; 4],
    offsets0: [u32; 4],
    offsets1: [u32; 4],
    switch_values: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResidentElectricFieldParamsGpu {
    // The fourth component holds the conserved molecular charge.
    field: [f32; 4],
    counts: [u32; 4],
    low: [f32; 4],
}

pub(super) struct GxtbResidentDensityFockGraph {
    density: wgpu::Buffer,
    _density_beta: Option<wgpu::Buffer>,
    mulliken: GxtbMullikenGraph,
    _shell_params: wgpu::Buffer,
    _cpu_shell: wgpu::Buffer,
    _cpu_atom: wgpu::Buffer,
    pub(super) repulsion_atom: wgpu::Buffer,
    mulliken_dispatch: ResidentDispatch,
    repulsion: Option<GxtbResidentRepulsionGraph>,
    d4: Option<GxtbResidentD4Graph>,
    potential_dispatches: Box<[ResidentDispatch]>,
    external_field: Option<(wgpu::Buffer, ResidentElectricFieldParamsGpu)>,
    final_atom_scalar: wgpu::Buffer,
    final_atom_scalar_dispatch: ResidentDispatch,
}

impl GxtbResidentDensityFockGraph {

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_density_and_physics(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        density_beta: Option<&wgpu::Buffer>,
        mulliken_input: GxtbMullikenReferenceF32<'_>,
        repulsion_input: Option<GxtbResidentRepulsionInputF32<'_>>,
        d4_input: Option<GxtbResidentD4InputF32<'_>>,
        extra_energy: &wgpu::Buffer,
        repulsion_energy_slot: usize,
        d4_energy_slot: usize,
        external_field: Option<([[f32; 2]; 4], usize)>,
    ) -> Result<Self> {
        let mut graph = Self::new_with_density_impl(
            context,
            potential,
            fock,
            density,
            density_beta,
            mulliken_input,
            repulsion_input.map(|input| (input, extra_energy, repulsion_energy_slot)),
            d4_input.map(|input| (input, extra_energy, d4_energy_slot)),
        )?;
        if let Some((field, energy_slot)) = external_field {
            let geometry = potential.finite_plan.as_ref()
                .and_then(|plan| plan.geometry.upgrade())
                .ok_or_else(|| Error::InvalidInput("missing molecular field geometry".into()))?;
            if !field.iter().flatten().all(|value| value.is_finite())
                || graph.repulsion.is_none()
                || geometry.data.size() != super::gxtb_periodic::finite_geometry_bytes(potential.atom_count)
            {
                return Err(Error::InvalidInput("invalid molecular field or split coordinates".into()));
            }
            let params = ResidentElectricFieldParamsGpu {
                field: field.map(|v| v[0]),
                low: field.map(|v| v[1]),
                counts: [
                    to_u32(potential.atom_count, "electric field atom count")?,
                    to_u32(energy_slot, "electric field energy slot")?, 0, 0,
                ],
            };
            // Mutable per-calculation data must stay outside the shared uniform cache.
            let buffer = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SCF external electric field"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let dispatch = resident_dispatch(
                context, "resident electric field", "gxtb_resident_electric_field_main",
                &[
                    (0, &buffer), (1, &geometry.data),
                    (2, &graph.mulliken.atom_output), (3, &graph.repulsion_atom),
                    (4, &fock.atom_buffer), (5, extra_energy),
                ],
                [1, 1, 1],
            )?;
            // Repulsion resets the per-atom scalar before D4 and the field add to it.
            // The AES scalar must exclude the field from its bilinear energy.
            let mut dispatches = graph.potential_dispatches.into_vec();
            dispatches.insert(1, dispatch);
            graph.potential_dispatches = dispatches.into_boxed_slice();
            graph.external_field = Some((buffer, params));
        }
        Ok(graph)
    }

    pub(super) fn has_external_field(&self) -> bool {
        self.external_field.is_some()
    }

    pub(super) fn update_external_field(&mut self, context: &WebGpuContext, field: Option<[[f32; 2]; 4]>) {
        if let (Some((buffer, params)), Some(field)) = (self.external_field.as_mut(), field) {
            let value = field.map(|v| v[0]);
            let low = field.map(|v| v[1]);
            if params.field != value || params.low != low {
                params.field = value;
                params.low = low;
                context.write_buffer(buffer, 0, bytemuck::bytes_of(params));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_density_impl(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        density_beta: Option<&wgpu::Buffer>,
        mulliken_input: GxtbMullikenReferenceF32<'_>,
        repulsion_input: Option<(GxtbResidentRepulsionInputF32<'_>, &wgpu::Buffer, usize)>,
        d4_input: Option<(GxtbResidentD4InputF32<'_>, &wgpu::Buffer, usize)>,
    ) -> Result<Self> {
        if !matches!(fock.nspin, 1 | 2)
            || (fock.nspin == 2) != density_beta.is_some()
            || fock.n == 0
            || potential.shell_count != fock.shell_count
            || potential.atom_count != fock.atom_count
            || mulliken_input.reference_shell.len() != potential.shell_count
            || mulliken_input.reference_atom.len() != potential.atom_count
        {
            return Err(Error::InvalidInput(
                "resident density-to-Fock graph requires matching potential, Fock, and Mulliken extents"
                    .to_string(),
            ));
        }
        let density_buffer = density.clone();
        let density_beta_buffer = density_beta.cloned();
        let mulliken = context.prepare_gxtb_mulliken_graph_from_buffer(
            mulliken_input,
            fock.nspin,
            fock.n,
            fock._integral_buffer.clone(),
            fock.integral_record_count,
        )?;
        let shell_params_value = ResidentShellParamsGpu {
            counts: [
                to_u32(potential.shell_count, "resident direct shell count")?,
                to_u32(potential.atom_count, "resident direct atom count")?,
                u32::from(potential.has_third),
                u32::from(potential.has_spin),
            ],
            offsets0: potential.fused_shell_offsets0,
            offsets1: potential.fused_shell_offsets1,
            switch_values: potential.first_order_switch,
        };
        let shell_params =
            context.create_uniform("resident direct g-xTB shell params", &shell_params_value);
        let cpu_shell = context.create_storage_mutable(
            "resident direct g-xTB CPU residual shell potential",
            &vec![[0.0_f32; 4]; potential.shell_count],
        )?;
        let cpu_atom = context.create_storage_mutable(
            "resident direct g-xTB CPU residual atom potential",
            &vec![AtomPotentialGpu::zeroed(); potential.atom_count],
        )?;
        let repulsion_atom = context.create_mutable_readback_storage(
            "resident direct g-xTB repulsion atom energy and potential",
            &vec![[0.0_f32; 2]; potential.atom_count],
        )?;
        let mulliken_dispatch = resident_dispatch(
            context,
            "resident direct g-xTB Mulliken",
            "gxtb_resident_mulliken_indexed_main",
            &[
                (0, &mulliken.params),
                (1, &density_buffer),
                (2, density_beta_buffer.as_ref().unwrap_or(&density_buffer)),
                (3, &mulliken.integrals),
                (4, &mulliken.owners),
                (5, &mulliken.reference_shell),
                (6, &mulliken.reference_atom),
                (7, &mulliken.shell_output),
                (8, &mulliken.atom_output),
            ],
            mulliken.dispatch,
        )?;
        let repulsion = match repulsion_input {
            Some((input, extra_energy, energy_slot)) => {
                if input.atom_count != potential.atom_count {
                    return Err(Error::InvalidInput(
                        "resident density-to-Fock repulsion atom count differs from prepared potential"
                            .to_string(),
                    ));
                }
                Some(GxtbResidentRepulsionGraph::new(
                    context,
                    &mulliken.atom_output,
                    &repulsion_atom,
                    extra_energy,
                    energy_slot,
                    input,
                )?)
            }
            None => None,
        };
        let d4 = match d4_input {
            Some((input, extra_energy, energy_slot)) => {
                if input.atom_count != potential.atom_count {
                    return Err(Error::InvalidInput(
                        "resident density-to-Fock D4 atom count differs from prepared potential"
                            .to_string(),
                    ));
                }
                Some(GxtbResidentD4Graph::new(
                    context,
                    &mulliken.atom_output,
                    &repulsion_atom,
                    extra_energy,
                    energy_slot,
                    repulsion.is_some(),
                    input,
                )?)
            }
            None => None,
        };
        let atom_dispatch = if let Some(kernel) = potential.periodic_aes.as_ref() {
            resident_dispatch(
                context,
                "resident periodic Ewald atom potential",
                "gxtb_scf_periodic_atom_potential_main",
                &[
                    (0, &potential.aes_params),
                    (2, &mulliken.atom_output),
                    (4, kernel),
                    (5, &cpu_atom),
                    (6, &potential.aes_scalar_output),
                    (7, &fock.atom_buffer),
                ],
                [
                    div_ceil(to_u32(potential.atom_count, "periodic AES atom count")?, 64),
                    1,
                    1,
                ],
            )?
        } else {
            resident_dispatch(
                context,
                "resident direct g-xTB atom potential",
                "gxtb_scf_atom_potential_resident_main",
                &[
                    (0, &potential.aes_params),
                    (1, &potential.positions),
                    (2, &mulliken.atom_output),
                    (3, &potential.dipole_response),
                    (4, &potential.reference_distances),
                    (5, &cpu_atom),
                    (6, &potential.aes_scalar_output),
                    (7, &fock.atom_buffer),
                ],
                [
                    div_ceil(
                        to_u32(potential.atom_count, "resident direct atom count")?,
                        64,
                    ),
                    1,
                    1,
                ],
            )?
        };
        let shell_dispatch = resident_dispatch(
            context,
            "resident direct g-xTB shell potential",
            "gxtb_scf_shell_potential_resident_main",
            &[
                (0, &shell_params),
                (1, &mulliken.shell_output),
                (2, &mulliken.atom_output),
                (3, &potential.shell_to_atom),
                (4, &potential.fused_shell_static),
                (5, &cpu_shell),
                (6, &potential.aes_scalar_output),
                (7, &fock.shell_buffer),
                (8, &repulsion_atom),
            ],
            [
                div_ceil(
                    to_u32(potential.shell_count, "resident direct shell count")?,
                    64,
                ),
                1,
                1,
            ],
        )?;
        let final_atom_scalar = context
            .create_output::<f32>("resident final atom scalar potential", potential.atom_count)?;
        let final_atom_scalar_dispatch = resident_dispatch(
            context,
            "resident final atom scalar potential",
            "gxtb_resident_final_atom_scalar_main",
            &[
                (0, &shell_params),
                (1, &mulliken.shell_output),
                (2, &mulliken.atom_output),
                (3, &potential.shell_to_atom),
                (4, &potential.fused_shell_static),
                (5, &potential.aes_scalar_output),
                (6, &repulsion_atom),
                (7, &final_atom_scalar),
            ],
            [
                div_ceil(to_u32(potential.atom_count, "final atom count")?, 64),
                1,
                1,
            ],
        )?;
        Ok(Self {
            density: density_buffer,
            _density_beta: density_beta_buffer,
            mulliken,
            _shell_params: shell_params,
            _cpu_shell: cpu_shell,
            _cpu_atom: cpu_atom,
            repulsion_atom,
            mulliken_dispatch,
            repulsion,
            d4,
            potential_dispatches: vec![atom_dispatch, shell_dispatch].into_boxed_slice(),
            external_field: None,
            final_atom_scalar,
            final_atom_scalar_dispatch,
        })
    }

    pub(super) fn final_atom_scalar(&self) -> &wgpu::Buffer {
        &self.final_atom_scalar
    }

    pub(super) fn field_uniform(&self) -> Option<&wgpu::Buffer> {
        self.external_field.as_ref().map(|(buffer, _)| buffer)
    }

    pub(super) fn encode_final_atom_scalar(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let dispatch = &self.final_atom_scalar_dispatch;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident final atom scalar potential"),
            ..Default::default()
        });
        pass.set_pipeline(&dispatch.pipeline);
        pass.set_bind_group(0, &dispatch.bind_group, &[]);
        let [x, y, z] = dispatch.workgroups;
        pass.dispatch_workgroups(x, y, z);
        context.telemetry.record_dispatch();
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        &self.density
    }

    pub(super) fn mulliken(&self) -> &GxtbMullikenGraph {
        &self.mulliken
    }

    pub(super) fn append_dispatches(
        &self,
        fock: &GxtbScfFockResident,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        target.push(self.mulliken_dispatch.workgroups.into());
        if let Some(repulsion) = self.repulsion.as_ref() {
            repulsion.append_dispatches(target);
        }
        if let Some(d4) = self.d4.as_ref() {
            d4.append_dispatches(target);
        }
        target.extend(
            self.potential_dispatches
                .iter()
                .map(|dispatch| ResidentDispatchIndirectArgs::from(dispatch.workgroups)),
        );
        fock.append_dispatches(target)
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB density-to-Fock graph"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, fock, &mut pass, cursor)
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        pass.set_pipeline(&self.mulliken_dispatch.pipeline);
        pass.set_bind_group(0, &self.mulliken_dispatch.bind_group, &[]);
        cursor.dispatch(pass, self.mulliken_dispatch.workgroups);
        context.telemetry.record_dispatch();
        self.encode_potential_in_pass_with_cursor(context, fock, pass, cursor)
    }

    // EEQBC/SAD seeds supply populations independently of their initial density.
    // Subsequent cycles reach this same producer after the Mulliken projection.
    pub(super) fn encode_potential_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        if let Some(repulsion) = self.repulsion.as_ref() {
            repulsion.encode_in_pass_with_cursor(context, pass, cursor);
        }
        if let Some(d4) = self.d4.as_ref() {
            d4.encode_in_pass_with_cursor(context, pass, cursor);
        }
        for dispatch in self.potential_dispatches.iter() {
            pass.set_pipeline(&dispatch.pipeline);
            pass.set_bind_group(0, &dispatch.bind_group, &[]);
            cursor.dispatch(pass, dispatch.workgroups);
            context.telemetry.record_dispatch();
        }
        fock.encode_in_pass_with_cursor(context, pass, cursor)
    }

}

impl WebGpuContext {
    pub(crate) fn clear_gxtb_resident_density_fock(&self) {
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}
