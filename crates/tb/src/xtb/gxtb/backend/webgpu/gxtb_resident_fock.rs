use super::super::{
    GxtbMullikenInputF32, GxtbMullikenReferenceF32, GxtbResidentDensityFockOutputF32,
    GxtbScfFockOutputF32,
};
use super::gxtb_mulliken::{decode_mulliken_state, GxtbMullikenGraph};
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_resident_d4::{GxtbResidentD4Graph, GxtbResidentD4InputF32};
use super::gxtb_resident_repulsion::{GxtbResidentRepulsionGraph, GxtbResidentRepulsionInputF32};
use super::gxtb_scf::{AtomPotentialGpu, GxtbScfFockResident};
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "gxtb_resident_electric_field_tests.rs"]
mod electric_field_tests;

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
    field: [f32; 4],
    counts: [u32; 4],
}

fn mulliken_signature(input: GxtbMullikenReferenceF32<'_>) -> u64 {
    #[inline]
    fn mix(state: &mut u64, value: u64) {
        *state ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15).rotate_left(17);
        *state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    let mut state = 0x1319_8a2e_0370_7344_u64;
    for &value in input.reference_shell.iter().chain(input.reference_atom) {
        mix(&mut state, u64::from(value.to_bits()));
    }
    for &value in input.ao_to_shell.iter().chain(input.ao_to_atom) {
        mix(&mut state, u64::from(value));
    }
    state
}

pub(super) struct GxtbResidentDensityFockGraph {
    potential_signature: u64,
    fock_signature: u64,
    mulliken_signature: u64,
    n: usize,
    shell_count: usize,
    atom_count: usize,
    density: wgpu::Buffer,
    density_beta: Option<wgpu::Buffer>,
    mulliken: GxtbMullikenGraph,
    _shell_params: wgpu::Buffer,
    cpu_shell: wgpu::Buffer,
    cpu_atom: wgpu::Buffer,
    host_cpu_shell: Box<[[f32; 4]]>,
    host_cpu_atom: Box<[AtomPotentialGpu]>,
    _repulsion_atom: wgpu::Buffer,
    mulliken_dispatch: ResidentDispatch,
    repulsion: Option<GxtbResidentRepulsionGraph>,
    d4: Option<GxtbResidentD4Graph>,
    potential_dispatches: Box<[ResidentDispatch]>,
    external_field: Option<(wgpu::Buffer, ResidentElectricFieldParamsGpu)>,
    final_atom_scalar: wgpu::Buffer,
    final_atom_scalar_dispatch: ResidentDispatch,
}

impl GxtbResidentDensityFockGraph {
    pub(super) fn matches(
        &self,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        signature: u64,
    ) -> bool {
        self.potential_signature == potential.signature
            && self.fock_signature == fock.signature
            && self.mulliken_signature == signature
            && self.n == fock.n
            && self.shell_count == potential.shell_count
            && self.atom_count == potential.atom_count
            && self.density_beta.is_some() == (fock.nspin == 2)
    }

    fn new(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &[f32],
        mulliken_input: GxtbMullikenInputF32<'_>,
    ) -> Result<Self> {
        let square = fock.n.checked_mul(fock.n).ok_or_else(|| {
            Error::InvalidInput("resident density-to-Fock AO-square overflows usize".to_string())
        })?;
        if density.len() != square || !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident density-to-Fock initial density is inconsistent or non-finite"
                    .to_string(),
            ));
        }
        let density_buffer =
            context.create_mutable_storage("resident g-xTB authoritative density", density)?;
        Self::new_with_density(context, potential, fock, &density_buffer, mulliken_input)
    }

    pub(super) fn new_with_density(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        mulliken_input: GxtbMullikenInputF32<'_>,
    ) -> Result<Self> {
        Self::new_with_density_impl(
            context,
            potential,
            fock,
            density,
            None,
            mulliken_input.reference(),
            None,
            None,
        )
    }

    pub(super) fn new_with_density_and_repulsion(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        mulliken_input: GxtbMullikenInputF32<'_>,
        repulsion_input: GxtbResidentRepulsionInputF32<'_>,
        extra_energy: &wgpu::Buffer,
        energy_slot: usize,
    ) -> Result<Self> {
        Self::new_with_density_impl(
            context,
            potential,
            fock,
            density,
            None,
            mulliken_input.reference(),
            Some((repulsion_input, extra_energy, energy_slot)),
            None,
        )
    }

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
        external_field: Option<([f32; 3], usize)>,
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
            if !field.iter().all(|value| value.is_finite()) {
                return Err(Error::InvalidInput("resident electric field must be finite".into()));
            }
            let params = ResidentElectricFieldParamsGpu {
                field: [field[0], field[1], field[2], 0.0],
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
                    (0, &buffer), (1, &potential.positions),
                    (2, &graph.mulliken.atom_output), (3, &potential.aes_scalar_output),
                    (4, &fock.atom_buffer), (5, extra_energy),
                ],
                [1, 1, 1],
            )?;
            // AES first, then the external field, then vat-to-vsh assembly.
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

    pub(super) fn update_external_field(&mut self, context: &WebGpuContext, field: Option<[f32; 3]>) {
        if let (Some((buffer, params)), Some(field)) = (self.external_field.as_mut(), field) {
            let value = [field[0], field[1], field[2], 0.0];
            if params.field != value {
                params.field = value;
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
            "gxtb_resident_mulliken_main",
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
            potential_signature: potential.signature,
            fock_signature: fock.signature,
            mulliken_signature: mulliken_signature(mulliken_input),
            n: fock.n,
            shell_count: potential.shell_count,
            atom_count: potential.atom_count,
            density: density_buffer,
            density_beta: density_beta_buffer,
            mulliken,
            _shell_params: shell_params,
            cpu_shell,
            cpu_atom,
            host_cpu_shell: vec![[0.0_f32; 4]; potential.shell_count].into_boxed_slice(),
            host_cpu_atom: vec![AtomPotentialGpu::zeroed(); potential.atom_count]
                .into_boxed_slice(),
            _repulsion_atom: repulsion_atom,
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

    pub(super) fn density_beta(&self) -> Option<&wgpu::Buffer> {
        self.density_beta.as_ref()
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

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, fock, encoder, &mut cursor)
    }

    pub(super) fn cpu_shell(&self) -> &wgpu::Buffer {
        &self.cpu_shell
    }

    pub(super) fn cpu_atom(&self) -> &wgpu::Buffer {
        &self.cpu_atom
    }

    pub(super) fn repulsion_atom(&self) -> &wgpu::Buffer {
        &self._repulsion_atom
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

    pub(super) fn encode_in_pass(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        pass: &mut wgpu::ComputePass<'_>,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_in_pass_with_cursor(context, fock, pass, &mut cursor)
    }

    pub(super) fn pack_cpu_residual(
        &mut self,
        shell_potential: &[[f32; 2]],
        atom_dipole_potential: &[[[f32; 3]; 2]],
        atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<()> {
        if shell_potential.len() != self.shell_count
            || atom_dipole_potential.len() != self.atom_count
            || atom_quadrupole_potential.len() != self.atom_count
            || !shell_potential
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || !atom_dipole_potential
                .iter()
                .flatten()
                .flatten()
                .chain(atom_quadrupole_potential.iter().flatten().flatten())
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident density-to-Fock CPU residual potentials are inconsistent or non-finite"
                    .to_string(),
            ));
        }
        for (packed, value) in self.host_cpu_shell.iter_mut().zip(shell_potential) {
            *packed = [value[0], value[1], 0.0, 0.0];
        }
        for (((packed, dipole), quadrupole), _) in self
            .host_cpu_atom
            .iter_mut()
            .zip(atom_dipole_potential)
            .zip(atom_quadrupole_potential)
            .zip(0..self.atom_count)
        {
            *packed = AtomPotentialGpu {
                dipole_charge: [dipole[0][0], dipole[0][1], dipole[0][2], 0.0],
                dipole_magnet: [dipole[1][0], dipole[1][1], dipole[1][2], 0.0],
                quadrupole_charge0: [
                    quadrupole[0][0],
                    quadrupole[0][1],
                    quadrupole[0][2],
                    quadrupole[0][3],
                ],
                quadrupole_charge1: [quadrupole[0][4], quadrupole[0][5], 0.0, 0.0],
                quadrupole_magnet0: [
                    quadrupole[1][0],
                    quadrupole[1][1],
                    quadrupole[1][2],
                    quadrupole[1][3],
                ],
                quadrupole_magnet1: [quadrupole[1][4], quadrupole[1][5], 0.0, 0.0],
            };
        }
        Ok(())
    }
}

impl WebGpuContext {
    pub(crate) fn clear_gxtb_resident_density_fock(&self) {
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Build restricted g-xTB Fock directly from an AO density. Mulliken state,
    /// first- through fourth-order potentials, AES, and Fock lowering remain on
    /// the device in one command submission.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gxtb_resident_density_fock_f32(
        &self,
        density: &[f32],
        mulliken_input: GxtbMullikenInputF32<'_>,
        cpu_shell_potential: &[[f32; 2]],
        cpu_atom_dipole_potential: &[[[f32; 3]; 2]],
        cpu_atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<GxtbResidentDensityFockOutputF32> {
        let potential_guard = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = potential_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident density-to-Fock potential state is absent".to_string())
        })?;
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident density-to-Fock Fock state is absent".to_string())
        })?;
        let signature = mulliken_signature(mulliken_input.reference());
        let square = fock.n.checked_mul(fock.n).ok_or_else(|| {
            Error::InvalidInput("resident density-to-Fock AO-square overflows usize".to_string())
        })?;
        if density.len() != square || !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident density-to-Fock density is inconsistent or non-finite".to_string(),
            ));
        }
        let mut graph_guard = self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = graph_guard
            .as_ref()
            .map(|graph| !graph.matches(potential, fock, signature))
            .unwrap_or(true);
        if rebuild {
            *graph_guard = Some(GxtbResidentDensityFockGraph::new(
                self,
                potential,
                fock,
                density,
                mulliken_input,
            )?);
        }
        let graph = graph_guard
            .as_mut()
            .expect("resident density-to-Fock graph initialized above");
        graph.pack_cpu_residual(
            cpu_shell_potential,
            cpu_atom_dipole_potential,
            cpu_atom_quadrupole_potential,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident g-xTB density-to-Fock graph"),
            });
        {
            let mut belt = self
                .upload_belt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &graph.density,
                0,
                bytemuck::cast_slice(density),
            )?;
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &graph.cpu_shell,
                0,
                bytemuck::cast_slice(&graph.host_cpu_shell),
            )?;
            self.encode_upload(
                &mut belt,
                &mut encoder,
                &graph.cpu_atom,
                0,
                bytemuck::cast_slice(&graph.host_cpu_atom),
            )?;
            belt.finish_and_recall_on_submit(&encoder);
        }
        graph.encode(self, fock, &mut encoder)?;
        let sources = [
            (&fock.alpha_output, square * size_of::<f32>()),
            (
                &graph.mulliken.shell_output,
                graph.mulliken.shell_count * size_of::<[f32; 4]>(),
            ),
            (
                &graph.mulliken.atom_output,
                graph.mulliken.atom_count * size_of::<super::gxtb_mulliken::AtomMullikenStateGpu>(),
            ),
        ];
        self.begin_readback_many_static(
            encoder,
            &sources,
            "resident g-xTB density-to-Fock outputs",
        )?
        .wait_decode(|slices| {
            Ok(GxtbResidentDensityFockOutputF32 {
                fock: GxtbScfFockOutputF32 {
                    alpha: pod_vec_from_bytes::<f32>(
                        slices[0],
                        square,
                        "resident direct alpha Fock",
                    )?,
                    beta: None,
                },
                mulliken: decode_mulliken_state(
                    slices[1],
                    slices[2],
                    graph.mulliken.shell_count,
                    graph.mulliken.atom_count,
                )?,
            })
        })
    }
}
