use super::super::{GxtbMullikenInputF32, GxtbResidentDensityFockOutputF32, GxtbScfFockOutputF32};
use super::gxtb_mulliken::{decode_mulliken_state, GxtbMullikenGraph};
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_scf::{AtomPotentialGpu, GxtbScfFockResident};
use super::resident_subspace::{resident_dispatch, ResidentDispatch};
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

fn mulliken_signature(input: GxtbMullikenInputF32<'_>) -> u64 {
    #[inline]
    fn mix(state: &mut u64, value: u64) {
        *state ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15).rotate_left(17);
        *state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    let mut state = 0x1319_8a2e_0370_7344_u64;
    for &value in input
        .overlap
        .iter()
        .chain(input.dipole_integrals)
        .chain(input.quadrupole_integrals)
        .chain(input.reference_shell)
        .chain(input.reference_atom)
    {
        mix(&mut state, u64::from(value.to_bits()));
    }
    for &value in input.ao_to_shell.iter().chain(input.ao_to_atom) {
        mix(&mut state, u64::from(value));
    }
    state
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GxtbResidentDensityFockGraph {
    potential_signature: u64,
    fock_signature: u64,
    mulliken_signature: u64,
    n: usize,
    shell_count: usize,
    atom_count: usize,
    density: wgpu::Buffer,
    mulliken: GxtbMullikenGraph,
    _shell_params: wgpu::Buffer,
    cpu_shell: wgpu::Buffer,
    cpu_atom: wgpu::Buffer,
    host_cpu_shell: Box<[[f32; 4]]>,
    host_cpu_atom: Box<[AtomPotentialGpu]>,
    dispatches: Box<[ResidentDispatch]>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GxtbResidentDensityFockGraph {
    fn matches(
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
            && fock.nspin == 1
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
        if fock.nspin != 1
            || fock.n == 0
            || potential.shell_count != fock.shell_count
            || potential.atom_count != fock.atom_count
            || mulliken_input.reference_shell.len() != potential.shell_count
            || mulliken_input.reference_atom.len() != potential.atom_count
        {
            return Err(Error::InvalidInput(
                "resident density-to-Fock graph requires matching restricted potential, Fock, and Mulliken extents"
                    .to_string(),
            ));
        }
        let density_buffer = density.clone();
        let mulliken = context.prepare_gxtb_mulliken_graph(mulliken_input, 1, fock.n)?;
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
        let mulliken_dispatch = resident_dispatch(
            context,
            "resident direct g-xTB Mulliken",
            "gxtb_resident_mulliken_main",
            &[
                (0, &mulliken.params),
                (1, &density_buffer),
                (2, &density_buffer),
                (3, &mulliken.integrals),
                (4, &mulliken.owners),
                (5, &mulliken.reference_shell),
                (6, &mulliken.reference_atom),
                (7, &mulliken.shell_output),
                (8, &mulliken.atom_output),
            ],
            mulliken.dispatch,
        )?;
        let atom_dispatch = resident_dispatch(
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
        )?;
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
        Ok(Self {
            potential_signature: potential.signature,
            fock_signature: fock.signature,
            mulliken_signature: mulliken_signature(mulliken_input),
            n: fock.n,
            shell_count: potential.shell_count,
            atom_count: potential.atom_count,
            density: density_buffer,
            mulliken,
            _shell_params: shell_params,
            cpu_shell,
            cpu_atom,
            host_cpu_shell: vec![[0.0_f32; 4]; potential.shell_count].into_boxed_slice(),
            host_cpu_atom: vec![AtomPotentialGpu::zeroed(); potential.atom_count]
                .into_boxed_slice(),
            dispatches: vec![mulliken_dispatch, atom_dispatch, shell_dispatch].into_boxed_slice(),
        })
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        &self.density
    }

    pub(super) fn mulliken(&self) -> &GxtbMullikenGraph {
        &self.mulliken
    }

    pub(super) fn encode_mulliken_in_pass(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        let dispatch = &self.dispatches[0];
        pass.set_pipeline(&dispatch.pipeline);
        pass.set_bind_group(0, &dispatch.bind_group, &[]);
        pass.dispatch_workgroups(
            dispatch.workgroups[0],
            dispatch.workgroups[1],
            dispatch.workgroups[2],
        );
        context.telemetry.record_dispatch();
    }

    pub(super) fn encode_potential_fock_in_pass(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        pass: &mut wgpu::ComputePass<'_>,
    ) -> Result<()> {
        for dispatch in self.dispatches.iter().skip(1) {
            pass.set_pipeline(&dispatch.pipeline);
            pass.set_bind_group(0, &dispatch.bind_group, &[]);
            pass.dispatch_workgroups(
                dispatch.workgroups[0],
                dispatch.workgroups[1],
                dispatch.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
        pass.set_pipeline(&fock.pipeline);
        pass.set_bind_group(0, &fock.bind_group, &[]);
        pass.dispatch_workgroups(
            div_ceil(to_u32(fock.n, "resident direct Fock dimension")?, 8),
            div_ceil(to_u32(fock.n, "resident direct Fock dimension")?, 8),
            1,
        );
        context.telemetry.record_dispatch();
        Ok(())
    }

    pub(super) fn encode_in_pass(
        &self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        pass: &mut wgpu::ComputePass<'_>,
    ) -> Result<()> {
        self.encode_mulliken_in_pass(context, pass);
        self.encode_potential_fock_in_pass(context, fock, pass)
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

    pub(super) fn encode_cpu_residual_uploads(
        &self,
        context: &WebGpuContext,
        belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        context.encode_upload(
            belt,
            encoder,
            &self.cpu_shell,
            0,
            bytemuck::cast_slice(&self.host_cpu_shell),
        )?;
        context.encode_upload(
            belt,
            encoder,
            &self.cpu_atom,
            0,
            bytemuck::cast_slice(&self.host_cpu_atom),
        )?;
        Ok(())
    }
}

impl WebGpuContext {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn clear_gxtb_resident_density_fock(&self) {
        *self
            .gxtb_resident_density_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Build restricted g-xTB Fock directly from an AO density. Mulliken state,
    /// first- through fourth-order potentials, AES, and Fock lowering remain on
    /// the device in one command submission.
    #[cfg(not(target_arch = "wasm32"))]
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
        let signature = mulliken_signature(mulliken_input);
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
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident g-xTB density-to-Fock graph"),
                ..Default::default()
            });
            graph.encode_in_pass(self, fock, &mut pass)?;
        }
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
