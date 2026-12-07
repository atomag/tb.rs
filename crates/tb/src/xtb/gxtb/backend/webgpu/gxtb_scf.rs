use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FockParamsGpu {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DirectedIntegralGpu {
    overlap: f32,
    dipole: [f32; 3],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 2],
}
const _: () = assert!(size_of::<DirectedIntegralGpu>() == 40);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AoOwnerGpu {
    atom: u32,
    shell: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct AtomPotentialGpu {
    pub(super) dipole_charge: [f32; 4],
    pub(super) dipole_magnet: [f32; 4],
    pub(super) quadrupole_charge0: [f32; 4],
    pub(super) quadrupole_charge1: [f32; 4],
    pub(super) quadrupole_magnet0: [f32; 4],
    pub(super) quadrupole_magnet1: [f32; 4],
}

pub(super) struct GxtbScfFockResident {
    pub(super) signature: u64,
    pub(super) n: usize,
    pub(super) nspin: usize,
    pub(super) shell_count: usize,
    pub(super) atom_count: usize,
    pub(super) _params_buffer: wgpu::Buffer,
    pub(super) _h0_buffer: wgpu::Buffer,
    pub(super) overlap_buffer: wgpu::Buffer,
    pub(super) kfock_overlap_tiles: super::gxtb_kfock::KfockOverlapSupport,
    pub(super) _integral_buffer: wgpu::Buffer,
    pub(super) integral_record_count: usize,
    pub(super) _owner_buffer: wgpu::Buffer,
    pub(super) shell_buffer: wgpu::Buffer,
    pub(super) atom_buffer: wgpu::Buffer,
    pub(super) alpha_output: wgpu::Buffer,
    pub(super) beta_output: wgpu::Buffer,
    pub(super) orthogonalizer: Option<(wgpu::Buffer, wgpu::Buffer)>,
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
}

impl GxtbScfFockResident {
    fn dispatch_workgroups(&self) -> Result<[u32; 3]> {
        let groups = div_ceil(to_u32(self.n, "resident SCF Fock AO dimension")?, 8);
        Ok([groups, groups, 1])
    }

    pub(super) fn append_dispatches(
        &self,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        target.push(self.dispatch_workgroups()?.into());
        Ok(())
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, self.dispatch_workgroups()?);
        context.telemetry.record_dispatch();
        Ok(())
    }

    pub(super) fn alpha_fock(&self) -> &wgpu::Buffer {
        &self.alpha_output
    }

    pub(super) fn beta_fock(&self) -> &wgpu::Buffer {
        &self.beta_output
    }
}

impl WebGpuContext {
    pub(crate) fn gxtb_scf_fock_resident_matches(
        &self,
        signature: u64,
        n: usize,
        nspin: usize,
        shell_count: usize,
        atom_count: usize,
    ) -> bool {
        self.gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|resident| {
                resident.signature == signature
                    && resident.n == n
                    && resident.nspin == nspin
                    && resident.shell_count == shell_count
                    && resident.atom_count == atom_count
            })
            .unwrap_or(false)
    }

    /// Upload geometry-static Fock data once and retain its bind group and output buffers.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_gxtb_scf_fock_resident_f32(
        &self,
        h0: &[f32],
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        signature: u64,
        nspin: usize,
        n: usize,
        shell_count: usize,
        atom_count: usize,
    ) -> Result<()> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU resident SCF Fock extent overflows".to_string())
        })?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || shell_count == 0
            || atom_count == 0
            || h0.len() != square
            || overlap.len() != square
            || dipole_integrals.len() != 3 * square
            || quadrupole_integrals.len() != 6 * square
            || ao_to_atom.len() != n
            || ao_to_shell.len() != n
            || !h0
                .iter()
                .chain(overlap)
                .chain(dipole_integrals)
                .chain(quadrupole_integrals)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU resident SCF Fock static inputs are inconsistent".to_string(),
            ));
        }
        for ao in 0..n {
            if ao_to_atom[ao] as usize >= atom_count || ao_to_shell[ao] as usize >= shell_count {
                return Err(Error::InvalidInput(format!(
                    "WebGPU resident SCF Fock AO {ao} owner is out of bounds"
                )));
            }
        }
        let packed_integrals = (0..square)
            .map(|index| DirectedIntegralGpu {
                overlap: overlap[index],
                dipole: [
                    dipole_integrals[index],
                    dipole_integrals[square + index],
                    dipole_integrals[2 * square + index],
                ],
                quadrupole0: [
                    quadrupole_integrals[index],
                    quadrupole_integrals[square + index],
                    quadrupole_integrals[2 * square + index],
                    quadrupole_integrals[3 * square + index],
                ],
                quadrupole1: [
                    quadrupole_integrals[4 * square + index],
                    quadrupole_integrals[5 * square + index],
                ],
            })
            .collect::<Vec<_>>();
        let one_electron = super::gxtb_prepared::GxtbOneElectronResident {
            nao: n,
            hamiltonian: self.create_storage("g-xTB resident SCF Fock H0", h0)?,
            periodic_geometry: None,
            overlap: self.create_storage("g-xTB resident SCF overlap", overlap)?,
            integrals: self
                .create_storage("g-xTB resident SCF Fock integrals", &packed_integrals)?,
            integral_tiles: None,
        };
        self.prepare_gxtb_scf_fock_from_buffers_f32(
            one_electron,
            ao_to_atom,
            ao_to_shell,
            signature,
            nspin,
            shell_count,
            atom_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_gxtb_scf_fock_from_buffers_f32(
        &self,
        one_electron: super::gxtb_prepared::GxtbOneElectronResident,
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        signature: u64,
        nspin: usize,
        shell_count: usize,
        atom_count: usize,
    ) -> Result<()> {
        let integral_record_count = one_electron.integral_record_count();
        let support = match one_electron.integral_tiles.as_deref() {
            Some(tiles) => super::gxtb_kfock::kfock_sparse_integral_tiles(tiles)?,
            None => super::gxtb_kfock::kfock_full_overlap_tiles(one_electron.nao)?,
        };
        let kfock_overlap_tiles = super::gxtb_kfock::kfock_overlap_support(
            self, one_electron.nao, &support)?;
        let super::gxtb_prepared::GxtbOneElectronResident {
            nao: n,
            hamiltonian: h0_buffer,
            overlap: overlap_buffer,
            integrals: integral_buffer,
            ..
        } = one_electron;
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("resident SCF buffer extent overflows".into()))?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || shell_count == 0
            || atom_count == 0
            || h0_buffer.size() != (square * size_of::<f32>()) as u64
            || overlap_buffer.size() != (square * size_of::<f32>()) as u64
            || integral_buffer.size() != (integral_record_count * size_of::<DirectedIntegralGpu>()) as u64
            || ao_to_atom.len() != n
            || ao_to_shell.len() != n
            || ao_to_atom.iter().any(|&atom| atom as usize >= atom_count)
            || ao_to_shell
                .iter()
                .any(|&shell| shell as usize >= shell_count)
        {
            return Err(Error::InvalidInput(
                "resident SCF device buffers have inconsistent extents".into(),
            ));
        }
        if let Some(previous) = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            previous.retain_algebra(self);
        }
        self.clear_gxtb_resident_density_fock();
        let owners = ao_to_atom
            .iter()
            .zip(ao_to_shell)
            .map(|(&atom, &shell)| AoOwnerGpu {
                atom,
                shell,
                reserved0: 0,
                reserved1: 0,
            })
            .collect::<Vec<_>>();
        let params = FockParamsGpu {
            n: to_u32(n, "resident SCF Fock AO dimension")?,
            nspin: to_u32(nspin, "resident SCF Fock spin count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB resident SCF Fock params", &params);
        let owner_buffer = self.create_storage("g-xTB resident SCF Fock AO owners", &owners)?;
        let shell_buffer = self.create_mutable_readback_storage(
            "g-xTB resident SCF Fock shell potential",
            &vec![[0.0_f32; 4]; shell_count],
        )?;
        let atom_buffer = self.create_mutable_readback_storage(
            "g-xTB resident SCF Fock atom potential",
            &vec![AtomPotentialGpu::zeroed(); atom_count],
        )?;
        let alpha_output = self.create_output::<f32>("g-xTB resident SCF alpha Fock", square)?;
        let beta_len = if nspin == 2 { square } else { 1 };
        let beta_output = self.create_output::<f32>("g-xTB resident SCF beta Fock", beta_len)?;
        let pipeline = self.pipeline(find_kernel("gxtb_scf_fock_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("g-xTB resident SCF Fock"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h0_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: integral_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: owner_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: shell_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: atom_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: alpha_output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: beta_output.as_entire_binding(),
                },
            ],
        });
        *self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(GxtbScfFockResident {
            signature,
            n,
            nspin,
            shell_count,
            atom_count,
            _params_buffer: params_buffer,
            _h0_buffer: h0_buffer,
            overlap_buffer,
            kfock_overlap_tiles,
            _integral_buffer: integral_buffer,
            integral_record_count,
            _owner_buffer: owner_buffer,
            shell_buffer,
            atom_buffer,
            alpha_output,
            beta_output,
            orthogonalizer: None,
            pipeline,
            bind_group,
        });
        Ok(())
    }
}
