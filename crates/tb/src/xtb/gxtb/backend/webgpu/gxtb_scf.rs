use super::super::{
    GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesPotentialF32, GxtbAesWeightsF32, GxtbScfFockOutputF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct AesParamsGpu {
    pub(super) atom_count: u32,
    pub(super) reserved0: u32,
    pub(super) reserved1: u32,
    pub(super) reserved2: u32,
    pub(super) amplitudes: [f32; 4],
    pub(super) slopes: [f32; 4],
    pub(super) weights0: [f32; 4],
    pub(super) weights1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct AesAtomGpu {
    pub(super) charge_response: [f32; 4],
    pub(super) dipole: [f32; 4],
    pub(super) quadrupole0: [f32; 4],
    pub(super) quadrupole1: [f32; 4],
}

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

    pub(super) fn encode_in_pass(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_in_pass_with_cursor(context, pass, &mut cursor)
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g-xTB resident SCF Fock"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor)
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor)
    }

    pub(super) fn alpha_fock(&self) -> &wgpu::Buffer {
        &self.alpha_output
    }

    pub(super) fn beta_fock(&self) -> &wgpu::Buffer {
        &self.beta_output
    }
}

/// Submitted resident Fock work joined after independent CPU contributions finish.
enum GxtbScfFockTicketLayout {
    Base { square: usize, nspin: usize },
    RestrictedGeneration { square: usize, shell_count: usize },
}

pub(crate) struct GxtbScfFockTicket {
    readback: ReadbackTicket,
    layout: GxtbScfFockTicketLayout,
}

impl GxtbScfFockTicket {
    pub(super) fn new(readback: ReadbackTicket, square: usize, nspin: usize) -> Self {
        Self {
            readback,
            layout: GxtbScfFockTicketLayout::Base { square, nspin },
        }
    }

    pub(super) fn new_restricted_generation(
        readback: ReadbackTicket,
        square: usize,
        shell_count: usize,
    ) -> Self {
        Self {
            readback,
            layout: GxtbScfFockTicketLayout::RestrictedGeneration {
                square,
                shell_count,
            },
        }
    }

    pub(crate) fn owns_dense_exchange(&self) -> bool {
        matches!(
            self.layout,
            GxtbScfFockTicketLayout::RestrictedGeneration { .. }
        )
    }

    pub(crate) fn settle_restricted_generation(&mut self) -> Result<(f64, Vec<f64>)> {
        let GxtbScfFockTicketLayout::RestrictedGeneration { shell_count, .. } = self.layout else {
            return Err(Error::InvalidInput(
                "base WebGPU Fock ticket has no dense-exchange generation to settle".to_string(),
            ));
        };
        self.readback.settle_decode(|slices| {
            let response = pod_slice_from_bytes::<f32>(
                slices[1],
                shell_count,
                "resident KFOCK scalar response",
            )?
            .iter()
            .copied()
            .map(f64::from)
            .collect();
            let energy = pod_slice_from_bytes::<f32>(slices[2], 2, "resident KFOCK energy")?;
            Ok((f64::from(energy[0]) + f64::from(energy[1]), response))
        })
    }

    pub(crate) fn settle_with<R>(
        &mut self,
        inspect: impl FnOnce(&[f32], Option<&[f32]>) -> Result<R>,
    ) -> Result<R> {
        match self.layout {
            GxtbScfFockTicketLayout::Base { square, nspin } => self.readback.settle_decode(|slices| {
                let alpha = pod_slice_from_bytes::<f32>(
                    slices[0],
                    square,
                    "g-xTB resident SCF alpha Fock",
                )?;
                let beta = if nspin == 2 {
                    Some(pod_slice_from_bytes::<f32>(
                        slices[1],
                        square,
                        "g-xTB resident SCF beta Fock",
                    )?)
                } else {
                    None
                };
                inspect(alpha, beta)
            }),
            GxtbScfFockTicketLayout::RestrictedGeneration { square, .. } => {
                self.readback.settle_decode(|slices| {
                    let complete = pod_slice_from_bytes::<f32>(
                        slices[0],
                        square,
                        "g-xTB resident complete generation Fock",
                    )?;
                    inspect(complete, None)
                })
            }
        }
    }

    pub(crate) fn finish_with<R>(
        self,
        consume: impl FnOnce(&[f32], Option<&[f32]>) -> Result<R>,
    ) -> Result<R> {
        match self.layout {
            GxtbScfFockTicketLayout::Base { square, nspin } => self.readback.finish(|slices| {
                let alpha = pod_slice_from_bytes::<f32>(
                    slices[0],
                    square,
                    "g-xTB resident SCF alpha Fock",
                )?;
                let beta = if nspin == 2 {
                    Some(pod_slice_from_bytes::<f32>(
                        slices[1],
                        square,
                        "g-xTB resident SCF beta Fock",
                    )?)
                } else {
                    None
                };
                consume(alpha, beta)
            }),
            GxtbScfFockTicketLayout::RestrictedGeneration { square, .. } => {
                self.readback.finish(|slices| {
                    let complete = pod_slice_from_bytes::<f32>(
                        slices[0],
                        square,
                        "g-xTB resident complete generation Fock",
                    )?;
                    consume(complete, None)
                })
            }
        }
    }

    pub(crate) fn finish(self) -> Result<GxtbScfFockOutputF32> {
        self.finish_with(|alpha, beta| {
            Ok(GxtbScfFockOutputF32 {
                alpha: alpha.to_vec(),
                beta: beta.map(<[f32]>::to_vec),
            })
        })
    }

    pub(crate) fn finish_discard(self) -> Result<()> {
        self.readback.finish_discard()
    }
}

fn all_finite(values: impl IntoIterator<Item = f32>) -> bool {
    values.into_iter().all(f32::is_finite)
}

impl WebGpuContext {
    /// Evaluate the finite SI Eq. 116/117 AES potential without atomics.
    pub(crate) fn gxtb_aes_atom_potential_f32(
        &self,
        positions: &[[f32; 3]],
        atoms: &[GxtbAesAtomF32],
        reference_distances: &[f32],
        damping: GxtbAesDampingF32,
        weights: GxtbAesWeightsF32,
    ) -> Result<GxtbAesPotentialF32> {
        let nat = positions.len();
        if nat == 0
            || atoms.len() != nat
            || reference_distances.len() != nat * nat
            || !positions.iter().flatten().all(|value| value.is_finite())
            || !reference_distances.iter().all(|value| value.is_finite())
            || !all_finite(damping.amplitudes.into_iter().chain(damping.slopes).chain([
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
                weights.quadrupole_quadrupole,
            ]))
        {
            return Err(Error::InvalidInput(
                "WebGPU AES potential requires equal nonempty finite atom arrays and parameters"
                    .to_string(),
            ));
        }
        if !atoms.iter().all(|atom| {
            atom.charge.is_finite()
                && atom.dipole_response.is_finite()
                && atom
                    .dipole
                    .iter()
                    .chain(&atom.quadrupole)
                    .all(|value| value.is_finite())
        }) {
            return Err(Error::InvalidInput(
                "WebGPU AES potential atom data contains a non-finite value".to_string(),
            ));
        }

        let params = AesParamsGpu {
            atom_count: to_u32(nat, "AES atom count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            amplitudes: damping.amplitudes,
            slopes: damping.slopes,
            weights0: [
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
            ],
            weights1: [weights.quadrupole_quadrupole, 0.0, 0.0, 0.0],
        };
        let packed_positions = positions
            .iter()
            .map(|value| [value[0], value[1], value[2], 0.0])
            .collect::<Vec<_>>();
        let packed_atoms = atoms
            .iter()
            .map(|atom| AesAtomGpu {
                charge_response: [atom.charge, atom.dipole_response, 0.0, 0.0],
                dipole: [atom.dipole[0], atom.dipole[1], atom.dipole[2], 0.0],
                quadrupole0: [
                    atom.quadrupole[0],
                    atom.quadrupole[1],
                    atom.quadrupole[2],
                    atom.quadrupole[3],
                ],
                quadrupole1: [atom.quadrupole[4], atom.quadrupole[5], 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let params_buffer = self.create_uniform("g-xTB AES potential params", &params);
        let positions_buffer =
            self.create_storage("g-xTB AES potential positions", &packed_positions)?;
        let atoms_buffer = self.create_storage("g-xTB AES potential atoms", &packed_atoms)?;
        let reference_buffer = self.create_storage(
            "g-xTB AES potential reference distances",
            reference_distances,
        )?;
        let scalar_output = self.create_output::<f32>("g-xTB AES scalar potential", nat)?;
        let dipole_output = self.create_output::<[f32; 4]>("g-xTB AES dipole potential", nat)?;
        let quadrupole0_output =
            self.create_output::<[f32; 4]>("g-xTB AES quadrupole0 potential", nat)?;
        let quadrupole1_output =
            self.create_output::<[f32; 4]>("g-xTB AES quadrupole1 potential", nat)?;
        self.dispatch(
            find_kernel("gxtb_aes_atom_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &positions_buffer),
                (2, &atoms_buffer),
                (3, &reference_buffer),
                (4, &scalar_output),
                (5, &dipole_output),
                (6, &quadrupole0_output),
                (7, &quadrupole1_output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        let (scalar, dipole, quadrupole0, quadrupole1) = self.readback_many(
            &[
                (&scalar_output, nat * std::mem::size_of::<f32>()),
                (&dipole_output, nat * std::mem::size_of::<[f32; 4]>()),
                (&quadrupole0_output, nat * std::mem::size_of::<[f32; 4]>()),
                (&quadrupole1_output, nat * std::mem::size_of::<[f32; 4]>()),
            ],
            "g-xTB AES potential outputs",
            |slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], nat, "g-xTB AES scalar potential")?,
                    pod_vec_from_bytes::<[f32; 4]>(slices[1], nat, "g-xTB AES dipole potential")?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[2],
                        nat,
                        "g-xTB AES quadrupole0 potential",
                    )?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[3],
                        nat,
                        "g-xTB AES quadrupole1 potential",
                    )?,
                ))
            },
        )?;
        Ok(GxtbAesPotentialF32 {
            atom_scalar: scalar,
            atom_dipole: dipole
                .iter()
                .map(|value| [value[0], value[1], value[2]])
                .collect(),
            atom_quadrupole: quadrupole0
                .iter()
                .zip(quadrupole1)
                .map(|(first, second)| {
                    [first[0], first[1], first[2], first[3], second[0], second[1]]
                })
                .collect(),
        })
    }

    /// Drop geometry-scoped Fock resources before preparing a different structure.
    pub(crate) fn clear_gxtb_scf_fock_resident(&self) {
        self.clear_gxtb_fused_potential_fock_resident();
        *self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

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

    pub(crate) fn take_gxtb_prepared_one_electron(
        &self,
        n: usize,
    ) -> Option<super::gxtb_prepared::GxtbOneElectronResident> {
        let mut guard = self
            .gxtb_prepared_one_electron
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.as_ref().is_some_and(|resident| resident.nao == n) {
            guard.take()
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_gxtb_scf_fock_from_hamiltonian_integrals_f32(
        &self,
        h0: &ndarray::Array2<f64>,
        integrals: &crate::electronic::integrals::HamiltonianIntegrals,
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        signature: u64,
        nspin: usize,
        n: usize,
        shell_count: usize,
        atom_count: usize,
    ) -> Result<()> {
        if let Some(one_electron) = self.take_gxtb_prepared_one_electron(n) {
            return self.prepare_gxtb_scf_fock_from_buffers_f32(
                one_electron,
                ao_to_atom,
                ao_to_shell,
                signature,
                nspin,
                shell_count,
                atom_count,
            );
        }
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU resident SCF Fock extent overflows usize".to_string())
        })?;
        if n == 0
            || !(1..=2).contains(&nspin)
            || shell_count == 0
            || atom_count == 0
            || h0.dim() != (n, n)
            || integrals.overlap.dim() != (n, n)
            || ao_to_atom.len() != n
            || ao_to_shell.len() != n
            || !h0.iter().chain(integrals.overlap.iter()).all(|v| v.is_finite())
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
        let h0_f32 = h0.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let overlap_f32 = integrals.overlap.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let integral_tiles = super::gxtb_prepared::integral_tiles::IntegralTiles::from_hamiltonian_integrals(
            n, integrals,
        )?
        .map(std::sync::Arc::new);
        let record_count = integral_tiles
            .as_ref()
            .map_or(square, |tiles| tiles.record_count);
        let mut packed_integrals = vec![DirectedIntegralGpu::zeroed(); record_count];
        let values = &integrals.multipole_values;
        if let Some(tiles) = integral_tiles.as_deref() {
            for (dst, word) in packed_integrals.iter_mut().zip(tiles.prefix()) {
                *dst = bytemuck::cast(word);
            }
            for row in 0..n {
                for col in 0..n {
                    if let Some(idx) = tiles.index(row, col) {
                        packed_integrals[idx].overlap = overlap_f32[row * n + col];
                    }
                }
            }
            for block in &integrals.multipole_blocks {
                let span = block.span;
                for local_r in 0..span.nrows {
                    let row = span.row_start + local_r;
                    for local_c in 0..span.ncols {
                        let col = span.col_start + local_c;
                        if let Some(idx) = tiles.index(row, col) {
                            let d0 = block.dipole_value(values, 0, local_r, local_c) as f32;
                            let d1 = block.dipole_value(values, 1, local_r, local_c) as f32;
                            let d2 = block.dipole_value(values, 2, local_r, local_c) as f32;
                            let q0 = block.quadrupole_value(values, 0, local_r, local_c) as f32;
                            let q1 = block.quadrupole_value(values, 1, local_r, local_c) as f32;
                            let q2 = block.quadrupole_value(values, 2, local_r, local_c) as f32;
                            let q3 = block.quadrupole_value(values, 3, local_r, local_c) as f32;
                            let q4 = block.quadrupole_value(values, 4, local_r, local_c) as f32;
                            let q5 = block.quadrupole_value(values, 5, local_r, local_c) as f32;
                            if ![d0, d1, d2, q0, q1, q2, q3, q4, q5]
                                .into_iter()
                                .all(f32::is_finite)
                            {
                                return Err(Error::InvalidInput(
                                    "WebGPU resident SCF Fock static inputs are inconsistent"
                                        .to_string(),
                                ));
                            }
                            let record = &mut packed_integrals[idx];
                            record.dipole[0] += d0;
                            record.dipole[1] += d1;
                            record.dipole[2] += d2;
                            record.quadrupole0[0] += q0;
                            record.quadrupole0[1] += q1;
                            record.quadrupole0[2] += q2;
                            record.quadrupole0[3] += q3;
                            record.quadrupole1[0] += q4;
                            record.quadrupole1[1] += q5;
                        }
                    }
                }
            }
        } else {
            for (idx, &ov) in overlap_f32.iter().enumerate() {
                packed_integrals[idx].overlap = ov;
            }
            for block in &integrals.multipole_blocks {
                let span = block.span;
                for local_r in 0..span.nrows {
                    let row = span.row_start + local_r;
                    for local_c in 0..span.ncols {
                        let col = span.col_start + local_c;
                        let idx = row * n + col;
                        let d0 = block.dipole_value(values, 0, local_r, local_c) as f32;
                        let d1 = block.dipole_value(values, 1, local_r, local_c) as f32;
                        let d2 = block.dipole_value(values, 2, local_r, local_c) as f32;
                        let q0 = block.quadrupole_value(values, 0, local_r, local_c) as f32;
                        let q1 = block.quadrupole_value(values, 1, local_r, local_c) as f32;
                        let q2 = block.quadrupole_value(values, 2, local_r, local_c) as f32;
                        let q3 = block.quadrupole_value(values, 3, local_r, local_c) as f32;
                        let q4 = block.quadrupole_value(values, 4, local_r, local_c) as f32;
                        let q5 = block.quadrupole_value(values, 5, local_r, local_c) as f32;
                        if ![d0, d1, d2, q0, q1, q2, q3, q4, q5]
                            .into_iter()
                            .all(f32::is_finite)
                        {
                            return Err(Error::InvalidInput(
                                "WebGPU resident SCF Fock static inputs are inconsistent"
                                    .to_string(),
                            ));
                        }
                        let record = &mut packed_integrals[idx];
                        record.dipole[0] += d0;
                        record.dipole[1] += d1;
                        record.dipole[2] += d2;
                        record.quadrupole0[0] += q0;
                        record.quadrupole0[1] += q1;
                        record.quadrupole0[2] += q2;
                        record.quadrupole0[3] += q3;
                        record.quadrupole1[0] += q4;
                        record.quadrupole1[1] += q5;
                    }
                }
            }
        }
        let one_electron = super::gxtb_prepared::GxtbOneElectronResident {
            nao: n,
            hamiltonian: self.create_storage("g-xTB resident SCF Fock H0", &h0_f32)?,
            periodic_geometry: None,
            overlap: self.create_storage("g-xTB resident SCF overlap", &overlap_f32)?,
            integrals: self
                .create_storage("g-xTB resident SCF Fock integrals", &packed_integrals)?,
            integral_tiles,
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
        self.clear_gxtb_fused_potential_fock_resident();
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

    /// Update only iteration-dependent potentials and execute the retained Fock graph.
    pub(crate) fn begin_gxtb_scf_fock_resident_f32(
        &self,
        shell_potential: &[[f32; 2]],
        atom_dipole_potential: &[[[f32; 3]; 2]],
        atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<GxtbScfFockTicket> {
        if shell_potential.is_empty()
            || atom_dipole_potential.len() != atom_quadrupole_potential.len()
            || atom_dipole_potential.is_empty()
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
                "WebGPU resident SCF Fock dynamic potentials are inconsistent".to_string(),
            ));
        }
        let packed_shell = shell_potential
            .iter()
            .map(|value| [value[0], value[1], 0.0, 0.0])
            .collect::<Vec<_>>();
        let packed_atom = atom_dipole_potential
            .iter()
            .zip(atom_quadrupole_potential)
            .map(|(dipole, quadrupole)| AtomPotentialGpu {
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
            })
            .collect::<Vec<_>>();
        let resident_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resident = resident_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("WebGPU resident SCF Fock graph is not prepared".to_string())
        })?;
        if packed_shell.len() != resident.shell_count || packed_atom.len() != resident.atom_count {
            return Err(Error::InvalidInput(
                "WebGPU resident SCF Fock dynamic extent changed after preparation".to_string(),
            ));
        }
        self.write_buffer(
            &resident.shell_buffer,
            0,
            bytemuck::cast_slice(&packed_shell),
        );
        self.write_buffer(&resident.atom_buffer, 0, bytemuck::cast_slice(&packed_atom));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB resident SCF Fock"),
            });
        resident.encode(self, &mut encoder)?;
        self.submit(encoder.finish());
        let square = resident.n * resident.n;
        let nspin = resident.nspin;
        let mut sources = vec![(&resident.alpha_output, square * size_of::<f32>())];
        if nspin == 2 {
            sources.push((&resident.beta_output, square * size_of::<f32>()));
        }
        let readback = self
            .begin_readback_many_after_submit_static(&sources, "g-xTB resident SCF Fock outputs")?;
        Ok(GxtbScfFockTicket::new(readback, square, nspin))
    }

    /// Synchronous resident Fock compatibility path.
    pub(crate) fn gxtb_scf_fock_resident_f32(
        &self,
        shell_potential: &[[f32; 2]],
        atom_dipole_potential: &[[[f32; 3]; 2]],
        atom_quadrupole_potential: &[[[f32; 6]; 2]],
    ) -> Result<GxtbScfFockOutputF32> {
        self.begin_gxtb_scf_fock_resident_f32(
            shell_potential,
            atom_dipole_potential,
            atom_quadrupole_potential,
        )?
        .finish()
    }

    /// Compatibility entry point for isolated tests and non-resident callers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gxtb_scf_fock_f32(
        &self,
        h0: &[f32],
        overlap: &[f32],
        dipole_integrals: &[f32],
        quadrupole_integrals: &[f32],
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        shell_potential: &[[f32; 2]],
        atom_dipole_potential: &[[[f32; 3]; 2]],
        atom_quadrupole_potential: &[[[f32; 6]; 2]],
        nspin: usize,
        n: usize,
    ) -> Result<GxtbScfFockOutputF32> {
        self.clear_gxtb_scf_fock_resident();
        self.prepare_gxtb_scf_fock_resident_f32(
            h0,
            overlap,
            dipole_integrals,
            quadrupole_integrals,
            ao_to_atom,
            ao_to_shell,
            0,
            nspin,
            n,
            shell_potential.len(),
            atom_dipole_potential.len(),
        )?;
        self.gxtb_scf_fock_resident_f32(
            shell_potential,
            atom_dipole_potential,
            atom_quadrupole_potential,
        )
    }
}
