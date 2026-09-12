use super::super::{
    gxtb_acp_primitive_normalization_f32, validate_gxtb_acp_qvszp_inputs_f32, GxtbAcpProjectorF32,
    GxtbAcpQvszpHamiltonianF32, GxtbQvszpAtomF32, GxtbQvszpShellInputF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpParamsGpu {
    atom_count: u32,
    shell_count: u32,
    primitive_count: u32,
    reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpAtomGpu {
    charge_cn: [f32; 4],
    parameters: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpShellGpu {
    offset_count_angular_atom: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpPrimitiveGpu {
    exponent_coefficients: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpShellOutputGpu {
    state: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QvszpPrimitiveOutputGpu {
    exponent_coefficient_derivative: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OverlapParamsGpu {
    shell_count: u32,
    pair_count: u32,
    primitive_count: u32,
    value_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OverlapPairGpu {
    shell_indices_reserved: [u32; 4],
    overlap_target: [u32; 4],
    displacement_intcut: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightParamsGpu {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightInputGpu {
    values: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightOutputGpu {
    values: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpHamiltonianParamsGpu {
    nao: u32,
    naux: u32,
    reserved0: u32,
    reserved1: u32,
}

pub(super) struct GxtbAcpResidentBufferF32 {
    pub(super) nao: u32,
    pub(super) naux: u32,
    pub(super) ao_shell_count: u32,
    pub(super) total_shell_count: u32,
    pub(super) total_primitive_count: u32,
    pub(super) shells: wgpu::Buffer,
    pub(super) prepared_primitives: wgpu::Buffer,
    pub(super) positions: wgpu::Buffer,
    pub(super) hamiltonian: wgpu::Buffer,
}

impl WebGpuContext {
    /// Execute finite q-vSZP basis preparation through HACP while retaining
    /// the completed Hamiltonian buffer on the device.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn gxtb_acp_from_qvszp_buffer_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
    ) -> Result<GxtbAcpResidentBufferF32> {
        let plan =
            validate_gxtb_acp_qvszp_inputs_f32(atoms, positions, qvszp_shells, projectors, intcut)?;
        let total_shell_count = qvszp_shells
            .len()
            .checked_add(projectors.len())
            .ok_or_else(|| {
                Error::InvalidInput("resident ACP shell extent overflows usize".to_string())
            })?;
        let total_primitive_count = plan
            .ao_primitive_count
            .checked_add(projectors.len())
            .ok_or_else(|| {
                Error::InvalidInput("resident ACP primitive extent overflows usize".to_string())
            })?;

        let qvszp_atoms = atoms
            .iter()
            .map(|atom| QvszpAtomGpu {
                charge_cn: [
                    atom.charge,
                    atom.coordination_number,
                    atom.eeqbc_charge,
                    0.0,
                ],
                parameters: atom.parameters,
            })
            .collect::<Vec<_>>();
        let mut shell_records = Vec::with_capacity(total_shell_count);
        let mut source_primitives = Vec::with_capacity(plan.ao_primitive_count);
        for shell in qvszp_shells {
            let offset = to_u32(
                source_primitives.len(),
                "resident ACP q-vSZP primitive offset",
            )?;
            let count = to_u32(
                shell.primitives.len(),
                "resident ACP q-vSZP shell primitive count",
            )?;
            shell_records.push(QvszpShellGpu {
                offset_count_angular_atom: [offset, count, shell.angular, shell.atom],
            });
            source_primitives.extend(shell.primitives.iter().map(|primitive| QvszpPrimitiveGpu {
                exponent_coefficients: [
                    primitive.exponent,
                    primitive.base_coefficient,
                    primitive.charge_coefficient,
                    0.0,
                ],
            }));
        }
        debug_assert_eq!(source_primitives.len(), plan.ao_primitive_count);

        let mut prepared_primitives =
            vec![QvszpPrimitiveOutputGpu::zeroed(); total_primitive_count];
        for (projector_index, projector) in projectors.iter().enumerate() {
            let primitive_offset = plan.ao_primitive_count + projector_index;
            shell_records.push(QvszpShellGpu {
                offset_count_angular_atom: [
                    to_u32(primitive_offset, "resident ACP projector primitive offset")?,
                    1,
                    projector.angular,
                    projector.atom,
                ],
            });
            prepared_primitives[primitive_offset].exponent_coefficient_derivative = [
                projector.exponent,
                gxtb_acp_primitive_normalization_f32(projector.angular, projector.exponent)?,
                0.0,
                0.0,
            ];
        }

        let pair_count = projectors
            .len()
            .checked_mul(qvszp_shells.len())
            .ok_or_else(|| {
                Error::InvalidInput("resident ACP shell-pair extent overflows usize".to_string())
            })?;
        let naux = to_u32(plan.naux, "resident ACP overlap row stride")?;
        let mut pair_key = Vec::with_capacity(qvszp_shells.len() + projectors.len() + 1);
        pair_key.push([
            to_u32(qvszp_shells.len(), "resident ACP AO shell count")?,
            to_u32(projectors.len(), "resident ACP projector count")?,
            naux,
            intcut.to_bits(),
        ]);
        for (shell_index, shell) in qvszp_shells.iter().enumerate() {
            pair_key.push([
                0,
                shell.atom,
                shell.angular,
                to_u32(plan.ao_offsets[shell_index], "resident ACP AO shell offset")?,
            ]);
        }
        for (projector_index, projector) in projectors.iter().enumerate() {
            pair_key.push([
                1,
                projector.atom,
                projector.angular,
                to_u32(
                    plan.aux_offsets[projector_index],
                    "resident ACP auxiliary shell offset",
                )?,
            ]);
        }
        let auxiliary_shell_base = qvszp_shells.len();
        let overlap_pairs_buffer = self.create_geometry_static_storage_with(
            "resident ACP overlap pairs",
            bytemuck::cast_slice(&pair_key),
            pair_count,
            || {
                let mut overlap_pairs = Vec::with_capacity(pair_count);
                for (projector_index, _) in projectors.iter().enumerate() {
                    let aux_offset = plan.aux_offsets[projector_index];
                    for (ao_shell_index, _) in qvszp_shells.iter().enumerate() {
                        overlap_pairs.push(OverlapPairGpu {
                            shell_indices_reserved: [
                                to_u32(ao_shell_index, "resident ACP AO shell index")?,
                                to_u32(
                                    auxiliary_shell_base + projector_index,
                                    "resident ACP auxiliary shell index",
                                )?,
                                0,
                                0,
                            ],
                            overlap_target: [
                                0,
                                naux,
                                to_u32(
                                    plan.ao_offsets[ao_shell_index],
                                    "resident ACP AO shell offset",
                                )?,
                                to_u32(aux_offset, "resident ACP auxiliary shell offset")?,
                            ],
                            displacement_intcut: [0.0, 0.0, 0.0, intcut],
                        });
                    }
                }
                Ok(overlap_pairs)
            },
        )?;
        let position_records = positions
            .iter()
            .map(|position| [position[0], position[1], position[2], 0.0])
            .collect::<Vec<_>>();
        let positions_buffer = self.create_storage("resident ACP positions", &position_records)?;

        let weight_inputs = plan
            .expanded_weight_inputs
            .iter()
            .map(|input| AcpWeightInputGpu {
                values: [
                    input.base_coefficient,
                    input.coordination_number,
                    input.average_coordination_number,
                    input.coefficient_cn_scale,
                ],
            })
            .collect::<Vec<_>>();

        let qvszp_params = QvszpParamsGpu {
            atom_count: to_u32(atoms.len(), "resident ACP q-vSZP atom count")?,
            shell_count: to_u32(qvszp_shells.len(), "resident ACP q-vSZP shell count")?,
            primitive_count: to_u32(
                plan.ao_primitive_count,
                "resident ACP q-vSZP primitive count",
            )?,
            reserved0: 0,
        };
        let overlap_params = OverlapParamsGpu {
            shell_count: to_u32(total_shell_count, "resident ACP total shell count")?,
            pair_count: to_u32(pair_count, "resident ACP overlap pair count")?,
            primitive_count: to_u32(total_primitive_count, "resident ACP total primitive count")?,
            value_count: to_u32(plan.nao * plan.naux, "resident ACP overlap value count")?,
        };
        let weight_params = AcpWeightParamsGpu {
            count: to_u32(plan.naux, "resident ACP weight count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let hamiltonian_params = AcpHamiltonianParamsGpu {
            nao: to_u32(plan.nao, "resident ACP AO count")?,
            naux: to_u32(plan.naux, "resident ACP auxiliary count")?,
            reserved0: 0,
            reserved1: 0,
        };

        let qvszp_params_buffer = self.create_uniform("resident ACP q-vSZP params", &qvszp_params);
        let qvszp_atoms_buffer = self.create_storage("resident ACP q-vSZP atoms", &qvszp_atoms)?;
        let shells_buffer = self.create_storage("resident ACP combined shells", &shell_records)?;
        let source_primitives_buffer =
            self.create_storage("resident ACP q-vSZP source primitives", &source_primitives)?;
        let shell_output = self.create_output::<QvszpShellOutputGpu>(
            "resident ACP q-vSZP shell output",
            qvszp_shells.len(),
        )?;
        let prepared_primitives_buffer = self.create_storage(
            "resident ACP prepared AO/projector primitives",
            &prepared_primitives,
        )?;

        let overlap_params_buffer =
            self.create_uniform("resident ACP overlap params", &overlap_params);
        let overlap_output =
            self.create_output::<f32>("resident ACP AO-projector overlap", plan.nao * plan.naux)?;

        let weight_params_buffer =
            self.create_uniform("resident ACP weight params", &weight_params);
        let weight_inputs_buffer =
            self.create_storage("resident ACP weight inputs", &weight_inputs)?;
        let weight_output =
            self.create_output::<AcpWeightOutputGpu>("resident ACP weight output", plan.naux)?;

        let hamiltonian_params_buffer =
            self.create_uniform("resident ACP Hamiltonian params", &hamiltonian_params);
        let hamiltonian_output =
            self.create_output::<f32>("resident ACP Hamiltonian", plan.nao * plan.nao)?;

        self.dispatch(
            find_kernel("gxtb_qvszp_shell_prepare_main")?,
            &[
                (0, &qvszp_params_buffer),
                (1, &qvszp_atoms_buffer),
                (2, &shells_buffer),
                (3, &source_primitives_buffer),
                (4, &shell_output),
                (5, &prepared_primitives_buffer),
            ],
            [div_ceil(qvszp_params.shell_count, 64), 1, 1],
        );
        self.dispatch(
            find_kernel("gxtb_overlap_shell_pair_positions_main")?,
            &[
                (0, &overlap_params_buffer),
                (1, &shells_buffer),
                (2, &prepared_primitives_buffer),
                (3, &overlap_pairs_buffer),
                (4, &positions_buffer),
                (5, &overlap_output),
            ],
            linear_workgroups_2d(overlap_params.pair_count),
        );
        self.dispatch(
            find_kernel("gxtb_acp_weights_main")?,
            &[
                (0, &weight_params_buffer),
                (1, &weight_inputs_buffer),
                (2, &weight_output),
            ],
            [div_ceil(weight_params.count, 64), 1, 1],
        );
        self.dispatch(
            find_kernel("gxtb_acp_hamiltonian_from_weight_output_main")?,
            &[
                (0, &hamiltonian_params_buffer),
                (1, &overlap_output),
                (2, &weight_output),
                (3, &hamiltonian_output),
            ],
            [
                div_ceil(hamiltonian_params.nao, 8),
                div_ceil(hamiltonian_params.nao, 8),
                1,
            ],
        );

        Ok(GxtbAcpResidentBufferF32 {
            nao: hamiltonian_params.nao,
            naux: hamiltonian_params.naux,
            ao_shell_count: qvszp_params.shell_count,
            total_shell_count: overlap_params.shell_count,
            total_primitive_count: overlap_params.primitive_count,
            shells: shells_buffer,
            prepared_primitives: prepared_primitives_buffer,
            positions: positions_buffer,
            hamiltonian: hamiltonian_output,
        })
    }

    /// Execute finite q-vSZP basis preparation through the final ACP Hamiltonian.
    ///
    /// AO shell roots and normalized ACP projector primitives share one shell
    /// buffer. The first host synchronization is the final `H_ACP` readback.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_acp_from_qvszp_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
    ) -> Result<GxtbAcpQvszpHamiltonianF32> {
        let resident = self.gxtb_acp_from_qvszp_buffer_f32(
            atoms,
            positions,
            qvszp_shells,
            projectors,
            intcut,
        )?;
        let matrix_len = (resident.nao as usize)
            .checked_mul(resident.nao as usize)
            .ok_or_else(|| {
                Error::InvalidInput("resident ACP Hamiltonian extent overflows usize".to_string())
            })?;
        let hamiltonian = self.readback::<f32>(
            &resident.hamiltonian,
            matrix_len,
            "resident ACP Hamiltonian",
        )?;
        if !hamiltonian.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "resident ACP Hamiltonian contains a non-finite value".to_string(),
            ));
        }
        Ok(GxtbAcpQvszpHamiltonianF32 {
            nao: resident.nao,
            naux: resident.naux,
            hamiltonian,
        })
    }
}
