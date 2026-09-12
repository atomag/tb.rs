use super::super::{
    validate_gxtb_qvszp_h0_inputs_f32, validate_gxtb_qvszp_shell_inputs_f32, GxtbEhtShellF32,
    GxtbQvszpAtomF32, GxtbQvszpH0AtomPairF32, GxtbQvszpH0AtomPairOutputF32, GxtbQvszpH0PlanF32,
    GxtbQvszpShellInputF32,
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
struct DiatomicParamsGpu {
    block_count: u32,
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DiatomicBlockGpu {
    offset_dimensions: [u32; 4],
    shell_counts: [u32; 4],
    scales_reserved: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtParamsGpu {
    pair_count: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtShellGpu {
    level_cn: [f32; 4],
    polynomial: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtPairGpu {
    shell_indices: [u32; 2],
    block_index: u32,
    hscale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtPairOutputGpu {
    values: [f32; 4],
    polynomial_data: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtAoParamsGpu {
    block_count: u32,
    value_count: u32,
    factor_count: u32,
    reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EhtAoBlockGpu {
    offsets_dimensions: [u32; 4],
    shell_counts: [u32; 4],
}

impl WebGpuContext {
    /// Execute the complete offsite q-vSZP-to-H0 atom-pair pipeline and retain
    /// the completed packed AO-block buffer on the device.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn gxtb_qvszp_h0_atom_pairs_buffer_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        eht_shells: &[GxtbEhtShellF32],
        atom_pairs: &[GxtbQvszpH0AtomPairF32],
    ) -> Result<(GxtbQvszpH0PlanF32, Option<wgpu::Buffer>)> {
        let plan = validate_gxtb_qvszp_h0_inputs_f32(atoms, qvszp_shells, eht_shells, atom_pairs)?;
        if atom_pairs.is_empty() {
            return Ok((plan, None));
        }
        let primitive_count = validate_gxtb_qvszp_shell_inputs_f32(atoms, qvszp_shells)?;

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
        let mut qvszp_shell_records = Vec::with_capacity(qvszp_shells.len());
        let mut qvszp_primitives = Vec::with_capacity(primitive_count);
        for shell in qvszp_shells {
            let offset = to_u32(
                qvszp_primitives.len(),
                "resident H0 q-vSZP primitive offset",
            )?;
            let count = to_u32(
                shell.primitives.len(),
                "resident H0 q-vSZP shell primitive count",
            )?;
            qvszp_shell_records.push(QvszpShellGpu {
                offset_count_angular_atom: [offset, count, shell.angular, shell.atom],
            });
            qvszp_primitives.extend(shell.primitives.iter().map(|primitive| QvszpPrimitiveGpu {
                exponent_coefficients: [
                    primitive.exponent,
                    primitive.base_coefficient,
                    primitive.charge_coefficient,
                    0.0,
                ],
            }));
        }

        let pair_count = plan.pair_count;
        let mut pair_key = Vec::with_capacity(qvszp_shells.len() + atom_pairs.len() + 1);
        pair_key.push([
            to_u32(qvszp_shells.len(), "resident H0 shell count")?,
            to_u32(atom_pairs.len(), "resident H0 atom-pair count")?,
            to_u32(pair_count, "resident H0 overlap pair count")?,
            to_u32(plan.total_values, "resident H0 overlap value count")?,
        ]);
        for shell in qvszp_shells {
            pair_key.push([shell.atom, shell.angular, 0, 0]);
        }
        for block in atom_pairs {
            pair_key.push([block.row_atom, block.col_atom, block.intcut.to_bits(), 0]);
        }
        let overlap_pairs_buffer = self.create_geometry_static_storage_with(
            "resident H0 overlap pairs",
            bytemuck::cast_slice(&pair_key),
            pair_count,
            || {
                let mut overlap_pairs = Vec::with_capacity(pair_count);
                for (block_index, (block, layout)) in
                    atom_pairs.iter().zip(&plan.block_layouts).enumerate()
                {
                    for &row_shell in &layout.row_shells {
                        let row_angular = qvszp_shells[row_shell].angular as usize;
                        let row_offset = row_angular * row_angular;
                        for &col_shell in &layout.col_shells {
                            let col_angular = qvszp_shells[col_shell].angular as usize;
                            let col_offset = col_angular * col_angular;
                            overlap_pairs.push(OverlapPairGpu {
                                shell_indices_reserved: [
                                    to_u32(row_shell, "resident H0 row shell")?,
                                    to_u32(col_shell, "resident H0 column shell")?,
                                    to_u32(block_index, "resident H0 atom-pair index")?,
                                    0,
                                ],
                                overlap_target: [
                                    to_u32(
                                        layout.value_offset,
                                        "resident H0 overlap block offset",
                                    )?,
                                    to_u32(layout.col_dimension, "resident H0 overlap row stride")?,
                                    to_u32(row_offset, "resident H0 overlap row AO offset")?,
                                    to_u32(col_offset, "resident H0 overlap column AO offset")?,
                                ],
                                displacement_intcut: [0.0, 0.0, 0.0, block.intcut],
                            });
                        }
                    }
                }
                Ok(overlap_pairs)
            },
        )?;

        let mut h0_static_key = Vec::<u32>::with_capacity(
            4 + qvszp_shells.len() * 2 + atom_pairs.len() * 9 + pair_count,
        );
        h0_static_key.extend_from_slice(&[
            to_u32(qvszp_shells.len(), "resident H0 static shell count")?,
            to_u32(atom_pairs.len(), "resident H0 static block count")?,
            to_u32(pair_count, "resident H0 static pair count")?,
            to_u32(plan.total_values, "resident H0 static value count")?,
        ]);
        for shell in qvszp_shells {
            h0_static_key.extend_from_slice(&[shell.atom, shell.angular]);
        }
        for (block, layout) in atom_pairs.iter().zip(&plan.block_layouts) {
            h0_static_key.extend_from_slice(&[
                block.row_atom,
                block.col_atom,
                to_u32(layout.value_offset, "resident H0 static value offset")?,
                to_u32(layout.factor_offset, "resident H0 static factor offset")?,
                to_u32(layout.row_dimension, "resident H0 static row dimension")?,
                to_u32(layout.col_dimension, "resident H0 static column dimension")?,
                block.diatomic_scales[0].to_bits(),
                block.diatomic_scales[1].to_bits(),
                block.diatomic_scales[2].to_bits(),
            ]);
            h0_static_key.extend(block.hscale.iter().map(|value| value.to_bits()));
        }
        let diatomic_blocks_buffer = self.create_geometry_static_storage_with(
            "resident H0 diatomic static blocks",
            bytemuck::cast_slice(&h0_static_key),
            atom_pairs.len(),
            || {
                Ok(atom_pairs
                    .iter()
                    .zip(&plan.block_layouts)
                    .map(|(block, layout)| {
                        let maximum_shell_count =
                            layout.row_shells.len().max(layout.col_shells.len());
                        DiatomicBlockGpu {
                            offset_dimensions: [
                                layout.value_offset as u32,
                                layout.row_dimension as u32,
                                layout.col_dimension as u32,
                                (maximum_shell_count * maximum_shell_count) as u32,
                            ],
                            shell_counts: [
                                layout.row_shells.len() as u32,
                                layout.col_shells.len() as u32,
                                0,
                                0,
                            ],
                            scales_reserved: [
                                block.diatomic_scales[0],
                                block.diatomic_scales[1],
                                block.diatomic_scales[2],
                                0.0,
                            ],
                        }
                    })
                    .collect::<Vec<_>>())
            },
        )?;
        let diatomic_geometry = atom_pairs
            .iter()
            .map(|block| {
                let distance = block
                    .displacement
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt();
                [
                    block.displacement[0],
                    block.displacement[1],
                    block.displacement[2],
                    distance,
                ]
            })
            .collect::<Vec<_>>();
        let diatomic_geometry_buffer =
            self.create_storage("resident H0 diatomic geometry", &diatomic_geometry)?;

        let eht_shell_records = eht_shells
            .iter()
            .map(|shell| EhtShellGpu {
                level_cn: [
                    shell.base_level,
                    shell.cn_coefficient,
                    shell.coordination_number,
                    shell.radius,
                ],
                polynomial: [
                    shell.shell_polynomial[0],
                    shell.shell_polynomial[1],
                    shell.shell_polynomial[2],
                    0.0,
                ],
            })
            .collect::<Vec<_>>();
        let eht_pairs_buffer = self.create_geometry_static_storage_with(
            "resident H0 EHT pairs",
            bytemuck::cast_slice(&h0_static_key),
            pair_count,
            || {
                let mut pairs = Vec::with_capacity(pair_count);
                for (block_index, (block, layout)) in
                    atom_pairs.iter().zip(&plan.block_layouts).enumerate()
                {
                    let mut local_pair = 0usize;
                    for &row_shell in &layout.row_shells {
                        for &col_shell in &layout.col_shells {
                            pairs.push(EhtPairGpu {
                                shell_indices: [
                                    to_u32(col_shell, "resident H0 EHT shell A")?,
                                    to_u32(row_shell, "resident H0 EHT shell B")?,
                                ],
                                block_index: to_u32(block_index, "resident H0 EHT block index")?,
                                hscale: block.hscale[local_pair],
                            });
                            local_pair += 1;
                        }
                    }
                    debug_assert_eq!(local_pair, block.hscale.len());
                }
                Ok(pairs)
            },
        )?;
        let mut eht_ao_key = Vec::with_capacity(plan.block_layouts.len());
        for layout in &plan.block_layouts {
            eht_ao_key.push([
                to_u32(layout.value_offset, "resident H0 EHT AO value offset")?,
                to_u32(layout.factor_offset, "resident H0 EHT AO factor offset")?,
                to_u32(layout.row_dimension, "resident H0 EHT AO row dimension")?,
                to_u32(layout.col_dimension, "resident H0 EHT AO column dimension")?,
                to_u32(
                    layout.row_shells.len(),
                    "resident H0 EHT AO row shell count",
                )?,
                to_u32(
                    layout.col_shells.len(),
                    "resident H0 EHT AO column shell count",
                )?,
                0,
                0,
            ]);
        }

        let qvszp_params = QvszpParamsGpu {
            atom_count: to_u32(atoms.len(), "resident H0 q-vSZP atom count")?,
            shell_count: to_u32(qvszp_shells.len(), "resident H0 q-vSZP shell count")?,
            primitive_count: to_u32(primitive_count, "resident H0 q-vSZP primitive count")?,
            reserved0: 0,
        };
        let overlap_params = OverlapParamsGpu {
            shell_count: qvszp_params.shell_count,
            pair_count: to_u32(pair_count, "resident H0 overlap pair count")?,
            primitive_count: qvszp_params.primitive_count,
            value_count: to_u32(plan.total_values, "resident H0 overlap value count")?,
        };
        let diatomic_params = DiatomicParamsGpu {
            block_count: to_u32(atom_pairs.len(), "resident H0 diatomic block count")?,
            value_count: to_u32(plan.total_values, "resident H0 diatomic value count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let eht_params = EhtParamsGpu {
            pair_count: to_u32(pair_count, "resident H0 EHT pair count")?,
            shell_count: to_u32(eht_shells.len(), "resident H0 EHT shell count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let eht_ao_params = EhtAoParamsGpu {
            block_count: diatomic_params.block_count,
            value_count: diatomic_params.value_count,
            factor_count: eht_params.pair_count,
            reserved0: 0,
        };

        let qvszp_params_buffer = self.create_uniform("resident H0 q-vSZP params", &qvszp_params);
        let qvszp_atoms_buffer = self.create_storage("resident H0 q-vSZP atoms", &qvszp_atoms)?;
        let qvszp_shells_buffer =
            self.create_storage("resident H0 q-vSZP shells", &qvszp_shell_records)?;
        let qvszp_primitives_buffer =
            self.create_storage("resident H0 q-vSZP primitives", &qvszp_primitives)?;
        let qvszp_shell_output = self.create_output::<QvszpShellOutputGpu>(
            "resident H0 q-vSZP shell output",
            qvszp_shells.len(),
        )?;
        let qvszp_primitive_output = self.create_output::<QvszpPrimitiveOutputGpu>(
            "resident H0 q-vSZP primitive output",
            primitive_count,
        )?;

        let overlap_params_buffer =
            self.create_uniform("resident H0 overlap params", &overlap_params);
        let raw_overlap_output =
            self.create_output::<f32>("resident H0 raw overlap", plan.total_values)?;

        let diatomic_params_buffer =
            self.create_uniform("resident H0 diatomic params", &diatomic_params);
        let scaled_overlap_output =
            self.create_output::<f32>("resident H0 scaled overlap", plan.total_values)?;

        let eht_params_buffer = self.create_uniform("resident H0 EHT params", &eht_params);
        let eht_shells_buffer =
            self.create_storage("resident H0 EHT shells", &eht_shell_records)?;
        let eht_pair_output =
            self.create_output::<EhtPairOutputGpu>("resident H0 EHT pair output", pair_count)?;

        let eht_ao_params_buffer = self.create_uniform("resident H0 EHT AO params", &eht_ao_params);
        let eht_ao_blocks_buffer = self.create_geometry_static_storage_with(
            "resident H0 EHT AO blocks",
            bytemuck::cast_slice(&eht_ao_key),
            plan.block_layouts.len(),
            || {
                Ok(plan
                    .block_layouts
                    .iter()
                    .map(|layout| EhtAoBlockGpu {
                        offsets_dimensions: [
                            layout.value_offset as u32,
                            layout.factor_offset as u32,
                            layout.row_dimension as u32,
                            layout.col_dimension as u32,
                        ],
                        shell_counts: [
                            layout.row_shells.len() as u32,
                            layout.col_shells.len() as u32,
                            0,
                            0,
                        ],
                    })
                    .collect::<Vec<_>>())
            },
        )?;
        let hamiltonian_output =
            self.create_output::<f32>("resident H0 Hamiltonian", plan.total_values)?;

        self.dispatch(
            find_kernel("gxtb_qvszp_shell_prepare_main")?,
            &[
                (0, &qvszp_params_buffer),
                (1, &qvszp_atoms_buffer),
                (2, &qvszp_shells_buffer),
                (3, &qvszp_primitives_buffer),
                (4, &qvszp_shell_output),
                (5, &qvszp_primitive_output),
            ],
            [div_ceil(qvszp_params.shell_count, 64), 1, 1],
        );
        self.dispatch(
            find_kernel("gxtb_overlap_shell_pair_main")?,
            &[
                (0, &overlap_params_buffer),
                (1, &qvszp_shells_buffer),
                (2, &qvszp_primitive_output),
                (3, &overlap_pairs_buffer),
                (4, &raw_overlap_output),
                (5, &diatomic_geometry_buffer),
            ],
            linear_workgroups_2d(overlap_params.pair_count),
        );
        self.dispatch(
            find_kernel("gxtb_eht_shell_pair_main")?,
            &[
                (0, &eht_params_buffer),
                (1, &eht_shells_buffer),
                (2, &eht_pairs_buffer),
                (3, &eht_pair_output),
                (4, &diatomic_geometry_buffer),
            ],
            [div_ceil(eht_params.pair_count, 64), 1, 1],
        );
        self.dispatch(
            find_kernel("gxtb_diatomic_scaled_overlap_main")?,
            &[
                (0, &diatomic_params_buffer),
                (1, &diatomic_blocks_buffer),
                (2, &diatomic_geometry_buffer),
                (3, &raw_overlap_output),
                (4, &scaled_overlap_output),
            ],
            linear_workgroups_2d(diatomic_params.block_count),
        );
        self.dispatch(
            find_kernel("gxtb_eht_ao_from_pair_output_main")?,
            &[
                (0, &eht_ao_params_buffer),
                (1, &eht_ao_blocks_buffer),
                (2, &scaled_overlap_output),
                (3, &eht_pair_output),
                (4, &hamiltonian_output),
            ],
            linear_workgroups_2d(eht_ao_params.block_count),
        );

        Ok((plan, Some(hamiltonian_output)))
    }

    /// Execute the complete offsite q-vSZP-to-H0 atom-pair pipeline on WebGPU.
    ///
    /// No intermediate buffer is mapped or copied to the host. The first host
    /// synchronization is the final H0 AO-block readback.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_qvszp_h0_atom_pairs_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        eht_shells: &[GxtbEhtShellF32],
        atom_pairs: &[GxtbQvszpH0AtomPairF32],
    ) -> Result<Vec<GxtbQvszpH0AtomPairOutputF32>> {
        let (plan, hamiltonian_output) =
            self.gxtb_qvszp_h0_atom_pairs_buffer_f32(atoms, qvszp_shells, eht_shells, atom_pairs)?;
        let Some(hamiltonian_output) = hamiltonian_output else {
            return Ok(Vec::new());
        };
        let packed_hamiltonian = self.readback::<f32>(
            &hamiltonian_output,
            plan.total_values,
            "resident H0 Hamiltonian",
        )?;
        atom_pairs
            .iter()
            .zip(&plan.block_layouts)
            .enumerate()
            .map(|(block_index, (block, layout))| {
                let value_count = layout.row_dimension * layout.col_dimension;
                let end = layout
                    .value_offset
                    .checked_add(value_count)
                    .ok_or_else(|| {
                        Error::InvalidInput("resident H0 output range overflows usize".to_string())
                    })?;
                let hamiltonian = packed_hamiltonian
                    .get(layout.value_offset..end)
                    .ok_or_else(|| {
                        Error::External(format!(
                            "resident H0 output is truncated at atom-pair block {block_index}"
                        ))
                    })?
                    .to_vec();
                if !hamiltonian.iter().all(|value| value.is_finite()) {
                    return Err(Error::Numerical(format!(
                        "resident H0 atom-pair block {block_index} produced a non-finite value"
                    )));
                }
                Ok(GxtbQvszpH0AtomPairOutputF32 {
                    row_atom: block.row_atom,
                    col_atom: block.col_atom,
                    row_shell_count: layout.row_shells.len() as u32,
                    col_shell_count: layout.col_shells.len() as u32,
                    hamiltonian,
                })
            })
            .collect()
    }
}
