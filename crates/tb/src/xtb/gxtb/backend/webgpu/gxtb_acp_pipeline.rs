use super::super::{
    gxtb_acp_primitive_normalization_f32, validate_gxtb_acp_qvszp_inputs_f32, GxtbAcpProjectorF32,
    GxtbAcpQvszpHamiltonianF32, GxtbQvszpAtomF32, GxtbQvszpShellInputF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[cfg(test)]
mod periodic_image_tests {
    use super::*;
    #[test]
    fn webgpu_acp_sums_images_before_projector_contraction() {
        use mctc::io::{Element,Structure,Lattice,PeriodicBoundary};
        use nalgebra::{Point3,Matrix3};
        let molecule=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
            vec![Point3::origin(),Point3::new(1.8,0.1,0.0),Point3::new(-0.5,1.7,0.2)]).unwrap();
        let model=crate::xtb::gxtb::Model::from_gxtb_tables(&molecule).unwrap();
        let prepared=model.prepare_pre_scf_components_with_gxtb_defaults(&molecule,0.0).unwrap();
        // Freeze descriptors/bases: this isolates the periodic overlap sum.
        let plan=super::super::super::gxtb_prepared_one_electron_plan_f32(&molecule,&prepared.state,&prepared.h0_basis,&prepared.acp_basis,None).unwrap();
        let structure=molecule.with_lattice(Lattice::new(Matrix3::new(5.0,0.4,0.2,0.0,5.5,0.3,0.0,0.0,6.0)),PeriodicBoundary::Bulk);
        let acp=crate::xtb::acp::AcpModel::new(crate::xtb::acp::AcpParameters::from_gxtb_tables()).unwrap();
        let cn=prepared.state.coordination_numbers().internal();
        let expected=acp.periodic_projector_source(&structure,&prepared.acp_basis,cn).unwrap().hamiltonian().unwrap();
        let images=acp.periodic_projector_images(&structure,&prepared.acp_basis).unwrap().into_iter().map(|r|r.map(|x|x as f32)).collect::<Vec<_>>();
        let context=WebGpuContext::request_blocking().unwrap();
        let run=|images:&[[f32;3]]| {
            let result=context.gxtb_acp_from_qvszp_images_buffer_f32(&plan.acp_atoms,&plan.positions,&plan.acp_shells,&plan.projectors,plan.acp_intcut,images).unwrap();
            context.readback::<f32>(&result.hamiltonian,plan.nao*plan.nao,"periodic ACP test").unwrap()
        };
        let actual=run(&images);let central=run(&[[0.0;3]]);
        let error=actual.iter().zip(expected.iter()).map(|(a,b)|(*a as f64-*b).abs()).fold(0.0,f64::max);
        let image_effect=actual.iter().zip(&central).map(|(a,b)|(a-b).abs()).fold(0.0,f32::max);
        assert!(image_effect>1e-5,"periodic ACP fixture must exercise images");
        assert!(error<2e-6,"periodic ACP error {error:e}");
        assert!(context.gxtb_acp_from_qvszp_images_buffer_f32(&plan.acp_atoms,&plan.positions,&plan.acp_shells,&plan.projectors,plan.acp_intcut,&[]).is_err());
    }
}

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
    ao_shell_count: u32,
    naux: u32,
    image_count: u32,
    intcut: f32,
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
    pub(super) overlap: wgpu::Buffer,
    pub(super) weights: wgpu::Buffer,
}

#[path = "gxtb_periodic_acp.rs"]
mod periodic;
pub(super) use periodic::PeriodicAcp;

impl WebGpuContext {
    /// Execute finite q-vSZP basis preparation through HACP while retaining
    /// the completed Hamiltonian buffer on the device.
    pub(super) fn gxtb_acp_from_qvszp_buffer_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
    ) -> Result<GxtbAcpResidentBufferF32> {
        self.gxtb_acp_from_qvszp_images_buffer_f32(atoms,positions,qvszp_shells,projectors,intcut,&[[0.0;3]])
    }

    pub(super) fn gxtb_acp_from_qvszp_prepare_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
        target_hamiltonian: &wgpu::Buffer,
    ) -> Result<GxtbAcpResidentBufferF32> {
        self.gxtb_acp_from_qvszp_images_impl_f32(
            atoms,
            positions,
            qvszp_shells,
            projectors,
            intcut,
            &[[0.0; 3]],
            Some(target_hamiltonian),
        )
    }

    pub(super) fn dispatch_acp_hamiltonian_accumulate_f32(
        &self,
        acp: &GxtbAcpResidentBufferF32,
    ) -> Result<()> {
        let hamiltonian_params = AcpHamiltonianParamsGpu {
            nao: acp.nao,
            naux: acp.naux,
            reserved0: 1,
            reserved1: 0,
        };
        let hamiltonian_params_buffer =
            self.create_uniform("resident ACP Hamiltonian params", &hamiltonian_params);
        self.dispatch(
            find_kernel("gxtb_acp_hamiltonian_from_weight_output_main")?,
            &[
                (0, &hamiltonian_params_buffer),
                (1, &acp.overlap),
                (2, &acp.weights),
                (3, &acp.hamiltonian),
            ],
            [
                div_ceil(hamiltonian_params.nao, 8),
                div_ceil(hamiltonian_params.nao, 8),
                1,
            ],
        );
        Ok(())
    }

    pub(super) fn gxtb_acp_from_qvszp_images_buffer_f32(
        &self, atoms:&[GxtbQvszpAtomF32],positions:&[[f32;3]],
        qvszp_shells:&[GxtbQvszpShellInputF32],projectors:&[GxtbAcpProjectorF32],
        intcut:f32,images:&[[f32;3]],
    )->Result<GxtbAcpResidentBufferF32> {
        self.gxtb_acp_from_qvszp_images_impl_f32(
            atoms,
            positions,
            qvszp_shells,
            projectors,
            intcut,
            images,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gxtb_acp_from_qvszp_images_impl_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        qvszp_shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
        images: &[[f32; 3]],
        accumulate_target: Option<&wgpu::Buffer>,
    ) -> Result<GxtbAcpResidentBufferF32> {
        if images.is_empty() || images.iter().flatten().any(|x|!x.is_finite()) {
            return Err(Error::InvalidInput("ACP requires finite nonempty image support".into()));
        }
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

        let (qvszp_atoms_buffer, positions_buffer) = {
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
            let records = positions.iter().map(|p| [p[0],p[1],p[2],0.0]).collect::<Vec<_>>();
            (self.create_storage("resident ACP q-vSZP atoms", &qvszp_atoms)?,
                self.create_storage("resident ACP positions", &records)?)
        };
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
            0,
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
        let overlap_pairs_buffer = self.create_geometry_static_storage_with(
            "resident ACP shell offsets",
            bytemuck::cast_slice(&pair_key),
            total_shell_count,
            || {
                let mut offsets = Vec::with_capacity(total_shell_count);
                for &ao_offset in &plan.ao_offsets {
                    offsets.push(to_u32(ao_offset, "resident ACP AO shell offset")?);
                }
                for &aux_offset in &plan.aux_offsets {
                    offsets.push(to_u32(aux_offset, "resident ACP auxiliary shell offset")?);
                }
                Ok(offsets)
            },
        )?;
        let image_records:Vec<_>=images.iter().map(|r|[r[0],r[1],r[2],0.0]).collect();
        let images_buffer=self.create_storage("resident ACP lattice images",&image_records)?;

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
            ao_shell_count: to_u32(qvszp_shells.len(), "resident ACP AO shell count")?,
            naux,
            image_count: to_u32(images.len(), "ACP image count")?,
            intcut,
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
            reserved0: u32::from(accumulate_target.is_some()),
            reserved1: 0,
        };

        let qvszp_params_buffer = self.create_uniform("resident ACP q-vSZP params", &qvszp_params);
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

        let hamiltonian_output = if let Some(target) = accumulate_target {
            target.clone()
        } else {
            self.create_output::<f32>("resident ACP Hamiltonian", plan.nao * plan.nao)?
        };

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
                (6, &images_buffer),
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
        if accumulate_target.is_none() {
            let hamiltonian_params_buffer =
                self.create_uniform("resident ACP Hamiltonian params", &hamiltonian_params);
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
        }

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
            overlap: overlap_output,
            weights: weight_output,
        })
    }

    /// Execute finite q-vSZP basis preparation through the final ACP Hamiltonian.
    ///
    /// AO shell roots and normalized ACP projector primitives share one shell
    /// buffer. The first host synchronization is the final `H_ACP` readback.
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
