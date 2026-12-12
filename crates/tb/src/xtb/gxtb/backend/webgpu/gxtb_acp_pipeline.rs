use super::super::gxtb_acp_primitive_normalization_f32;
#[cfg(test)]
use super::super::{
    fixture_shell_layout, gxtb_qvszp_normalized_primitives_f32, validate_gxtb_acp_qvszp_inputs_f32,
    GxtbAcpProjectorF32, GxtbAcpQvszpHamiltonianF32, GxtbQvszpAtomF32, GxtbQvszpShellF32,
    GxtbQvszpShellInputF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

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

#[path = "gxtb_periodic_acp.rs"]
mod periodic;
pub(super) use periodic::PeriodicAcp;

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightParamsGpu {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightInputGpu {
    values: [f32; 4],
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpWeightOutputGpu {
    values: [f32; 4],
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AcpHamiltonianParamsGpu {
    nao: u32,
    naux: u32,
    reserved0: u32,
    reserved1: u32,
}

#[cfg(test)]
impl WebGpuContext {
    /// Read back only the final ACP Hamiltonian for comparison with the CPU reference.
    pub(crate) fn gxtb_acp_from_qvszp_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        positions: &[[f32; 3]],
        shells: &[GxtbQvszpShellInputF32],
        projectors: &[GxtbAcpProjectorF32],
        intcut: f32,
    ) -> Result<GxtbAcpQvszpHamiltonianF32> {
        let qvszp_shells = fixture_shell_layout(shells)?;
        let mut normalized = gxtb_qvszp_normalized_primitives_f32(atoms, shells)?;
        let plan =
            validate_gxtb_acp_qvszp_inputs_f32(atoms, positions, &qvszp_shells, projectors, intcut)?;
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

        let positions_buffer = {
            let records = positions
                .iter()
                .map(|p| [p[0], p[1], p[2], 0.0])
                .collect::<Vec<_>>();
            self.create_storage("resident ACP positions", &records)?
        };
        let mut shell_records = Vec::with_capacity(total_shell_count);
        shell_records.extend(qvszp_shells.iter().map(GxtbQvszpShellF32::layout));
        if normalized.len() != plan.ao_primitive_count {
            return Err(Error::InvalidInput(
                "resident ACP normalized q-vSZP primitives disagree with the shell inputs".into(),
            ));
        }
        normalized.reserve_exact(projectors.len());
        // Only the radial norm is common to equal channels. Each atom keeps
        // its own projector position, weight and auxiliary offset.
        let mut norms = std::collections::BTreeMap::new();
        for projector in projectors {
            shell_records.push([
                to_u32(normalized.len(), "resident ACP projector primitive offset")?,
                1,
                projector.angular,
                projector.atom,
            ]);
            let key = (projector.angular, projector.exponent.to_bits());
            let norm = match norms.entry(key) {
                std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::btree_map::Entry::Vacant(entry) => *entry.insert(
                    gxtb_acp_primitive_normalization_f32(projector.angular, projector.exponent)?,
                ),
            };
            normalized.push([projector.exponent, norm, 0.0, 0.0]);
        }
        drop(norms);
        let prepared_primitives_buffer = self.create_storage(
            "resident ACP prepared AO/projector primitives",
            &normalized,
        )?;
        drop(normalized);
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
        // The finite fixture uses only the central cell.
        let images_buffer = self.create_storage("resident ACP lattice images", &[[0.0_f32; 4]])?;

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

        let overlap_params = OverlapParamsGpu {
            shell_count: to_u32(total_shell_count, "resident ACP total shell count")?,
            pair_count: to_u32(pair_count, "resident ACP overlap pair count")?,
            primitive_count: to_u32(total_primitive_count, "resident ACP total primitive count")?,
            value_count: to_u32(plan.nao * plan.naux, "resident ACP overlap value count")?,
            ao_shell_count: to_u32(qvszp_shells.len(), "resident ACP AO shell count")?,
            naux,
            image_count: 1,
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
            reserved0: 0,
            reserved1: 0,
        };

        let shells_buffer = self.create_storage("resident ACP combined shells", &shell_records)?;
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

        let matrix_len = plan.nao.checked_mul(plan.nao).ok_or_else(|| {
            Error::InvalidInput("resident ACP Hamiltonian extent overflows usize".to_string())
        })?;
        let hamiltonian_output =
            self.create_output::<f32>("resident ACP Hamiltonian", matrix_len)?;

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

        let hamiltonian = self.readback::<f32>(
            &hamiltonian_output,
            matrix_len,
            "resident ACP Hamiltonian",
        )?;
        if !hamiltonian.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "resident ACP Hamiltonian contains a non-finite value".to_string(),
            ));
        }
        Ok(GxtbAcpQvszpHamiltonianF32 {
            nao: hamiltonian_params.nao,
            naux: hamiltonian_params.naux,
            hamiltonian,
        })
    }
}
