use super::super::{
    gxtb_prepared_one_electron_plan_f32, gxtb_spherical_count_f32,
    GxtbPreparedOneElectronHamiltonianF32, GxtbPreparedOneElectronOutputF32,
};
use super::gxtb_acp_pipeline::GxtbAcpResidentBufferF32;
use super::*;
use crate::error::{Error, Result};
use crate::xtb::gxtb::PreparedSystem;
use bytemuck::{Pod, Zeroable};
use mctc::io::Structure;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct H0ScatterParamsGpu {
    nao: u32,
    block_count: u32,
    packed_value_count: u32,
    reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct H0ScatterBlockGpu {
    source_destination: [u32; 4],
    dimensions: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PreparedOneElectronParamsGpu {
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OverlapDipoleParamsGpu {
    shell_count: u32,
    pair_count: u32,
    primitive_count: u32,
    nao: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OverlapDipolePairGpu {
    shell_indices_reserved: [u32; 4],
    dense_target: [u32; 4],
    displacement_intcut: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PreparedH1ParamsGpu {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
}

impl WebGpuContext {
    #[cfg(not(target_arch = "wasm32"))]
    fn gxtb_prepared_h1_buffer_f32(
        &self,
        plan: &super::super::GxtbPreparedOneElectronPlanF32,
        acp: &GxtbAcpResidentBufferF32,
    ) -> Result<wgpu::Buffer> {
        let shell_count = plan.acp_shells.len();
        if shell_count == 0
            || acp.ao_shell_count as usize != shell_count
            || plan.acp_shell_ao_offsets.len() != shell_count
            || plan.acp_shell_ao_counts.len() != shell_count
        {
            return Err(Error::InvalidInput(format!(
                "resident prepared H1 has {shell_count} normal shells, {} resident AO shells, {} offsets, and {} counts",
                acp.ao_shell_count,
                plan.acp_shell_ao_offsets.len(),
                plan.acp_shell_ao_counts.len()
            )));
        }
        let pair_count = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("resident prepared H1 shell-pair count overflows usize".to_string())
        })?;
        let mut pairs = Vec::with_capacity(pair_count);
        for row_shell in 0..shell_count {
            let row = &plan.acp_shells[row_shell];
            let row_count = plan.acp_shell_ao_counts[row_shell];
            if row_count != gxtb_spherical_count_f32(row.angular) {
                return Err(Error::InvalidInput(format!(
                    "resident prepared H1 row shell {row_shell} has angular {} but {} AOs",
                    row.angular, row_count
                )));
            }
            let row_atom = row.atom as usize;
            let row_position = *plan.positions.get(row_atom).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "resident prepared H1 row shell {row_shell} atom {row_atom} is out of range"
                ))
            })?;
            for col_shell in 0..shell_count {
                let col = &plan.acp_shells[col_shell];
                let col_count = plan.acp_shell_ao_counts[col_shell];
                if col_count != gxtb_spherical_count_f32(col.angular) {
                    return Err(Error::InvalidInput(format!(
                        "resident prepared H1 column shell {col_shell} has angular {} but {} AOs",
                        col.angular, col_count
                    )));
                }
                let col_atom = col.atom as usize;
                let col_position = *plan.positions.get(col_atom).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "resident prepared H1 column shell {col_shell} atom {col_atom} is out of range"
                    ))
                })?;
                pairs.push(OverlapDipolePairGpu {
                    shell_indices_reserved: [
                        to_u32(row_shell, "resident H1 row shell")?,
                        to_u32(col_shell, "resident H1 column shell")?,
                        0,
                        0,
                    ],
                    dense_target: [
                        to_u32(
                            plan.acp_shell_ao_offsets[row_shell],
                            "resident H1 row AO offset",
                        )?,
                        to_u32(
                            plan.acp_shell_ao_offsets[col_shell],
                            "resident H1 column AO offset",
                        )?,
                        0,
                        0,
                    ],
                    displacement_intcut: [
                        col_position[0] - row_position[0],
                        col_position[1] - row_position[1],
                        col_position[2] - row_position[2],
                        plan.acp_intcut,
                    ],
                });
            }
        }

        let nao = to_u32(plan.nao, "resident prepared H1 AO count")?;
        let matrix_len = plan.nao.checked_mul(plan.nao).ok_or_else(|| {
            Error::InvalidInput("resident prepared H1 dense extent overflows usize".to_string())
        })?;
        let multipole_params = OverlapDipoleParamsGpu {
            shell_count: acp.total_shell_count,
            pair_count: to_u32(pairs.len(), "resident prepared H1 shell-pair count")?,
            primitive_count: acp.total_primitive_count,
            nao,
        };
        let multipole_params_buffer =
            self.create_uniform("resident prepared H1 multipole params", &multipole_params);
        let pairs_buffer = self.create_storage("resident prepared H1 shell pairs", &pairs)?;
        let overlap = self.create_output::<f32>("resident prepared H1 overlap", matrix_len)?;
        let dipole = self.create_output::<[f32; 4]>("resident prepared H1 dipole", matrix_len)?;
        self.dispatch(
            find_kernel("gxtb_overlap_dipole_dense_shell_pair_main")?,
            &[
                (0, &multipole_params_buffer),
                (1, &acp.shells),
                (2, &acp.prepared_primitives),
                (3, &pairs_buffer),
                (4, &overlap),
                (5, &dipole),
            ],
            linear_workgroups_2d(multipole_params.pair_count),
        );

        let field = self.gxtb_h1_binary_field_buffer_f32(&plan.h1_field)?;
        let positions = plan
            .positions
            .iter()
            .map(|position| [position[0], position[1], position[2], 0.0])
            .collect::<Vec<_>>();
        let positions_buffer = self.create_storage("resident prepared H1 positions", &positions)?;
        let ao_atoms_buffer =
            self.create_storage("resident prepared H1 AO owners", &plan.ao_atoms)?;
        let h1_params = PreparedH1ParamsGpu {
            nao,
            atom_count: to_u32(plan.positions.len(), "resident prepared H1 atom count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let h1_params_buffer = self.create_uniform("resident prepared H1 params", &h1_params);
        let directed = self.create_output::<f32>("resident prepared directed H1", matrix_len)?;
        let symmetric = self.create_output::<f32>("resident prepared symmetric H1", matrix_len)?;
        self.dispatch(
            find_kernel("gxtb_h1_local_centered_from_field_output_main")?,
            &[
                (0, &h1_params_buffer),
                (1, &ao_atoms_buffer),
                (2, &positions_buffer),
                (3, &field),
                (4, &overlap),
                (5, &dipole),
                (6, &directed),
            ],
            [div_ceil(nao, 8), div_ceil(nao, 8), 1],
        );
        self.dispatch(
            find_kernel("gxtb_h1_local_centered_symmetrize_main")?,
            &[(0, &h1_params_buffer), (1, &directed), (2, &symmetric)],
            [div_ceil(nao, 8), div_ceil(nao, 8), 1],
        );
        Ok(symmetric)
    }

    /// Execute a maintained finite g-xTB pre-SCF one-electron graph on WebGPU.
    ///
    /// The bridge derives all kernel records from the production `PreparedSystem`.
    /// The current implementation synchronizes at the completed H0 and ACP planes,
    /// assembles global AO placement on the host, then dispatches the final ordered
    /// one-electron recomposition. No primitive, shell-root, overlap, or ACP weight
    /// intermediate is copied to the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_prepared_one_electron_f32(
        &self,
        structure: &Structure,
        prepared: &PreparedSystem,
    ) -> Result<GxtbPreparedOneElectronOutputF32> {
        let plan = gxtb_prepared_one_electron_plan_f32(structure, prepared)?;
        let h0_blocks = self.gxtb_qvszp_h0_atom_pairs_f32(
            &plan.h0_atoms,
            &plan.h0_shells,
            &plan.eht_shells,
            &plan.h0_pairs,
        )?;
        let acp = self.gxtb_acp_from_qvszp_f32(
            &plan.acp_atoms,
            &plan.positions,
            &plan.acp_shells,
            &plan.projectors,
            plan.acp_intcut,
        )?;
        if acp.nao as usize != plan.nao {
            return Err(Error::InvalidInput(format!(
                "prepared WebGPU ACP returned {} AOs for an H0 plan with {} AOs",
                acp.nao, plan.nao
            )));
        }
        let h_eht = plan.assemble_h_eht(&h0_blocks)?;
        let input = plan.one_electron_input(h_eht, acp.hamiltonian)?;
        let hamiltonian = self.gxtb_one_electron_hamiltonian_f32(&input)?;
        Ok(GxtbPreparedOneElectronOutputF32 {
            nao: input.nao,
            h_eht: input.h_eht,
            h_h1_anisotropy: input.h_h1_anisotropy,
            h_acp: input.h_acp,
            hamiltonian,
        })
    }

    /// Execute the finite prepared one-electron graph with one final readback.
    ///
    /// H0 q-vSZP roots, overlap, diatomic scaling, EHT factors, packed-block AO
    /// placement, ACP overlap/weights/contraction, and final ordered component
    /// sum remain device-resident. Queue submission order provides all inter-pass
    /// dependencies; the host waits only for the completed one-electron matrix.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_prepared_one_electron_resident_f32(
        &self,
        structure: &Structure,
        prepared: &PreparedSystem,
    ) -> Result<GxtbPreparedOneElectronHamiltonianF32> {
        let plan = gxtb_prepared_one_electron_plan_f32(structure, prepared)?;
        let matrix_len = plan.nao.checked_mul(plan.nao).ok_or_else(|| {
            Error::InvalidInput(
                "resident prepared one-electron matrix extent overflows usize".to_string(),
            )
        })?;
        let nao = to_u32(plan.nao, "resident prepared AO count")?;

        let (h0_plan, packed_h0) = self.gxtb_qvszp_h0_atom_pairs_buffer_f32(
            &plan.h0_atoms,
            &plan.h0_shells,
            &plan.eht_shells,
            &plan.h0_pairs,
        )?;
        let acp = self.gxtb_acp_from_qvszp_buffer_f32(
            &plan.acp_atoms,
            &plan.positions,
            &plan.acp_shells,
            &plan.projectors,
            plan.acp_intcut,
        )?;
        if acp.nao != nao {
            return Err(Error::InvalidInput(format!(
                "resident prepared ACP returned {} AOs for a plan with {nao} AOs",
                acp.nao
            )));
        }

        let dense_h_eht = self.create_storage("resident prepared dense H_EHT", &plan.h0_onsite)?;
        if let Some(packed_h0) = packed_h0 {
            if h0_plan.block_layouts.len() != plan.h0_pair_ao_offsets.len() {
                return Err(Error::InvalidInput(format!(
                    "resident prepared H0 has {} packed layouts and {} AO placements",
                    h0_plan.block_layouts.len(),
                    plan.h0_pair_ao_offsets.len()
                )));
            }
            let scatter_blocks = h0_plan
                .block_layouts
                .iter()
                .zip(&plan.h0_pair_ao_offsets)
                .map(|(layout, offsets)| {
                    Ok(H0ScatterBlockGpu {
                        source_destination: [
                            to_u32(layout.value_offset, "resident H0 packed offset")?,
                            to_u32(offsets[0], "resident H0 global row AO offset")?,
                            to_u32(offsets[1], "resident H0 global column AO offset")?,
                            to_u32(layout.row_dimension, "resident H0 row dimension")?,
                        ],
                        dimensions: [
                            to_u32(layout.col_dimension, "resident H0 column dimension")?,
                            0,
                            0,
                            0,
                        ],
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let scatter_params = H0ScatterParamsGpu {
                nao,
                block_count: to_u32(scatter_blocks.len(), "resident H0 scatter block count")?,
                packed_value_count: to_u32(h0_plan.total_values, "resident H0 packed value count")?,
                reserved0: 0,
            };
            let scatter_params_buffer =
                self.create_uniform("resident H0 scatter params", &scatter_params);
            let scatter_blocks_buffer =
                self.create_storage("resident H0 scatter blocks", &scatter_blocks)?;
            self.dispatch(
                find_kernel("gxtb_h0_packed_scatter_main")?,
                &[
                    (0, &scatter_params_buffer),
                    (1, &scatter_blocks_buffer),
                    (2, &packed_h0),
                    (3, &dense_h_eht),
                ],
                linear_workgroups_2d(scatter_params.block_count),
            );
        }

        let h1 = self.gxtb_prepared_h1_buffer_f32(&plan, &acp)?;
        let final_params = PreparedOneElectronParamsGpu {
            value_count: to_u32(matrix_len, "resident prepared matrix value count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let final_params_buffer =
            self.create_uniform("resident prepared one-electron params", &final_params);
        let output =
            self.create_output::<f32>("resident prepared one-electron Hamiltonian", matrix_len)?;
        self.dispatch(
            find_kernel("gxtb_one_electron_sum_main")?,
            &[
                (0, &final_params_buffer),
                (1, &dense_h_eht),
                (2, &h1),
                (3, &acp.hamiltonian),
                (4, &output),
            ],
            [div_ceil(final_params.value_count, 64), 1, 1],
        );
        let hamiltonian = self.readback::<f32>(
            &output,
            matrix_len,
            "resident prepared one-electron Hamiltonian",
        )?;
        if !hamiltonian.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "resident prepared one-electron Hamiltonian contains a non-finite value"
                    .to_string(),
            ));
        }
        Ok(GxtbPreparedOneElectronHamiltonianF32 { nao, hamiltonian })
    }
}
