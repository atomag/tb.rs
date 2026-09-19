#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "integral_tiles_tests.rs"]
mod integral_tiles_tests;
#[path = "integral_tiles.rs"]
pub(super) mod integral_tiles;
use integral_tiles::IntegralTiles;
use std::sync::Arc;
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
    intcut: f32,
    nao: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PreparedH1ParamsGpu {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbOneElectronResident {
    pub(crate) nao: usize,
    pub(crate) hamiltonian: wgpu::Buffer,
    pub(crate) overlap: wgpu::Buffer,
    pub(crate) integrals: wgpu::Buffer,
    pub(crate) integral_tiles: Option<Arc<IntegralTiles>>,
}

impl GxtbOneElectronResident {
    pub(crate) fn integral_record_count(&self) -> usize {
        self.integral_tiles.as_ref().map_or(self.nao * self.nao, |tiles| tiles.record_count)
    }
}

impl WebGpuContext {
    pub(super) fn gxtb_h0_onsite_f32(
        &self,
        n: usize,
        onsite: &[super::super::GxtbH0OnsiteF32],
    ) -> Result<wgpu::Buffer> {
        let mut next_ao = 0_usize;
        for shell in onsite {
            if shell.ao_range[0] as usize != next_ao
                || shell.ao_range[1] == 0
                || shell.coefficients.iter().any(|value| !value.is_finite())
            {
                return Err(Error::InvalidInput(
                    "invalid device H0 onsite shell data".into(),
                ));
            }
            next_ao = next_ao
                .checked_add(shell.ao_range[1] as usize)
                .ok_or_else(|| Error::InvalidInput("device H0 onsite AO range overflow".into()))?;
        }
        if n == 0 || next_ao != n {
            return Err(Error::InvalidInput(
                "device H0 onsite shells do not cover the AO space".into(),
            ));
        }
        let params = self.create_uniform(
            "resident H0 onsite parameters",
            &[
                to_u32(n, "onsite AO count")?,
                to_u32(onsite.len(), "onsite shell count")?,
                0_u32,
                0,
            ],
        );
        let source = self.create_storage("resident H0 onsite shell data", onsite)?;
        let matrix = self.create_output::<f32>("resident H0 onsite matrix", n * n)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident H0 accumulator initialization"),
            });
        // This buffer is recycled on geometry updates. The onsite kernel only
        // writes the diagonal; pair accumulation requires fresh offdiagonals.
        encoder.clear_buffer(&matrix, 0, None);
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_h0_onsite_main")?,
            &[(0, &params), (1, &source), (2, &matrix)],
            [
                div_ceil(to_u32(onsite.len(), "onsite shell count")?, 64),
                1,
                1,
            ],
        );
        self.submit(encoder.finish());
        Ok(matrix)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn materialize_gxtb_overlap(
        &self,
        resident: &GxtbOneElectronResident,
    ) -> Result<ndarray::Array2<f64>> {
        let n = resident.nao;
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("device overlap matrix extent overflow".into()))?;
        self.readback_many(
            &[(&resident.overlap, square * size_of::<f32>())],
            "device overlap host view",
            |slices| {
                let values = pod_vec_from_bytes::<f32>(slices[0], square, "device overlap")?;
                ndarray::Array2::from_shape_vec((n, n), values.into_iter().map(f64::from).collect())
                    .map_err(|error| {
                        Error::InvalidInput(format!("reshape device overlap: {error}"))
                    })
            },
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn materialize_gxtb_one_electron(
        &self,
        basis: &crate::basis::BasisSet,
        resident: &GxtbOneElectronResident,
    ) -> Result<(
        crate::xtb::gxtb::Hamiltonian,
        crate::electronic::integrals::HamiltonianIntegrals,
    )> {
        use ndarray::Array2;
        let n = resident.nao;
        if basis.nao() != n {
            return Err(Error::InvalidInput(
                "device one-electron basis mismatch".into(),
            ));
        }
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("device one-electron matrix extent overflow".into())
        })?;
        self.readback_many(
            &[
                (&resident.hamiltonian, square * size_of::<f32>()),
                (&resident.integrals, resident.integral_record_count() * size_of::<[f32; 10]>()),
            ],
            "device one-electron host view",
            |slices| {
                let h0 = pod_slice_from_bytes::<f32>(slices[0], square, "device H0")?;
                let packed =
                    pod_slice_from_bytes::<[f32; 10]>(slices[1], resident.integral_record_count(), "device integrals")?;
                let integrals = if let Some(tiles) = resident.integral_tiles.as_ref() {
                    crate::electronic::integrals::HamiltonianIntegrals::from_record_reader(
                        basis, |row, col, c| tiles.component(packed, row, col, c),
                    )?
                } else {
                    crate::electronic::integrals::HamiltonianIntegrals::from_interleaved_f32(
                        basis, packed, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    )?
                };
                let one_electron = crate::xtb::gxtb::Hamiltonian {
                    h_eht: Array2::zeros((0, 0)),
                    h_h1_anisotropy: Array2::zeros((0, 0)),
                    h_acp: Array2::zeros((0, 0)),
                    hamiltonian: Array2::from_shape_fn((n, n), |(row, col)| {
                        f64::from(h0[row * n + col])
                    }),
                };
                Ok((one_electron, integrals))
            },
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn gxtb_prepared_h1_buffer_f32(
        &self,
        plan: &super::super::GxtbPreparedOneElectronPlanF32,
        acp: &GxtbAcpResidentBufferF32,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, Option<Arc<IntegralTiles>>)> {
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
        let nao = to_u32(plan.nao, "resident prepared H1 AO count")?;
        let mut pair_key = Vec::with_capacity(shell_count + 1);
        pair_key.push([
            to_u32(shell_count, "resident H1 shell count")?,
            nao,
            plan.acp_intcut.to_bits(),
            0,
        ]);
        for (shell_index, shell) in plan.acp_shells.iter().enumerate() {
            let count = plan.acp_shell_ao_counts[shell_index];
            if count != gxtb_spherical_count_f32(shell.angular) {
                return Err(Error::InvalidInput(format!(
                    "resident prepared H1 shell {shell_index} has angular {} but {} AOs",
                    shell.angular, count
                )));
            }
            if shell.atom as usize >= plan.positions.len() {
                return Err(Error::InvalidInput(format!(
                    "resident prepared H1 shell {shell_index} atom {} is out of range",
                    shell.atom
                )));
            }
            pair_key.push([
                shell.atom,
                shell.angular,
                to_u32(
                    plan.acp_shell_ao_offsets[shell_index],
                    "resident H1 AO offset",
                )?,
                to_u32(count, "resident H1 AO count")?,
            ]);
        }
        let positions_buffer = &acp.positions;
        // Ordered pair (i,j) is recovered from the workgroup index. Store only
        // O(nshell) AO starts instead of O(nshell^2) duplicated pair records.
        let pairs_buffer = self.create_geometry_static_storage_with(
            "resident prepared H1 shell AO starts",
            bytemuck::cast_slice(&pair_key),
            shell_count,
            || {
                plan.acp_shell_ao_offsets
                    .iter()
                    .map(|&offset| to_u32(offset, "resident H1 AO start"))
                    .collect()
            },
        )?;
        let matrix_len = plan.nao.checked_mul(plan.nao).ok_or_else(|| {
            Error::InvalidInput("resident prepared H1 dense extent overflows usize".to_string())
        })?;
        let multipole_params = OverlapDipoleParamsGpu {
            shell_count: to_u32(shell_count, "resident H1 normal shell count")?,
            pair_count: to_u32(pair_count, "resident prepared H1 shell-pair count")?,
            intcut: plan.acp_intcut,
            nao,
        };
        let multipole_params_buffer =
            self.create_uniform("resident prepared H1 multipole params", &multipole_params);
        let overlap = self.create_output::<f32>("resident prepared H1 overlap", matrix_len)?;
        let integral_tiles = if plan.nao >= 256 {
            let minimum: Vec<_> = plan.acp_shells.iter().map(|s|
                s.primitives.iter().map(|p| f64::from(p.exponent)).fold(f64::INFINITY, f64::min)
            ).collect();
            IntegralTiles::from_shells(plan.nao, &plan.acp_shell_ao_offsets,
                &plan.acp_shell_ao_counts, &minimum, f64::from(plan.acp_intcut), |row, col| {
                    let a = plan.positions[plan.acp_shells[row].atom as usize];
                    let b = plan.positions[plan.acp_shells[col].atom as usize];
                    (0..3).map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2)).sum()
                })?.map(Arc::new)
        } else { None };
        let records = integral_tiles.as_ref().map_or(matrix_len, |tiles| tiles.record_count);
        let integrals = self.create_output::<[f32; 10]>("resident prepared SCF integrals", records)?;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if let Some(tiles) = integral_tiles.as_ref() {
            self.write_buffer(&integrals, 0, bytemuck::cast_slice(&tiles.prefix()));
            encoder.clear_buffer(&integrals, (tiles.header_records * 40) as u64, None);
            encoder.clear_buffer(&overlap, 0, None);
        }
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_overlap_dipole_dense_shell_pair_main")?,
            &[
                (0, &multipole_params_buffer),
                (1, &acp.shells),
                (2, &acp.prepared_primitives),
                (3, &pairs_buffer),
                (4, positions_buffer),
                (5, &overlap),
                (7, &integrals),
            ],
            linear_workgroups_2d(multipole_params.pair_count),
        );
        self.submit(encoder.finish());

        let field = self.gxtb_h1_binary_field_indexed_buffer_f32(
            &plan.h1_field,
            &plan.h1_field_pair_indices,
            &plan.h1_field_pairs,
            &plan.h1_field_pair_displacements,
        )?;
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
                (2, positions_buffer),
                (3, &field),
                (4, &overlap),
                (5, &integrals),
                (6, &directed),
            ],
            [div_ceil(nao, 8), div_ceil(nao, 8), 1],
        );
        self.dispatch(
            find_kernel("gxtb_h1_local_centered_symmetrize_main")?,
            &[(0, &h1_params_buffer), (1, &directed), (2, &symmetric)],
            [div_ceil(nao, 8), div_ceil(nao, 8), 1],
        );
        Ok((symmetric, overlap, integrals, integral_tiles))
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
        let plan = gxtb_prepared_one_electron_plan_f32(
            structure,
            &prepared.state,
            &prepared.h0_basis,
            &prepared.acp_basis,
            (!prepared.one_electron.h_h1_anisotropy.is_empty())
                .then_some(&prepared.one_electron.h_h1_anisotropy),
        )?;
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
        let resident = self.gxtb_prepared_one_electron_buffers_f32(
            structure,
            &prepared.state,
            &prepared.h0_basis,
            &prepared.acp_basis,
        )?;
        let hamiltonian = self.readback::<f32>(
            &resident.hamiltonian,
            resident.nao * resident.nao,
            "resident prepared one-electron Hamiltonian",
        )?;
        if !hamiltonian.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "resident prepared one-electron Hamiltonian contains a non-finite value".into(),
            ));
        }
        Ok(GxtbPreparedOneElectronHamiltonianF32 {
            nao: to_u32(resident.nao, "resident prepared AO count")?,
            hamiltonian,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_prepared_one_electron_buffers_f32(
        &self,
        structure: &Structure,
        state: &crate::xtb::gxtb::AtomicEnvironment,
        h0_basis: &crate::basis::BasisSet,
        acp_basis: &crate::basis::BasisSet,
    ) -> Result<GxtbOneElectronResident> {
        if structure.periodic == mctc::io::PeriodicBoundary::Bulk {
            return self.prepare_periodic_one_electron_f32(structure, state, h0_basis, acp_basis);
        }
        let plan =
            gxtb_prepared_one_electron_plan_f32(structure, state, h0_basis, acp_basis, None)?;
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

        let dense_h_eht = self.gxtb_h0_onsite_f32(plan.nao, &plan.h0_onsite)?;
        if let Some(packed_h0) = packed_h0 {
            if h0_plan.block_layouts.len() != plan.h0_pair_ao_offsets.len() {
                return Err(Error::InvalidInput(format!(
                    "resident prepared H0 has {} packed layouts and {} AO placements",
                    h0_plan.block_layouts.len(),
                    plan.h0_pair_ao_offsets.len()
                )));
            }
            let block_count = h0_plan.block_layouts.len();
            let mut scatter_key = Vec::with_capacity(block_count + 1);
            scatter_key.push([
                nao,
                to_u32(block_count, "resident H0 scatter block count")?,
                to_u32(h0_plan.total_values, "resident H0 packed value count")?,
                0,
                0,
                0,
                0,
                0,
            ]);
            for (layout, offsets) in h0_plan.block_layouts.iter().zip(&plan.h0_pair_ao_offsets) {
                scatter_key.push([
                    to_u32(layout.value_offset, "resident H0 packed offset")?,
                    to_u32(offsets[0], "resident H0 global row AO offset")?,
                    to_u32(offsets[1], "resident H0 global column AO offset")?,
                    to_u32(layout.row_dimension, "resident H0 row dimension")?,
                    to_u32(layout.col_dimension, "resident H0 column dimension")?,
                    0,
                    0,
                    0,
                ]);
            }
            let scatter_params = H0ScatterParamsGpu {
                nao,
                block_count: to_u32(block_count, "resident H0 scatter block count")?,
                packed_value_count: to_u32(h0_plan.total_values, "resident H0 packed value count")?,
                reserved0: 0,
            };
            let scatter_params_buffer =
                self.create_uniform("resident H0 scatter params", &scatter_params);
            let scatter_blocks_buffer = self.create_geometry_static_storage_with(
                "resident H0 scatter blocks",
                bytemuck::cast_slice(&scatter_key),
                block_count,
                || {
                    h0_plan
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
                        .collect::<Result<Vec<_>>>()
                },
            )?;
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

        let (h1, overlap, integrals, integral_tiles) = self.gxtb_prepared_h1_buffer_f32(&plan, &acp)?;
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
        Ok(GxtbOneElectronResident {
            nao: plan.nao,
            hamiltonian: output,
            overlap,
            integrals,
            integral_tiles,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::xtb::gxtb::Model;
    use mctc::io::{read_structure, CoordinateUnit};
    use std::path::Path;

    #[test]
    #[ignore = "opt-in isolated memory benchmark"]
    fn memory123_gpu_materialize() {
        use crate::basis::BasisSet;
        use mctc::io::Element;
        use nalgebra::Point3;
        let n = crate::test_memory::dimension();
        let structure = Structure::new(
            vec![Element::Hydrogen; n],
            (0..n)
                .map(|i| Point3::new(i as f64 * 2.0, 0.0, 0.0))
                .collect(),
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let mut records = vec![[0.0_f32; 10]; n * n];
        for row in 0..n {
            for col in row.saturating_sub(1)..(row + 2).min(n) {
                let record = &mut records[row * n + col];
                record[0] = if row == col { 1.0 } else { 0.03125 };
                for (component, index) in (1..10).enumerate() {
                    record[index] = (component + 1) as f32 * 0.0078125;
                }
            }
        }
        let integrals = context
            .create_mutable_readback_storage("memory probe integrals", &records)
            .unwrap();
        drop(records);
        let hamiltonian = context
            .create_mutable_readback_storage("memory probe H0", &vec![0.125_f32; n * n])
            .unwrap();
        let resident = GxtbOneElectronResident {
            nao: n,
            overlap: hamiltonian.clone(),
            hamiltonian,
            integrals,
            integral_tiles: None,
        };
        let start = std::time::Instant::now();
        let (stats, (h, ints)) = crate::test_memory::measure(4 * n * n, || {
            context
                .materialize_gxtb_one_electron(&basis, &resident)
                .unwrap()
        });
        let elapsed = start.elapsed().as_secs_f64();
        let expected_sum = n as f64 + (2 * n - 2) as f64 * 0.03125;
        assert_eq!(ints.overlap.sum(), expected_sum);
        assert_eq!(h.hamiltonian.sum(), n as f64 * n as f64 * 0.125);
        assert_eq!(ints.multipole_blocks.len(), 3 * n - 2);
        std::println!(
            "MEMORY123 {}",
            serde_json::json!({"case":"gpu_materialize", "n":n,
            "integral_device_bytes":resident.integrals.size(), "allocated_bytes":stats.allocated,
            "peak_delta_bytes":stats.peak_delta, "plane_allocations":stats.plane_allocations,
            "checksum":ints.multipole_values.iter().sum::<f64>()+ints.overlap.sum()+h.hamiltonian.sum(),
            "elapsed_s":elapsed})
        );
        std::hint::black_box((h, ints));
    }

    #[test]
    fn lowdin_reports_rank_deficient_overlap() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let overlap = context
            .create_mutable_readback_storage("singular overlap", &[1.0_f32; 4])
            .unwrap();
        let (matrix, status) = context.lowdin_from_overlap_f32(&overlap, 2).unwrap();
        assert_eq!(
            context
                .readback::<u32>(&status, 2, "singular Löwdin status")
                .unwrap(),
            [5, 1]
        );
        assert_eq!(
            context
                .readback::<f32>(&matrix, 4, "singular Löwdin matrix")
                .unwrap(),
            [0.0; 4]
        );
    }

    #[test]
    fn resident_repulsion_geometry_matches_released_kernel() {
        use crate::repulsion::gxtb::{update_repulsion_cache, GxtbRepulsionCache};
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for fixture in [
            "tests/fixtures/gxtb/water/water.xyz",
            "../../bench_data/caffeine.xyz",
        ] {
            let structure = read_structure(
                &Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture),
                None,
                CoordinateUnit::Angstrom,
            )
            .unwrap();
            let model = Model::from_gxtb_tables(&structure).unwrap();
            let prepared = model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .unwrap();
            let before = context.telemetry.snapshot();
            let matrix = context
                .gxtb_prepared_repulsion_kernel_f32(&model, &prepared)
                .unwrap();
            assert_eq!(
                context.telemetry.snapshot().readback_calls,
                before.readback_calls
            );
            let nat = structure.natoms;
            let actual = context
                .readback::<f32>(&matrix, nat * nat, "repulsion kernel test")
                .unwrap();
            let input = prepared.state.repulsion_input();
            let element = &model.repulsion().element;
            let mut expected = GxtbRepulsionCache::new(nat);
            update_repulsion_cache(
                input.positions,
                model.element_ids(),
                model.atomic_numbers(),
                input.coordination_numbers,
                &element.rep_alpha,
                &element.rep_cn,
                input.translations,
                &model.repulsion().parameters,
                &mut expected,
            );
            let mut error = 0.0_f64;
            for row in 0..nat {
                assert_eq!(actual[row * nat + row], 0.0);
                for col in 0..nat {
                    assert_eq!(actual[row * nat + col], actual[col * nat + row]);
                    error = error.max(
                        (f64::from(actual[row * nat + col]) - expected.matrix[[row, col]]).abs(),
                    );
                }
            }
            assert!(actual.iter().any(|&value| value > 1.0e-4));
            let scale = expected.matrix.iter().copied().fold(0.0_f64, f64::max);
            assert!(
                error <= 2.0e-6 * scale.max(1.0),
                "{fixture} repulsion kernel error {error:e}"
            );
            eprintln!("DEVICE_REPULSION {fixture} max_error={error:e} scale={scale:e}");
        }
    }

    #[test]
    fn device_h0_onsite_preserves_reference_rounding() {
        let context = WebGpuContext::request_blocking().unwrap();
        let inputs = [
            (-1.278941734923_f64, 0.015794321049, 2.618073290011, 1_u32),
            (-0.503781463171, -0.008432110098, 1.901719383715, 3),
            (1.0 + 2.0_f64.powi(-30), 0.5, 2.0, 1),
            (-4.394827190374, 0.048179351972, 6.100319618037, 5),
        ];
        let mut onsite = Vec::new();
        let mut expected = Vec::new();
        let mut start = 0_u32;
        for (level, coefficient, coordination, count) in inputs {
            let mut coefficients = [0.0_f32; 6];
            for (index, value) in [level, coefficient, coordination].into_iter().enumerate() {
                coefficients[index * 2] = value as f32;
                coefficients[index * 2 + 1] = (value - f64::from(value as f32)) as f32;
            }
            onsite.push(super::super::super::GxtbH0OnsiteF32 {
                coefficients,
                ao_range: [start, count],
            });
            expected.extend(std::iter::repeat_n(
                (level - coefficient * coordination) as f32,
                count as usize,
            ));
            start += count;
        }
        let n = start as usize;
        let before = context.telemetry.snapshot();
        let output = context.gxtb_h0_onsite_f32(n, &onsite).unwrap();
        let telemetry = context.telemetry.snapshot().delta_since(before);
        assert_eq!(
            telemetry.initialization_bytes,
            (16 + onsite.len() * size_of::<super::super::super::GxtbH0OnsiteF32>()) as u64
        );
        assert_eq!(telemetry.readback_calls, 0);
        assert_eq!(telemetry.dispatches, 1);
        let values = context
            .readback::<f32>(&output, n * n, "onsite test")
            .unwrap();
        for row in 0..n {
            for col in 0..n {
                assert_eq!(
                    values[row * n + col],
                    if row == col { expected[row] } else { 0.0 }
                );
            }
        }
        assert!(expected[4] > 0.0 && expected[4] < f32::EPSILON);
    }

    #[test]
    fn resident_one_electron_integrals_match_cpu() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for fixture in [
            "tests/fixtures/gxtb/water/water.xyz",
            "tests/fixtures/gxtb/h2s_bent/h2s_bent.xyz",
            "tests/fixtures/gxtb/fecl2_high_spin/fecl2.xyz",
            "../../bench_data/caffeine.xyz",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let model = Model::from_gxtb_tables(&structure).unwrap();
            let prepared = model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .unwrap();
            let before = context.telemetry.snapshot();
            let device_prepared = model
                .prepare_resident_pre_scf_components(
                    &structure,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                    &context,
                )
                .unwrap();
            assert!(device_prepared.repulsion_energies.is_none());
            assert!(device_prepared.repulsion_energy.is_none());
            assert!(device_prepared.scf_integrals.overlap.is_empty());
            assert!(device_prepared.one_electron.hamiltonian.is_empty());
            let resident = device_prepared.device_one_electron.as_ref().unwrap();
            assert_eq!(
                resident.integrals.size(),
                (40 * resident.nao * resident.nao) as u64
            );
            let after = context.telemetry.snapshot();
            assert_eq!(
                after.readback_calls, before.readback_calls,
                "device producer must retain its outputs"
            );
            let n = resident.nao;
            let (orthogonalizer, status) = context
                .lowdin_from_overlap_f32(&resident.overlap, n)
                .unwrap();
            let state = context
                .readback::<u32>(&status, 2, "test Löwdin status")
                .unwrap();
            assert_eq!(state, [0, n as u32], "{fixture} Löwdin status");
            let x = context
                .readback::<f32>(&orthogonalizer, n * n, "test Löwdin matrix")
                .unwrap();
            let x = ndarray::Array2::from_shape_vec((n, n), x.into_iter().map(f64::from).collect())
                .unwrap();
            let metric = x.t().dot(&prepared.scf_integrals.overlap.dot(&x));
            let metric_error = metric
                .indexed_iter()
                .map(|((row, col), value)| (value - if row == col { 1.0 } else { 0.0 }).abs())
                .fold(0.0_f64, f64::max);
            let s = context
                .readback::<f32>(&resident.overlap, n * n, "test device overlap")
                .unwrap();
            let s = ndarray::Array2::from_shape_vec((n, n), s.into_iter().map(f64::from).collect())
                .unwrap();
            let device_metric = x.t().dot(&s.dot(&x));
            let device_metric_error = device_metric
                .indexed_iter()
                .map(|((row, col), value)| (value - if row == col { 1.0 } else { 0.0 }).abs())
                .fold(0.0_f64, f64::max);
            let overlap_diagonal_error = (0..n)
                .map(|ao| (s[[ao, ao]] - prepared.scf_integrals.overlap[[ao, ao]]).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("DEVICE_LOWDIN {fixture} metric_error={metric_error:e} device_metric_error={device_metric_error:e} overlap_diagonal_error={overlap_diagonal_error:e}");
            assert!(
                metric_error < 2.0e-5,
                "{fixture} metric error {metric_error:e}"
            );
            assert!(
                device_metric_error <= 5.0e-7,
                "{fixture} device metric error {device_metric_error:e}"
            );
            let actual = context
                .readback::<[f32; 10]>(&resident.integrals, n * n, "test device integrals")
                .unwrap();
            let dipole = prepared.scf_integrals.materialize_dipole_dense(n);
            let quadrupole = prepared.scf_integrals.materialize_quadrupole_dense(n);
            let mut max_error = [0.0_f64; 10];
            let mut max_reference = [0.0_f64; 10];
            for row in 0..n {
                for col in 0..n {
                    let value = actual[row * n + col];
                    let expected = std::iter::once(prepared.scf_integrals.overlap[[row, col]])
                        .chain(dipole.iter().map(|matrix| matrix[[row, col]]))
                        .chain(quadrupole.iter().map(|matrix| matrix[[row, col]]));
                    for (component, reference) in expected.enumerate() {
                        let index = component;
                        assert!(value[index].is_finite());
                        max_error[component] =
                            max_error[component].max((f64::from(value[index]) - reference).abs());
                        max_reference[component] = max_reference[component].max(reference.abs());
                    }
                }
            }
            eprintln!("DEVICE_INTEGRALS {fixture} error={max_error:?}");
            for component in 0..10 {
                assert!(
                    max_error[component] <= 2.0e-5 * (1.0 + max_reference[component]),
                    "{fixture} component {component}: error={}, scale={}",
                    max_error[component],
                    max_reference[component]
                );
            }
        }
    }
}
