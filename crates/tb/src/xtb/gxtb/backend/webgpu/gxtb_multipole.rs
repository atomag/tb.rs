use super::super::{
    gxtb_spherical_count_f32, validate_gxtb_multipole_inputs_f32, GxtbGaussianShellF32,
    GxtbMultipoleBlockF32, GxtbMultipolePairF32, GxtbMultipoleValueF32,
};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MultipoleParamsGpu {
    shell_count: u32,
    pair_count: u32,
    primitive_count: u32,
    value_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GaussianShellGpu {
    offset_count_angular_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GaussianPrimitiveGpu {
    exponent_coefficient: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MultipolePairGpu {
    shell_indices_offset_reserved: [u32; 4],
    overlap_target: [u32; 4],
    displacement_intcut: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MultipoleValueGpu {
    overlap_dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

impl WebGpuContext {
    /// Evaluate source-backed overlap, dipole, and quadrupole shell blocks on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_multipole_shell_pairs_f32(
        &self,
        shells: &[GxtbGaussianShellF32],
        pairs: &[GxtbMultipolePairF32],
    ) -> Result<Vec<GxtbMultipoleBlockF32>> {
        let value_count = validate_gxtb_multipole_inputs_f32(shells, pairs)?;
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let mut shells_gpu = Vec::with_capacity(shells.len());
        let primitive_count = shells
            .iter()
            .try_fold(0usize, |total, shell| {
                total.checked_add(shell.exponents.len())
            })
            .ok_or_else(|| {
                crate::error::Error::InvalidInput(
                    "WebGPU g-xTB multipole primitive extent overflows usize".to_string(),
                )
            })?;
        let mut primitives_gpu = Vec::with_capacity(primitive_count);
        for shell in shells {
            let offset = to_u32(primitives_gpu.len(), "g-xTB multipole primitive offset")?;
            let count = to_u32(shell.exponents.len(), "g-xTB multipole primitive count")?;
            shells_gpu.push(GaussianShellGpu {
                offset_count_angular_reserved: [offset, count, shell.angular, 0],
            });
            primitives_gpu.extend(shell.exponents.iter().zip(&shell.coefficients).map(
                |(&exponent, &coefficient)| GaussianPrimitiveGpu {
                    exponent_coefficient: [exponent, coefficient, 0.0, 0.0],
                },
            ));
        }

        let mut output_offset = 0usize;
        let mut pair_offsets = Vec::with_capacity(pairs.len());
        let mut pairs_gpu = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let row = &shells[pair.row_shell as usize];
            let col = &shells[pair.col_shell as usize];
            let block_len =
                gxtb_spherical_count_f32(row.angular) * gxtb_spherical_count_f32(col.angular);
            pair_offsets.push((output_offset, block_len, row.angular, col.angular));
            pairs_gpu.push(MultipolePairGpu {
                shell_indices_offset_reserved: [
                    pair.row_shell,
                    pair.col_shell,
                    to_u32(output_offset, "g-xTB multipole output offset")?,
                    0,
                ],
                overlap_target: [
                    to_u32(output_offset, "g-xTB multipole overlap offset")?,
                    to_u32(
                        gxtb_spherical_count_f32(col.angular),
                        "g-xTB multipole overlap stride",
                    )?,
                    0,
                    0,
                ],
                displacement_intcut: [
                    pair.displacement[0],
                    pair.displacement[1],
                    pair.displacement[2],
                    pair.intcut,
                ],
            });
            output_offset += block_len;
        }
        debug_assert_eq!(output_offset, value_count);
        let params = MultipoleParamsGpu {
            shell_count: to_u32(shells.len(), "g-xTB multipole shell count")?,
            pair_count: to_u32(pairs.len(), "g-xTB multipole pair count")?,
            primitive_count: to_u32(primitive_count, "g-xTB multipole primitive count")?,
            value_count: to_u32(value_count, "g-xTB multipole value count")?,
        };
        let params_buffer = self.create_uniform("g-xTB multipole params", &params);
        let shell_buffer = self.create_storage("g-xTB multipole shells", &shells_gpu)?;
        let primitive_buffer =
            self.create_storage("g-xTB multipole primitives", &primitives_gpu)?;
        let pair_buffer = self.create_storage("g-xTB multipole pairs", &pairs_gpu)?;
        let output_buffer =
            self.create_output::<MultipoleValueGpu>("g-xTB multipole output", value_count)?;
        let overlap_output =
            self.create_output::<f32>("g-xTB multipole overlap output", value_count)?;
        self.dispatch(
            find_kernel("gxtb_multipole_shell_pair_main")?,
            &[
                (0, &params_buffer),
                (1, &shell_buffer),
                (2, &primitive_buffer),
                (3, &pair_buffer),
                (4, &output_buffer),
                (5, &overlap_output),
            ],
            linear_workgroups_2d(params.pair_count),
        );
        let output = self.readback::<MultipoleValueGpu>(
            &output_buffer,
            value_count,
            "g-xTB multipole output",
        )?;
        Ok(pair_offsets
            .into_iter()
            .map(
                |(offset, count, row_angular, col_angular)| GxtbMultipoleBlockF32 {
                    row_angular,
                    col_angular,
                    values: output[offset..offset + count]
                        .iter()
                        .map(|value| GxtbMultipoleValueF32 {
                            overlap: value.overlap_dipole[0],
                            dipole: [
                                value.overlap_dipole[1],
                                value.overlap_dipole[2],
                                value.overlap_dipole[3],
                            ],
                            quadrupole: [
                                value.quadrupole0[0],
                                value.quadrupole0[1],
                                value.quadrupole0[2],
                                value.quadrupole0[3],
                                value.quadrupole1[0],
                                value.quadrupole1[1],
                            ],
                        })
                        .collect(),
                },
            )
            .collect())
    }
}
