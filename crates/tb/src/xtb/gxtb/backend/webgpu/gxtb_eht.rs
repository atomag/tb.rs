use super::super::{
    validate_gxtb_eht_shell_pair_inputs_f32, GxtbEhtPairF32, GxtbEhtPairOutputF32, GxtbEhtShellF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtParamsGpu {
    pair_count: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtShellGpu {
    level_cn: [f32; 4],
    polynomial: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtPairGpu {
    shell_indices: [u32; 2],
    block_index: u32,
    hscale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtPairOutputGpu {
    values: [f32; 4],
    polynomial_data: [f32; 4],
}

impl WebGpuContext {
    /// Execute the maintained g-xTB EHT shell-pair scalar kernel on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_eht_shell_pair_factors_f32(
        &self,
        shells: &[GxtbEhtShellF32],
        pairs: &[GxtbEhtPairF32],
    ) -> Result<Vec<GxtbEhtPairOutputF32>> {
        validate_gxtb_eht_shell_pair_inputs_f32(shells, pairs)?;
        let packed_shells = shells
            .iter()
            .map(|shell| GxtbEhtShellGpu {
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
        let packed_pairs = pairs
            .iter()
            .enumerate()
            .map(|(pair_index, pair)| {
                Ok(GxtbEhtPairGpu {
                    shell_indices: [pair.shell_a, pair.shell_b],
                    block_index: to_u32(pair_index, "g-xTB EHT pair geometry index")?,
                    hscale: pair.hscale,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let pair_geometry = pairs
            .iter()
            .map(|pair| [0.0_f32, 0.0, 0.0, pair.distance])
            .collect::<Vec<_>>();
        let params = GxtbEhtParamsGpu {
            pair_count: to_u32(pairs.len(), "g-xTB EHT pair count")?,
            shell_count: to_u32(shells.len(), "g-xTB EHT shell count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB EHT params", &params);
        let shells_buffer = self.create_storage("g-xTB EHT shells", &packed_shells)?;
        let pairs_buffer = self.create_storage("g-xTB EHT pairs", &packed_pairs)?;
        let geometry_buffer = self.create_storage("g-xTB EHT pair geometry", &pair_geometry)?;
        let output_buffer =
            self.create_output::<GxtbEhtPairOutputGpu>("g-xTB EHT pair output", pairs.len())?;
        self.dispatch(
            find_kernel("gxtb_eht_shell_pair_main")?,
            &[
                (0, &params_buffer),
                (1, &shells_buffer),
                (2, &pairs_buffer),
                (3, &output_buffer),
                (4, &geometry_buffer),
            ],
            [div_ceil(params.pair_count, 64), 1, 1],
        );
        let packed = self.readback::<GxtbEhtPairOutputGpu>(
            &output_buffer,
            pairs.len(),
            "g-xTB EHT pair output",
        )?;
        packed
            .into_iter()
            .zip(pairs)
            .enumerate()
            .map(|(index, (value, pair))| {
                let result = GxtbEhtPairOutputF32 {
                    hamiltonian_factor: value.values[0],
                    radial_derivative: value.values[1],
                    cn_derivative_a: value.values[2],
                    cn_derivative_b: value.values[3],
                    shell_polynomial_product: value.polynomial_data[0],
                    shell_polynomial_radial_derivative: value.polynomial_data[1],
                    shell_polynomial_a: value.polynomial_data[2],
                    shell_polynomial_b: value.polynomial_data[3],
                    distance: pair.distance,
                };
                if ![
                    result.hamiltonian_factor,
                    result.radial_derivative,
                    result.cn_derivative_a,
                    result.cn_derivative_b,
                    result.shell_polynomial_product,
                    result.shell_polynomial_radial_derivative,
                    result.shell_polynomial_a,
                    result.shell_polynomial_b,
                    result.distance,
                ]
                .into_iter()
                .all(f32::is_finite)
                {
                    return Err(Error::Numerical(format!(
                        "WebGPU g-xTB EHT pair {index} produced a non-finite result"
                    )));
                }
                Ok(result)
            })
            .collect()
    }
}
