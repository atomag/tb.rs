use super::super::{
    validate_gxtb_acp_contraction_f32, validate_gxtb_acp_weight_inputs_f32, GxtbAcpContractionF32,
    GxtbAcpWeightInputF32, GxtbAcpWeightOutputF32,
};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbAcpWeightParamsGpu {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbAcpWeightInputGpu {
    values: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbAcpWeightOutputGpu {
    values: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbAcpHamiltonianParamsGpu {
    nao: u32,
    naux: u32,
    reserved0: u32,
    reserved1: u32,
}

impl WebGpuContext {
    /// Evaluate signed g-xTB ACP levels and their Eq. 80 CN derivatives.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_acp_weights_f32(
        &self,
        inputs: &[GxtbAcpWeightInputF32],
    ) -> Result<Vec<GxtbAcpWeightOutputF32>> {
        validate_gxtb_acp_weight_inputs_f32(inputs)?;
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let packed_inputs = inputs
            .iter()
            .map(|input| GxtbAcpWeightInputGpu {
                values: [
                    input.base_coefficient,
                    input.coordination_number,
                    input.average_coordination_number,
                    input.coefficient_cn_scale,
                ],
            })
            .collect::<Vec<_>>();
        let params = GxtbAcpWeightParamsGpu {
            count: to_u32(inputs.len(), "g-xTB ACP weight count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let params_buffer = self.create_uniform("g-xTB ACP weight params", &params);
        let input_buffer = self.create_storage("g-xTB ACP weight input", &packed_inputs)?;
        let output_buffer =
            self.create_output::<GxtbAcpWeightOutputGpu>("g-xTB ACP weight output", inputs.len())?;
        self.dispatch(
            find_kernel("gxtb_acp_weights_main")?,
            &[(0, &params_buffer), (1, &input_buffer), (2, &output_buffer)],
            [div_ceil(params.count, 64), 1, 1],
        );
        let packed_output = self.readback::<GxtbAcpWeightOutputGpu>(
            &output_buffer,
            inputs.len(),
            "g-xTB ACP weight output",
        )?;
        Ok(packed_output
            .into_iter()
            .map(|output| GxtbAcpWeightOutputF32 {
                weight: output.values[0],
                cn_derivative: output.values[1],
            })
            .collect())
    }

    /// Build the finite g-xTB ACP Hamiltonian on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_acp_hamiltonian_f32(
        &self,
        input: &GxtbAcpContractionF32,
    ) -> Result<Vec<f32>> {
        let output_len = validate_gxtb_acp_contraction_f32(input)?;
        let params = GxtbAcpHamiltonianParamsGpu {
            nao: input.nao,
            naux: input.naux,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB ACP Hamiltonian params", &params);
        let overlap_buffer = self.create_storage("g-xTB ACP overlap", &input.overlap)?;
        let weights_buffer = self.create_storage("g-xTB ACP weights", &input.weights)?;
        let output_buffer =
            self.create_output::<f32>("g-xTB ACP Hamiltonian output", output_len)?;
        self.dispatch(
            find_kernel("gxtb_acp_hamiltonian_main")?,
            &[
                (0, &params_buffer),
                (1, &overlap_buffer),
                (2, &weights_buffer),
                (3, &output_buffer),
            ],
            [div_ceil(params.nao, 8), div_ceil(params.nao, 8), 1],
        );
        self.readback::<f32>(&output_buffer, output_len, "g-xTB ACP Hamiltonian output")
    }
}
