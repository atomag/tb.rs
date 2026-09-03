use super::super::{validate_gxtb_one_electron_input_f32, GxtbOneElectronInputF32};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbOneElectronParamsGpu {
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

impl WebGpuContext {
    /// Recompose the prepared g-xTB one-electron Hamiltonian on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_one_electron_hamiltonian_f32(
        &self,
        input: &GxtbOneElectronInputF32,
    ) -> Result<Vec<f32>> {
        let len = validate_gxtb_one_electron_input_f32(input)?;
        let params = GxtbOneElectronParamsGpu {
            value_count: to_u32(len, "g-xTB one-electron value count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let params_buffer = self.create_uniform("g-xTB one-electron params", &params);
        let eht_buffer = self.create_storage("g-xTB one-electron EHT", &input.h_eht)?;
        let h1_buffer =
            self.create_storage("g-xTB one-electron static H1", &input.h_h1_anisotropy)?;
        let acp_buffer = self.create_storage("g-xTB one-electron ACP", &input.h_acp)?;
        let output_buffer = self.create_output::<f32>("g-xTB one-electron output", len)?;
        self.dispatch(
            find_kernel("gxtb_one_electron_sum_main")?,
            &[
                (0, &params_buffer),
                (1, &eht_buffer),
                (2, &h1_buffer),
                (3, &acp_buffer),
                (4, &output_buffer),
            ],
            [div_ceil(params.value_count, 64), 1, 1],
        );
        self.readback::<f32>(&output_buffer, len, "g-xTB one-electron output")
    }
}
