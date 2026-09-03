use super::super::{validate_gxtb_h1_field_input_f32, GxtbH1FieldInputF32};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbH1FieldParamsGpu {
    atom_count: u32,
    term_count: u32,
    reserved0: u32,
    reserved1: u32,
    steepness: f32,
    reserved2: f32,
    reserved3: f32,
    reserved4: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbH1FieldTermGpu {
    displacement_scale: [f32; 4],
    reference_sign: [f32; 4],
}

impl WebGpuContext {
    /// Evaluate the released static-H1 atom field and retain its vec4 buffer.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn gxtb_h1_binary_field_buffer_f32(
        &self,
        input: &GxtbH1FieldInputF32,
    ) -> Result<wgpu::Buffer> {
        validate_gxtb_h1_field_input_f32(input)?;
        if input.terms.is_empty() {
            return self.create_storage(
                "g-xTB static H1 zero field",
                &vec![[0.0_f32; 4]; input.atom_count as usize],
            );
        }
        let terms = input
            .terms
            .iter()
            .map(|term| GxtbH1FieldTermGpu {
                displacement_scale: [
                    term.displacement[0],
                    term.displacement[1],
                    term.displacement[2],
                    term.pair_scale,
                ],
                reference_sign: [term.reference_distance, term.sign, 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        let params = GxtbH1FieldParamsGpu {
            atom_count: input.atom_count,
            term_count: to_u32(input.terms.len(), "g-xTB static H1 field term count")?,
            reserved0: 0,
            reserved1: 0,
            steepness: input.steepness,
            reserved2: 0.0,
            reserved3: 0.0,
            reserved4: 0.0,
        };
        let params_buffer = self.create_uniform("g-xTB static H1 field params", &params);
        let offsets_buffer =
            self.create_storage("g-xTB static H1 field offsets", &input.offsets)?;
        let terms_buffer = self.create_storage("g-xTB static H1 field terms", &terms)?;
        let output_buffer = self
            .create_output::<[f32; 4]>("g-xTB static H1 field output", input.atom_count as usize)?;
        self.dispatch(
            find_kernel("gxtb_h1_binary_field_main")?,
            &[
                (0, &params_buffer),
                (1, &offsets_buffer),
                (2, &terms_buffer),
                (3, &output_buffer),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        Ok(output_buffer)
    }

    /// Evaluate the separately named released static-H1 atom field on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_h1_binary_field_f32(
        &self,
        input: &GxtbH1FieldInputF32,
    ) -> Result<Vec<[f32; 3]>> {
        let output_buffer = self.gxtb_h1_binary_field_buffer_f32(input)?;
        Ok(self
            .readback::<[f32; 4]>(
                &output_buffer,
                input.atom_count as usize,
                "g-xTB static H1 field output",
            )?
            .into_iter()
            .map(|value| [value[0], value[1], value[2]])
            .collect())
    }
}
