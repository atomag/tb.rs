use super::super::{validate_gxtb_h1_local_centered_input_f32, GxtbH1LocalCenteredInputF32};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbH1ParamsGpu {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbH1AtomGpu {
    position: [f32; 4],
    field: [f32; 4],
}

impl WebGpuContext {
    /// Evaluate the separately named released static g-xTB H1 AO matrix.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_h1_local_centered_matrix_f32(
        &self,
        input: &GxtbH1LocalCenteredInputF32,
    ) -> Result<Vec<f32>> {
        let matrix_len = validate_gxtb_h1_local_centered_input_f32(input)?;
        let params = GxtbH1ParamsGpu {
            nao: input.nao,
            atom_count: input.atom_count,
            reserved0: 0,
            reserved1: 0,
        };
        let atoms = input
            .positions
            .iter()
            .zip(&input.field)
            .map(|(position, field)| GxtbH1AtomGpu {
                position: [position[0], position[1], position[2], 0.0],
                field: [field[0], field[1], field[2], 0.0],
            })
            .collect::<Vec<_>>();
        let dipole = input
            .dipole_col
            .iter()
            .map(|value| [value[0], value[1], value[2], 0.0])
            .collect::<Vec<_>>();

        let params_buffer = self.create_uniform("g-xTB static H1 params", &params);
        let ao_atoms_buffer = self.create_storage("g-xTB static H1 AO owners", &input.ao_atoms)?;
        let atoms_buffer = self.create_storage("g-xTB static H1 atoms", &atoms)?;
        let overlap_buffer = self.create_storage("g-xTB static H1 overlap", &input.overlap)?;
        let dipole_buffer = self.create_storage("g-xTB static H1 column dipoles", &dipole)?;
        let directed_buffer =
            self.create_output::<f32>("g-xTB static H1 directed output", matrix_len)?;
        let symmetric_buffer =
            self.create_output::<f32>("g-xTB static H1 symmetric output", matrix_len)?;

        self.dispatch(
            find_kernel("gxtb_h1_local_centered_raw_main")?,
            &[
                (0, &params_buffer),
                (1, &ao_atoms_buffer),
                (2, &atoms_buffer),
                (3, &overlap_buffer),
                (4, &dipole_buffer),
                (5, &directed_buffer),
            ],
            [div_ceil(params.nao, 8), div_ceil(params.nao, 8), 1],
        );
        self.dispatch(
            find_kernel("gxtb_h1_local_centered_symmetrize_main")?,
            &[
                (0, &params_buffer),
                (1, &directed_buffer),
                (2, &symmetric_buffer),
            ],
            [div_ceil(params.nao, 8), div_ceil(params.nao, 8), 1],
        );
        self.readback::<f32>(
            &symmetric_buffer,
            matrix_len,
            "g-xTB static H1 symmetric output",
        )
    }
}
