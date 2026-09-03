use super::super::{
    validate_gxtb_qvszp_shell_inputs_f32, GxtbQvszpAtomF32, GxtbQvszpPreparedShellF32,
    GxtbQvszpShellInputF32,
};
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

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

impl WebGpuContext {
    /// Materialize source/binary g-xTB q-vSZP shells and local coefficient responses.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_qvszp_prepare_shells_f32(
        &self,
        atoms: &[GxtbQvszpAtomF32],
        shells: &[GxtbQvszpShellInputF32],
    ) -> Result<Vec<GxtbQvszpPreparedShellF32>> {
        let primitive_count = validate_gxtb_qvszp_shell_inputs_f32(atoms, shells)?;
        if shells.is_empty() {
            return Ok(Vec::new());
        }
        let atoms_gpu = atoms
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
        let mut shells_gpu = Vec::with_capacity(shells.len());
        let mut primitives_gpu = Vec::with_capacity(primitive_count);
        let mut offsets = Vec::with_capacity(shells.len());
        for shell in shells {
            let offset = to_u32(primitives_gpu.len(), "q-vSZP primitive offset")?;
            let count = to_u32(shell.primitives.len(), "q-vSZP shell primitive count")?;
            offsets.push((offset as usize, count as usize));
            shells_gpu.push(QvszpShellGpu {
                offset_count_angular_atom: [offset, count, shell.angular, shell.atom],
            });
            primitives_gpu.extend(shell.primitives.iter().map(|primitive| QvszpPrimitiveGpu {
                exponent_coefficients: [
                    primitive.exponent,
                    primitive.base_coefficient,
                    primitive.charge_coefficient,
                    0.0,
                ],
            }));
        }
        let params = QvszpParamsGpu {
            atom_count: to_u32(atoms.len(), "q-vSZP atom count")?,
            shell_count: to_u32(shells.len(), "q-vSZP shell count")?,
            primitive_count: to_u32(primitive_count, "q-vSZP primitive count")?,
            reserved0: 0,
        };
        let params_buffer = self.create_uniform("g-xTB q-vSZP params", &params);
        let atom_buffer = self.create_storage("g-xTB q-vSZP atoms", &atoms_gpu)?;
        let shell_buffer = self.create_storage("g-xTB q-vSZP shells", &shells_gpu)?;
        let primitive_buffer = self.create_storage("g-xTB q-vSZP primitives", &primitives_gpu)?;
        let shell_output =
            self.create_output::<QvszpShellOutputGpu>("g-xTB q-vSZP shell output", shells.len())?;
        let primitive_output = self.create_output::<QvszpPrimitiveOutputGpu>(
            "g-xTB q-vSZP primitive output",
            primitive_count,
        )?;
        self.dispatch(
            find_kernel("gxtb_qvszp_shell_prepare_main")?,
            &[
                (0, &params_buffer),
                (1, &atom_buffer),
                (2, &shell_buffer),
                (3, &primitive_buffer),
                (4, &shell_output),
                (5, &primitive_output),
            ],
            [div_ceil(params.shell_count, 64), 1, 1],
        );
        let shell_values = self.readback::<QvszpShellOutputGpu>(
            &shell_output,
            shells.len(),
            "g-xTB q-vSZP shell output",
        )?;
        let primitive_values = self.readback::<QvszpPrimitiveOutputGpu>(
            &primitive_output,
            primitive_count,
            "g-xTB q-vSZP primitive output",
        )?;

        Ok(shells
            .iter()
            .zip(shell_values)
            .zip(offsets)
            .map(|((shell, state), (offset, count))| {
                let primitive_slice = &primitive_values[offset..offset + count];
                GxtbQvszpPreparedShellF32 {
                    angular: shell.angular,
                    atom: shell.atom,
                    effective_charge: state.state[0],
                    self_overlap: state.state[1],
                    normalization: state.state[2],
                    normalization_derivative: state.state[3],
                    exponents: shell
                        .primitives
                        .iter()
                        .map(|primitive| primitive.exponent)
                        .collect(),
                    coefficients: primitive_slice
                        .iter()
                        .map(|value| value.exponent_coefficient_derivative[1])
                        .collect(),
                    coefficient_derivatives: primitive_slice
                        .iter()
                        .map(|value| value.exponent_coefficient_derivative[2])
                        .collect(),
                }
            })
            .collect())
    }
}
