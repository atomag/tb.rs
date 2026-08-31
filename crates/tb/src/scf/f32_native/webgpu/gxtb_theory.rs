use super::super::{CompensatedSumF32, GxtbEnergyPotentialF32};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct GxtbTheoryParamsGpu {
    pub(super) shell_count: u32,
    pub(super) atom_count: u32,
    pub(super) reserved0: u32,
    pub(super) reserved1: u32,
}

fn reduce_energy_potential(packed: Vec<[f32; 2]>) -> GxtbEnergyPotentialF32 {
    let mut energy = CompensatedSumF32::default();
    let mut energy_partials = Vec::with_capacity(packed.len());
    let mut potential = Vec::with_capacity(packed.len());
    for value in packed {
        energy.add(value[0]);
        energy_partials.push(value[0]);
        potential.push(value[1]);
    }
    GxtbEnergyPotentialF32 {
        energy: energy.total(),
        energy_partials,
        potential,
    }
}

impl WebGpuContext {
    /// Execute g-xTB SI Eqs. 120/124 onsite spin energy and shell potential.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_spin_energy_potential_f32(
        &self,
        shell_magnetization: &[f32],
        shell_to_atom: &[u32],
        shell_spin_matrix: &[f32],
    ) -> Result<GxtbEnergyPotentialF32> {
        let shell_count = shell_magnetization.len();
        let matrix_len = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB spin matrix shape overflows usize".to_string())
        })?;
        if shell_count == 0
            || shell_to_atom.len() != shell_count
            || shell_spin_matrix.len() != matrix_len
            || !shell_magnetization
                .iter()
                .chain(shell_spin_matrix)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB spin requires matching nonempty finite shell arrays".to_string(),
            ));
        }
        let atom_count = shell_to_atom
            .iter()
            .copied()
            .max()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Error::InvalidInput("WebGPU g-xTB spin has no atoms".to_string()))?;
        let params = GxtbTheoryParamsGpu {
            shell_count: to_u32(shell_count, "g-xTB spin shell count")?,
            atom_count,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB spin params", &params);
        let magnetization_buffer =
            self.create_storage("g-xTB spin magnetization", shell_magnetization)?;
        let map_buffer = self.create_storage("g-xTB spin shell-to-atom", shell_to_atom)?;
        let matrix_buffer = self.create_storage("g-xTB spin matrix", shell_spin_matrix)?;
        let output = self.create_output::<[f32; 2]>("g-xTB spin energy-potential", shell_count)?;
        self.dispatch(
            find_kernel("gxtb_spin_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &magnetization_buffer),
                (2, &map_buffer),
                (3, &matrix_buffer),
                (4, &output),
            ],
            [div_ceil(params.shell_count, 64), 1, 1],
        );
        Ok(reduce_energy_potential(self.readback::<[f32; 2]>(
            &output,
            shell_count,
            "g-xTB spin energy-potential",
        )?))
    }

    /// Execute g-xTB SI Eqs. 140b/143 fourth-order charge confinement.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_fourth_order_energy_potential_f32(
        &self,
        atomic_charge: &[f32],
        fourth_order_derivative: &[f32],
    ) -> Result<GxtbEnergyPotentialF32> {
        let atom_count = atomic_charge.len();
        if atom_count == 0
            || fourth_order_derivative.len() != atom_count
            || !atomic_charge
                .iter()
                .chain(fourth_order_derivative)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB fourth-order term requires matching nonempty finite atom arrays"
                    .to_string(),
            ));
        }
        let params = GxtbTheoryParamsGpu {
            shell_count: 0,
            atom_count: to_u32(atom_count, "g-xTB fourth-order atom count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB fourth-order params", &params);
        let charge_buffer = self.create_storage("g-xTB fourth-order charge", atomic_charge)?;
        let derivative_buffer =
            self.create_storage("g-xTB fourth-order derivative", fourth_order_derivative)?;
        let output =
            self.create_output::<[f32; 2]>("g-xTB fourth-order energy-potential", atom_count)?;
        self.dispatch(
            find_kernel("gxtb_fourth_order_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (5, &charge_buffer),
                (6, &derivative_buffer),
                (7, &output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        Ok(reduce_energy_potential(self.readback::<[f32; 2]>(
            &output,
            atom_count,
            "g-xTB fourth-order energy-potential",
        )?))
    }
}
