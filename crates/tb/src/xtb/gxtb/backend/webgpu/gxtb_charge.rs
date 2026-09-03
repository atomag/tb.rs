use super::super::{
    CompensatedSumF32, GxtbEnergyPotentialF32, GxtbFirstOrderF32, GxtbFirstOrderSwitchF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct GxtbChargeParamsGpu {
    pub(super) shell_count: u32,
    pub(super) atom_count: u32,
    pub(super) reserved0: u32,
    pub(super) reserved1: u32,
    pub(super) erf_scale: f32,
    pub(super) charge_offset: f32,
    pub(super) damping_strength: f32,
    pub(super) discontinuity_weight: f32,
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

fn finite(mut values: impl Iterator<Item = f32>) -> bool {
    values.all(f32::is_finite)
}

fn validate_shell_vector(values: &[f32], shell_count: usize, label: &str) -> Result<()> {
    if shell_count == 0 || values.len() != shell_count || !finite(values.iter().copied()) {
        return Err(Error::InvalidInput(format!(
            "WebGPU {label} requires {shell_count} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

fn base_params(shell_count: usize) -> Result<GxtbChargeParamsGpu> {
    Ok(GxtbChargeParamsGpu {
        shell_count: to_u32(shell_count, "g-xTB charge shell count")?,
        atom_count: 0,
        reserved0: 0,
        reserved1: 0,
        erf_scale: 1.0,
        charge_offset: 0.0,
        damping_strength: 0.0,
        discontinuity_weight: 0.0,
    })
}

impl WebGpuContext {
    /// Execute the released-finite TB1 shell energy and its local/atom-wide potential owners.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_first_order_energy_potential_f32(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        shell_to_atom: &[u32],
        onsite_chemical_potential: &[f32],
        fixed_offsite_potential: &[f32],
        switch_parameters: GxtbFirstOrderSwitchF32,
    ) -> Result<GxtbFirstOrderF32> {
        let shell_count = shell_charge.len();
        let atom_count = atomic_charge.len();
        for (label, values) in [
            ("g-xTB TB1 shell charge", shell_charge),
            (
                "g-xTB TB1 onsite chemical potential",
                onsite_chemical_potential,
            ),
            ("g-xTB TB1 fixed offsite potential", fixed_offsite_potential),
        ] {
            validate_shell_vector(values, shell_count, label)?;
        }
        if atom_count == 0
            || atomic_charge.len() != atom_count
            || !finite(atomic_charge.iter().copied())
            || shell_to_atom.len() != shell_count
            || ![
                switch_parameters.erf_scale,
                switch_parameters.charge_offset,
                switch_parameters.damping_strength,
                switch_parameters.discontinuity_weight,
            ]
            .into_iter()
            .all(f32::is_finite)
            || switch_parameters.erf_scale <= 0.0
            || switch_parameters.charge_offset < 0.0
            || switch_parameters.damping_strength < 0.0
            || switch_parameters.discontinuity_weight < 0.0
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB TB1 atom arrays or switch parameters are invalid".to_string(),
            ));
        }
        for (shell, &atom) in shell_to_atom.iter().enumerate() {
            if atom as usize >= atom_count {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB TB1 shell {shell} maps to atom {atom}, atom count is {atom_count}"
                )));
            }
        }
        let params = GxtbChargeParamsGpu {
            shell_count: to_u32(shell_count, "g-xTB TB1 shell count")?,
            atom_count: to_u32(atom_count, "g-xTB TB1 atom count")?,
            reserved0: 0,
            reserved1: 0,
            erf_scale: switch_parameters.erf_scale,
            charge_offset: switch_parameters.charge_offset,
            damping_strength: switch_parameters.damping_strength,
            discontinuity_weight: switch_parameters.discontinuity_weight,
        };
        let params_buffer = self.create_uniform("g-xTB TB1 params", &params);
        let shell_buffer = self.create_storage("g-xTB TB1 shell charge", shell_charge)?;
        let atom_buffer = self.create_storage("g-xTB TB1 atomic charge", atomic_charge)?;
        let map_buffer = self.create_storage("g-xTB TB1 shell-to-atom", shell_to_atom)?;
        let onsite_buffer = self.create_storage(
            "g-xTB TB1 onsite chemical potential",
            onsite_chemical_potential,
        )?;
        let offsite_buffer =
            self.create_storage("g-xTB TB1 fixed offsite potential", fixed_offsite_potential)?;
        let shell_output =
            self.create_output::<[f32; 2]>("g-xTB TB1 shell energy-potential", shell_count)?;
        let atom_output = self.create_output::<f32>("g-xTB TB1 atom potential", atom_count)?;
        self.dispatch(
            find_kernel("gxtb_first_order_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &shell_buffer),
                (2, &atom_buffer),
                (3, &map_buffer),
                (4, &onsite_buffer),
                (5, &offsite_buffer),
                (6, &shell_output),
                (7, &atom_output),
            ],
            [
                div_ceil(params.shell_count.max(params.atom_count), 64),
                1,
                1,
            ],
        );
        let (packed, atom_potential) = self.readback_many(
            &[
                (&shell_output, shell_count * std::mem::size_of::<[f32; 2]>()),
                (&atom_output, atom_count * std::mem::size_of::<f32>()),
            ],
            "g-xTB TB1 outputs",
            |slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 2]>(
                        slices[0],
                        shell_count,
                        "g-xTB TB1 shell energy-potential",
                    )?,
                    pod_vec_from_bytes::<f32>(slices[1], atom_count, "g-xTB TB1 atom potential")?,
                ))
            },
        )?;
        let mut energy = CompensatedSumF32::default();
        let mut energy_partials = Vec::with_capacity(shell_count);
        let mut local_shell_potential = Vec::with_capacity(shell_count);
        for value in packed {
            energy.add(value[0]);
            energy_partials.push(value[0]);
            local_shell_potential.push(value[1]);
        }
        let total_shell_potential = shell_to_atom
            .iter()
            .enumerate()
            .map(|(shell, &atom)| local_shell_potential[shell] + atom_potential[atom as usize])
            .collect();
        Ok(GxtbFirstOrderF32 {
            energy: energy.total(),
            energy_partials,
            local_shell_potential,
            atom_potential,
            total_shell_potential,
        })
    }

    /// Execute the quadratic TB2 shell energy and potential.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_second_order_energy_potential_f32(
        &self,
        shell_charge: &[f32],
        kernel: &[f32],
    ) -> Result<GxtbEnergyPotentialF32> {
        let shell_count = shell_charge.len();
        validate_shell_vector(shell_charge, shell_count, "g-xTB TB2 shell charge")?;
        let matrix_len = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB TB2 matrix shape overflows usize".to_string())
        })?;
        if kernel.len() != matrix_len || !finite(kernel.iter().copied()) {
            return Err(Error::InvalidInput(format!(
                "WebGPU g-xTB TB2 kernel needs {matrix_len} finite values, got {}",
                kernel.len()
            )));
        }
        let params = base_params(shell_count)?;
        let params_buffer = self.create_uniform("g-xTB TB2 params", &params);
        let charge_buffer = self.create_storage("g-xTB TB2 shell charge", shell_charge)?;
        let kernel_buffer = self.create_storage("g-xTB TB2 kernel", kernel)?;
        let output = self.create_output::<[f32; 2]>("g-xTB TB2 energy-potential", shell_count)?;
        self.dispatch(
            find_kernel("gxtb_second_order_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &charge_buffer),
                (8, &kernel_buffer),
                (9, &output),
            ],
            [div_ceil(params.shell_count, 64), 1, 1],
        );
        Ok(reduce_energy_potential(self.readback::<[f32; 2]>(
            &output,
            shell_count,
            "g-xTB TB2 energy-potential",
        )?))
    }

    /// Execute the released-finite shell-only cubic TB3 energy and potential.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_third_order_energy_potential_f32(
        &self,
        shell_charge: &[f32],
        gamma: &[f32],
        tau: &[f32],
    ) -> Result<GxtbEnergyPotentialF32> {
        let shell_count = shell_charge.len();
        validate_shell_vector(shell_charge, shell_count, "g-xTB TB3 shell charge")?;
        validate_shell_vector(gamma, shell_count, "g-xTB TB3 Gamma")?;
        let matrix_len = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB TB3 matrix shape overflows usize".to_string())
        })?;
        if tau.len() != matrix_len || !finite(tau.iter().copied()) {
            return Err(Error::InvalidInput(format!(
                "WebGPU g-xTB TB3 tau needs {matrix_len} finite values, got {}",
                tau.len()
            )));
        }
        let params = base_params(shell_count)?;
        let params_buffer = self.create_uniform("g-xTB TB3 params", &params);
        let charge_buffer = self.create_storage("g-xTB TB3 shell charge", shell_charge)?;
        let gamma_buffer = self.create_storage("g-xTB TB3 Gamma", gamma)?;
        let tau_buffer = self.create_storage("g-xTB TB3 tau", tau)?;
        let output = self.create_output::<[f32; 2]>("g-xTB TB3 energy-potential", shell_count)?;
        self.dispatch(
            find_kernel("gxtb_third_order_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &charge_buffer),
                (10, &gamma_buffer),
                (11, &tau_buffer),
                (12, &output),
            ],
            [div_ceil(params.shell_count, 64), 1, 1],
        );
        Ok(reduce_energy_potential(self.readback::<[f32; 2]>(
            &output,
            shell_count,
            "g-xTB TB3 energy-potential",
        )?))
    }

    /// Execute the production shell-resolved quartic TB4 confinement.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_fourth_order_shell_energy_potential_f32(
        &self,
        shell_charge: &[f32],
        fourth_order_derivative: &[f32],
    ) -> Result<GxtbEnergyPotentialF32> {
        let shell_count = shell_charge.len();
        validate_shell_vector(shell_charge, shell_count, "g-xTB TB4 shell charge")?;
        validate_shell_vector(fourth_order_derivative, shell_count, "g-xTB TB4 derivative")?;
        let params = base_params(shell_count)?;
        let params_buffer = self.create_uniform("g-xTB TB4 params", &params);
        let charge_buffer = self.create_storage("g-xTB TB4 shell charge", shell_charge)?;
        let derivative_buffer =
            self.create_storage("g-xTB TB4 derivative", fourth_order_derivative)?;
        let output = self.create_output::<[f32; 2]>("g-xTB TB4 energy-potential", shell_count)?;
        self.dispatch(
            find_kernel("gxtb_fourth_order_shell_energy_potential_main")?,
            &[
                (0, &params_buffer),
                (1, &charge_buffer),
                (13, &derivative_buffer),
                (14, &output),
            ],
            [div_ceil(params.shell_count, 64), 1, 1],
        );
        Ok(reduce_energy_potential(self.readback::<[f32; 2]>(
            &output,
            shell_count,
            "g-xTB TB4 energy-potential",
        )?))
    }
}
