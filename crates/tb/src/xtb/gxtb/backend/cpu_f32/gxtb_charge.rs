use super::{
    portable_erf_derivative_f32, portable_erf_f32, CompensatedSumF32, GxtbEnergyPotentialF32,
};
use crate::error::{Error, Result};

/// Parameters of the smooth first-order derivative-discontinuity switch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GxtbFirstOrderSwitchF32 {
    pub erf_scale: f32,
    pub charge_offset: f32,
    pub damping_strength: f32,
    pub discontinuity_weight: f32,
}

impl Default for GxtbFirstOrderSwitchF32 {
    fn default() -> Self {
        Self {
            erf_scale: 1.0,
            charge_offset: 2.0 / 3.0,
            damping_strength: 0.025,
            discontinuity_weight: 0.5,
        }
    }
}

/// Native-f32 first-order g-xTB energy and its two potential owners.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbFirstOrderF32 {
    pub energy: f32,
    pub energy_partials: Vec<f32>,
    pub local_shell_potential: Vec<f32>,
    pub atom_potential: Vec<f32>,
    pub total_shell_potential: Vec<f32>,
}

fn require_finite(values: &[f32], expected: usize, label: &str) -> Result<()> {
    if expected == 0 || values.len() != expected || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} requires {expected} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

fn validate_switch(parameters: GxtbFirstOrderSwitchF32) -> Result<()> {
    if ![
        parameters.erf_scale,
        parameters.charge_offset,
        parameters.damping_strength,
        parameters.discontinuity_weight,
    ]
    .into_iter()
    .all(f32::is_finite)
        || parameters.erf_scale <= 0.0
        || parameters.charge_offset < 0.0
        || parameters.damping_strength < 0.0
        || parameters.discontinuity_weight < 0.0
    {
        return Err(Error::InvalidInput(
            "native-f32 g-xTB first-order switch parameters are invalid".to_string(),
        ));
    }
    Ok(())
}

/// Evaluate the target-portable first-order switch `f^(1)(q)`.
#[inline]
pub(crate) fn gxtb_first_order_switch_f32(charge: f32, parameters: GxtbFirstOrderSwitchF32) -> f32 {
    let minus = (charge - parameters.charge_offset) * parameters.erf_scale;
    let plus = (charge + parameters.charge_offset) * parameters.erf_scale;
    1.0 + parameters.discontinuity_weight
        * parameters.damping_strength
        * (portable_erf_f32(minus) + portable_erf_f32(plus))
}

/// Evaluate the exact derivative of [`gxtb_first_order_switch_f32`].
#[inline]
pub(crate) fn gxtb_first_order_switch_derivative_f32(
    charge: f32,
    parameters: GxtbFirstOrderSwitchF32,
) -> f32 {
    let minus = (charge - parameters.charge_offset) * parameters.erf_scale;
    let plus = (charge + parameters.charge_offset) * parameters.erf_scale;
    parameters.discontinuity_weight
        * parameters.damping_strength
        * parameters.erf_scale
        * (portable_erf_derivative_f32(minus) + portable_erf_derivative_f32(plus))
}

/// Evaluate the released-finite g-xTB first-order shell energy and potential.
///
/// The local contribution is
/// `q_i [mu_i f(q_A) + V_i^off]`. Since `q_A` is the sum of shell charges on
/// atom `A`, differentiation adds the atom-wide term
/// `f'(q_A) sum_{i in A} mu_i q_i` to every shell on that atom.
pub(crate) fn gxtb_first_order_energy_potential_f32(
    shell_charge: &[f32],
    atomic_charge: &[f32],
    shell_to_atom: &[u32],
    onsite_chemical_potential: &[f32],
    fixed_offsite_potential: &[f32],
    switch_parameters: GxtbFirstOrderSwitchF32,
) -> Result<GxtbFirstOrderF32> {
    validate_switch(switch_parameters)?;
    let shell_count = shell_charge.len();
    let atom_count = atomic_charge.len();
    require_finite(shell_charge, shell_count, "g-xTB first-order shell charge")?;
    require_finite(atomic_charge, atom_count, "g-xTB first-order atomic charge")?;
    require_finite(
        onsite_chemical_potential,
        shell_count,
        "g-xTB first-order onsite chemical potential",
    )?;
    require_finite(
        fixed_offsite_potential,
        shell_count,
        "g-xTB first-order fixed offsite potential",
    )?;
    if shell_to_atom.len() != shell_count {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB first-order atom map needs {shell_count} entries, got {}",
            shell_to_atom.len()
        )));
    }
    for (shell, &atom) in shell_to_atom.iter().enumerate() {
        if atom as usize >= atom_count {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB first-order shell {shell} maps to atom {atom}, atom count is {atom_count}"
            )));
        }
    }

    let switches = atomic_charge
        .iter()
        .map(|&charge| gxtb_first_order_switch_f32(charge, switch_parameters))
        .collect::<Vec<_>>();
    let derivatives = atomic_charge
        .iter()
        .map(|&charge| gxtb_first_order_switch_derivative_f32(charge, switch_parameters))
        .collect::<Vec<_>>();
    let mut energy = CompensatedSumF32::default();
    let mut energy_partials = vec![0.0; shell_count];
    let mut local_shell_potential = vec![0.0; shell_count];
    let mut atom_potential = vec![0.0; atom_count];
    for shell in 0..shell_count {
        let atom = shell_to_atom[shell] as usize;
        let local =
            onsite_chemical_potential[shell] * switches[atom] + fixed_offsite_potential[shell];
        local_shell_potential[shell] = local;
        let partial = shell_charge[shell] * local;
        energy_partials[shell] = partial;
        energy.add(partial);
        atom_potential[atom] = (onsite_chemical_potential[shell] * shell_charge[shell])
            .mul_add(derivatives[atom], atom_potential[atom]);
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

/// Evaluate the quadratic shell term `E = 0.5 q^T K q` and `V = K^T q`.
pub(crate) fn gxtb_second_order_energy_potential_f32(
    shell_charge: &[f32],
    kernel: &[f32],
) -> Result<GxtbEnergyPotentialF32> {
    let shell_count = shell_charge.len();
    let matrix_len = shell_count.checked_mul(shell_count).ok_or_else(|| {
        Error::InvalidInput("native-f32 g-xTB second-order matrix overflows usize".to_string())
    })?;
    require_finite(shell_charge, shell_count, "g-xTB second-order shell charge")?;
    require_finite(kernel, matrix_len, "g-xTB second-order kernel")?;
    let mut energy = CompensatedSumF32::default();
    let mut energy_partials = vec![0.0; shell_count];
    let mut potential = vec![0.0; shell_count];
    for target in 0..shell_count {
        let mut value = 0.0_f32;
        for source in 0..shell_count {
            value = kernel[source * shell_count + target].mul_add(shell_charge[source], value);
        }
        potential[target] = value;
        let partial = 0.5 * shell_charge[target] * value;
        energy_partials[target] = partial;
        energy.add(partial);
    }
    Ok(GxtbEnergyPotentialF32 {
        energy: energy.total(),
        energy_partials,
        potential,
    })
}

/// Evaluate the released-finite shell-only cubic g-xTB term.
///
/// `E = (1/3) sum_ij Gamma_i tau_ij q_i^2 q_j` and the returned potential is
/// its exact derivative with respect to each shell charge.
#[cfg(test)]
pub(crate) fn gxtb_third_order_energy_potential_f32(
    shell_charge: &[f32],
    gamma: &[f32],
    tau: &[f32],
) -> Result<GxtbEnergyPotentialF32> {
    let shell_count = shell_charge.len();
    let matrix_len = shell_count.checked_mul(shell_count).ok_or_else(|| {
        Error::InvalidInput("native-f32 g-xTB third-order matrix overflows usize".to_string())
    })?;
    require_finite(shell_charge, shell_count, "g-xTB third-order shell charge")?;
    require_finite(gamma, shell_count, "g-xTB third-order Gamma")?;
    require_finite(tau, matrix_len, "g-xTB third-order tau")?;

    let mut energy = CompensatedSumF32::default();
    let mut energy_partials = vec![0.0; shell_count];
    let mut potential = vec![0.0; shell_count];
    for shell in 0..shell_count {
        let mut row_contraction = 0.0_f32;
        let mut transpose_contraction = 0.0_f32;
        for source in 0..shell_count {
            let q_source = shell_charge[source];
            row_contraction = tau[shell * shell_count + source].mul_add(q_source, row_contraction);
            transpose_contraction = tau[source * shell_count + shell]
                .mul_add(gamma[source] * q_source * q_source, transpose_contraction);
        }
        let charge = shell_charge[shell];
        let partial = gamma[shell] * charge * charge * row_contraction / 3.0;
        energy_partials[shell] = partial;
        potential[shell] =
            (2.0 * charge * gamma[shell] * row_contraction + transpose_contraction) / 3.0;
        energy.add(partial);
    }
    Ok(GxtbEnergyPotentialF32 {
        energy: energy.total(),
        energy_partials,
        potential,
    })
}

/// Evaluate the shell-resolved production fourth-order confinement.
#[cfg(test)]
pub(crate) fn gxtb_fourth_order_shell_energy_potential_f32(
    shell_charge: &[f32],
    fourth_order_derivative: &[f32],
) -> Result<GxtbEnergyPotentialF32> {
    super::gxtb_fourth_order_energy_potential_f32(shell_charge, fourth_order_derivative)
}
