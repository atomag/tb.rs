#[cfg(test)]
use super::CompensatedSumF32;
#[cfg(test)]
use crate::error::{Error, Result};

/// One scalar g-xTB contribution represented by deterministic per-site energy
/// partials and its first derivative with respect to the corresponding state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbEnergyPotentialF32 {
    pub energy: f32,
    pub energy_partials: Vec<f32>,
    pub potential: Vec<f32>,
}

#[cfg(test)]
fn require_finite(values: &[f32], expected: usize, label: &str) -> Result<()> {
    if expected == 0 || values.len() != expected || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} requires {expected} finite values, got {}",
            values.len()
        )));
    }
    Ok(())
}

/// Evaluate the g-xTB atom-resolved fourth-order charge confinement.
///
/// The energy and potential are `Gamma_A q_A^4 / 24` and
/// `Gamma_A q_A^3 / 6`, respectively.
#[cfg(test)]
pub(crate) fn gxtb_fourth_order_energy_potential_f32(
    atomic_charge: &[f32],
    fourth_order_derivative: &[f32],
) -> Result<GxtbEnergyPotentialF32> {
    let atom_count = atomic_charge.len();
    require_finite(
        atomic_charge,
        atom_count,
        "g-xTB fourth-order atomic charge",
    )?;
    require_finite(
        fourth_order_derivative,
        atom_count,
        "g-xTB fourth-order derivative",
    )?;

    let mut energy_partials = Vec::with_capacity(atom_count);
    let mut potential = Vec::with_capacity(atom_count);
    let mut energy = CompensatedSumF32::default();
    for atom in 0..atom_count {
        let charge = atomic_charge[atom];
        let derivative = fourth_order_derivative[atom];
        let charge2 = charge * charge;
        let charge3 = charge2 * charge;
        let partial = charge2 * charge2 * derivative / 24.0;
        energy_partials.push(partial);
        potential.push(charge3 * derivative / 6.0);
        energy.add(partial);
    }
    Ok(GxtbEnergyPotentialF32 {
        energy: energy.total(),
        energy_partials,
        potential,
    })
}
