use super::CompensatedSumF32;
use crate::error::{Error, Result};

/// One scalar g-xTB contribution represented by deterministic per-site energy
/// partials and its first derivative with respect to the corresponding state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbEnergyPotentialF32 {
    pub energy: f32,
    pub energy_partials: Vec<f32>,
    pub potential: Vec<f32>,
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

/// Evaluate the g-xTB onsite spin-polarization energy and shell potential.
///
/// This is the native-f32 form of
/// `E_spin = 0.5 * sum_A sum_l,l' m_lA W_l,l',A m_l'A`, with
/// `V_lA = sum_l' W_l',l,A m_l'A`. Offsite entries of `shell_spin_matrix`
/// are ignored according to the atom map.
pub(crate) fn gxtb_spin_energy_potential_f32(
    shell_magnetization: &[f32],
    shell_to_atom: &[u32],
    shell_spin_matrix: &[f32],
) -> Result<GxtbEnergyPotentialF32> {
    let shell_count = shell_magnetization.len();
    require_finite(shell_magnetization, shell_count, "g-xTB spin magnetization")?;
    require_finite(
        shell_spin_matrix,
        shell_count * shell_count,
        "g-xTB spin matrix",
    )?;
    if shell_to_atom.len() != shell_count {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB spin atom map needs {shell_count} entries, got {}",
            shell_to_atom.len()
        )));
    }

    let mut potential = vec![0.0; shell_count];
    let mut energy_partials = vec![0.0; shell_count];
    let mut energy = CompensatedSumF32::default();
    for shell in 0..shell_count {
        let atom = shell_to_atom[shell];
        let mut value = 0.0_f32;
        for source_shell in 0..shell_count {
            if shell_to_atom[source_shell] == atom {
                value = shell_magnetization[source_shell]
                    .mul_add(shell_spin_matrix[source_shell * shell_count + shell], value);
            }
        }
        potential[shell] = value;
        let partial = 0.5 * shell_magnetization[shell] * value;
        energy_partials[shell] = partial;
        energy.add(partial);
    }
    Ok(GxtbEnergyPotentialF32 {
        energy: energy.total(),
        energy_partials,
        potential,
    })
}

/// Evaluate the g-xTB atom-resolved fourth-order charge confinement.
///
/// The energy and potential are `Gamma_A q_A^4 / 24` and
/// `Gamma_A q_A^3 / 6`, respectively.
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
