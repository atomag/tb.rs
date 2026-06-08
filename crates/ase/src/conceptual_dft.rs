use crate::population::OrbitalComposition;
use crate::{Error, Result};
use mctc::env::Real;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConceptualDft {
    pub neutral_energy_ev: Real,
    pub cation_energy_ev: Real,
    pub anion_energy_ev: Real,
    pub ionization_potential_ev: Real,
    pub electron_affinity_ev: Real,
    pub electronegativity_ev: Real,
    pub chemical_potential_ev: Real,
    pub chemical_hardness_ev: Real,
    pub softness_ev_inv: Real,
    pub electrophilicity_ev: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CondensedFukui {
    pub f_plus: Vec<Real>,
    pub f_minus: Vec<Real>,
    pub f_zero: Vec<Real>,
    pub dual_descriptor: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrbitalWeightedFukui {
    pub f_plus: Vec<Real>,
    pub f_minus: Vec<Real>,
    pub f_zero: Vec<Real>,
    pub dual_descriptor: Vec<Real>,
}

impl ConceptualDft {
    pub fn from_energies(
        neutral_energy_ev: Real,
        cation_energy_ev: Real,
        anion_energy_ev: Real,
    ) -> Result<Self> {
        let ionization_potential_ev = cation_energy_ev - neutral_energy_ev;
        let electron_affinity_ev = neutral_energy_ev - anion_energy_ev;
        Self::from_ip_ea(
            neutral_energy_ev,
            cation_energy_ev,
            anion_energy_ev,
            ionization_potential_ev,
            electron_affinity_ev,
        )
    }

    pub fn from_ip_ea(
        neutral_energy_ev: Real,
        cation_energy_ev: Real,
        anion_energy_ev: Real,
        ionization_potential_ev: Real,
        electron_affinity_ev: Real,
    ) -> Result<Self> {
        for (name, value) in [
            ("neutral energy", neutral_energy_ev),
            ("cation energy", cation_energy_ev),
            ("anion energy", anion_energy_ev),
            ("ionization potential", ionization_potential_ev),
            ("electron affinity", electron_affinity_ev),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "conceptual DFT {name} is not finite: {value}"
                )));
            }
        }
        let chemical_hardness_ev = ionization_potential_ev - electron_affinity_ev;
        if chemical_hardness_ev <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "conceptual DFT chemical hardness must be positive, got {chemical_hardness_ev}"
            )));
        }
        let electronegativity_ev = 0.5 * (ionization_potential_ev + electron_affinity_ev);
        let chemical_potential_ev = -electronegativity_ev;
        let softness_ev_inv = 1.0 / chemical_hardness_ev;
        let electrophilicity_ev =
            chemical_potential_ev * chemical_potential_ev / (2.0 * chemical_hardness_ev);

        Ok(Self {
            neutral_energy_ev,
            cation_energy_ev,
            anion_energy_ev,
            ionization_potential_ev,
            electron_affinity_ev,
            electronegativity_ev,
            chemical_potential_ev,
            chemical_hardness_ev,
            softness_ev_inv,
            electrophilicity_ev,
        })
    }
}

impl CondensedFukui {
    pub fn from_charges(
        neutral_charges: &[Real],
        cation_charges: &[Real],
        anion_charges: &[Real],
    ) -> Result<Self> {
        validate_same_len("condensed Fukui charges", neutral_charges, cation_charges)?;
        validate_same_len("condensed Fukui charges", neutral_charges, anion_charges)?;
        ensure_finite_slice("neutral charges", neutral_charges)?;
        ensure_finite_slice("cation charges", cation_charges)?;
        ensure_finite_slice("anion charges", anion_charges)?;

        let f_plus = neutral_charges
            .iter()
            .zip(anion_charges.iter())
            .map(|(neutral, anion)| neutral - anion)
            .collect::<Vec<_>>();
        let f_minus = cation_charges
            .iter()
            .zip(neutral_charges.iter())
            .map(|(cation, neutral)| cation - neutral)
            .collect::<Vec<_>>();
        Ok(Self::from_fukui_values(f_plus, f_minus))
    }

    pub fn from_fukui_values(f_plus: Vec<Real>, f_minus: Vec<Real>) -> Self {
        let (f_zero, dual_descriptor) = fukui_derived(&f_plus, &f_minus);
        Self {
            f_plus,
            f_minus,
            f_zero,
            dual_descriptor,
        }
    }

    pub fn local_softness_plus(&self, global_softness_ev_inv: Real) -> Vec<Real> {
        self.f_plus
            .iter()
            .map(|value| value * global_softness_ev_inv)
            .collect()
    }

    pub fn local_electrophilicity_plus(&self, electrophilicity_ev: Real) -> Vec<Real> {
        self.f_plus
            .iter()
            .map(|value| value * electrophilicity_ev)
            .collect()
    }
}

impl OrbitalWeightedFukui {
    pub fn from_homo_lumo(
        atom_composition: &OrbitalComposition,
        homo_spin: usize,
        homo_orbital: usize,
        lumo_spin: usize,
        lumo_orbital: usize,
    ) -> Result<Self> {
        let mut f_minus = atom_composition
            .orbital_weights(homo_spin, homo_orbital)?
            .to_vec();
        let mut f_plus = atom_composition
            .orbital_weights(lumo_spin, lumo_orbital)?
            .to_vec();
        normalize(&mut f_minus);
        normalize(&mut f_plus);
        let (f_zero, dual_descriptor) = fukui_derived(&f_plus, &f_minus);
        Ok(Self {
            f_plus,
            f_minus,
            f_zero,
            dual_descriptor,
        })
    }
}

fn fukui_derived(f_plus: &[Real], f_minus: &[Real]) -> (Vec<Real>, Vec<Real>) {
    let len = f_plus.len().min(f_minus.len());
    let mut f_zero = Vec::with_capacity(len);
    let mut dual_descriptor = Vec::with_capacity(len);
    for index in 0..len {
        f_zero.push(0.5 * (f_plus[index] + f_minus[index]));
        dual_descriptor.push(f_plus[index] - f_minus[index]);
    }
    (f_zero, dual_descriptor)
}

fn validate_same_len(name: &str, left: &[Real], right: &[Real]) -> Result<()> {
    if left.len() != right.len() {
        return Err(Error::InvalidInput(format!(
            "{name} length mismatch: {} vs {}",
            left.len(),
            right.len()
        )));
    }
    if left.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{name} require at least one atom"
        )));
    }
    Ok(())
}

fn ensure_finite_slice(name: &str, values: &[Real]) -> Result<()> {
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "{name} entry {index} is not finite: {value}"
        )));
    }
    Ok(())
}

fn normalize(values: &mut [Real]) {
    let sum: Real = values.iter().sum();
    if sum.abs() > 1.0e-14 {
        for value in values {
            *value /= sum;
        }
    }
}
