use crate::population::OrbitalComposition;
use crate::{Atoms, Error, Result};
use mctc::env::Real;
use nalgebra::Vector3;
use tblite::properties::{ExcitationSpectrum, OrbitalSpin, OrbitalTransition};

#[derive(Debug, Clone, PartialEq)]
pub struct ExcitationAnalysis {
    states: Vec<ExcitationStateAnalysis>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExcitationStateAnalysis {
    pub index: usize,
    pub energy_ev: Real,
    pub oscillator_strength: Real,
    pub transition_dipole_au: Option<[Real; 3]>,
    pub dominant_transitions: Vec<OrbitalTransition>,
    pub hole_atom_weights: Option<Vec<Real>>,
    pub electron_atom_weights: Option<Vec<Real>>,
    pub charge_transfer_amount: Option<Real>,
    pub charge_transfer_distance_bohr: Option<Real>,
}

impl ExcitationAnalysis {
    pub fn from_spectrum(
        spectrum: &ExcitationSpectrum,
        atom_composition: Option<&OrbitalComposition>,
        atoms: Option<&Atoms>,
    ) -> Result<Self> {
        if let (Some(composition), Some(atoms)) = (atom_composition, atoms) {
            if composition.ncomponents() != atoms.len() {
                return Err(Error::InvalidInput(format!(
                    "atom composition component count {} does not match atom count {}",
                    composition.ncomponents(),
                    atoms.len()
                )));
            }
        }

        let mut states = Vec::with_capacity(spectrum.states.len());
        for (index, state) in spectrum.states.iter().enumerate() {
            let mut transitions = state.dominant_transitions.clone();
            transitions.sort_by(|left, right| {
                right
                    .weight
                    .abs()
                    .partial_cmp(&left.weight.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let (hole_atom_weights, electron_atom_weights) =
                if let Some(composition) = atom_composition {
                    transition_atom_weights(composition, &transitions)?
                } else {
                    (None, None)
                };
            let (charge_transfer_amount, charge_transfer_distance_bohr) =
                if let (Some(hole), Some(electron)) =
                    (hole_atom_weights.as_ref(), electron_atom_weights.as_ref())
                {
                    (
                        Some(charge_transfer_amount(hole, electron)),
                        atoms.map(|atoms| charge_transfer_distance(atoms, hole, electron)),
                    )
                } else {
                    (None, None)
                };

            states.push(ExcitationStateAnalysis {
                index,
                energy_ev: state.energy_ev,
                oscillator_strength: state.oscillator_strength.unwrap_or(0.0).max(0.0),
                transition_dipole_au: state.transition_dipole_au,
                dominant_transitions: transitions,
                hole_atom_weights,
                electron_atom_weights,
                charge_transfer_amount,
                charge_transfer_distance_bohr,
            });
        }
        Ok(Self { states })
    }

    pub fn states(&self) -> &[ExcitationStateAnalysis] {
        &self.states
    }

    pub fn bright_states(&self, threshold: Real) -> Vec<&ExcitationStateAnalysis> {
        self.states
            .iter()
            .filter(|state| state.oscillator_strength >= threshold)
            .collect()
    }

    pub fn first_bright_state(&self, threshold: Real) -> Option<&ExcitationStateAnalysis> {
        self.states
            .iter()
            .find(|state| state.oscillator_strength >= threshold)
    }
}

fn transition_atom_weights(
    composition: &OrbitalComposition,
    transitions: &[OrbitalTransition],
) -> Result<(Option<Vec<Real>>, Option<Vec<Real>>)> {
    if transitions.is_empty() {
        return Ok((None, None));
    }
    let ncomponents = composition.ncomponents();
    let mut hole = vec![0.0; ncomponents];
    let mut electron = vec![0.0; ncomponents];
    let mut norm = 0.0;

    for transition in transitions {
        let spin = transition_spin_index(transition.spin);
        if spin >= composition.nspins() {
            return Err(Error::InvalidInput(format!(
                "transition spin {spin} exceeds composition spin count {}",
                composition.nspins()
            )));
        }
        if transition.occupied >= composition.norbitals()
            || transition.virtual_orbital >= composition.norbitals()
        {
            return Err(Error::InvalidInput(format!(
                "transition orbital index out of bounds: occupied={}, virtual={}",
                transition.occupied, transition.virtual_orbital
            )));
        }

        let weight = transition.weight * transition.weight;
        if weight <= 0.0 {
            continue;
        }
        let occupied = composition.orbital_weights(spin, transition.occupied)?;
        let virtual_orbital = composition.orbital_weights(spin, transition.virtual_orbital)?;
        for component in 0..ncomponents {
            hole[component] += weight * occupied[component];
            electron[component] += weight * virtual_orbital[component];
        }
        norm += weight;
    }

    if norm <= 0.0 {
        return Ok((None, None));
    }
    let inv_norm = 1.0 / norm;
    for value in &mut hole {
        *value *= inv_norm;
    }
    for value in &mut electron {
        *value *= inv_norm;
    }
    Ok((Some(hole), Some(electron)))
}

fn transition_spin_index(spin: Option<OrbitalSpin>) -> usize {
    match spin {
        Some(OrbitalSpin::Beta) => 1,
        Some(OrbitalSpin::Alpha) | None => 0,
    }
}

fn charge_transfer_amount(hole: &[Real], electron: &[Real]) -> Real {
    let shared: Real = hole
        .iter()
        .zip(electron.iter())
        .map(|(left, right)| left.min(*right))
        .sum();
    (1.0 - shared).clamp(0.0, 1.0)
}

fn charge_transfer_distance(atoms: &Atoms, hole: &[Real], electron: &[Real]) -> Real {
    let hole_center = weighted_center(atoms, hole);
    let electron_center = weighted_center(atoms, electron);
    (electron_center - hole_center).norm()
}

fn weighted_center(atoms: &Atoms, weights: &[Real]) -> Vector3<Real> {
    let mut center = Vector3::zeros();
    let mut norm = 0.0;
    for (position, &weight) in atoms.positions().iter().zip(weights.iter()) {
        center.x += weight * position.x;
        center.y += weight * position.y;
        center.z += weight * position.z;
        norm += weight;
    }
    if norm.abs() > 1.0e-14 {
        center /= norm;
    }
    center
}
