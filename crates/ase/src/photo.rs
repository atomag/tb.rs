use crate::{Error, Result};
use mctc::env::Real;
use tblite::properties::{ExcitationSpectrum, FrequencyPolarizability, TransitionResponse};

#[derive(Debug, Clone, PartialEq)]
pub struct PhotoState {
    pub energy_ev: Real,
    pub oscillator_strength: Real,
    pub transition_dipole_au: Option<[Real; 3]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhotoSpectrum {
    states: Vec<PhotoState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FoldedPhotoSpectrum {
    pub energies_ev: Vec<Real>,
    pub intensities: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpticalResponseSummary {
    pub frequencies_ev: Vec<Real>,
    pub isotropic_au: Vec<Real>,
    pub max_asymmetry_au: Vec<Real>,
}

impl PhotoSpectrum {
    pub fn new(states: Vec<PhotoState>) -> Self {
        let mut states = states
            .into_iter()
            .filter(|state| state.energy_ev.is_finite() && state.energy_ev >= 0.0)
            .collect::<Vec<_>>();
        states.sort_by(|left, right| {
            left.energy_ev
                .partial_cmp(&right.energy_ev)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self { states }
    }

    pub fn from_excitations(spectrum: &ExcitationSpectrum) -> Self {
        Self::new(
            spectrum
                .states
                .iter()
                .map(|state| PhotoState {
                    energy_ev: state.energy_ev,
                    oscillator_strength: state.oscillator_strength.unwrap_or(0.0).max(0.0),
                    transition_dipole_au: state.transition_dipole_au,
                })
                .collect(),
        )
    }

    pub fn states(&self) -> &[PhotoState] {
        &self.states
    }

    pub fn oscillator_strength_sum(&self) -> Real {
        self.states
            .iter()
            .map(|state| state.oscillator_strength)
            .sum()
    }

    pub fn bright_state_count(&self, threshold: Real) -> usize {
        self.states
            .iter()
            .filter(|state| state.oscillator_strength >= threshold)
            .count()
    }

    pub fn first_bright_energy_ev(&self, threshold: Real) -> Option<Real> {
        self.states
            .iter()
            .find(|state| state.oscillator_strength >= threshold)
            .map(|state| state.energy_ev)
    }

    pub fn gaussian(
        &self,
        emin_ev: Real,
        emax_ev: Real,
        spacing_ev: Real,
        sigma_ev: Real,
    ) -> Result<FoldedPhotoSpectrum> {
        if emax_ev < emin_ev || spacing_ev <= 0.0 || sigma_ev <= 0.0 {
            return Err(Error::InvalidInput(
                "photo spectrum folding requires emax >= emin, positive spacing, and positive sigma"
                    .to_string(),
            ));
        }
        let npoints = ((emax_ev - emin_ev) / spacing_ev).floor() as usize + 1;
        let norm = 1.0 / (sigma_ev * (2.0 * std::f64::consts::PI).sqrt());
        let mut energies_ev = Vec::with_capacity(npoints);
        let mut intensities = Vec::with_capacity(npoints);
        for index in 0..npoints {
            let energy = emin_ev + index as Real * spacing_ev;
            let intensity = self
                .states
                .iter()
                .map(|state| {
                    let x = (energy - state.energy_ev) / sigma_ev;
                    state.oscillator_strength * norm * (-0.5 * x * x).exp()
                })
                .sum();
            energies_ev.push(energy);
            intensities.push(intensity);
        }
        Ok(FoldedPhotoSpectrum {
            energies_ev,
            intensities,
        })
    }
}

impl OpticalResponseSummary {
    pub fn from_transition_response(response: &TransitionResponse) -> Self {
        Self::from_frequency_polarizabilities(&response.tensors_au)
    }

    pub fn from_frequency_polarizabilities(values: &[FrequencyPolarizability]) -> Self {
        Self {
            frequencies_ev: values.iter().map(|value| value.frequency_ev).collect(),
            isotropic_au: values.iter().map(|value| value.isotropic_au).collect(),
            max_asymmetry_au: values.iter().map(|value| value.max_asymmetry_au).collect(),
        }
    }

    pub fn static_isotropic_au(&self) -> Option<Real> {
        self.frequencies_ev
            .iter()
            .position(|frequency| frequency.abs() < 1.0e-12)
            .map(|index| self.isotropic_au[index])
    }
}
