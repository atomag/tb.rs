use crate::build::repeat;
use crate::thermochemistry::CrystalThermoBuilder;
use crate::{
    Atoms, Calculator, CrystalThermo, Result, VibrationalEnergy, Vibrations, VibrationsData,
};
use mctc::env::Real;

#[derive(Debug, Clone)]
pub struct Phonons {
    supercell: [usize; 3],
    delta_bohr: Real,
}

#[derive(Debug, Clone)]
pub struct PhononData {
    supercell: [usize; 3],
    vibrations: VibrationsData,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhononDos {
    pub energies_hartree: Vec<Real>,
    pub weights: Vec<Real>,
}

impl Phonons {
    pub fn new(_atoms: &Atoms) -> Self {
        Self {
            supercell: [1, 1, 1],
            delta_bohr: 0.01,
        }
    }

    pub fn with_supercell(mut self, supercell: [usize; 3]) -> Self {
        self.supercell = supercell;
        self
    }

    pub fn with_delta_bohr(mut self, delta_bohr: Real) -> Self {
        self.delta_bohr = delta_bohr;
        self
    }

    pub fn supercell(&self, atoms: &Atoms) -> Result<Atoms> {
        repeat(atoms, self.supercell)
    }

    pub fn calculate<C: Calculator>(&self, atoms: &Atoms, calc: &mut C) -> Result<PhononData> {
        let vibrations = Vibrations::new(atoms)
            .with_delta_bohr(self.delta_bohr)
            .calculate(atoms, calc)?;
        Ok(PhononData {
            supercell: self.supercell,
            vibrations,
        })
    }
}

impl PhononData {
    pub fn supercell(&self) -> [usize; 3] {
        self.supercell
    }

    pub fn vibrations(&self) -> &VibrationsData {
        &self.vibrations
    }

    pub fn energies_hartree(&self) -> Vec<VibrationalEnergy> {
        self.vibrations.energies_hartree()
    }

    pub fn frequencies_cm_inv(&self) -> Vec<crate::VibrationalFrequency> {
        self.vibrations.frequencies_cm_inv()
    }

    pub fn dos(
        &self,
        emin_hartree: Real,
        emax_hartree: Real,
        bin_width_hartree: Real,
    ) -> Result<PhononDos> {
        if emax_hartree <= emin_hartree || bin_width_hartree <= 0.0 {
            return Err(crate::Error::InvalidInput(
                "phonon DOS requires emax > emin and positive bin width".to_string(),
            ));
        }
        let nbins = ((emax_hartree - emin_hartree) / bin_width_hartree).ceil() as usize;
        let mut weights = vec![0.0; nbins];
        for energy in self.energies_hartree() {
            if energy.real <= 0.0 {
                continue;
            }
            if energy.real >= emin_hartree && energy.real < emax_hartree {
                let bin = ((energy.real - emin_hartree) / bin_width_hartree).floor() as usize;
                if bin < weights.len() {
                    weights[bin] += 1.0;
                }
            }
        }
        let energies_hartree = (0..nbins)
            .map(|bin| emin_hartree + (bin as Real + 0.5) * bin_width_hartree)
            .collect();
        Ok(PhononDos {
            energies_hartree,
            weights,
        })
    }

    pub fn crystal_thermo(
        &self,
        potential_energy_hartree: Real,
        formula_units: usize,
        emin_hartree: Real,
        emax_hartree: Real,
        bin_width_hartree: Real,
    ) -> Result<CrystalThermoBuilder> {
        let dos = self.dos(emin_hartree, emax_hartree, bin_width_hartree)?;
        Ok(CrystalThermo::new(dos.energies_hartree, dos.weights)
            .with_potential_energy_hartree(potential_energy_hartree)
            .with_formula_units(formula_units))
    }
}
