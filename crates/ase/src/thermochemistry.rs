use crate::{Atoms, Error, Result, VibrationsData};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use std::f64::consts::PI;

const KB_HARTREE_PER_K: Real = 3.166_811_563_455_607e-6;
const AMU_KG: Real = 1.660_539_066_60e-27;
const BOHR_M: Real = 5.291_772_109_03e-11;
const KB_J_PER_K: Real = 1.380_649e-23;
const H_PLANCK_J_S: Real = 6.626_070_15e-34;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    Monatomic,
    Linear,
    Nonlinear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VibSelection {
    Exact,
    Highest,
    AbsHighest,
    All,
}

#[derive(Debug, Clone)]
pub struct HarmonicThermoBuilder {
    vib_energies_hartree: Vec<Real>,
    potential_energy_hartree: Real,
    ignore_imag_modes: bool,
}

impl HarmonicThermoBuilder {
    pub fn with_potential_energy_hartree(mut self, energy: Real) -> Self {
        self.potential_energy_hartree = energy;
        self
    }

    pub fn with_ignore_imag_modes(mut self, ignore: bool) -> Self {
        self.ignore_imag_modes = ignore;
        self
    }

    pub fn build(self) -> Result<HarmonicThermo> {
        let vib_energies_hartree =
            clean_vib_energies(self.vib_energies_hartree, self.ignore_imag_modes)?;
        Ok(HarmonicThermo {
            vib_energies_hartree,
            potential_energy_hartree: self.potential_energy_hartree,
        })
    }
}

#[derive(Debug, Clone)]
pub struct HarmonicThermo {
    vib_energies_hartree: Vec<Real>,
    potential_energy_hartree: Real,
}

impl HarmonicThermo {
    pub fn new<I>(vib_energies_hartree: I) -> HarmonicThermoBuilder
    where
        I: Into<Vec<Real>>,
    {
        HarmonicThermoBuilder {
            vib_energies_hartree: vib_energies_hartree.into(),
            potential_energy_hartree: 0.0,
            ignore_imag_modes: false,
        }
    }

    pub fn from_vibrations(data: &VibrationsData) -> HarmonicThermoBuilder {
        Self::new(
            data.energies_hartree()
                .into_iter()
                .map(|energy| {
                    if energy.is_imaginary() {
                        -energy.imaginary
                    } else {
                        energy.real
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    pub fn vibrational_energies_hartree(&self) -> &[Real] {
        &self.vib_energies_hartree
    }

    pub fn zero_point_energy_hartree(&self) -> Real {
        zpe(&self.vib_energies_hartree)
    }

    pub fn internal_energy_hartree(&self, temperature: Real) -> Real {
        self.potential_energy_hartree
            + self.zero_point_energy_hartree()
            + vib_energy_contribution(&self.vib_energies_hartree, temperature)
    }

    pub fn entropy_hartree_per_kelvin(&self, temperature: Real) -> Real {
        vib_entropy_contribution(&self.vib_energies_hartree, temperature)
    }

    pub fn helmholtz_energy_hartree(&self, temperature: Real) -> Real {
        self.internal_energy_hartree(temperature)
            - temperature * self.entropy_hartree_per_kelvin(temperature)
    }
}

#[derive(Debug, Clone)]
pub struct IdealGasThermoBuilder {
    vib_energies_hartree: Vec<Real>,
    geometry: Geometry,
    potential_energy_hartree: Real,
    natoms: Option<usize>,
    vib_selection: VibSelection,
    ignore_imag_modes: bool,
    atoms: Option<Atoms>,
    symmetry_number: Option<usize>,
    spin: Option<Real>,
}

impl IdealGasThermoBuilder {
    pub fn with_potential_energy_hartree(mut self, energy: Real) -> Self {
        self.potential_energy_hartree = energy;
        self
    }

    pub fn with_natoms(mut self, natoms: usize) -> Self {
        self.natoms = Some(natoms);
        self
    }

    pub fn with_vib_selection(mut self, selection: VibSelection) -> Self {
        self.vib_selection = selection;
        self
    }

    pub fn with_atoms(mut self, atoms: Atoms) -> Self {
        self.natoms = Some(atoms.len());
        self.atoms = Some(atoms);
        self
    }

    pub fn with_symmetry_number(mut self, symmetry_number: usize) -> Self {
        self.symmetry_number = Some(symmetry_number);
        self
    }

    pub fn with_spin(mut self, spin: Real) -> Self {
        self.spin = Some(spin);
        self
    }

    pub fn with_ignore_imag_modes(mut self, ignore: bool) -> Self {
        self.ignore_imag_modes = ignore;
        self
    }

    pub fn build(self) -> Result<IdealGasThermo> {
        let mut vib_energies = self.vib_energies_hartree;
        vib_energies.sort_by(|a, b| {
            vib_square_sort_key(*a)
                .partial_cmp(&vib_square_sort_key(*b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(symmetry_number) = self.symmetry_number {
            if symmetry_number == 0 {
                return Err(Error::InvalidInput(
                    "symmetry number must be positive".to_string(),
                ));
            }
        }
        if let Some(spin) = self.spin {
            if !spin.is_finite() || 2.0 * spin + 1.0 <= 0.0 {
                return Err(Error::InvalidInput(
                    "spin must be finite with positive multiplicity".to_string(),
                ));
            }
        }
        if let Some(atoms) = &self.atoms {
            if atoms.pbc() != PeriodicBoundary::None {
                return Err(Error::InvalidInput(
                    "ideal-gas thermochemistry requires non-periodic atoms".to_string(),
                ));
            }
        }

        if self.vib_selection != VibSelection::All {
            let natoms = self.natoms.ok_or_else(|| {
                Error::InvalidInput(
                    "natoms must be specified to select true vibrational energies".to_string(),
                )
            })?;
            let num_vibs = match self.geometry {
                Geometry::Nonlinear => {
                    3 * natoms.checked_sub(2).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "number of atoms ({natoms}) too small for nonlinear geometry"
                        ))
                    })?
                }
                Geometry::Linear => {
                    3 * natoms.checked_sub(1).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "number of atoms ({natoms}) too small for linear geometry"
                        ))
                    })? - 2
                }
                Geometry::Monatomic => 0,
            };

            match self.vib_selection {
                VibSelection::Exact => {
                    if vib_energies.len() != num_vibs {
                        return Err(Error::InvalidInput(format!(
                            "{num_vibs} vibrational energies expected, {} received",
                            vib_energies.len()
                        )));
                    }
                }
                VibSelection::Highest | VibSelection::AbsHighest => {
                    if self.vib_selection == VibSelection::AbsHighest {
                        vib_energies.sort_by(|a, b| {
                            a.abs()
                                .partial_cmp(&b.abs())
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                    }
                    if num_vibs == 0 {
                        vib_energies.clear();
                    } else if vib_energies.len() >= num_vibs {
                        vib_energies = vib_energies[vib_energies.len() - num_vibs..].to_vec();
                    } else {
                        return Err(Error::InvalidInput(format!(
                            "too few vibration modes ({}) after selection; {num_vibs} expected",
                            vib_energies.len()
                        )));
                    }
                }
                VibSelection::All => {}
            }
        }

        let vib_energies_hartree = clean_vib_energies(vib_energies, self.ignore_imag_modes)?;
        Ok(IdealGasThermo {
            vib_energies_hartree,
            geometry: self.geometry,
            potential_energy_hartree: self.potential_energy_hartree,
            atoms: self.atoms,
            symmetry_number: self.symmetry_number,
            spin: self.spin,
        })
    }
}

#[derive(Debug, Clone)]
pub struct IdealGasThermo {
    vib_energies_hartree: Vec<Real>,
    geometry: Geometry,
    potential_energy_hartree: Real,
    atoms: Option<Atoms>,
    symmetry_number: Option<usize>,
    spin: Option<Real>,
}

impl IdealGasThermo {
    pub fn new<I>(vib_energies_hartree: I, geometry: Geometry) -> IdealGasThermoBuilder
    where
        I: Into<Vec<Real>>,
    {
        IdealGasThermoBuilder {
            vib_energies_hartree: vib_energies_hartree.into(),
            geometry,
            potential_energy_hartree: 0.0,
            natoms: None,
            vib_selection: VibSelection::Highest,
            ignore_imag_modes: false,
            atoms: None,
            symmetry_number: None,
            spin: None,
        }
    }

    pub fn vibrational_energies_hartree(&self) -> &[Real] {
        &self.vib_energies_hartree
    }

    pub fn zero_point_energy_hartree(&self) -> Real {
        zpe(&self.vib_energies_hartree)
    }

    pub fn internal_energy_hartree(&self, temperature: Real) -> Real {
        self.potential_energy_hartree
            + self.zero_point_energy_hartree()
            + ideal_translational_energy(temperature)
            + ideal_rotational_energy(self.geometry, temperature)
            + vib_energy_contribution(&self.vib_energies_hartree, temperature)
    }

    pub fn enthalpy_hartree(&self, temperature: Real) -> Real {
        self.internal_energy_hartree(temperature) + KB_HARTREE_PER_K * temperature
    }

    pub fn vibrational_entropy_hartree_per_kelvin(&self, temperature: Real) -> Real {
        vib_entropy_contribution(&self.vib_energies_hartree, temperature)
    }

    pub fn entropy_hartree_per_kelvin(&self, temperature: Real, pressure_pa: Real) -> Result<Real> {
        validate_positive_finite("temperature", temperature)?;
        validate_positive_finite("pressure", pressure_pa)?;
        let atoms = self.atoms.as_ref().ok_or_else(|| {
            Error::InvalidInput("atoms are required for ideal-gas entropy".to_string())
        })?;
        let symmetry_number = self.symmetry_number.ok_or_else(|| {
            Error::InvalidInput("symmetry number is required for ideal-gas entropy".to_string())
        })?;
        let spin = self.spin.ok_or_else(|| {
            Error::InvalidInput("spin is required for ideal-gas entropy".to_string())
        })?;

        let mut entropy = ideal_translational_entropy(atoms, temperature);
        entropy += ideal_rotational_entropy(atoms, self.geometry, symmetry_number, temperature);
        entropy += KB_HARTREE_PER_K * (2.0 * spin + 1.0).ln();
        entropy += self.vibrational_entropy_hartree_per_kelvin(temperature);
        entropy += -KB_HARTREE_PER_K * (pressure_pa / 1.0e5).ln();
        Ok(entropy)
    }

    pub fn gibbs_energy_hartree(&self, temperature: Real, pressure_pa: Real) -> Result<Real> {
        Ok(self.enthalpy_hartree(temperature)
            - temperature * self.entropy_hartree_per_kelvin(temperature, pressure_pa)?)
    }
}

#[derive(Debug, Clone)]
pub struct CrystalThermoBuilder {
    phonon_dos: Vec<Real>,
    phonon_energies_hartree: Vec<Real>,
    potential_energy_hartree: Real,
    formula_units: Option<usize>,
}

impl CrystalThermoBuilder {
    pub fn with_potential_energy_hartree(mut self, energy: Real) -> Self {
        self.potential_energy_hartree = energy;
        self
    }

    pub fn with_formula_units(mut self, formula_units: usize) -> Self {
        self.formula_units = Some(formula_units);
        self
    }

    pub fn build(self) -> Result<CrystalThermo> {
        if matches!(self.formula_units, Some(0)) {
            return Err(Error::InvalidInput(
                "formula units must be positive".to_string(),
            ));
        }
        if self.phonon_dos.len() != self.phonon_energies_hartree.len() {
            return Err(Error::InvalidInput(
                "phonon DOS and energy grid length mismatch".to_string(),
            ));
        }
        if self.phonon_dos.is_empty() {
            return Err(Error::InvalidInput(
                "phonon DOS must not be empty".to_string(),
            ));
        }
        let formula_units = self.formula_units.unwrap_or(0);
        let potential_energy_hartree = if formula_units == 0 {
            self.potential_energy_hartree
        } else {
            self.potential_energy_hartree / formula_units as Real
        };
        Ok(CrystalThermo {
            phonon_dos: self.phonon_dos,
            phonon_energies_hartree: self.phonon_energies_hartree,
            potential_energy_hartree,
            formula_units,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CrystalThermo {
    phonon_dos: Vec<Real>,
    phonon_energies_hartree: Vec<Real>,
    potential_energy_hartree: Real,
    formula_units: usize,
}

impl CrystalThermo {
    pub fn new<I, J>(phonon_energies_hartree: I, phonon_dos: J) -> CrystalThermoBuilder
    where
        I: Into<Vec<Real>>,
        J: Into<Vec<Real>>,
    {
        CrystalThermoBuilder {
            phonon_dos: phonon_dos.into(),
            phonon_energies_hartree: phonon_energies_hartree.into(),
            potential_energy_hartree: 0.0,
            formula_units: None,
        }
    }

    pub fn internal_energy_hartree(&self, temperature: Real) -> Real {
        let (energies, dos) = self.nonzero_grid();
        let zpe_values = energies
            .iter()
            .zip(dos.iter())
            .map(|(energy, weight)| 0.5 * energy * weight)
            .collect::<Vec<_>>();
        let beta = 1.0 / (KB_HARTREE_PER_K * temperature);
        let phonon_values = energies
            .iter()
            .zip(dos.iter())
            .map(|(energy, weight)| energy / ((energy * beta).exp() - 1.0) * weight)
            .collect::<Vec<_>>();
        self.potential_energy_hartree
            + self.scale_integral(trapezoid(energies, &zpe_values))
            + self.scale_integral(trapezoid(energies, &phonon_values))
    }

    pub fn entropy_hartree_per_kelvin(&self, temperature: Real) -> Real {
        let (energies, dos) = self.nonzero_grid();
        let beta = 1.0 / (KB_HARTREE_PER_K * temperature);
        let values = energies
            .iter()
            .zip(dos.iter())
            .map(|(energy, weight)| {
                (energy / (temperature * ((energy * beta).exp() - 1.0))
                    - KB_HARTREE_PER_K * (1.0 - (-energy * beta).exp()).ln())
                    * weight
            })
            .collect::<Vec<_>>();
        self.scale_integral(trapezoid(energies, &values))
    }

    pub fn helmholtz_energy_hartree(&self, temperature: Real) -> Real {
        self.internal_energy_hartree(temperature)
            - temperature * self.entropy_hartree_per_kelvin(temperature)
    }

    fn nonzero_grid(&self) -> (&[Real], &[Real]) {
        if self.phonon_energies_hartree.first().copied() == Some(0.0) {
            (&self.phonon_energies_hartree[1..], &self.phonon_dos[1..])
        } else {
            (&self.phonon_energies_hartree, &self.phonon_dos)
        }
    }

    fn scale_integral(&self, value: Real) -> Real {
        if self.formula_units == 0 {
            value
        } else {
            value / self.formula_units as Real
        }
    }
}

fn clean_vib_energies(energies: Vec<Real>, ignore_imag_modes: bool) -> Result<Vec<Real>> {
    let mut cleaned = Vec::with_capacity(energies.len());
    for energy in energies {
        if energy < 0.0 {
            if ignore_imag_modes {
                continue;
            }
            return Err(Error::InvalidInput(
                "imaginary frequencies are present".to_string(),
            ));
        }
        cleaned.push(energy);
    }
    Ok(cleaned)
}

fn vib_square_sort_key(energy: Real) -> Real {
    if energy < 0.0 {
        -(energy * energy)
    } else {
        energy * energy
    }
}

fn validate_positive_finite(name: &str, value: Real) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidInput(format!("{name} must be positive")));
    }
    Ok(())
}

fn zpe(vib_energies_hartree: &[Real]) -> Real {
    0.5 * vib_energies_hartree.iter().sum::<Real>()
}

fn vib_energy_contribution(vib_energies_hartree: &[Real], temperature: Real) -> Real {
    let kt = KB_HARTREE_PER_K * temperature;
    vib_energies_hartree
        .iter()
        .map(|energy| energy / ((energy / kt).exp() - 1.0))
        .sum()
}

fn vib_entropy_contribution(vib_energies_hartree: &[Real], temperature: Real) -> Real {
    let kt = KB_HARTREE_PER_K * temperature;
    vib_energies_hartree
        .iter()
        .map(|energy| {
            let x = energy / kt;
            KB_HARTREE_PER_K * (x / (x.exp() - 1.0) - (1.0 - (-x).exp()).ln())
        })
        .sum()
}

fn ideal_translational_energy(temperature: Real) -> Real {
    1.5 * KB_HARTREE_PER_K * temperature
}

fn ideal_rotational_energy(geometry: Geometry, temperature: Real) -> Real {
    let cv = match geometry {
        Geometry::Nonlinear => 1.5 * KB_HARTREE_PER_K,
        Geometry::Linear => KB_HARTREE_PER_K,
        Geometry::Monatomic => 0.0,
    };
    cv * temperature
}

fn ideal_translational_entropy(atoms: &Atoms, temperature: Real) -> Real {
    let mass = atoms.masses().iter().sum::<Real>() * AMU_KG;
    let partition = (2.0 * PI * mass * KB_J_PER_K * temperature / H_PLANCK_J_S.powi(2)).powf(1.5)
        * KB_J_PER_K
        * temperature
        / 1.0e5;
    KB_HARTREE_PER_K * (partition.ln() + 2.5)
}

fn ideal_rotational_entropy(
    atoms: &Atoms,
    geometry: Geometry,
    symmetry_number: usize,
    temperature: Real,
) -> Real {
    match geometry {
        Geometry::Monatomic => 0.0,
        Geometry::Linear => {
            let inertias = atoms.moments_of_inertia_amu_bohr2();
            let inertia = inertias.iter().copied().fold(0.0, Real::max) * AMU_KG * BOHR_M.powi(2);
            let partition = 8.0 * PI.powi(2) * inertia * KB_J_PER_K * temperature
                / symmetry_number as Real
                / H_PLANCK_J_S.powi(2);
            KB_HARTREE_PER_K * (partition.ln() + 1.0)
        }
        Geometry::Nonlinear => {
            let inertias = atoms.moments_of_inertia_amu_bohr2();
            let product = inertias
                .iter()
                .map(|value| value * AMU_KG * BOHR_M.powi(2))
                .product::<Real>();
            let partition = (PI * product).sqrt() / symmetry_number as Real
                * (8.0 * PI.powi(2) * KB_J_PER_K * temperature / H_PLANCK_J_S.powi(2)).powf(1.5);
            KB_HARTREE_PER_K * (partition.ln() + 1.5)
        }
    }
}

fn trapezoid(x: &[Real], y: &[Real]) -> Real {
    if x.len() < 2 {
        return 0.0;
    }
    x.windows(2)
        .zip(y.windows(2))
        .map(|(xw, yw)| 0.5 * (xw[1] - xw[0]) * (yw[0] + yw[1]))
        .sum()
}
