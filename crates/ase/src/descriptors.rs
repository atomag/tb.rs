use crate::grid_derivatives::GridDerivatives;
use crate::{Error, RegularGrid, Result};
use mctc::env::Real;
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
pub struct ElectronLocalizationDescriptors {
    pub elf: RegularGrid,
    pub lol: RegularGrid,
    pub weizsacker_kinetic_density: RegularGrid,
    pub homogeneous_kinetic_density: RegularGrid,
}

pub struct LocalEnergyDescriptors;

impl ElectronLocalizationDescriptors {
    pub fn from_density_and_kinetic(
        density: &RegularGrid,
        kinetic_energy_density: &RegularGrid,
        density_floor: Real,
    ) -> Result<Self> {
        density.ensure_compatible(kinetic_energy_density)?;
        if density_floor <= 0.0 || !density_floor.is_finite() {
            return Err(Error::InvalidInput(
                "ELF/LOL density floor must be positive and finite".to_string(),
            ));
        }

        let derivatives = GridDerivatives::new(density)?;
        let shape = density.shape();
        let mut elf_values = Vec::with_capacity(density.len());
        let mut lol_values = Vec::with_capacity(density.len());
        let mut weizsacker_values = Vec::with_capacity(density.len());
        let mut homogeneous_values = Vec::with_capacity(density.len());

        for ix in 0..shape[0] {
            for iy in 0..shape[1] {
                for iz in 0..shape[2] {
                    let rho = density.value(ix, iy, iz)?.max(density_floor);
                    let tau = kinetic_energy_density.value(ix, iy, iz)?.max(0.0);
                    let gradient = derivatives.gradient(ix, iy, iz)?;
                    let tau_w = gradient.norm_squared() / (8.0 * rho);
                    let tau_h = Self::homogeneous_kinetic_density_value(rho).max(Real::EPSILON);
                    let pauli = (tau - tau_w).max(0.0);
                    let chi = pauli / tau_h;
                    elf_values.push(1.0 / (1.0 + chi * chi));
                    lol_values.push(1.0 / (1.0 + tau / tau_h));
                    weizsacker_values.push(tau_w);
                    homogeneous_values.push(tau_h);
                }
            }
        }

        Ok(Self {
            elf: RegularGrid::new(
                density.origin(),
                density.axes(),
                density.shape(),
                elf_values,
            )?,
            lol: RegularGrid::new(
                density.origin(),
                density.axes(),
                density.shape(),
                lol_values,
            )?,
            weizsacker_kinetic_density: RegularGrid::new(
                density.origin(),
                density.axes(),
                density.shape(),
                weizsacker_values,
            )?,
            homogeneous_kinetic_density: RegularGrid::new(
                density.origin(),
                density.axes(),
                density.shape(),
                homogeneous_values,
            )?,
        })
    }

    pub fn homogeneous_kinetic_density_value(rho: Real) -> Real {
        if rho <= 0.0 {
            0.0
        } else {
            0.3 * (3.0 * PI * PI).powf(2.0 / 3.0) * rho.powf(5.0 / 3.0)
        }
    }
}

impl LocalEnergyDescriptors {
    pub fn average_local_ionization_energy(
        orbital_densities: &[RegularGrid],
        orbital_energies_ev: &[Real],
        occupations: &[Real],
        density_floor: Real,
    ) -> Result<RegularGrid> {
        weighted_orbital_energy_grid(
            orbital_densities,
            orbital_energies_ev,
            occupations,
            density_floor,
            |energy| -energy,
            "ALIE",
        )
    }

    pub fn local_electron_affinity(
        orbital_densities: &[RegularGrid],
        orbital_energies_ev: &[Real],
        weights: &[Real],
        density_floor: Real,
    ) -> Result<RegularGrid> {
        weighted_orbital_energy_grid(
            orbital_densities,
            orbital_energies_ev,
            weights,
            density_floor,
            |energy| energy,
            "LEA",
        )
    }
}

fn weighted_orbital_energy_grid<F>(
    orbital_densities: &[RegularGrid],
    orbital_energies_ev: &[Real],
    weights: &[Real],
    density_floor: Real,
    energy_map: F,
    label: &str,
) -> Result<RegularGrid>
where
    F: Fn(Real) -> Real,
{
    if orbital_densities.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{label} requires at least one orbital density"
        )));
    }
    if orbital_densities.len() != orbital_energies_ev.len()
        || orbital_densities.len() != weights.len()
    {
        return Err(Error::InvalidInput(format!(
            "{label} requires matching orbital density, energy, and weight counts"
        )));
    }
    if density_floor <= 0.0 || !density_floor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{label} density floor must be positive and finite"
        )));
    }
    let template = &orbital_densities[0];
    for grid in orbital_densities.iter().skip(1) {
        template.ensure_compatible(grid)?;
    }
    if orbital_energies_ev
        .iter()
        .chain(weights.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "{label} energies and weights must be finite"
        )));
    }

    let mut values = vec![0.0; template.len()];
    let mut denominator = vec![0.0; template.len()];
    for ((grid, &energy), &weight) in orbital_densities
        .iter()
        .zip(orbital_energies_ev.iter())
        .zip(weights.iter())
    {
        if weight == 0.0 {
            continue;
        }
        let mapped_energy = energy_map(energy);
        for index in 0..template.len() {
            let contribution = weight * grid.values()[index];
            denominator[index] += contribution;
            values[index] += contribution * mapped_energy;
        }
    }
    for (value, denom) in values.iter_mut().zip(denominator.iter()) {
        *value = if denom.abs() <= density_floor {
            0.0
        } else {
            *value / *denom
        };
    }
    RegularGrid::new(template.origin(), template.axes(), template.shape(), values)
}
