use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::container::ContainerCache;
use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::scf::info::PotentialInfo;

use super::DispersionCorrection;

impl DispersionCorrection {
    /// Return the electronic variables required by the selected correction.
    #[inline]
    pub fn variable_info(&self) -> PotentialInfo {
        match self {
            Self::None | Self::D3(_) => PotentialInfo::default(),
            Self::D4(model) => model.variable_info(),
        }
    }

    /// Refresh geometry-dependent state for the selected correction.
    #[inline]
    pub fn update(&self, structure: &Structure, cache: &mut ContainerCache) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::D3(model) => Ok(model.validate_structure(structure)?),
            Self::D4(model) => model.update(structure, cache),
        }
    }

    /// Evaluate the charge-dependent electronic dispersion energy.
    #[inline]
    pub fn scf_energy(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        match self {
            Self::None | Self::D3(_) => Ok(0.0),
            Self::D4(model) => model.scf_energy(structure, cache, wavefunction),
        }
    }

    /// Evaluate atom-resolved charge-dependent electronic dispersion energies.
    #[inline]
    pub fn scf_energies(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        match self {
            Self::None | Self::D3(_) => Ok(Array1::zeros(structure.natoms)),
            Self::D4(model) => model.scf_energies(structure, cache, wavefunction),
        }
    }

    /// Accumulate the charge-dependent electronic dispersion gradient and virial.
    #[inline]
    pub fn accumulate_scf_gradient_sigma(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        match self {
            Self::None | Self::D3(_) => Ok(()),
            Self::D4(model) => {
                model.accumulate_scf_gradient_sigma(structure, cache, wavefunction, gradient, sigma)
            }
        }
    }

    /// Accumulate the exact fixed-charge mixed derivative `(d^2 E_disp / dq dR) . dq`
    /// and virial along `response_wavefunction` at fixed `base_wavefunction`.
    #[inline]
    pub fn accumulate_scf_gradient_sigma_response(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        base_wavefunction: &ElectronicState,
        response_wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        match self {
            Self::None | Self::D3(_) => Ok(()),
            Self::D4(model) => model.accumulate_scf_gradient_sigma_response(
                structure,
                cache,
                base_wavefunction,
                response_wavefunction,
                gradient,
                sigma,
            ),
        }
    }

    /// Evaluate the complete charge-independent dispersion energy.
    #[inline]
    pub fn non_scf_energy(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Real> {
        match self {
            Self::None => Ok(0.0),
            Self::D3(model) => Ok(model.energy(structure)?),
            Self::D4(model) => model.non_scf_energy(structure, cache),
        }
    }

    /// Evaluate atom-resolved charge-independent dispersion energies.
    #[inline]
    pub fn non_scf_energies(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Array1<Real>> {
        match self {
            Self::None => Ok(Array1::zeros(structure.natoms)),
            Self::D3(model) => Ok(model.energy_atomwise(structure)?),
            Self::D4(model) => model.non_scf_energies(structure, cache),
        }
    }

    /// Evaluate scalar and atom-resolved charge-independent dispersion energies together.
    #[inline]
    pub fn non_scf_energy_atomwise(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>)> {
        match self {
            Self::None => Ok((0.0, Array1::zeros(structure.natoms))),
            Self::D3(model) => {
                let energies = model.energy_atomwise(structure)?;
                Ok((energies.sum(), energies))
            }
            Self::D4(model) => model.non_scf_energy_atomwise(structure, cache),
        }
    }

    /// Evaluate charge-independent energy, atomwise ledger, gradient, and virial together.
    #[inline]
    pub fn non_scf_full_atomwise(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        match self {
            Self::None => Ok((
                0.0,
                Array1::zeros(structure.natoms),
                Array2::zeros((structure.natoms, 3)),
                Array2::zeros((3, 3)),
            )),
            Self::D3(model) => Ok(model.energy_atomwise_gradient_sigma(structure)?),
            Self::D4(model) => model.non_scf_full_atomwise(structure, cache),
        }
    }
}
