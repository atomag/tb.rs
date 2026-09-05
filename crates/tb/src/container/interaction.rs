//! Container types for storing interactions.
//!
//! This module provides the generic list/cache helpers plus the calculator-owned
//! interaction lifecycle used by the xTB runtime.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::context::Context;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::electronic::ElectronicState;

/// Role of an interaction in the SCF cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionRole {
    /// Physical Hamiltonian contribution, active in all SCF and final property paths.
    Hamiltonian,
    /// SCF-only stabilizer contribution that can be enabled for bootstrap stages.
    ScfStabilizer,
}

/// Calculator-owned interaction contract mirroring the upstream container
/// lifecycle used inside xTB.
pub trait InteractionType {
    fn label(&self) -> &'static str {
        "interaction"
    }

    fn role(&self) -> InteractionRole {
        InteractionRole::Hamiltonian
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::default()
    }

    fn update(&self, _structure: &Structure, _cache: &mut super::ContainerCache) -> Result<()> {
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _gradient: Option<&mut Array2<Real>>,
        _sigma: Option<&mut Array2<Real>>,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn get_engrad_nonsc_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut super::ContainerCache,
    ) -> Result<Array1<Real>> {
        let energy = self.get_engrad_nonsc(ctx, structure, cache, None, None)?;
        if energy.abs() <= Real::EPSILON {
            Ok(Array1::zeros(structure.natoms))
        } else {
            Err(Error::InvalidInput(format!(
                "{} has no atom-resolved non-SCF interaction energy implementation",
                self.label()
            )))
        }
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &ElectronicState,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn get_energy_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut super::ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        let energy = self.get_energy(ctx, structure, cache, wavefunction)?;
        if energy.abs() <= Real::EPSILON {
            Ok(Array1::zeros(structure.natoms))
        } else {
            Err(Error::InvalidInput(format!(
                "{} has no atom-resolved SCF interaction energy implementation",
                self.label()
            )))
        }
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &ElectronicState,
        _potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &ElectronicState,
        _gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> Result<()> {
        Ok(())
    }

    fn get_results(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &ElectronicState,
    ) -> Result<super::InteractionResults> {
        let results = super::InteractionResults {
            label: Some(self.label().to_string()),
            ..super::InteractionResults::default()
        };
        Ok(results)
    }
}
