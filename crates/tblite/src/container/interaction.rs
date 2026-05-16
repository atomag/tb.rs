//! Container types for storing interactions.
//!
//! This module provides the generic list/cache helpers plus the calculator-owned
//! interaction lifecycle used by the xTB runtime.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

use crate::context::Context;
use crate::error::Result;
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;

/// Calculator-owned interaction contract mirroring the upstream container
/// lifecycle used inside xTB.
pub trait InteractionType {
    fn label(&self) -> &'static str {
        "interaction"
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

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &Wavefunction,
        _potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        Ok(())
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &Wavefunction,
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
        _wavefunction: &Wavefunction,
    ) -> Result<super::InteractionResults> {
        let mut results = super::InteractionResults::default();
        results.label = Some(self.label().to_string());
        Ok(results)
    }
}
