//! Container types for storing interactions.
//!
//! This module provides the generic list/cache helpers plus the calculator-owned
//! interaction lifecycle used by the xTB runtime.

#![deny(missing_docs)]

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::context::Context;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;
use crate::scf::potential::ScfPotentialScratch;

/// Role of an interaction in the SCF cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionRole {
    /// Physical Hamiltonian contribution, active in all SCF and final property paths.
    Hamiltonian,
    /// SCF-only stabilizer contribution that can be enabled for bootstrap stages.
    ScfStabilizer,
}

/// Session-owned additional interaction with geometry-local cache storage.
///
/// `update` prepares data in the supplied cache for the borrowed structure. Energy
/// values use Hartree and Cartesian gradients use Hartree/Bohr. Derivative methods
/// accumulate into existing outputs; implementations must preserve prior terms.
/// Geometry products belong in the cache, keeping the interaction's configuration
/// valid across transactional geometry replacement. The current classical ledger
/// requires an explicit atomwise implementation for every nonzero classical term.
pub trait InteractionType {
    /// Static label for diagnostics and named result reporting.
    fn label(&self) -> &'static str {
        "interaction"
    }

    /// Whether this term is physical or an explicitly enabled SCF-only stabilizer.
    fn role(&self) -> InteractionRole {
        InteractionRole::Hamiltonian
    }

    /// Declare charge, shell, dipole and quadrupole variables needed by this term.
    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::default()
    }

    /// Prepare geometry-dependent data in the supplied cache without changing configuration.
    ///
    /// The structure uses Bohr. This call can occur for a proposed geometry before
    /// the session commits that geometry, so errors must leave the interaction reusable.
    fn update(&self, _structure: &Structure, _cache: &mut super::ContainerCache) -> Result<()> {
        Ok(())
    }

    /// Return the state-independent Hartree energy and optionally accumulate derivatives.
    ///
    /// Gradient shape is `(natoms, 3)`; sigma is the raw `(3, 3)` deformation
    /// derivative in Hartree. Either output can be absent during scalar evaluation.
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

    /// Return classical Hartree energies for all atoms in input order.
    ///
    /// Their sum must equal `get_engrad_nonsc`. The default accepts only a zero
    /// total; a nonzero interaction must define a physically meaningful partition.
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

    /// Return the state-dependent Hartree contribution for the borrowed density.
    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut super::ContainerCache,
        _wavefunction: &ElectronicState,
    ) -> Result<Real> {
        Ok(0.0)
    }

    /// Return the atom-resolved state-dependent energy, with the same sum as `get_energy`.
    ///
    /// Nonzero terms must override this method when atom-resolved output is requested.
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

    /// Add the density derivative of this energy to the SCF potential scratch.
    ///
    /// Implementations must accumulate into the supplied channels and preserve the
    /// upstream charge, spin, multipole and Hartree conventions of each channel.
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

    /// Accumulate explicit geometry derivatives at the supplied electronic state.
    ///
    /// Gradient shape is `(natoms, 3)` in Hartree/Bohr; sigma shape is `(3, 3)`
    /// in Hartree. Pulay and other method-owned terms remain with their owners.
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

    /// Return optional scalar diagnostics without taking ownership of the electronic state.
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
