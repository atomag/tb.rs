//! Method-facing extension points for the generic SCF state machine.
//!
//! The generic iterator owns convergence, mixing, diagonalization, occupation
//! updates, and orbital controllers. Method implementations contribute only
//! their method-specific potential/energy terms through this narrow boundary.

use crate::basis::BasisSet;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::electronic::integrals::HamiltonianIntegrals;
use crate::error::Result;
use crate::scf::dense_fock::DenseFockContribution;
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, ArrayView1};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ScfMethodEnergy {
    pub(crate) shell_charge: Real,
    pub(crate) spin: Real,
    pub(crate) repulsion: Real,
    pub(crate) anisotropic_electrostatics: Real,
}

#[derive(Clone, Copy)]
pub(crate) struct ScfMethodInput<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) basis: &'a BasisSet,
    pub(crate) wavefunction: &'a Wavefunction,
}

#[derive(Clone, Copy)]
#[cfg_attr(any(not(feature = "webgpu"), target_arch = "wasm32"), allow(dead_code))]
pub(crate) struct ScfMethodFockInput<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) basis: &'a BasisSet,
    pub(crate) h0: &'a Array2<Real>,
    pub(crate) integrals: &'a HamiltonianIntegrals,
    pub(crate) potential: &'a ScfPotentialScratch,
    pub(crate) density: &'a [Array2<Real>],
    pub(crate) charge_shell_charges: Option<ArrayView1<'a, Real>>,
    pub(crate) nspin: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ScfMethodResponseInput<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) basis: &'a BasisSet,
    pub(crate) coordination_numbers: Option<&'a [Real]>,
}

/// Method-specific contributions needed by the generic SCF algorithm.
///
/// Calls are intentionally coarse grained: one potential hook and one energy
/// hook per SCF evaluation. This keeps the hot matrix/vector kernels outside
/// dynamic dispatch while preventing the generic driver from depending on
/// concrete GFN2/g-xTB implementation types.
pub(crate) struct SettledScfFockChannels {
    pub(crate) pending: Box<dyn PendingScfFockChannels>,
    pub(crate) dense_exchange_energy: Option<Real>,
    pub(crate) shell_potential_handoff: Option<Array1<Real>>,
}

pub(crate) trait PendingScfFockChannels {
    /// Whether the ticket already contains the active dense-exchange contribution.
    fn owns_dense_exchange(&self) -> bool {
        false
    }

    /// Complete the pending method-owned Fock in the caller's channels.
    ///
    /// A ticket that owns dense exchange writes a complete Fock and may overwrite
    /// dirty storage. Other tickets add their base Fock to caller-composed channels.
    fn finish_into(self: Box<Self>, channels: &mut [Array2<f64>]) -> Result<()>;

    /// Optionally join a prefetched ticket at the energy boundary while retaining
    /// a ready Fock object for the following macrocycle.
    fn settle_for_energy(self: Box<Self>) -> Result<SettledScfFockChannels>;

    /// Recycle a completed speculative ticket whose Fock matrix is no longer needed.
    fn finish_discard(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

pub(crate) trait ScfMethodHooks {
    /// Optional atom-charge seed used by a method-specific initial guess.
    fn initial_charge_seed(&self) -> Option<&[Real]> {
        None
    }

    /// Whether this method carries shell-resolved state in the SCF mixer.
    fn has_shell_charge_state(&self) -> bool {
        false
    }

    /// Whether this method carries anisotropic multipole state in the mixer.
    fn has_anisotropic_state(&self) -> bool {
        false
    }

    /// Whether this method may prefetch the next generation's Fock after density refresh.
    fn uses_generation_fock_pipeline(&self, _basis: &BasisSet) -> bool {
        false
    }

    /// Whether a generation-prefetched ticket is joined during energy evaluation.
    fn settles_generation_fock_for_energy(&self, _basis: &BasisSet, _nspin: usize) -> bool {
        false
    }

    /// Whether the method-owned Fock already includes the dense exchange contribution.
    fn owns_dense_fock_channels(&self) -> bool {
        false
    }

    /// Add method-specific SCC potential terms after the common potential.
    fn add_potential(
        &mut self,
        _input: ScfMethodInput<'_>,
        _potential: &mut ScfPotentialScratch,
        _multipole_input: &mut MultipoleInputScratch,
        _atom_buffer: &mut Array1<Real>,
    ) -> Result<()> {
        Ok(())
    }

    /// Optionally build the complete exposed AO Fock channels.
    /// Returns `true` when `channels` were replaced by the method owner.

    /// Begin an owned method Fock build whose device work may overlap CPU contributions.
    fn begin_fock_channels(
        &mut self,
        input: ScfMethodFockInput<'_>,
        channels: &mut [Array2<f64>],
        dense_fock: Option<&mut dyn DenseFockContribution>,
    ) -> Result<Option<Box<dyn PendingScfFockChannels>>> {
        let _ = (input, channels, dense_fock);
        Ok(None)
    }

    fn build_fock_channels(
        &mut self,
        _input: ScfMethodFockInput<'_>,
        _channels: &mut [Array2<Real>],
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optionally rebuild density matrices from the solved coefficients.
    /// Returns `true` when the density channels were replaced.
    fn update_density(&mut self, _wavefunction: &mut Wavefunction) -> Result<bool> {
        Ok(false)
    }

    /// Optionally build the analytical-gradient energy-weighted density matrix.
    /// Returns `true` when the method owner populated `wavefunction.xmat`.
    fn update_energy_weighted_density(&mut self, _wavefunction: &mut Wavefunction) -> Result<bool> {
        Ok(false)
    }

    /// Evaluate method-specific post-trace energy terms.
    fn energy(
        &mut self,
        _input: ScfMethodInput<'_>,
        _multipole_input: &mut MultipoleInputScratch,
    ) -> Result<ScfMethodEnergy> {
        Ok(ScfMethodEnergy::default())
    }

    /// Construct an independent method state for orbital-response trial work.
    fn fork_for_response(
        &self,
        _input: ScfMethodResponseInput<'_>,
    ) -> Result<Box<dyn ScfMethodHooks>> {
        Ok(Box::new(NoScfMethodHooks))
    }

    /// Method-owned diagnostics for one energy evaluation.
    fn emit_energy_diagnostics(&self, _iteration: usize, _energy: ScfMethodEnergy) {}
}

#[derive(Debug, Default)]
pub(crate) struct NoScfMethodHooks;

impl ScfMethodHooks for NoScfMethodHooks {}
