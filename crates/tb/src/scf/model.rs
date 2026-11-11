//! Theory-facing extension points for the generic SCF state machine.
//!
//! The generic iterator owns convergence, mixing, diagonalization, occupation
//! updates, and orbital controllers. Method implementations contribute their
//! physical potential, energy, state-resolution, and response behavior through
//! this contract. Alternate execution backends are owned by
//! [`crate::scf::execution`].

use crate::basis::BasisSet;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::scf::execution::ScfExecutionHooks;
use crate::scf::potential::ScfPotentialScratch;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array1;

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
    pub(crate) wavefunction: &'a ElectronicState,
}

#[derive(Clone, Copy)]
pub(crate) struct ScfMethodResponseInput<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) basis: &'a BasisSet,
    pub(crate) coordination_numbers: Option<&'a [Real]>,
}

/// Method-specific physical contributions needed by the generic SCF algorithm.
///
/// Calls are intentionally coarse grained: one potential hook and one energy
/// hook per SCF evaluation. This keeps hot matrix and vector kernels outside
/// dynamic dispatch while preventing the generic driver from depending on
/// concrete GFN2/g-xTB implementation types.
pub(crate) trait ScfMethodHooks: ScfExecutionHooks {
    /// CPU g-xTB hooks whose isolated fork preserves all density-energy owners.
    fn supports_density_energy_difference(&self) -> bool {
        false
    }

    /// Host CPU hooks whose candidate physical Fock can be rebuilt synchronously.
    fn supports_returned_state_fock_check(&self) -> bool {
        false
    }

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

    /// Whether `add_potential` deferred host SCC potential storage during SCF
    /// and requires a full host potential rebuild on the final wavefunction.
    fn requires_final_host_potential_rebuild(&self) -> bool {
        false
    }

    /// Switch the hook to materialize full host SCC potential terms.
    fn enable_host_potential_rebuild(&mut self) {}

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

impl ScfExecutionHooks for NoScfMethodHooks {}
impl ScfMethodHooks for NoScfMethodHooks {}
