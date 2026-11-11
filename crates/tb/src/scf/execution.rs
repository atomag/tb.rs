//! Backend-facing extension points for the generic SCF state machine.
//!
//! The SCF driver owns convergence and iteration control. Implementations of
//! this contract may replace coarse matrix-production stages with an alternate
//! execution backend while preserving the method-level potential and energy
//! contract in [`crate::scf::model`].

use crate::basis::BasisSet;
use crate::electronic::integrals::HamiltonianIntegrals;
use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::scf::dense_fock::DenseFockContribution;
use crate::scf::potential::ScfPotentialScratch;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, ArrayView1};

#[derive(Clone, Copy)]
#[cfg_attr(any(not(feature = "webgpu"), target_arch = "wasm32"), allow(dead_code))]
pub(crate) struct ScfExecutionFockInput<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) basis: &'a BasisSet,
    pub(crate) h0: &'a Array2<Real>,
    pub(crate) integrals: &'a HamiltonianIntegrals,
    pub(crate) potential: &'a ScfPotentialScratch,
    pub(crate) density: &'a [Array2<Real>],
    pub(crate) charge_shell_charges: Option<ArrayView1<'a, Real>>,
    pub(crate) nspin: usize,
}

pub(crate) struct SettledScfFockChannels {
    pub(crate) pending: Box<dyn PendingScfFockChannels>,
    pub(crate) dense_exchange_energy: Option<Real>,
    pub(crate) shell_potential_handoff: Option<Array1<Real>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScfResidentOrbitalStep {
    pub(crate) error_rmsd: Real,
    pub(crate) history_len: usize,
    pub(crate) replaced_eigensolve: bool,
}

pub(crate) trait PendingScfFockChannels {
    /// Whether the ticket already contains the active dense-exchange contribution.
    fn owns_dense_exchange(&self) -> bool {
        false
    }

    /// Complete the backend Fock in the caller's channels. Tickets owning dense
    /// exchange overwrite all entries with a symmetric complete Fock; partial
    /// tickets add their contribution to the caller's composed channels.
    fn finish_into(self: Box<Self>, channels: &mut [Array2<Real>]) -> Result<()>;

    /// Join a prefetched ticket at the energy boundary while retaining a ready
    /// Fock object for the following macrocycle.
    fn settle_for_energy(self: Box<Self>) -> Result<SettledScfFockChannels>;

    /// Copy or add the settled Fock channels into caller storage without consuming
    /// the ticket, allowing returned-state certification to retain the prefetched
    /// generation when another macrocycle is required.
    fn peek_into(&mut self, _channels: &mut [Array2<Real>]) -> Result<bool> {
        Ok(false)
    }

    /// Recycle a completed speculative ticket whose Fock matrix is no longer needed.
    fn finish_discard(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

/// Optional execution substitutions used by an SCF method implementation.
///
/// Default methods select the generic host implementation. Backend-specific
/// adapters override only the stages they own. All calls remain coarse-grained
/// so matrix kernels stay outside dynamic dispatch.
pub(crate) trait ScfExecutionHooks {
    /// Whether this backend may prefetch the next generation's Fock after density refresh.
    fn uses_generation_fock_pipeline(&self, _basis: &BasisSet) -> bool {
        false
    }

    /// Whether a generation-prefetched ticket is joined during energy evaluation.
    fn settles_generation_fock_for_energy(&self, _basis: &BasisSet, _nspin: usize) -> bool {
        false
    }

    /// Whether the backend-owned Fock already includes the dense exchange contribution.
    fn owns_dense_fock_channels(&self) -> bool {
        false
    }

    /// Whether backend-built Fock channels are quantized to single precision.
    fn uses_f32_fock_channels(&self) -> bool {
        false
    }

    /// Whether intermediate generalized eigensolves are replaced by a resident update.
    fn uses_resident_orbital_updates(&self) -> bool {
        false
    }

    /// Begin a backend-owned Fock build whose device work may overlap host contributions.
    fn begin_fock_channels(
        &mut self,
        input: ScfExecutionFockInput<'_>,
        channels: &mut [Array2<Real>],
        dense_fock: Option<&mut dyn DenseFockContribution>,
    ) -> Result<Option<Box<dyn PendingScfFockChannels>>> {
        let _ = (input, channels, dense_fock);
        Ok(None)
    }

    /// Build complete exposed AO Fock channels synchronously.
    fn build_fock_channels(
        &mut self,
        _input: ScfExecutionFockInput<'_>,
        _channels: &mut [Array2<Real>],
    ) -> Result<bool> {
        Ok(false)
    }

    /// Rebuild density matrices using the active backend.
    fn update_density(&mut self, _wavefunction: &mut ElectronicState) -> Result<bool> {
        Ok(false)
    }

    /// Replace one intermediate eigensolve and density update with a resident step.
    fn resident_orbital_step(
        &mut self,
        _zero_based_iteration: usize,
        _wavefunction: &mut ElectronicState,
        _overlap: &Array2<Real>,
    ) -> Result<Option<ScfResidentOrbitalStep>> {
        Ok(None)
    }

    /// Restore the final mixed Fock before canonical orbital reconstruction.
    fn restore_resident_final_fock(&mut self, _wavefunction: &mut ElectronicState) -> Result<bool> {
        Ok(false)
    }

    /// Build the analytical-gradient energy-weighted density matrix.
    fn update_energy_weighted_density(
        &mut self,
        _wavefunction: &mut ElectronicState,
    ) -> Result<bool> {
        Ok(false)
    }
}
