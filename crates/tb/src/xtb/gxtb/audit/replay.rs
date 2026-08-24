//! One-electron and prepared-H0 replay records.

use crate::basis::BasisSet;
use crate::electronic::integrals::HamiltonianIntegrals;
use crate::xtb::gxtb::environment::AtomicEnvironment;
use crate::xtb::gxtb::one_electron::Hamiltonian;
use mctc::env::Real;

/// Source used for one-electron response replay at a fixed geometry/CN boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneElectronResponseSource {
    /// Production pre-SCF source: EEQBC charges feed both charge descriptors.
    PreScfEeqbc,
    /// Accepted Mulliken charges replace only the q-vSZP charge descriptor.
    AcceptedDensityQvszpChargeOnly,
    /// Accepted Mulliken charges replace only the EEQBC descriptor charge.
    AcceptedDensityEeqbcDescriptorChargeOnly,
    /// Accepted Mulliken atom charges feed both descriptor channels.
    AcceptedDensityMullikenAtomCharges,
}

impl OneElectronResponseSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::PreScfEeqbc => "prescf_eeqbc",
            Self::AcceptedDensityQvszpChargeOnly => "accepted_density_qvszp_charge_only",
            Self::AcceptedDensityEeqbcDescriptorChargeOnly => {
                "accepted_density_eeqbc_descriptor_charge_only"
            }
            Self::AcceptedDensityMullikenAtomCharges => "accepted_density_mulliken_atom_charges",
        }
    }
}

/// Replayed q-vSZP/EHT/ACP boundary for a selected atom-charge source.
#[derive(Debug, Clone)]
pub struct OneElectronResponse {
    pub source: OneElectronResponseSource,
    pub state: AtomicEnvironment,
    pub h0_basis: BasisSet,
    pub acp_basis: BasisSet,
    pub integrals: HamiltonianIntegrals,
    pub scf_integrals: HamiltonianIntegrals,
    pub one_electron: Hamiltonian,
}

/// Recovered q-vSZP/H0 source-generator boundary.
#[derive(Debug, Clone)]
pub struct QvszpH0GeneratorOutput {
    pub state: AtomicEnvironment,
    pub qvszp_basis: BasisSet,
    pub h0_basis: BasisSet,
    pub acp_basis: BasisSet,
    pub integrals: HamiltonianIntegrals,
    pub scf_integrals: HamiltonianIntegrals,
    pub h0_shell_selfenergy: Vec<Real>,
    pub one_electron: Hamiltonian,
}

#[doc(hidden)]
pub use self::{
    OneElectronResponse as GxtbOneElectronResponseReplay,
    OneElectronResponseSource as GxtbOneElectronResponseReplaySource,
    QvszpH0GeneratorOutput as GxtbQvszpH0GeneratorOutput,
};
