//! Method-neutral electronic state and prepared Hamiltonian contracts.
//!
//! This namespace provides the shared data boundary used by calculation, SCF,
//! wavefunction, and concrete electronic-structure methods.

pub mod integrals;

pub use crate::scf::potential::{FinalizedScfPotential, Potential, ScfPotentialScratch};
pub use crate::wavefunction::{DensityMatrix, Wavefunction};
pub use integrals::{
    AoShellBlockSpan, HamiltonianIntegrals, MultipoleFockRef, ShellColumnIndex,
    SparseMultipoleBlock,
};
