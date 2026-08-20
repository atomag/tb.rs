//! Fixed-density source and Fock replay records.

use crate::xtb::gxtb::exchange::SourceGeneratorOutput;
use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Recovered source buffers at the fixed-density pre-Fock handoff.
#[derive(Debug, Clone)]
pub struct RecoveredComponentSources {
    pub atomic_charges: Array1<Real>,
    pub shell_charges: Array1<Real>,
    pub dipoles: Array2<Real>,
    pub quadrupoles_fortran: Array2<Real>,
    pub scalar_atom_potential: Array1<Real>,
    pub scalar_shell_potential_before_atom_spread: Array1<Real>,
    pub scalar_shell_potential_after_atom_spread: Array1<Real>,
    pub dipole_potential: Array2<Real>,
    pub quadrupole_potential_internal: Array2<Real>,
    pub exchange_source: SourceGeneratorOutput,
    pub exchange_fock: Array2<Real>,
}

/// Stepwise fixed-density Fock assembly replay.
#[derive(Debug, Clone)]
pub struct ComponentFockAssembly {
    pub one_electron: Array2<Real>,
    pub after_scalar_overlap: Array2<Real>,
    pub after_dipole: Array2<Real>,
    pub after_quadrupole: Array2<Real>,
    pub exchange_fock: Array2<Real>,
    pub total: Array2<Real>,
}

/// Complete fixed-density source and Fock replay.
#[derive(Debug, Clone)]
pub struct RecoveredFullFockReplay {
    pub sources: RecoveredComponentSources,
    pub assembly: ComponentFockAssembly,
}

#[doc(hidden)]
pub use self::{
    ComponentFockAssembly as GxtbFixedDensityComponentFockAssembly,
    RecoveredComponentSources as GxtbFixedDensityRecoveredComponentSources,
    RecoveredFullFockReplay as GxtbFixedDensityRecoveredFullFockReplay,
};
