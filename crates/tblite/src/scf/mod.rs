//! SCF (Self-Consistent Field) procedures
//!
//! Reference: tblite/src/tblite/scf/*.f90

pub mod convergence;
pub mod info;
pub mod iterator;
pub mod mixer;
pub mod potential;
pub mod shell_coulomb;
pub mod solver;

pub use convergence::{check_convergence, ConvergenceCriteria, ConvergenceStatus};
pub use info::ScfInfo;
pub use iterator::{
    build_integral_bundle_for_structure, build_scc_potential, scf_iterate, ScfResult, ScfSettings,
};
pub use mixer::{BroydenMixer, LinearMixer, Mixer, PulayMixer};
pub use potential::Potential;
pub use solver::{check_orthonormality, solve_generalized_eigenvalue};
