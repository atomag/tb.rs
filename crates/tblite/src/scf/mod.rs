//! SCF (Self-Consistent Field) procedures
//!
//! Reference: tblite/src/tblite/scf/*.f90

pub mod convergence;
pub(crate) mod debug;
pub(crate) mod diag;
pub(crate) mod driver;
pub(crate) mod energy;
pub(crate) mod fock;
pub mod geometry;
pub(crate) mod guess;
pub mod info;
pub mod iterator;
pub(crate) mod mixed_state;
pub mod mixer;
pub mod potential;
pub mod runtime;
pub(crate) mod scc_potential;
pub mod shell_coulomb;
pub mod solver;
pub(crate) mod spin;
pub mod types;

pub use convergence::{check_convergence, ConvergenceCriteria, ConvergenceStatus};
pub use driver::scf_iterate;
pub use geometry::build_integral_bundle_for_structure;
pub use info::ScfInfo;
pub use mixer::{AdaptiveBroydenMixer, BroydenMixer, LinearMixer, Mixer, PulayMixer};
pub use potential::Potential;
pub use scc_potential::build_scc_potential;
pub use solver::{check_orthonormality, solve_generalized_eigenvalue, ScfEigensolver};
pub use types::{InitialGuess, MixerSettings, ResidualPreconditioner, ScfResult, ScfSettings};
