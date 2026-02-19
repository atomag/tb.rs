//! SCF (Self-Consistent Field) procedures
//!
//! Reference: tblite/src/tblite/scf/*.f90

pub mod solver;
pub mod mixer;
pub mod potential;
pub mod iterator;
pub mod convergence;
pub mod info;

pub use solver::{solve_generalized_eigenvalue, check_orthonormality};
pub use mixer::{Mixer, PulayMixer, LinearMixer};
pub use potential::Potential;
pub use iterator::{ScfSettings, ScfResult, scf_iterate};
pub use convergence::{ConvergenceCriteria, ConvergenceStatus, check_convergence};
pub use info::ScfInfo;
