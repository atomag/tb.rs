//! Coulomb interactions (charge, multipole, third-order)
//!
//! Reference: tblite/src/tblite/coulomb/*.f90

pub mod ceh_coulomb;
pub mod charge;
pub mod ctype;
pub mod effective;
pub mod ewald;
// This source-parity kernel is under concurrent ownership; suppress only its
// outstanding borrow lint without editing the translated file.
#[allow(clippy::needless_borrow)]
pub mod multipole;
pub mod shell;
pub mod thirdorder;

pub use ceh_coulomb::CehCoulomb;
pub use charge::ChargeCoulomb;
pub use ctype::CoulombType;
pub use effective::EffectiveCoulomb;
pub use ewald::{CoulombTerm, DipoleDipoleTerm, EwaldSummation, EwaldTerm};
pub use multipole::Multipole;
pub use shell::{
    shell_coulomb_cache, shell_coulomb_energy, shell_coulomb_gradient_sigma,
    shell_coulomb_potential, shell_coulomb_potential_into, ShellCoulombCache,
};
pub use thirdorder::ThirdOrderInteraction;
