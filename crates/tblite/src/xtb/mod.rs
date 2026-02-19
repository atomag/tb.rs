//! xTB Hamiltonian implementation
//!
//! Reference: tblite/src/tblite/xtb/*.f90
//!
//! This module implements the GFN1-xTB, GFN2-xTB, and IPEA1-xTB
//! parameterized tight-binding Hamiltonians.

pub mod calculator;
pub mod gfn1;
pub mod gfn2;
pub mod ipea1;
pub mod spec;
pub mod h0;
pub mod singlepoint;
pub mod param;

pub use calculator::XtbCalculator;
pub use gfn1::Gfn1Parameters;
pub use gfn2::Gfn2Parameters;
pub use ipea1::Ipea1Parameters;
pub use spec::HamiltonianSpec;
pub use h0::CoreHamiltonian;
pub use singlepoint::xtb_singlepoint;
