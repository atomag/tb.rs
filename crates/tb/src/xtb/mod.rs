//! xTB Hamiltonian implementation
//!
//! Reference: tblite/src/tblite/xtb/*.f90
//!
//! This module implements the maintained GFN2-xTB and g-xTB
//! parameterized tight-binding Hamiltonians.

pub mod acp;
pub mod artifacts;
pub mod atomic_ref;
pub(crate) mod common;
pub mod coupled_perturbed;
mod dispatch;
pub mod result;
pub use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use crate::TraceSink;
pub(crate) use result::{atomic_energies_from_raw, energy_from_raw, gradient_from_raw};
pub use result::{
    AtomicEnergyResult, ConvergenceReport, EnergyResult, GradientResult, SolvationEnergy,
};
#[cfg(feature = "fixtures")]
pub mod fixture;
pub mod gfn2;
pub mod gxtb;
#[cfg(feature = "wgxtb")]
pub mod wgxtb;

pub(crate) mod gxtb_onecxints_data;
pub mod gxtb_param_data;
pub(crate) mod gxtb_spin_data;
pub mod gxtb_xtb_param_data;
// This module is concurrently maintained as a source-parity translation; keep
// its remaining mechanical cleanup isolated from workspace lint maintenance.
#[allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]
pub mod h0;
pub mod optimization;
pub mod param;
pub mod qvszp;
pub(crate) mod qvszp_basis_data;
pub(crate) mod qvszp_ncoord_data;
pub mod qvszp_param_data;
pub mod session;
pub mod singlepoint;
pub mod spec;
pub mod stress;

pub use dispatch::{XtbCalculation, XtbModel};
#[cfg(feature = "fixtures")]
pub use fixture::{
    generate_singlepoint_fixture, generate_singlepoint_fixture_from_file, D4StateFixture,
    FinalStateFixture, FixtureGuess, FixtureMethod, FrontierFixture, MatrixFixture,
    SinglepointFixture, SinglepointFixtureRequest, SinglepointResultFixture, StructureFixture,
};
#[cfg(feature = "fixture-json")]
pub use fixture::{read_singlepoint_fixture_json, write_singlepoint_fixture_json};
pub use gfn2::{Gfn2, Gfn2Calculation, Gfn2Dispersion};
pub use gxtb::{Gxtb, GxtbCalculation, GxtbDispersion};
#[cfg(feature = "wgxtb")]
pub use wgxtb::{Wgxtb, WgxtbCalculation, WgxtbEvaluation, WgxtbModel, WgxtbSpace};
pub use session::StateReuse;

pub use gxtb::model::{GxtbFixedDensityAoComponent, GxtbFixedDensityElectronicComponentSet};

pub use h0::CoreHamiltonian;
pub use optimization::{OptimizationResult, OptimizationSettings};
pub use singlepoint::{
    AtomEnergyMode, ElectronicTemperature, ScfOptions, ScfTemperatureAnneal,
    ScfTemperatureAnnealMode,
};
pub use spec::HamiltonianSpec;
