//! xTB Hamiltonian implementation
//!
//! Reference: tblite/src/tblite/xtb/*.f90
//!
//! This module implements the GFN1-xTB, GFN2-xTB, and IPEA1-xTB
//! parameterized tight-binding Hamiltonians.

pub mod acp;
pub mod artifacts;
pub mod atomic_ref;
pub mod calculator;
pub mod execution;
#[cfg(feature = "fixtures")]
pub mod fixture;
pub mod gfn1;
pub mod gfn2;
pub mod gfn2_basis_data;
pub mod gfn2_coulomb_data;
pub mod gfn2_h0_data;
pub mod gxtb;
pub mod gxtb_aes;
pub mod gxtb_exchange;
pub(crate) mod gxtb_onecxints_data;
pub mod gxtb_param_data;
pub mod gxtb_shell_tb;
pub mod gxtb_spin;
pub(crate) mod gxtb_spin_data;
pub mod gxtb_xtb_param_data;
// This module is concurrently maintained as a source-parity translation; keep
// its remaining mechanical cleanup isolated from workspace lint maintenance.
#[allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]
pub mod h0;
pub mod ipea1;
pub mod optimization;
pub mod param;
pub mod qvszp;
pub(crate) mod qvszp_basis_data;
pub(crate) mod qvszp_ncoord_data;
pub mod qvszp_param_data;
pub mod singlepoint;
pub mod spec;
pub mod stress;

pub use calculator::XtbCalculator;
#[cfg(feature = "fixtures")]
pub use fixture::{
    generate_singlepoint_fixture, generate_singlepoint_fixture_from_file, D4StateFixture,
    FinalStateFixture, FixtureGuess, FixtureMethod, FrontierFixture, MatrixFixture,
    SinglepointFixture, SinglepointFixtureRequest, SinglepointResultFixture, StructureFixture,
};
#[cfg(feature = "fixture-json")]
pub use fixture::{read_singlepoint_fixture_json, write_singlepoint_fixture_json};
pub use gfn1::Gfn1Parameters;
pub use gfn2::Gfn2Parameters;
pub use gxtb::{
    GxtbAtomMap, GxtbDerivativeCapability, GxtbElementRepulsionParameters,
    GxtbFixedDensityAoComponent, GxtbFixedDensityElectronicComponentSet, GxtbModel, GxtbModelCache,
    GxtbOneElectronHamiltonian, GxtbOneElectronResponseReplay, GxtbOneElectronResponseReplaySource,
    GxtbPreparedPreScfComponents, GxtbRepulsionInput, GxtbRepulsionModel,
};
pub use gxtb_shell_tb::{
    GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb, GxtbSecondOrderShellTb, GxtbShellTbEnergy,
    GxtbShellTbRuntime, GxtbThirdOrderGatingMode, GxtbThirdOrderShellTb,
};
pub use h0::CoreHamiltonian;
pub use ipea1::Ipea1Parameters;
pub use optimization::{
    xtb_optimize, xtb_optimize_with_calculator_factory, OptimizationResult, OptimizationSettings,
};
pub use singlepoint::xtb_singlepoint;
pub use spec::HamiltonianSpec;
