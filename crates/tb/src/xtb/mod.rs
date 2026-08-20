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

// Compatibility module paths for existing downstream callers. New production
// code should use the physics-oriented `xtb::gxtb::*` tree.
#[doc(hidden)]
pub use gxtb::charge as gxtb_shell_tb;
#[doc(hidden)]
pub use gxtb::exchange as gxtb_exchange;
pub(crate) use gxtb::model as gxtb_impl;
#[doc(hidden)]
pub use gxtb::multipole::electrostatics as gxtb_aes;
#[doc(hidden)]
pub use gxtb::spin as gxtb_spin;

pub(crate) mod gxtb_onecxints_data;
pub mod gxtb_param_data;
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

// Compatibility type names at the broader xTB namespace. The canonical names
// live under `xtb::gxtb` and its physical submodules.
#[cfg(feature = "gxtb-audit")]
pub use gxtb::audit::{GxtbOneElectronResponseReplay, GxtbOneElectronResponseReplaySource};
pub use gxtb::Model as GxtbModel;
#[doc(hidden)]
pub use gxtb_aes::GxtbAnisotropicElectrostatics;
#[doc(hidden)]
pub use gxtb_exchange::{
    GxtbMfxDenseFock, GxtbMfxKernelParameters, GxtbMfxOfxDenseFock, GxtbOfxDenseFock,
};
pub use gxtb_impl::{
    GxtbAtomMap, GxtbDerivativeCapability, GxtbElementRepulsionParameters,
    GxtbFixedDensityAoComponent, GxtbFixedDensityElectronicComponentSet, GxtbModelCache,
    GxtbOneElectronHamiltonian, GxtbPreparedPreScfComponents, GxtbRepulsionInput,
    GxtbRepulsionModel,
};
pub use gxtb_shell_tb::{
    GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb, GxtbSecondOrderShellTb, GxtbShellTbEnergy,
    GxtbShellTbRuntime, GxtbThirdOrderGatingMode, GxtbThirdOrderShellTb,
};
#[doc(hidden)]
pub use gxtb_spin::GxtbSpinPolarization;
pub use h0::CoreHamiltonian;
pub use ipea1::Ipea1Parameters;
pub use optimization::{
    xtb_optimize, xtb_optimize_with_calculator_factory, OptimizationResult, OptimizationSettings,
};
pub use singlepoint::xtb_singlepoint;
pub use spec::HamiltonianSpec;
