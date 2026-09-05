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
pub mod gfn2_basis_data;
pub mod gfn2_coulomb_data;
pub mod gfn2_h0_data;
pub mod gxtb;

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
pub use gfn2::Gfn2Parameters;
pub use gfn2::{Gfn2, Gfn2Calculation, Gfn2Dispersion};
pub use gxtb::{Gxtb, GxtbCalculation, GxtbDispersion};
pub use session::StateReuse;

// Compatibility type names at the broader xTB namespace. The canonical names
// live under `xtb::gxtb` and its physical submodules.
pub use gxtb::charge::{
    GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb, GxtbSecondOrderShellTb, GxtbShellTbEnergy,
    GxtbShellTbRuntime, GxtbThirdOrderGatingMode, GxtbThirdOrderShellTb,
};
#[doc(hidden)]
pub use gxtb::exchange::{
    GxtbMfxDenseFock, GxtbMfxKernelParameters, GxtbMfxOfxDenseFock, GxtbOfxDenseFock,
};
pub use gxtb::model::{
    GxtbAtomMap, GxtbDerivativeCapability, GxtbElementRepulsionParameters,
    GxtbFixedDensityAoComponent, GxtbFixedDensityElectronicComponentSet, GxtbModelCache,
    GxtbOneElectronHamiltonian, GxtbPreparedPreScfComponents, GxtbRepulsionInput,
    GxtbRepulsionModel,
};
#[doc(hidden)]
pub use gxtb::multipole::electrostatics::GxtbAnisotropicElectrostatics;
#[doc(hidden)]
pub use gxtb::spin::GxtbSpinPolarization;
pub use gxtb::Model as GxtbModel;
pub use h0::CoreHamiltonian;
pub use optimization::{OptimizationResult, OptimizationSettings};
pub use singlepoint::{
    AtomEnergyMode, ElectronicTemperature, ScfOptions, ScfTemperatureAnneal,
    ScfTemperatureAnnealMode,
};
pub use spec::HamiltonianSpec;
