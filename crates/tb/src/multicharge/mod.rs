//! Multicharge models.
//!
//! Reference namespace: `multicharge_*` in the g-xTB binary.

pub mod eeqbc2025;
pub use eeqbc2025::fragment::{EeqbcFragmentModel, EeqbcFragmentSpec};
mod eeqbc2025_gxtb_param;
mod eeqbc2025_param;

pub use eeqbc2025::{
    Eeqbc2025AssemblyInput, Eeqbc2025Cache, Eeqbc2025ElementParameters, Eeqbc2025GlobalParameters,
    Eeqbc2025Input, Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025PeriodicSolveInput,
    Eeqbc2025SolveInput, Eeqbc2025State, Eeqbc2025StateInput,
};
