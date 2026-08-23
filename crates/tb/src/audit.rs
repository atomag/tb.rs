//! Explicit g-xTB recovery and released-binary observation surface.
//!
//! This module exists only with the `gxtb-audit` feature. Production
//! calculations do not depend on it. Audit tools should import replay records
//! and recovery primitives through this boundary.

pub use crate::xtb::gxtb::audit::fixed_density::{
    ComponentFockAssembly, RecoveredComponentSources, RecoveredFullFockReplay,
};
pub use crate::xtb::gxtb::audit::replay::{
    OneElectronResponse, OneElectronResponseSource, QvszpH0GeneratorOutput,
};
pub use crate::xtb::gxtb::model::GxtbClassicalEnergyComponents;

pub mod binary {
    pub use crate::xtb::gxtb::audit::binary::*;
}

pub mod exchange_recovery {
    pub use crate::xtb::gxtb::audit::exchange_recovery::*;
}
