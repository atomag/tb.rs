//! Typed g-xTB preparation entry point.

use crate::error::Result;

use super::environment::GeometryInput;
use super::{Model, PreparedSystem, ResponseLevel};

/// Options controlling the physical response data retained during preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrepareOptions {
    pub response: ResponseLevel,
}

impl Default for PrepareOptions {
    #[inline]
    fn default() -> Self {
        Self {
            response: ResponseLevel::Gradient,
        }
    }
}

impl Model {
    /// Prepare the g-xTB physical model for a molecular or periodic structure.
    ///
    /// This is the canonical public preparation boundary. It delegates to the
    /// validated source-backed preparation graph and retains the full physical
    /// ledger requested by [`PrepareOptions::response`]. Geometry, lattice/PBC,
    /// total charge, and unpaired-electron state are taken from the same
    /// [`mctc::io::Structure`] value.
    #[inline]
    pub fn prepare(
        &self,
        geometry: GeometryInput<'_>,
        options: PrepareOptions,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            geometry.structure,
            geometry.structure.total_charge,
            options.response,
        )
    }
}
