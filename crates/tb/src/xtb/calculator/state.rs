//! Theory-owned calculator state kept outside the common calculator fields.

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{GxtbDerivativeCapability, GxtbPreparedPreScfComponents};
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;
use std::sync::Arc;

/// Geometry-owned g-xTB preparation cached by [`super::XtbCalculator`].
///
/// The prepared graph, the geometry that produced it, and the exact H0
/// provenance form one invariant. Keeping them in one value prevents the
/// partially initialized combinations that were possible with three unrelated
/// `Option` fields.
pub(crate) struct GxtbCalculatorState {
    components: Arc<GxtbPreparedPreScfComponents>,
    structure: Structure,
    h0_digest: [u8; 32],
}

impl GxtbCalculatorState {
    pub(crate) fn new(
        components: Arc<GxtbPreparedPreScfComponents>,
        structure: Structure,
        h0: &CoreHamiltonian,
    ) -> Self {
        Self {
            components,
            structure,
            h0_digest: h0.provenance_digest(),
        }
    }

    pub(crate) fn derivative_capability(&self) -> GxtbDerivativeCapability {
        self.components.derivative_capability
    }

    pub(crate) fn prepared_for_structure(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
    ) -> Result<Option<Arc<GxtbPreparedPreScfComponents>>> {
        if &self.structure != structure {
            return Ok(None);
        }

        if basis != &self.components.acp_basis {
            return Err(Error::InvalidInput(
                "g-xTB calculator basis changed after pre-SCF preparation; rebuild the calculator instead of reusing stale integrals"
                    .to_string(),
            ));
        }
        if self.h0_digest != h0.provenance_digest() {
            return Err(Error::InvalidInput(
                "g-xTB Hamiltonian parameters changed after pre-SCF preparation; rebuild the calculator instead of reusing stale H0 state"
                    .to_string(),
            ));
        }

        Ok(Some(Arc::clone(&self.components)))
    }
}
