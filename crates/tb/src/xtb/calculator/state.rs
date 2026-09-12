//! Theory-owned calculator state kept outside common calculator settings.

use crate::basis::BasisSet;
use crate::classical::halogen::HalogenCorrection;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::error::{Error, Result};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::xtb::gxtb::{GxtbDerivativeCapability, GxtbPreparedPreScfComponents};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::theory::XtbTheory;
use mctc::io::{PeriodicBoundary, Structure};
use std::sync::Arc;

/// GFN2-only calculator components.
///
/// g-xTB has its own shell-charge, repulsion, and anisotropic interaction
/// models. Keeping these components in the GFN2 variant removes the inactive
/// g-xTB sentinels previously stored in every calculator.
pub(crate) struct Gfn2CalculatorState {
    pub(crate) coulomb: EffectiveCoulomb,
    pub(crate) repulsion: EffectiveRepulsion,
    pub(crate) halogen: Option<HalogenCorrection>,
}

impl Gfn2CalculatorState {
    pub(crate) fn new(structure: &Structure) -> Result<Self> {
        let mut coulomb = EffectiveCoulomb::from_gfn2(structure);
        if structure.periodic != PeriodicBoundary::None {
            coulomb.enable_periodic(structure, 1.0e-6)?;
        }
        Ok(Self {
            coulomb,
            repulsion: EffectiveRepulsion::from_gfn2(structure),
            halogen: Some(HalogenCorrection::new(
                structure,
                1.0,
                1.0,
                vec![0.0; structure.natoms],
                None,
                None,
            )),
        })
    }
}

/// Geometry-owned g-xTB preparation cached by the calculator.
///
/// The prepared graph, the geometry that produced it, and the exact H0
/// provenance form one invariant. Keeping them in one value prevents the
/// partially initialized combinations that were possible with unrelated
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

/// Closed theory-owned calculator state.
pub(crate) enum XtbCalculatorTheoryState {
    Gfn2(Gfn2CalculatorState),
    Gxtb(GxtbCalculatorState),
}

impl XtbCalculatorTheoryState {
    pub(crate) const fn theory(&self) -> XtbTheory {
        match self {
            Self::Gfn2(_) => XtbTheory::Gfn2,
            Self::Gxtb(_) => XtbTheory::Gxtb,
        }
    }

    pub(crate) fn gfn2(&self) -> Option<&Gfn2CalculatorState> {
        match self {
            Self::Gfn2(state) => Some(state),
            Self::Gxtb(_) => None,
        }
    }

    pub(crate) fn gxtb(&self) -> Option<&GxtbCalculatorState> {
        match self {
            Self::Gfn2(_) => None,
            Self::Gxtb(state) => Some(state),
        }
    }
}
