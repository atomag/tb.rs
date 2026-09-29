//! Geometry-derived atomic environment and coordination channels.

use mctc::io::Structure;

pub use super::model::{
    gxtb_d4s_rev_coordination_numbers, gxtb_internal_coordination_numbers,
    gxtb_internal_coordination_numbers_with_derivatives, AtomicEnvironment, AtomicEnvironmentInput,
    ChargeEquilibrationInput, CoordinationChannels, CoordinationDerivatives, CoordinationView,
};

/// Physical input for preparing g-xTB from a molecular or periodic structure.
///
/// [`Structure`] owns Cartesian geometry, lattice and periodic flags, total
/// charge, and the number of unpaired electrons. The wrapper makes that complete
/// physical request explicit without duplicating or permitting inconsistent
/// charge/spin/lattice fields.
#[derive(Debug, Clone, Copy)]
pub struct GeometryInput<'a> {
    pub structure: &'a Structure,
}

impl<'a> GeometryInput<'a> {
    #[inline]
    pub const fn new(structure: &'a Structure) -> Self {
        Self { structure }
    }
}

impl<'a> From<&'a Structure> for GeometryInput<'a> {
    #[inline]
    fn from(structure: &'a Structure) -> Self {
        Self::new(structure)
    }
}

pub use super::model::AtomMap;
