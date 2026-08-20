//! Built-in g-xTB parameterization ownership.

use crate::error::Result;
use mctc::io::Structure;

use super::Model;

/// Handle selecting the validated built-in g-xTB parameter tables.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Parameters;

impl Parameters {
    #[inline]
    pub const fn builtin() -> Self {
        Self
    }

    #[inline]
    pub fn model(self, structure: &Structure) -> Result<Model> {
        Model::from_gxtb_tables(structure)
    }
}
