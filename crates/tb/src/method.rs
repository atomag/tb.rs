//! Maintained electronic-structure method identities and constructors.
//!
//! Calculation lifecycle types live in [`crate::calculation`]. This module owns
//! method selection so callers do not depend on the `xtb` implementation tree.

#![deny(missing_docs)]

pub use crate::xtb::calculator::{XtbCalculator, XtbMethod};
