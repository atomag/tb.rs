//! GFN2-xTB method configuration and calculation sessions.
//!
//! Parameter tables, charge binding, and SCF construction are crate-internal.
//! External callers configure [`Gfn2`] and prepare [`Gfn2Calculation`].
//!
//! Internal parameter assembly is intentionally unavailable downstream:
//! ```compile_fail
//! use tb::xtb::gfn2::parameters::Parameters;
//! ```
//! Internal charge builders are intentionally unavailable downstream:
//! ```compile_fail
//! use tb::xtb::gfn2::charge::shell::potential;
//! ```

mod basis;
mod calculation;
pub(crate) mod charge;
mod method;
pub(crate) mod parameters;
pub(crate) mod repulsion;
pub(crate) mod scf;
mod system;

pub use calculation::Gfn2Calculation;
pub use method::{Gfn2, Gfn2Dispersion};
#[cfg(any(test, feature = "fixtures"))]
pub(crate) use system::Gfn2System;

#[cfg(test)]
mod tests;
