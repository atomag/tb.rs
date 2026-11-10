//! Integral calculation (overlap, kinetic, nuclear, dipole, quadrupole, etc.)
//!
//! Reference: tblite/src/tblite/integral/*.f90

pub mod cutoff;
pub mod dipole;
pub mod kinetic;
// These source-parity kernels are under concurrent ownership; suppress only
// their outstanding borrow lint without editing the translated files.
#[allow(clippy::needless_borrow)]
pub mod multipole;
#[allow(clippy::needless_borrow)]
pub mod multipole_grad;
pub mod nuclear;
pub mod overlap;
pub mod quadrupole;
pub(crate) mod recurrence;
pub mod trafo;
pub mod r#type;

pub use dipole::{compute_dipole, DipoleIntegrals};
pub use kinetic::compute_kinetic;
pub use multipole::{compute_multipole, MultipoleIntegrals};
pub use nuclear::compute_nuclear;
pub use overlap::{compute_overlap, Basis, OverlapIntegrals};
pub use quadrupole::{compute_quadrupole, QuadrupoleIntegrals};
pub use r#type::IntegralStorage;
