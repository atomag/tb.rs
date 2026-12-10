// SPDX-License-Identifier: LGPL-3.0-or-later
// Reference parameter tables are transcribed verbatim from the Fortran
// sources and published parametrisations; their digits must not be shortened.
#![allow(clippy::excessive_precision)]
#![deny(missing_docs)]
//! DFT-D4, D4S, and revD4 dispersion correction library.
//!
//! The crate provides reference models, EEQ charges, coordination numbers,
//! damping functions, and high-level molecular dispersion energy evaluation.
//!
//! # Example
//!
//! ```
//! use dftd4::{
//!     compute_dispersion_energy, D4Model, D4QMod, Element, Point3,
//!     RationalDampingParameters, RealspaceCutoff, Structure,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let structure = Structure::new(
//!     vec![Element::Hydrogen, Element::Hydrogen],
//!     vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
//! )?;
//! let model = D4Model::new(&structure, D4QMod::Eeq);
//! let energy = compute_dispersion_energy(
//!     &structure,
//!     &model,
//!     &RationalDampingParameters::GFN2_XTB,
//!     &RealspaceCutoff::default(),
//! );
//! assert!(energy.total.is_finite());
//! # Ok(())
//! # }
//! ```

pub mod charges;
mod cubic;
pub mod damping;
mod data;
pub mod dispersion;
pub mod hessian;
#[allow(clippy::too_many_arguments)]
pub mod model;
#[allow(clippy::too_many_arguments)]
pub mod ncoord;
mod param;
mod reference_data;
pub mod shaders;
#[cfg(feature = "webgpu")]
pub mod webgpu;

pub use damping::RationalDampingParameters;
pub use dispersion::{
    compute_dispersion_energy, compute_dispersion_energy_with_charges, DispersionEnergy,
    Properties, RealspaceCutoff,
};
pub use hessian::{
    compute_d4_force_matrix_at_q, compute_d4_hessian, compute_d4_hessian_block,
    compute_d4_hessian_vector, D4AnalyticalHessian,
};
pub use mctc::env::Real;
pub use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
pub use model::{
    dzeta, dzeta_tanh, precompute_reference_c6, reference, trapzd, weight_cn, zeta, zeta_tanh,
    D4Model, D4QMod, D4SModel, DispersionModel, Model, RevD4Model,
};
pub use nalgebra::{Point3, Vector3};
pub use ncoord::{get_coordination_number, get_coordination_number_d4};
