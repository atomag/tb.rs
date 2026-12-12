// SPDX-License-Identifier: LGPL-3.0-or-later
#![allow(clippy::excessive_precision)]
#![cfg_attr(feature = "webgpu", recursion_limit = "256")]
//! Unified London dispersion library: DFT-D3, DFT-D4, D4S, revD4, and EEQ2019
//! on CPU and WebGPU, with a single authoritative XC functional parameter registry.

pub mod d3;
pub mod d4;
pub mod params;
#[cfg(feature = "webgpu")]
pub mod webgpu;

pub use d4::charges as eeq;
pub use d4::shaders;
pub use mctc::env::Real;
pub use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
pub use nalgebra::{Point3, Vector3};

/// Complete the basis for fractional coordinates. Only the active columns
/// translate atoms. The extra unit normals carry no physical volume.
pub fn dispersion_cell(structure: &Structure) -> mctc::env::Result<nalgebra::Matrix3<f64>> {
    let invalid =
        || mctc::env::Error::InvalidInput("missing or dependent periodic lattice vectors".into());
    let mut cell = structure.lattice.as_ref().ok_or_else(invalid)?.vectors;
    if matches!(
        structure.periodic,
        PeriodicBoundary::Chain | PeriodicBoundary::Slab
    ) {
        let a = cell
            .column(0)
            .try_normalize(f64::EPSILON)
            .ok_or_else(invalid)?;
        if structure.periodic == PeriodicBoundary::Chain {
            let axis = a.iamin();
            let b = a.cross(&Vector3::ith(axis, 1.)).normalize();
            cell.set_column(1, &b);
        }
        let normal = a
            .cross(&cell.column(1))
            .try_normalize(f64::EPSILON)
            .ok_or_else(invalid)?;
        cell.set_column(2, &normal);
    }
    if !cell.iter().all(|v| v.is_finite()) {
        return Err(invalid());
    }
    Ok(cell)
}

fn canonical_structure(structure: &Structure) -> mctc::env::Result<Structure> {
    if matches!(
        structure.periodic,
        PeriodicBoundary::Chain | PeriodicBoundary::Slab
    ) {
        let mut s = structure.clone();
        s.lattice = Some(Lattice::new(dispersion_cell(structure)?));
        s.central_cell_canonicalized()
    } else {
        structure.central_cell_canonicalized()
    }
}
