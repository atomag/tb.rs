//! Structure wrappers used by the API layer.

use crate::error::{Error, Result};
use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

/// API-owned structure handle.
#[derive(Debug, Clone)]
pub struct VpStructure {
    pub inner: Structure,
}

impl VpStructure {
    /// Access the underlying structure by reference.
    pub fn as_structure(&self) -> &Structure {
        &self.inner
    }

    /// Access the underlying structure by mutable reference.
    pub fn as_structure_mut(&mut self) -> &mut Structure {
        &mut self.inner
    }
}

fn into_positions(coords: Vec<[Real; 3]>) -> Vec<Point3<Real>> {
    coords
        .into_iter()
        .map(|coord| Point3::new(coord[0], coord[1], coord[2]))
        .collect()
}

/// Allocate a new structure from element symbols and coordinates.
pub fn new_structure_api(
    elements: Vec<Element>,
    coordinates: Vec<[Real; 3]>,
) -> Result<VpStructure> {
    let positions = into_positions(coordinates);
    let inner = Structure::new(elements, positions)?;
    Ok(VpStructure { inner })
}

/// Replace all Cartesian coordinates.
pub fn update_structure_geometry_api(
    structure: &mut VpStructure,
    coordinates: Vec<[Real; 3]>,
) -> Result<()> {
    if structure.inner.natoms != coordinates.len() {
        return Err(Error::InvalidInput(format!(
            "Coordinate count {} does not match natoms {}",
            coordinates.len(),
            structure.inner.natoms
        )));
    }
    structure.inner.positions = into_positions(coordinates);
    Ok(())
}

/// Set total charge.
pub fn update_structure_charge_api(structure: &mut VpStructure, charge: Real) {
    structure.inner.total_charge = charge;
}

/// Set unrestricted Hartree-Fock electron count proxy.
pub fn update_structure_uhf_api(structure: &mut VpStructure, unpaired: usize) {
    structure.inner.num_unpaired = unpaired;
}

/// Verify a structure has a consistent internal state.
pub fn verify_structure(structure: &VpStructure) -> Result<()> {
    if structure.inner.natoms != structure.inner.positions.len() {
        return Err(Error::InvalidInput(
            "Number of atoms and position entries differ".to_string(),
        ));
    }
    if structure.inner.natoms == 0 {
        return Err(Error::InvalidInput("Structure has no atoms".to_string()));
    }
    Ok(())
}
