//! Constant electric field utilities.

use crate::error::Error;
use crate::error::Result;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::Point3;
use ndarray::Array2;

/// Simple constant electric field representation.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectricField {
    /// Direction vector, not required to be normalized.
    direction: [Real; 3],
    /// Strength in atomic units.
    strength: Real,
    /// Optional field origin.
    origin: Option<[Real; 3]>,
}

impl ElectricField {
    /// Create a new electric field from direction and strength.
    pub fn new(direction: [Real; 3], strength: Real) -> Self {
        Self {
            direction,
            strength,
            origin: None,
        }
    }

    /// Create a new field with an origin offset.
    pub fn with_origin(direction: [Real; 3], strength: Real, origin: [Real; 3]) -> Self {
        Self {
            direction,
            strength,
            origin: Some(origin),
        }
    }

    /// Evaluate total electrostatic energy and atomic forces for the field.
    pub fn evaluate(
        &self,
        structure: &Structure,
        charges: &[Real],
    ) -> Result<(Real, Array2<Real>)> {
        if structure.natoms != charges.len() {
            return Err(Error::InvalidInput(
                "charge count does not match number of atoms".to_string(),
            ));
        }
        if structure.periodic != PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "external field evaluation does not support periodic systems".to_string(),
            ));
        }

        let norm =
            (self.direction[0].powi(2) + self.direction[1].powi(2) + self.direction[2].powi(2))
                .sqrt();
        let efield = if norm > 0.0 {
            [
                self.direction[0] / norm * self.strength,
                self.direction[1] / norm * self.strength,
                self.direction[2] / norm * self.strength,
            ]
        } else {
            [0.0, 0.0, 0.0]
        };

        let origin = self.origin.unwrap_or([0.0, 0.0, 0.0]);
        let origin = Point3::new(origin[0], origin[1], origin[2]);
        let mut force = Array2::<Real>::zeros((structure.natoms, 3));
        let mut energy = 0.0;

        for (iat, (pos, charge)) in structure.positions.iter().zip(charges.iter()).enumerate() {
            let displacement = *pos - origin;
            let projection = displacement.x * efield[0]
                + displacement.y * efield[1]
                + displacement.z * efield[2];
            energy -= charge * projection;
            force[[iat, 0]] = charge * efield[0];
            force[[iat, 1]] = charge * efield[1];
            force[[iat, 2]] = charge * efield[2];
        }
        Ok((energy, force))
    }

    /// Field strength accessor.
    pub fn strength(&self) -> Real {
        self.strength
    }

    /// Field direction accessor.
    pub fn direction(&self) -> [Real; 3] {
        self.direction
    }
}
