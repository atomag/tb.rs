//! Constant electric field utilities.

use crate::container::InteractionType;
use crate::context::Context;
use crate::error::Error;
use crate::error::Result;
use crate::scf::info::{PotentialInfo, Resolution};
use crate::scf::potential::ScfPotentialScratch;
use crate::electronic::ElectronicState;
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
    /// Create a new electric field from its Cartesian vector in atomic units.
    pub fn from_vector(vector_au: [Real; 3]) -> Self {
        Self {
            direction: vector_au,
            strength: vector_norm(vector_au),
            origin: None,
        }
    }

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

    /// Cartesian field vector in atomic units.
    pub fn vector(&self) -> [Real; 3] {
        normalized_scaled(self.direction, self.strength)
    }

    /// Return dependency on density channels.
    pub fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved().with_dipole(Resolution::AtomResolved)
    }

    /// Add electric-field potential channels to SCC potential scratch.
    pub fn apply_potential(
        &self,
        structure: &Structure,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        if potential.nspin == 0
            || potential.vat.nrows() < structure.natoms
            || potential.vdp.shape()[0] < 3
            || potential.vdp.shape()[1] < structure.natoms
            || potential.vdp.shape()[2] == 0
        {
            return Err(Error::InvalidInput(
                "electric field potential shape does not match structure".to_string(),
            ));
        }

        let field = self.vector();
        for (iat, pos) in structure.positions.iter().enumerate() {
            let projection = field[0] * pos.x + field[1] * pos.y + field[2] * pos.z;
            potential.vat[[iat, 0]] -= projection;
            for ic in 0..3 {
                potential.vdp[[ic, iat, 0]] -= field[ic];
            }
        }
        Ok(())
    }

    /// Electric-field interaction energy, `-E dot molecular_dipole`.
    pub fn energy(&self, structure: &Structure, wfn: &ElectronicState) -> Result<Real> {
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("electric field energy requires atomic charges".to_string())
        })?;
        let dpat = wfn.dpat.first().ok_or_else(|| {
            Error::InvalidInput("electric field energy requires atomic dipoles".to_string())
        })?;
        if qat.len() < structure.natoms || dpat.nrows() < 3 || dpat.ncols() < structure.natoms {
            return Err(Error::InvalidInput(
                "electric field energy shape does not match structure".to_string(),
            ));
        }

        let field = self.vector();
        let mut energy = 0.0;
        for (iat, pos) in structure.positions.iter().enumerate() {
            let projection = field[0] * pos.x + field[1] * pos.y + field[2] * pos.z;
            energy -= projection * qat[iat];
            for ic in 0..3 {
                energy -= field[ic] * dpat[[ic, iat]];
            }
        }
        Ok(energy)
    }

    /// Add electric-field gradient and stress contributions.
    pub fn add_gradient(
        &self,
        structure: &Structure,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        if gradient.dim() != (structure.natoms, 3) || sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(
                "electric field gradient shape does not match structure".to_string(),
            ));
        }

        let field = self.vector();
        for iat in 0..structure.natoms {
            for ic in 0..3 {
                gradient[[iat, ic]] -= field[ic];
            }
        }

        for i in 0..3 {
            for j in 0..3 {
                let mut value = 0.0;
                for pos in &structure.positions {
                    let coords = [pos.x, pos.y, pos.z];
                    value += field[i] * coords[j] + field[j] * coords[i];
                }
                sigma[[i, j]] -= 0.5 * value;
            }
        }
        Ok(())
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

        let efield = self.vector();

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

impl InteractionType for ElectricField {
    fn label(&self) -> &'static str {
        "electric field"
    }

    fn variable_info(&self) -> PotentialInfo {
        ElectricField::variable_info(self)
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut crate::container::ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        self.energy(structure, wavefunction)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut crate::container::ContainerCache,
        _wavefunction: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        self.apply_potential(structure, potential)
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut crate::container::ContainerCache,
        _wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        self.add_gradient(structure, gradient, sigma)
    }
}

fn vector_norm(vector: [Real; 3]) -> Real {
    (vector[0].powi(2) + vector[1].powi(2) + vector[2].powi(2)).sqrt()
}

fn normalized_scaled(direction: [Real; 3], strength: Real) -> [Real; 3] {
    let norm = vector_norm(direction);
    if norm > 0.0 {
        [
            direction[0] / norm * strength,
            direction[1] / norm * strength,
            direction[2] / norm * strength,
        ]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::info::Resolution;
    use crate::scf::potential::ScfPotentialScratch;
    use crate::electronic::ElectronicState;
    use mctc::io::Element;
    use ndarray::Array1;

    fn h2_structure() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn electric_field_reports_charge_and_dipole_channels() {
        let field = ElectricField::from_vector([0.1, -0.2, 0.3]);
        let info = field.variable_info();

        assert_eq!(info.charge, Resolution::AtomResolved);
        assert_eq!(info.dipole, Resolution::AtomResolved);
        assert_eq!(info.quadrupole, Resolution::NotUsed);
    }

    #[test]
    fn electric_field_potential_and_energy_match_fortran_signs() {
        let structure = h2_structure();
        let field = ElectricField::from_vector([0.5, 0.0, 0.0]);
        let mut wfn = ElectronicState::default();
        wfn.qat = vec![Array1::from(vec![0.25, -0.25])];
        wfn.dpat =
            vec![Array2::from_shape_vec((3, 2), vec![0.1, 0.2, 0.0, 0.0, 0.0, 0.0]).unwrap()];

        let mut potential = ScfPotentialScratch {
            nspin: 1,
            nat: 2,
            nsh: 0,
            nao: 0,
            vat: Array2::zeros((2, 1)),
            vsh: Array2::zeros((0, 1)),
            vdp: ndarray::Array3::zeros((3, 2, 1)),
            vqp: ndarray::Array3::zeros((6, 2, 1)),
        };
        field.apply_potential(&structure, &mut potential).unwrap();
        let energy = field.energy(&structure, &wfn).unwrap();

        assert_eq!(potential.vat[[0, 0]], 0.0);
        assert_eq!(potential.vat[[1, 0]], -1.0);
        assert_eq!(potential.vdp[[0, 0, 0]], -0.5);
        assert_eq!(potential.vdp[[0, 1, 0]], -0.5);
        assert!((energy - 0.1).abs() < 1.0e-15);
    }
}
