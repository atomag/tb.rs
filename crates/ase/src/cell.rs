use crate::{Atoms, Error, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, Point3, Vector3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellRelaxation {
    strain_mask: [bool; 6],
    cell_factor: Option<Real>,
}

impl CellRelaxation {
    pub fn fixed() -> Self {
        Self {
            strain_mask: [false; 6],
            cell_factor: None,
        }
    }

    pub fn full() -> Self {
        Self {
            strain_mask: [true; 6],
            cell_factor: None,
        }
    }

    pub fn lengths_only() -> Self {
        Self::parameters([true, true, true], [false, false, false])
    }

    pub fn angles_only() -> Self {
        Self::parameters([false, false, false], [true, true, true])
    }

    pub fn axis_lengths(lengths: [bool; 3]) -> Self {
        Self::parameters(lengths, [false, false, false])
    }

    pub fn parameters(lengths: [bool; 3], angles: [bool; 3]) -> Self {
        Self {
            // ASE order: xx, yy, zz, yz(alpha), xz(beta), xy(gamma).
            strain_mask: [
                lengths[0], lengths[1], lengths[2], angles[0], angles[1], angles[2],
            ],
            cell_factor: None,
        }
    }

    pub fn strain_mask(mask: [bool; 6]) -> Self {
        Self {
            strain_mask: mask,
            cell_factor: None,
        }
    }

    pub fn with_cell_factor(mut self, cell_factor: Real) -> Self {
        self.cell_factor = Some(cell_factor);
        self
    }

    pub fn mask(&self) -> [bool; 6] {
        self.strain_mask
    }

    pub fn cell_factor(&self) -> Option<Real> {
        self.cell_factor
    }

    pub fn has_cell_degrees_of_freedom(&self) -> bool {
        self.strain_mask.iter().any(|active| *active)
    }

    pub(crate) fn mask_matrix(&self) -> Matrix3<Real> {
        strain_mask_matrix(self.strain_mask)
    }
}

#[derive(Debug, Clone)]
pub struct UnitCellFilter {
    original_cell: Matrix3<Real>,
    relaxation: CellRelaxation,
    cell_factor: Real,
}

impl UnitCellFilter {
    pub fn new(atoms: &Atoms, relaxation: CellRelaxation) -> Result<Self> {
        let original_cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("UnitCellFilter requires a cell".to_string()))?;
        let cell_factor = relaxation.cell_factor().unwrap_or(atoms.len() as Real);
        if !cell_factor.is_finite() || cell_factor <= 0.0 {
            return Err(Error::InvalidInput(
                "UnitCellFilter cell_factor must be positive".to_string(),
            ));
        }
        Ok(Self {
            original_cell,
            relaxation,
            cell_factor,
        })
    }

    pub fn original_cell(&self) -> &Matrix3<Real> {
        &self.original_cell
    }

    pub fn cell_factor(&self) -> Real {
        self.cell_factor
    }

    pub fn relaxation(&self) -> CellRelaxation {
        self.relaxation
    }

    pub fn positions(&self, atoms: &Atoms) -> Result<Vec<[Real; 3]>> {
        if atoms.len() == 0 {
            return Err(Error::InvalidInput(
                "UnitCellFilter requires at least one atom".to_string(),
            ));
        }
        let current_cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("UnitCellFilter requires a cell".to_string()))?;
        let deformation = deformation_gradient(self.original_cell, current_cell)?;
        let inverse_deformation = deformation.try_inverse().ok_or_else(|| {
            Error::InvalidInput("UnitCellFilter deformation gradient is singular".to_string())
        })?;

        let mut positions = Vec::with_capacity(atoms.len() + 3);
        for position in atoms.positions() {
            let undeformed = inverse_deformation * position.coords;
            positions.push([undeformed[0], undeformed[1], undeformed[2]]);
        }
        for row in 0..3 {
            positions.push([
                self.cell_factor * deformation[(row, 0)],
                self.cell_factor * deformation[(row, 1)],
                self.cell_factor * deformation[(row, 2)],
            ]);
        }
        Ok(positions)
    }

    pub fn set_positions(&self, atoms: &mut Atoms, positions: &[[Real; 3]]) -> Result<()> {
        if positions.len() != atoms.len() + 3 {
            return Err(Error::InvalidInput(format!(
                "UnitCellFilter position row mismatch: got {}, expected {}",
                positions.len(),
                atoms.len() + 3
            )));
        }
        let target_deformation = Matrix3::new(
            positions[atoms.len()][0] / self.cell_factor,
            positions[atoms.len()][1] / self.cell_factor,
            positions[atoms.len()][2] / self.cell_factor,
            positions[atoms.len() + 1][0] / self.cell_factor,
            positions[atoms.len() + 1][1] / self.cell_factor,
            positions[atoms.len() + 1][2] / self.cell_factor,
            positions[atoms.len() + 2][0] / self.cell_factor,
            positions[atoms.len() + 2][1] / self.cell_factor,
            positions[atoms.len() + 2][2] / self.cell_factor,
        );
        let deformation = Matrix3::identity()
            + (target_deformation - Matrix3::identity())
                .component_mul(&self.relaxation.mask_matrix());
        let new_cell = deformation * self.original_cell;
        validate_cell(new_cell)?;

        let trial_positions = positions[..atoms.len()]
            .iter()
            .map(|row| Point3::from(deformation * Vector3::new(row[0], row[1], row[2])))
            .collect::<Vec<_>>();
        let pbc = atoms.pbc();
        let current_cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("UnitCellFilter requires a cell".to_string()))?;
        let current_inverse = current_cell.try_inverse().ok_or_else(|| {
            Error::InvalidInput("UnitCellFilter current cell is singular".to_string())
        })?;
        let scaled_current_positions = atoms
            .positions()
            .iter()
            .map(|position| Point3::from(new_cell * (current_inverse * position.coords)))
            .collect::<Vec<_>>();
        atoms.set_cell(new_cell, pbc);
        *atoms.positions_mut() = scaled_current_positions;
        atoms.set_positions_points_bohr(trial_positions)?;
        Ok(())
    }
}

pub(crate) fn strain_mask_matrix(mask: [bool; 6]) -> Matrix3<Real> {
    let value = |active: bool| if active { 1.0 } else { 0.0 };
    Matrix3::new(
        value(mask[0]),
        value(mask[5]),
        value(mask[4]),
        value(mask[5]),
        value(mask[1]),
        value(mask[3]),
        value(mask[4]),
        value(mask[3]),
        value(mask[2]),
    )
}

pub(crate) fn deformation_gradient(
    original_cell: Matrix3<Real>,
    current_cell: Matrix3<Real>,
) -> Result<Matrix3<Real>> {
    let inverse = original_cell.try_inverse().ok_or_else(|| {
        Error::InvalidInput("UnitCellFilter original cell is singular".to_string())
    })?;
    Ok(current_cell * inverse)
}

fn validate_cell(cell: Matrix3<Real>) -> Result<()> {
    let det = cell.determinant();
    if !det.is_finite() || det.abs() < 1.0e-10 {
        return Err(Error::InvalidInput(
            "UnitCellFilter trial cell is singular".to_string(),
        ));
    }
    for column in 0..3 {
        let norm = cell.column(column).norm();
        if !norm.is_finite() || norm < 1.0e-6 {
            return Err(Error::InvalidInput(format!(
                "UnitCellFilter trial cell column {column} is degenerate"
            )));
        }
    }
    Ok(())
}
