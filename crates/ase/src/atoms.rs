use crate::calculator::Calculator;
use crate::constraints::Constraint;
use crate::{Error, Result};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::Array2;
use std::sync::Arc;

/// ASE-style atoms object backed by `mctc::Structure`.
#[derive(Debug, Clone)]
pub struct Atoms {
    structure: Structure,
    velocities: Vec<Vector3<Real>>,
    constraints: Vec<Arc<dyn Constraint>>,
}

impl Atoms {
    pub fn from_structure(structure: Structure) -> Self {
        let velocities = vec![Vector3::zeros(); structure.natoms];
        Self {
            structure,
            velocities,
            constraints: Vec::new(),
        }
    }

    pub fn from_symbols_positions_bohr(symbols: &[&str], positions: &[[Real; 3]]) -> Result<Self> {
        if symbols.len() != positions.len() {
            return Err(Error::InvalidInput(format!(
                "symbols/positions length mismatch: {} symbols, {} positions",
                symbols.len(),
                positions.len()
            )));
        }

        let elements = symbols
            .iter()
            .map(|symbol| Element::from_symbol(symbol))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let positions = positions
            .iter()
            .map(|xyz| Point3::new(xyz[0], xyz[1], xyz[2]))
            .collect();

        Ok(Self::from_structure(Structure::new(elements, positions)?))
    }

    pub fn len(&self) -> usize {
        self.structure.natoms
    }

    pub fn is_empty(&self) -> bool {
        self.structure.natoms == 0
    }

    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    pub fn structure_mut(&mut self) -> &mut Structure {
        &mut self.structure
    }

    pub fn into_structure(self) -> Structure {
        self.structure
    }

    pub fn symbols(&self) -> Vec<&'static str> {
        self.structure
            .elements
            .iter()
            .map(|element| element.symbol())
            .collect()
    }

    pub fn numbers(&self) -> Vec<u8> {
        self.structure
            .elements
            .iter()
            .map(|element| element.atomic_number())
            .collect()
    }

    pub fn positions(&self) -> &Vec<Point3<Real>> {
        &self.structure.positions
    }

    pub fn positions_mut(&mut self) -> &mut Vec<Point3<Real>> {
        &mut self.structure.positions
    }

    pub(crate) fn set_positions_points_bohr(&mut self, positions: Vec<Point3<Real>>) -> Result<()> {
        if positions.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "position length mismatch: got {}, expected {}",
                positions.len(),
                self.len()
            )));
        }
        let old = self.structure.positions.clone();
        let mut positions = positions;
        self.adjust_positions(&old, &mut positions);
        self.structure.positions = positions;
        Ok(())
    }

    pub fn set_positions_bohr(&mut self, positions: &[[Real; 3]]) -> Result<()> {
        if positions.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "position length mismatch: got {}, expected {}",
                positions.len(),
                self.len()
            )));
        }
        let old = self.structure.positions.clone();
        let mut new_positions = positions
            .iter()
            .map(|xyz| Point3::new(xyz[0], xyz[1], xyz[2]))
            .collect::<Vec<_>>();
        self.adjust_positions(&old, &mut new_positions);
        self.structure.positions = new_positions;
        Ok(())
    }

    pub fn velocities(&self) -> &Vec<Vector3<Real>> {
        &self.velocities
    }

    pub fn velocities_mut(&mut self) -> &mut Vec<Vector3<Real>> {
        &mut self.velocities
    }

    pub fn set_velocities_bohr_per_au(&mut self, velocities: &[[Real; 3]]) -> Result<()> {
        if velocities.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "velocity length mismatch: got {}, expected {}",
                velocities.len(),
                self.len()
            )));
        }
        self.velocities = velocities
            .iter()
            .map(|xyz| Vector3::new(xyz[0], xyz[1], xyz[2]))
            .collect();
        self.zero_fixed_velocities();
        Ok(())
    }

    pub fn set_velocity_vectors_bohr_per_au(&mut self, velocities: &[Vector3<Real>]) -> Result<()> {
        if velocities.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "velocity length mismatch: got {}, expected {}",
                velocities.len(),
                self.len()
            )));
        }
        self.velocities = velocities.to_vec();
        self.zero_fixed_velocities();
        Ok(())
    }

    pub fn momenta(&self) -> Vec<Vector3<Real>> {
        let masses = self.masses_me();
        self.velocities
            .iter()
            .zip(masses.iter())
            .map(|(velocity, mass)| velocity * *mass)
            .collect()
    }

    pub fn set_momenta(&mut self, momenta: &[Vector3<Real>]) -> Result<()> {
        if momenta.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "momenta length mismatch: got {}, expected {}",
                momenta.len(),
                self.len()
            )));
        }
        let masses = self.masses_me();
        self.velocities = momenta
            .iter()
            .zip(masses.iter())
            .map(|(momentum, mass)| momentum / *mass)
            .collect();
        self.zero_fixed_velocities();
        Ok(())
    }

    pub fn set_constraint<C>(&mut self, constraint: C) -> Result<()>
    where
        C: Constraint + 'static,
    {
        constraint.validate(self.len())?;
        self.constraints = vec![Arc::new(constraint)];
        Ok(())
    }

    pub fn append_constraint<C>(&mut self, constraint: C) -> Result<()>
    where
        C: Constraint + 'static,
    {
        constraint.validate(self.len())?;
        self.constraints.push(Arc::new(constraint));
        Ok(())
    }

    pub fn clear_constraints(&mut self) {
        self.constraints.clear();
    }

    pub fn constraints(&self) -> &[Arc<dyn Constraint>] {
        &self.constraints
    }

    pub(crate) fn fixed_atom_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.len()];
        for constraint in &self.constraints {
            constraint.fixed_atoms(&mut mask);
        }
        mask
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for constraint in &self.constraints {
            constraint.adjust_positions(old, new);
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        for constraint in &self.constraints {
            constraint.adjust_forces(forces);
        }
    }

    pub fn cell(&self) -> Option<&Matrix3<Real>> {
        self.structure
            .lattice
            .as_ref()
            .map(|lattice| &lattice.vectors)
    }

    pub fn set_cell(&mut self, cell: Matrix3<Real>, pbc: PeriodicBoundary) {
        self.structure.lattice = Some(Lattice::new(cell));
        self.structure.periodic = pbc;
    }

    pub fn set_cell_scaled(
        &mut self,
        cell: Matrix3<Real>,
        pbc: PeriodicBoundary,
        scale_atoms: bool,
    ) -> Result<()> {
        if scale_atoms {
            let old_cell = self.cell().copied().ok_or_else(|| {
                Error::InvalidInput("cannot scale atoms without a cell".to_string())
            })?;
            let inverse = old_cell.try_inverse().ok_or_else(|| {
                Error::InvalidInput("cannot scale atoms from a singular cell".to_string())
            })?;
            let new_positions = self
                .structure
                .positions
                .iter()
                .map(|position| {
                    let reduced = inverse * position.coords;
                    Point3::from(cell * reduced)
                })
                .collect::<Vec<_>>();
            self.set_positions_points_bohr(new_positions)?;
        }
        self.set_cell(cell, pbc);
        Ok(())
    }

    pub fn clear_cell(&mut self) {
        self.structure.lattice = None;
        self.structure.periodic = PeriodicBoundary::None;
    }

    pub fn pbc(&self) -> PeriodicBoundary {
        self.structure.periodic
    }

    pub fn with_charge(mut self, charge: Real) -> Self {
        self.structure.total_charge = charge;
        self
    }

    pub fn set_charge(&mut self, charge: Real) {
        self.structure.total_charge = charge;
    }

    pub fn charge(&self) -> Real {
        self.structure.total_charge
    }

    pub fn with_unpaired(mut self, unpaired: usize) -> Self {
        self.structure.num_unpaired = unpaired;
        self
    }

    pub fn set_unpaired(&mut self, unpaired: usize) {
        self.structure.num_unpaired = unpaired;
    }

    pub fn unpaired(&self) -> usize {
        self.structure.num_unpaired
    }

    pub fn masses(&self) -> Vec<Real> {
        self.structure
            .elements
            .iter()
            .map(|element| element.mass())
            .collect()
    }

    pub fn masses_me(&self) -> Vec<Real> {
        const AMU_TO_ME: Real = 1822.888_486_192;
        self.masses()
            .into_iter()
            .map(|mass| mass * AMU_TO_ME)
            .collect()
    }

    pub fn degrees_of_freedom(&self) -> usize {
        let dof = 3 * self.len();
        let removed = self
            .constraints
            .iter()
            .map(|constraint| constraint.removed_degrees_of_freedom(self.len()))
            .sum::<usize>();
        dof.saturating_sub(removed)
    }

    pub fn kinetic_energy(&self) -> Real {
        let masses = self.masses_me();
        self.velocities
            .iter()
            .zip(masses.iter())
            .map(|(velocity, mass)| 0.5 * mass * velocity.norm_squared())
            .sum()
    }

    pub fn temperature_k(&self) -> Real {
        const KB_HARTREE_PER_K: Real = 3.166_811_563_455_607e-6;
        let dof = self.degrees_of_freedom();
        if dof == 0 {
            0.0
        } else {
            2.0 * self.kinetic_energy() / (dof as Real * KB_HARTREE_PER_K)
        }
    }

    pub(crate) fn zero_fixed_velocities(&mut self) {
        for constraint in &self.constraints {
            constraint.adjust_velocities(&mut self.velocities);
        }
    }

    pub(crate) fn center_of_mass_velocity(&self) -> Vector3<Real> {
        let masses = self.masses_me();
        let total_mass = masses.iter().sum::<Real>();
        if total_mass == 0.0 {
            return Vector3::zeros();
        }
        self.velocities
            .iter()
            .zip(masses.iter())
            .map(|(velocity, mass)| velocity * *mass)
            .sum::<Vector3<Real>>()
            / total_mass
    }

    pub(crate) fn remove_center_of_mass_velocity(&mut self) {
        let com_velocity = self.center_of_mass_velocity();
        for velocity in &mut self.velocities {
            *velocity -= com_velocity;
        }
        self.zero_fixed_velocities();
    }

    pub fn get_potential_energy<C: Calculator + ?Sized>(&self, calc: &mut C) -> Result<Real> {
        calc.get_potential_energy(self)
    }

    pub fn get_forces<C: Calculator + ?Sized>(&self, calc: &mut C) -> Result<Array2<Real>> {
        let mut forces = calc.get_forces(self)?;
        self.adjust_forces(&mut forces);
        Ok(forces)
    }

    pub fn get_stress<C: Calculator + ?Sized>(&self, calc: &mut C) -> Result<Array2<Real>> {
        calc.get_stress(self)
    }
}
