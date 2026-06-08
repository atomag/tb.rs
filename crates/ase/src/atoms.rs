use crate::calculator::Calculator;
use crate::constraints::Constraint;
use crate::{Error, Result};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, SymmetricEigen, Vector3};
use ndarray::Array2;
use std::sync::Arc;
use tblite::properties::{
    AtomicPolarizabilities, AtomicPolarizabilityMethod, ExcitationRequest, ExcitationSpectrum,
    MolecularPolarizability, PolarizabilityRequest, TransitionResponse, TransitionResponseRequest,
};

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

    pub fn extend(&mut self, other: &Atoms) {
        self.structure
            .elements
            .extend(other.structure.elements.iter().copied());
        self.structure
            .positions
            .extend(other.structure.positions.iter().copied());
        self.structure.natoms = self.structure.elements.len();
        self.velocities.extend(other.velocities.iter().copied());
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
        let mut positions = positions;
        if !self.constraints.is_empty() {
            let old = self.structure.positions.clone();
            self.adjust_positions(&old, &mut positions);
        }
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
        let mut new_positions = positions
            .iter()
            .map(|xyz| Point3::new(xyz[0], xyz[1], xyz[2]))
            .collect::<Vec<_>>();
        if !self.constraints.is_empty() {
            let old = self.structure.positions.clone();
            self.adjust_positions(&old, &mut new_positions);
        }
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
        self.momenta_with_masses(&masses)
    }

    pub(crate) fn momenta_with_masses(&self, masses: &[Real]) -> Vec<Vector3<Real>> {
        self.velocities
            .iter()
            .zip(masses.iter())
            .map(|(velocity, mass)| velocity * *mass)
            .collect()
    }

    pub fn set_momenta(&mut self, momenta: &[Vector3<Real>]) -> Result<()> {
        let masses = self.masses_me();
        self.set_momenta_with_masses(momenta, &masses)
    }

    pub(crate) fn set_momenta_with_masses(
        &mut self,
        momenta: &[Vector3<Real>],
        masses: &[Real],
    ) -> Result<()> {
        if momenta.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "momenta length mismatch: got {}, expected {}",
                momenta.len(),
                self.len()
            )));
        }
        if masses.len() != self.len() {
            return Err(Error::InvalidInput(format!(
                "mass length mismatch: got {}, expected {}",
                masses.len(),
                self.len()
            )));
        }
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
        let cell = self.cell();
        for constraint in &self.constraints {
            constraint.adjust_positions_with_cell(old, new, cell);
        }
    }

    pub(crate) fn adjust_forces(&self, forces: &mut Array2<Real>) {
        let cell = self.cell();
        for constraint in &self.constraints {
            constraint.adjust_forces_with_cell(&self.structure.positions, forces, cell);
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

    pub fn center_of_mass_bohr(&self) -> Point3<Real> {
        let masses = self.masses();
        let total_mass = masses.iter().sum::<Real>();
        if total_mass == 0.0 {
            return Point3::origin();
        }
        let center = self
            .structure
            .positions
            .iter()
            .zip(masses.iter())
            .map(|(position, mass)| position.coords * *mass)
            .sum::<Vector3<Real>>()
            / total_mass;
        Point3::from(center)
    }

    pub fn moments_of_inertia_amu_bohr2(&self) -> [Real; 3] {
        let center = self.center_of_mass_bohr();
        let masses = self.masses();
        let mut tensor = Matrix3::<Real>::zeros();
        for (position, mass) in self.structure.positions.iter().zip(masses.iter()) {
            let r = position - center;
            tensor[(0, 0)] += mass * (r.y * r.y + r.z * r.z);
            tensor[(1, 1)] += mass * (r.x * r.x + r.z * r.z);
            tensor[(2, 2)] += mass * (r.x * r.x + r.y * r.y);
            tensor[(0, 1)] -= mass * r.x * r.y;
            tensor[(0, 2)] -= mass * r.x * r.z;
            tensor[(1, 2)] -= mass * r.y * r.z;
        }
        tensor[(1, 0)] = tensor[(0, 1)];
        tensor[(2, 0)] = tensor[(0, 2)];
        tensor[(2, 1)] = tensor[(1, 2)];

        let eig = SymmetricEigen::new(tensor);
        let mut values = [eig.eigenvalues[0], eig.eigenvalues[1], eig.eigenvalues[2]];
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        values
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
        let cell = self.cell().copied();
        for constraint in &self.constraints {
            constraint.adjust_velocities_with_cell(&mut self.velocities, cell.as_ref());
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
        let mut energy = calc.get_potential_energy(self)?;
        for constraint in &self.constraints {
            energy += constraint.adjust_potential_energy(&self.structure.positions);
        }
        Ok(energy)
    }

    pub fn get_forces<C: Calculator + ?Sized>(&self, calc: &mut C) -> Result<Array2<Real>> {
        let mut forces = calc.get_forces(self)?;
        self.adjust_forces(&mut forces);
        Ok(forces)
    }

    pub fn get_stress<C: Calculator + ?Sized>(&self, calc: &mut C) -> Result<Array2<Real>> {
        calc.get_stress(self)
    }

    pub fn get_atomic_polarizabilities<C: Calculator + ?Sized>(
        &self,
        calc: &mut C,
        method: AtomicPolarizabilityMethod,
    ) -> Result<AtomicPolarizabilities> {
        calc.get_atomic_polarizabilities(self, method)
    }

    pub fn get_molecular_polarizability<C: Calculator + ?Sized>(
        &self,
        calc: &mut C,
        request: PolarizabilityRequest,
    ) -> Result<MolecularPolarizability> {
        calc.get_molecular_polarizability(self, request)
    }

    pub fn get_excitations<C: Calculator + ?Sized>(
        &self,
        calc: &mut C,
        request: ExcitationRequest,
    ) -> Result<ExcitationSpectrum> {
        calc.get_excitations(self, request)
    }

    pub fn get_transition_response<C: Calculator + ?Sized>(
        &self,
        calc: &mut C,
        request: TransitionResponseRequest,
    ) -> Result<TransitionResponse> {
        calc.get_transition_response(self, request)
    }
}
