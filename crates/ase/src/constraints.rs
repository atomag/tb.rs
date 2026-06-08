use crate::{Error, Result};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::Array2;
use std::fmt;

pub trait Constraint: fmt::Debug + Send + Sync {
    fn validate(&self, _natoms: usize) -> Result<()> {
        Ok(())
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]);

    fn adjust_forces(&self, forces: &mut Array2<Real>);

    fn adjust_forces_with_positions(&self, _positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        self.adjust_forces(forces);
    }

    fn adjust_velocities(&self, _velocities: &mut [Vector3<Real>]) {}

    fn removed_degrees_of_freedom(&self, _natoms: usize) -> usize {
        0
    }

    fn fixed_atoms(&self, mask: &mut [bool]);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixBondLength {
    a: usize,
    b: usize,
}

impl FixBondLength {
    pub fn new(a: usize, b: usize) -> Self {
        Self { a, b }
    }
}

impl Constraint for FixBondLength {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_pair(self.a, self.b, natoms, "fixed bond")
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        if self.a >= old.len() || self.b >= old.len() || self.a >= new.len() || self.b >= new.len()
        {
            return;
        }
        let target = (old[self.b] - old[self.a]).norm();
        enforce_bond_length(new, self.a, self.b, target);
    }

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_positions(&self, positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        project_bond_force(positions, forces, self.a, self.b);
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        (self.a < natoms && self.b < natoms && self.a != self.b) as usize
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixBondLengths {
    pairs: Vec<(usize, usize)>,
}

impl FixBondLengths {
    pub fn new<I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (usize, usize)>,
    {
        Self {
            pairs: pairs.into_iter().collect(),
        }
    }
}

impl Constraint for FixBondLengths {
    fn validate(&self, natoms: usize) -> Result<()> {
        for &(a, b) in &self.pairs {
            validate_pair(a, b, natoms, "fixed bond")?;
        }
        Ok(())
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &(a, b) in &self.pairs {
            if a < old.len() && b < old.len() && a < new.len() && b < new.len() {
                enforce_bond_length(new, a, b, (old[b] - old[a]).norm());
            }
        }
    }

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_positions(&self, positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        for &(a, b) in &self.pairs {
            project_bond_force(positions, forces, a, b);
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        self.pairs
            .iter()
            .filter(|&&(a, b)| a < natoms && b < natoms && a != b)
            .count()
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq)]
pub struct FixInternals {
    bonds: Vec<(usize, usize, Real)>,
}

impl FixInternals {
    pub fn bonds<I>(bonds: I) -> Self
    where
        I: IntoIterator<Item = (usize, usize, Real)>,
    {
        Self {
            bonds: bonds.into_iter().collect(),
        }
    }
}

impl Constraint for FixInternals {
    fn validate(&self, natoms: usize) -> Result<()> {
        for &(a, b, target) in &self.bonds {
            validate_pair(a, b, natoms, "fixed internal bond")?;
            if target <= 0.0 {
                return Err(Error::InvalidInput(
                    "fixed internal bond length must be positive".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn adjust_positions(&self, _old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &(a, b, target) in &self.bonds {
            enforce_bond_length(new, a, b, target);
        }
    }

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_positions(&self, positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        for &(a, b, _) in &self.bonds {
            project_bond_force(positions, forces, a, b);
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        self.bonds
            .iter()
            .filter(|&&(a, b, _)| a < natoms && b < natoms && a != b)
            .count()
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hookean {
    a: usize,
    b: usize,
    threshold: Real,
    spring: Real,
}

impl Hookean {
    pub fn new(a: usize, b: usize, threshold: Real, spring: Real) -> Self {
        Self {
            a,
            b,
            threshold,
            spring,
        }
    }
}

impl Constraint for Hookean {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_pair(self.a, self.b, natoms, "Hookean pair")?;
        if self.threshold < 0.0 || self.spring < 0.0 {
            return Err(Error::InvalidInput(
                "Hookean threshold and spring must be non-negative".to_string(),
            ));
        }
        Ok(())
    }

    fn adjust_positions(&self, _old: &[Point3<Real>], _new: &mut [Point3<Real>]) {}

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_positions(&self, positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        if self.a >= positions.len()
            || self.b >= positions.len()
            || self.a >= forces.nrows()
            || self.b >= forces.nrows()
        {
            return;
        }
        let vector = positions[self.b] - positions[self.a];
        let distance = vector.norm();
        if distance <= self.threshold || distance <= 0.0 {
            return;
        }
        let force = self.spring * (distance - self.threshold) * vector / distance;
        for component in 0..3 {
            forces[[self.a, component]] += force[component];
            forces[[self.b, component]] -= force[component];
        }
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixCom;

impl FixCom {
    pub fn new() -> Self {
        Self
    }
}

impl Default for FixCom {
    fn default() -> Self {
        Self::new()
    }
}

impl Constraint for FixCom {
    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        if old.is_empty() || new.is_empty() {
            return;
        }
        let old_center = centroid(old);
        let new_center = centroid(new);
        let shift = old_center - new_center;
        for position in new {
            *position += shift;
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        if forces.nrows() == 0 {
            return;
        }
        for component in 0..3 {
            let mean = (0..forces.nrows())
                .map(|row| forces[[row, component]])
                .sum::<Real>()
                / forces.nrows() as Real;
            for row in 0..forces.nrows() {
                forces[[row, component]] -= mean;
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        3.min(3 * natoms)
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixRotation;

impl FixRotation {
    pub fn new() -> Self {
        Self
    }
}

impl Default for FixRotation {
    fn default() -> Self {
        Self::new()
    }
}

impl Constraint for FixRotation {
    fn adjust_positions(&self, _old: &[Point3<Real>], _new: &mut [Point3<Real>]) {}

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_positions(&self, positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        if positions.len() != forces.nrows() || positions.is_empty() {
            return;
        }
        let center = centroid(positions);
        let mut inertia = nalgebra::Matrix3::<Real>::zeros();
        let mut torque = Vector3::<Real>::zeros();
        for (iat, position) in positions.iter().enumerate() {
            let r = position.coords - center;
            let f = Vector3::new(forces[[iat, 0]], forces[[iat, 1]], forces[[iat, 2]]);
            torque += r.cross(&f);
            inertia += nalgebra::Matrix3::identity() * r.norm_squared() - r * r.transpose();
        }
        let Some(inv) = inertia.try_inverse() else {
            return;
        };
        let omega = inv * torque;
        for (iat, position) in positions.iter().enumerate() {
            let correction = omega.cross(&(position.coords - center));
            for component in 0..3 {
                forces[[iat, component]] -= correction[component];
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        if natoms >= 3 {
            3
        } else {
            0
        }
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixAtoms {
    indices: Vec<usize>,
}

impl FixAtoms {
    pub fn indices<I>(indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        let mut indices = indices.into_iter().collect::<Vec<_>>();
        indices.sort_unstable();
        indices.dedup();
        Self { indices }
    }

    pub fn mask(mask: &[bool]) -> Self {
        Self::indices(
            mask.iter()
                .enumerate()
                .filter_map(|(index, fixed)| (*fixed).then_some(index)),
        )
    }

    pub fn indices_slice(&self) -> &[usize] {
        &self.indices
    }

    fn validate_indices(&self, natoms: usize) -> Result<()> {
        if let Some(index) = self.indices.iter().copied().find(|&index| index >= natoms) {
            return Err(Error::InvalidInput(format!(
                "fixed atom index {index} out of bounds for {natoms} atoms"
            )));
        }
        Ok(())
    }
}

impl Constraint for FixAtoms {
    fn validate(&self, natoms: usize) -> Result<()> {
        self.validate_indices(natoms)
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &index in &self.indices {
            if index < old.len() && index < new.len() {
                new[index] = old[index];
            }
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        for &index in &self.indices {
            if index < forces.nrows() {
                for component in 0..3 {
                    forces[[index, component]] = 0.0;
                }
            }
        }
    }

    fn adjust_velocities(&self, velocities: &mut [Vector3<Real>]) {
        for &index in &self.indices {
            if index < velocities.len() {
                velocities[index] = Vector3::zeros();
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        3 * self.indices.iter().filter(|&&index| index < natoms).count()
    }

    fn fixed_atoms(&self, mask: &mut [bool]) {
        for &index in &self.indices {
            if index < mask.len() {
                mask[index] = true;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixCartesian {
    indices: Vec<usize>,
    mask: [bool; 3],
}

impl FixCartesian {
    pub fn new<I>(indices: I, mask: [bool; 3]) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        let mut indices = indices.into_iter().collect::<Vec<_>>();
        indices.sort_unstable();
        indices.dedup();
        Self { indices, mask }
    }

    pub fn indices<I>(indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        Self::new(indices, [true, true, true])
    }

    pub fn indices_slice(&self) -> &[usize] {
        &self.indices
    }

    pub fn mask(&self) -> [bool; 3] {
        self.mask
    }

    fn validate_indices(&self, natoms: usize) -> Result<()> {
        if let Some(index) = self.indices.iter().copied().find(|&index| index >= natoms) {
            return Err(Error::InvalidInput(format!(
                "fixed Cartesian atom index {index} out of bounds for {natoms} atoms"
            )));
        }
        Ok(())
    }
}

impl Constraint for FixCartesian {
    fn validate(&self, natoms: usize) -> Result<()> {
        self.validate_indices(natoms)
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &index in &self.indices {
            if index < old.len() && index < new.len() {
                if self.mask[0] {
                    new[index].x = old[index].x;
                }
                if self.mask[1] {
                    new[index].y = old[index].y;
                }
                if self.mask[2] {
                    new[index].z = old[index].z;
                }
            }
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        for &index in &self.indices {
            if index < forces.nrows() {
                for component in 0..3 {
                    if self.mask[component] {
                        forces[[index, component]] = 0.0;
                    }
                }
            }
        }
    }

    fn adjust_velocities(&self, velocities: &mut [Vector3<Real>]) {
        for &index in &self.indices {
            if index < velocities.len() {
                if self.mask[0] {
                    velocities[index].x = 0.0;
                }
                if self.mask[1] {
                    velocities[index].y = 0.0;
                }
                if self.mask[2] {
                    velocities[index].z = 0.0;
                }
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        let fixed_components = self.mask.iter().filter(|&&fixed| fixed).count();
        fixed_components * self.indices.iter().filter(|&&index| index < natoms).count()
    }

    fn fixed_atoms(&self, mask: &mut [bool]) {
        if !self.mask.iter().all(|fixed| *fixed) {
            return;
        }
        for &index in &self.indices {
            if index < mask.len() {
                mask[index] = true;
            }
        }
    }
}

fn validate_pair(a: usize, b: usize, natoms: usize, label: &str) -> Result<()> {
    if a == b {
        return Err(Error::InvalidInput(format!(
            "{label} requires two distinct atom indices"
        )));
    }
    if a >= natoms || b >= natoms {
        return Err(Error::InvalidInput(format!(
            "{label} indices ({a}, {b}) out of bounds for {natoms} atoms"
        )));
    }
    Ok(())
}

fn enforce_bond_length(positions: &mut [Point3<Real>], a: usize, b: usize, target: Real) {
    if a >= positions.len() || b >= positions.len() || target < 0.0 {
        return;
    }
    let vector = positions[b] - positions[a];
    let distance = vector.norm();
    if distance <= 0.0 {
        return;
    }
    let correction = 0.5 * (distance - target) * vector / distance;
    positions[a] += correction;
    positions[b] -= correction;
}

fn project_bond_force(positions: &[Point3<Real>], forces: &mut Array2<Real>, a: usize, b: usize) {
    if a >= positions.len() || b >= positions.len() || a >= forces.nrows() || b >= forces.nrows() {
        return;
    }
    let vector = positions[b] - positions[a];
    let distance = vector.norm();
    if distance <= 0.0 {
        return;
    }
    let unit = vector / distance;
    let relative_force = Vector3::new(
        forces[[b, 0]] - forces[[a, 0]],
        forces[[b, 1]] - forces[[a, 1]],
        forces[[b, 2]] - forces[[a, 2]],
    );
    let correction = 0.5 * relative_force.dot(&unit) * unit;
    for component in 0..3 {
        forces[[a, component]] += correction[component];
        forces[[b, component]] -= correction[component];
    }
}

fn centroid(positions: &[Point3<Real>]) -> Vector3<Real> {
    if positions.is_empty() {
        return Vector3::zeros();
    }
    positions
        .iter()
        .map(|position| position.coords)
        .sum::<Vector3<Real>>()
        / positions.len() as Real
}
