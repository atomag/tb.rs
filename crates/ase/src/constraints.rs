use crate::{Error, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::Array2;
use std::fmt;

pub trait Constraint: fmt::Debug + Send + Sync {
    fn validate(&self, _natoms: usize) -> Result<()> {
        Ok(())
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]);

    fn adjust_positions_with_cell(
        &self,
        old: &[Point3<Real>],
        new: &mut [Point3<Real>],
        _cell: Option<&Matrix3<Real>>,
    ) {
        self.adjust_positions(old, new);
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>);

    fn adjust_forces_with_positions(&self, _positions: &[Point3<Real>], forces: &mut Array2<Real>) {
        self.adjust_forces(forces);
    }

    fn adjust_forces_with_cell(
        &self,
        positions: &[Point3<Real>],
        forces: &mut Array2<Real>,
        _cell: Option<&Matrix3<Real>>,
    ) {
        self.adjust_forces_with_positions(positions, forces);
    }

    fn adjust_potential_energy(&self, _positions: &[Point3<Real>]) -> Real {
        0.0
    }

    fn adjust_velocities(&self, _velocities: &mut [Vector3<Real>]) {}

    fn adjust_velocities_with_cell(
        &self,
        velocities: &mut [Vector3<Real>],
        _cell: Option<&Matrix3<Real>>,
    ) {
        self.adjust_velocities(velocities);
    }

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixScaled {
    indices: Vec<usize>,
    mask: [bool; 3],
}

impl FixScaled {
    pub fn new<I>(indices: I, mask: [bool; 3]) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        let mut indices = indices.into_iter().collect::<Vec<_>>();
        indices.sort_unstable();
        indices.dedup();
        Self { indices, mask }
    }
}

impl Constraint for FixScaled {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_indices(&self.indices, natoms, "fixed scaled atom")
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        let _ = (old, new);
    }

    fn adjust_positions_with_cell(
        &self,
        old: &[Point3<Real>],
        new: &mut [Point3<Real>],
        cell: Option<&Matrix3<Real>>,
    ) {
        let Some(cell) = cell else {
            return;
        };
        let Some(inverse) = cell.try_inverse() else {
            return;
        };
        for &index in &self.indices {
            if index >= old.len() || index >= new.len() {
                continue;
            }
            let old_scaled = inverse * old[index].coords;
            let mut new_scaled = inverse * new[index].coords;
            for axis in 0..3 {
                if self.mask[axis] {
                    new_scaled[axis] = old_scaled[axis];
                }
            }
            new[index] = Point3::from(cell * new_scaled);
        }
    }

    fn adjust_forces(&self, _forces: &mut Array2<Real>) {}

    fn adjust_forces_with_cell(
        &self,
        _positions: &[Point3<Real>],
        forces: &mut Array2<Real>,
        cell: Option<&Matrix3<Real>>,
    ) {
        let Some(cell) = cell else {
            return;
        };
        let Some(inverse) = cell.try_inverse() else {
            return;
        };
        for &index in &self.indices {
            if index >= forces.nrows() {
                continue;
            }
            let force = Vector3::new(forces[[index, 0]], forces[[index, 1]], forces[[index, 2]]);
            let mut scaled_force = cell * force;
            for axis in 0..3 {
                if self.mask[axis] {
                    scaled_force[axis] = 0.0;
                }
            }
            let projected = inverse * scaled_force;
            for component in 0..3 {
                forces[[index, component]] = projected[component];
            }
        }
    }

    fn adjust_velocities_with_cell(
        &self,
        velocities: &mut [Vector3<Real>],
        cell: Option<&Matrix3<Real>>,
    ) {
        let Some(cell) = cell else {
            return;
        };
        let Some(inverse) = cell.try_inverse() else {
            return;
        };
        for &index in &self.indices {
            if index >= velocities.len() {
                continue;
            }
            let mut scaled_velocity = inverse * velocities[index];
            for axis in 0..3 {
                if self.mask[axis] {
                    scaled_velocity[axis] = 0.0;
                }
            }
            velocities[index] = cell * scaled_velocity;
        }
    }

    fn adjust_velocities(&self, _velocities: &mut [Vector3<Real>]) {}

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        self.mask.iter().filter(|&&fixed| fixed).count()
            * self.indices.iter().filter(|&&index| index < natoms).count()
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

#[derive(Debug, Clone, PartialEq)]
pub struct FixedLine {
    indices: Vec<usize>,
    direction: Vector3<Real>,
}

impl FixedLine {
    pub fn new<I>(indices: I, direction: [Real; 3]) -> Result<Self>
    where
        I: IntoIterator<Item = usize>,
    {
        Ok(Self {
            indices: sorted_unique(indices),
            direction: normalize_direction(direction, "FixedLine direction")?,
        })
    }
}

impl Constraint for FixedLine {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_indices(&self.indices, natoms, "fixed-line atom")
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &index in &self.indices {
            if index < old.len() && index < new.len() {
                let step = new[index] - old[index];
                new[index] = old[index] + projection(step, self.direction);
            }
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        for &index in &self.indices {
            if index < forces.nrows() {
                let force =
                    Vector3::new(forces[[index, 0]], forces[[index, 1]], forces[[index, 2]]);
                let projected = projection(force, self.direction);
                for component in 0..3 {
                    forces[[index, component]] = projected[component];
                }
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        2 * self.indices.iter().filter(|&&index| index < natoms).count()
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq)]
pub struct FixedPlane {
    indices: Vec<usize>,
    normal: Vector3<Real>,
}

impl FixedPlane {
    pub fn new<I>(indices: I, normal: [Real; 3]) -> Result<Self>
    where
        I: IntoIterator<Item = usize>,
    {
        Ok(Self {
            indices: sorted_unique(indices),
            normal: normalize_direction(normal, "FixedPlane normal")?,
        })
    }
}

impl Constraint for FixedPlane {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_indices(&self.indices, natoms, "fixed-plane atom")
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        for &index in &self.indices {
            if index < old.len() && index < new.len() {
                let step = new[index] - old[index];
                new[index] -= projection(step, self.normal);
            }
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        for &index in &self.indices {
            if index < forces.nrows() {
                let force =
                    Vector3::new(forces[[index, 0]], forces[[index, 1]], forces[[index, 2]]);
                let projected = force - projection(force, self.normal);
                for component in 0..3 {
                    forces[[index, component]] = projected[component];
                }
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        self.indices.iter().filter(|&&index| index < natoms).count()
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq)]
pub struct FixedMode {
    mode: Vec<Vector3<Real>>,
}

impl FixedMode {
    pub fn new<I>(mode: I) -> Result<Self>
    where
        I: IntoIterator<Item = [Real; 3]>,
    {
        let mut mode = mode
            .into_iter()
            .map(|xyz| Vector3::new(xyz[0], xyz[1], xyz[2]))
            .collect::<Vec<_>>();
        let norm = mode.iter().map(Vector3::norm_squared).sum::<Real>().sqrt();
        if norm <= 0.0 || !norm.is_finite() {
            return Err(Error::InvalidInput(
                "FixedMode requires a finite non-zero mode".to_string(),
            ));
        }
        for vector in &mut mode {
            *vector /= norm;
        }
        Ok(Self { mode })
    }
}

impl Constraint for FixedMode {
    fn validate(&self, natoms: usize) -> Result<()> {
        if self.mode.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "FixedMode length {} does not match atom count {natoms}",
                self.mode.len()
            )));
        }
        Ok(())
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        if old.len() != self.mode.len() || new.len() != self.mode.len() {
            return;
        }
        let amplitude = old
            .iter()
            .zip(new.iter())
            .zip(self.mode.iter())
            .map(|((old, new), mode)| (new - old).dot(mode))
            .sum::<Real>();
        for (position, mode) in new.iter_mut().zip(self.mode.iter()) {
            *position -= mode * amplitude;
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        if forces.nrows() != self.mode.len() {
            return;
        }
        let amplitude = self
            .mode
            .iter()
            .enumerate()
            .map(|(index, mode)| {
                let force =
                    Vector3::new(forces[[index, 0]], forces[[index, 1]], forces[[index, 2]]);
                force.dot(mode)
            })
            .sum::<Real>();
        for (index, mode) in self.mode.iter().enumerate() {
            let projected =
                Vector3::new(forces[[index, 0]], forces[[index, 1]], forces[[index, 2]])
                    - mode * amplitude;
            for component in 0..3 {
                forces[[index, component]] = projected[component];
            }
        }
    }

    fn removed_degrees_of_freedom(&self, natoms: usize) -> usize {
        if self.mode.len() == natoms {
            natoms
        } else {
            0
        }
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalForce {
    a: usize,
    b: usize,
    force: Real,
}

impl ExternalForce {
    pub fn new(a: usize, b: usize, force: Real) -> Self {
        Self { a, b, force }
    }
}

impl Constraint for ExternalForce {
    fn validate(&self, natoms: usize) -> Result<()> {
        validate_pair(self.a, self.b, natoms, "external force")?;
        if !self.force.is_finite() {
            return Err(Error::InvalidInput(
                "external force magnitude must be finite".to_string(),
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
        let vector = positions[self.a] - positions[self.b];
        let distance = vector.norm();
        if distance <= 0.0 {
            return;
        }
        let force = self.force * vector / distance;
        for component in 0..3 {
            forces[[self.a, component]] += force[component];
            forces[[self.b, component]] -= force[component];
        }
    }

    fn adjust_potential_energy(&self, positions: &[Point3<Real>]) -> Real {
        if self.a >= positions.len() || self.b >= positions.len() {
            return 0.0;
        }
        -(positions[self.a] - positions[self.b]).norm() * self.force
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
}

#[derive(Debug, Clone, PartialEq)]
pub struct SymmetryOperation {
    rotation: Matrix3<Real>,
    translation: Vector3<Real>,
    map: Vec<usize>,
}

impl SymmetryOperation {
    pub fn new(rotation: Matrix3<Real>, translation: [Real; 3], map: Vec<usize>) -> Result<Self> {
        if map.is_empty() {
            return Err(Error::InvalidInput(
                "symmetry operation map must not be empty".to_string(),
            ));
        }
        if rotation.iter().any(|value| !value.is_finite())
            || translation.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "symmetry operation rotation and translation must be finite".to_string(),
            ));
        }
        Ok(Self {
            rotation,
            translation: Vector3::new(translation[0], translation[1], translation[2]),
            map,
        })
    }

    pub fn identity(natoms: usize) -> Self {
        Self {
            rotation: Matrix3::identity(),
            translation: Vector3::zeros(),
            map: (0..natoms).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FixSymmetry {
    operations: Vec<SymmetryOperation>,
}

impl FixSymmetry {
    pub fn new(operations: Vec<SymmetryOperation>) -> Result<Self> {
        if operations.is_empty() {
            return Err(Error::InvalidInput(
                "FixSymmetry requires at least one symmetry operation".to_string(),
            ));
        }
        let natoms = operations[0].map.len();
        for operation in &operations {
            if operation.map.len() != natoms {
                return Err(Error::InvalidInput(
                    "all FixSymmetry operations must have the same atom-map length".to_string(),
                ));
            }
        }
        Ok(Self { operations })
    }
}

impl Constraint for FixSymmetry {
    fn validate(&self, natoms: usize) -> Result<()> {
        for operation in &self.operations {
            validate_permutation(&operation.map, natoms, "FixSymmetry map")?;
        }
        Ok(())
    }

    fn adjust_positions(&self, old: &[Point3<Real>], new: &mut [Point3<Real>]) {
        if old.len() != new.len() {
            return;
        }
        let mut averaged = vec![Vector3::zeros(); old.len()];
        let mut counts = vec![0usize; old.len()];
        for operation in &self.operations {
            for atom in 0..old.len() {
                let target = operation.map[atom];
                if target >= old.len() {
                    continue;
                }
                let step = new[atom] - old[atom];
                averaged[target] += operation.rotation * step;
                counts[target] += 1;
            }
        }
        for atom in 0..new.len() {
            if counts[atom] > 0 {
                new[atom] = old[atom] + averaged[atom] / counts[atom] as Real;
            }
        }
    }

    fn adjust_forces(&self, forces: &mut Array2<Real>) {
        let natoms = forces.nrows();
        let mut averaged = vec![Vector3::zeros(); natoms];
        let mut counts = vec![0usize; natoms];
        for operation in &self.operations {
            for atom in 0..natoms {
                let target = operation.map[atom];
                if target >= natoms {
                    continue;
                }
                let force = Vector3::new(forces[[atom, 0]], forces[[atom, 1]], forces[[atom, 2]]);
                averaged[target] += operation.rotation * force;
                counts[target] += 1;
            }
        }
        for atom in 0..natoms {
            if counts[atom] > 0 {
                let force = averaged[atom] / counts[atom] as Real;
                for component in 0..3 {
                    forces[[atom, component]] = force[component];
                }
            }
        }
    }

    fn fixed_atoms(&self, _mask: &mut [bool]) {}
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

fn validate_indices(indices: &[usize], natoms: usize, label: &str) -> Result<()> {
    if let Some(index) = indices.iter().copied().find(|&index| index >= natoms) {
        return Err(Error::InvalidInput(format!(
            "{label} index {index} out of bounds for {natoms} atoms"
        )));
    }
    Ok(())
}

fn validate_permutation(map: &[usize], natoms: usize, label: &str) -> Result<()> {
    if map.len() != natoms {
        return Err(Error::InvalidInput(format!(
            "{label} length {} does not match atom count {natoms}",
            map.len()
        )));
    }
    let mut seen = vec![false; natoms];
    for &index in map {
        if index >= natoms {
            return Err(Error::InvalidInput(format!(
                "{label} index {index} out of bounds for {natoms} atoms"
            )));
        }
        if seen[index] {
            return Err(Error::InvalidInput(format!(
                "{label} is not a permutation; index {index} appears more than once"
            )));
        }
        seen[index] = true;
    }
    Ok(())
}

fn sorted_unique<I>(indices: I) -> Vec<usize>
where
    I: IntoIterator<Item = usize>,
{
    let mut indices = indices.into_iter().collect::<Vec<_>>();
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn normalize_direction(direction: [Real; 3], label: &str) -> Result<Vector3<Real>> {
    let vector = Vector3::new(direction[0], direction[1], direction[2]);
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(format!("{label} must be finite")));
    }
    let norm = vector.norm();
    if norm <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{label} must be a non-zero vector"
        )));
    }
    Ok(vector / norm)
}

fn projection(vector: Vector3<Real>, direction: Vector3<Real>) -> Vector3<Real> {
    direction * vector.dot(&direction)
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
