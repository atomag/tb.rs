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

    fn adjust_velocities(&self, _velocities: &mut [Vector3<Real>]) {}

    fn removed_degrees_of_freedom(&self, _natoms: usize) -> usize {
        0
    }

    fn fixed_atoms(&self, mask: &mut [bool]);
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
