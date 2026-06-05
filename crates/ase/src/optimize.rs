//! Generic ASE-style optimization primitives.
//!
//! This module owns the `Optimizable` abstraction that ASE uses to let ordinary
//! atoms, cell filters, NEB bands, and dimer wrappers share optimizer
//! implementations. Backend-specific shortcuts live outside this module.

use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::Point3;

#[derive(Debug, Clone)]
pub struct OptimizerTraceEntry {
    pub step: usize,
    pub energy: Real,
    pub fmax: Real,
    pub max_step: Real,
}

#[derive(Debug, Clone)]
pub struct OptimizerRunResult {
    pub converged: bool,
    pub steps: usize,
    pub final_energy: Real,
    pub final_fmax: Real,
    pub trace: Vec<OptimizerTraceEntry>,
}

pub trait Optimizable {
    fn ndofs(&self) -> usize;
    fn get_x(&self) -> Vec<Real>;
    fn set_x(&mut self, x: &[Real]) -> Result<()>;
    fn get_gradient(&mut self) -> Result<Vec<Real>>;
    fn get_value(&mut self) -> Result<Real>;

    fn gradient_norms(&self, vector: &[Real]) -> Vec<Real> {
        vector
            .chunks_exact(3)
            .map(|chunk| (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt())
            .collect()
    }

    fn converged(&self, gradient: &[Real], fmax: Real) -> bool {
        OptimizerCore::max_gradient_norm(self, gradient) < fmax
    }
}

pub struct OptimizerCore;

impl OptimizerCore {
    pub fn max_gradient_norm<O: Optimizable + ?Sized>(optimizable: &O, gradient: &[Real]) -> Real {
        optimizable
            .gradient_norms(gradient)
            .into_iter()
            .fold(0.0, Real::max)
    }

    pub fn validate_x_len(expected: usize, actual: usize, label: &str) -> Result<()> {
        if expected != actual {
            return Err(Error::InvalidInput(format!(
                "{label} length mismatch: got {actual}, expected {expected}"
            )));
        }
        Ok(())
    }
}

pub struct AtomsOptimizable<'a, C: Calculator + ?Sized> {
    atoms: &'a mut Atoms,
    calc: &'a mut C,
}

impl<'a, C: Calculator + ?Sized> AtomsOptimizable<'a, C> {
    pub fn new(atoms: &'a mut Atoms, calc: &'a mut C) -> Self {
        Self { atoms, calc }
    }

    pub fn atoms(&self) -> &Atoms {
        self.atoms
    }

    pub fn atoms_mut(&mut self) -> &mut Atoms {
        self.atoms
    }
}

impl<C: Calculator + ?Sized> Optimizable for AtomsOptimizable<'_, C> {
    fn ndofs(&self) -> usize {
        3 * self.atoms.len()
    }

    fn get_x(&self) -> Vec<Real> {
        self.atoms
            .positions()
            .iter()
            .flat_map(|position| [position.x, position.y, position.z])
            .collect()
    }

    fn set_x(&mut self, x: &[Real]) -> Result<()> {
        OptimizerCore::validate_x_len(self.ndofs(), x.len(), "AtomsOptimizable position")?;
        let positions = x
            .chunks_exact(3)
            .map(|chunk| Point3::new(chunk[0], chunk[1], chunk[2]))
            .collect::<Vec<_>>();
        self.atoms.set_positions_points_bohr(positions)
    }

    fn get_gradient(&mut self) -> Result<Vec<Real>> {
        let forces = self.atoms.get_forces(self.calc)?;
        Ok(forces.iter().map(|force| -*force).collect())
    }

    fn get_value(&mut self) -> Result<Real> {
        self.atoms.get_potential_energy(self.calc)
    }
}

pub(crate) fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b.iter()).map(|(ai, bi)| ai * bi).sum()
}

pub(crate) fn max_abs(values: &[Real]) -> Real {
    values.iter().map(|value| value.abs()).fold(0.0, Real::max)
}
