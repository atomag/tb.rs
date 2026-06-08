use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::Matrix3;

#[derive(Debug, Clone)]
pub struct ElasticAnalysis {
    atoms: Atoms,
    delta: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElasticTensor {
    tensor: [[Real; 6]; 6],
}

impl ElasticAnalysis {
    pub fn new(atoms: &Atoms) -> Self {
        Self {
            atoms: atoms.clone(),
            delta: 1.0e-3,
        }
    }

    pub fn with_delta(mut self, delta: Real) -> Self {
        self.delta = delta;
        self
    }

    pub fn calculate<C: Calculator>(&self, calc: &mut C) -> Result<ElasticTensor> {
        if self.delta <= 0.0 || !self.delta.is_finite() {
            return Err(Error::InvalidInput(
                "elastic finite-difference delta must be positive".to_string(),
            ));
        }
        let cell =
            self.atoms.cell().copied().ok_or_else(|| {
                Error::InvalidInput("elastic analysis requires a cell".to_string())
            })?;
        let mut tensor = [[0.0; 6]; 6];
        for component in 0..6 {
            let plus = self.stress_for_strain(calc, cell, component, self.delta)?;
            let minus = self.stress_for_strain(calc, cell, component, -self.delta)?;
            for row in 0..6 {
                tensor[row][component] = (plus[row] - minus[row]) / (2.0 * self.delta);
            }
        }
        Ok(ElasticTensor { tensor }.symmetrized())
    }

    fn stress_for_strain<C: Calculator>(
        &self,
        calc: &mut C,
        cell: Matrix3<Real>,
        component: usize,
        value: Real,
    ) -> Result<[Real; 6]> {
        let mut strained = self.atoms.clone();
        let strain = strain_matrix(component, value);
        strained.set_cell_scaled((Matrix3::identity() + strain) * cell, strained.pbc(), true)?;
        let stress = strained.get_stress(calc)?;
        Ok([
            stress[[0, 0]],
            stress[[1, 1]],
            stress[[2, 2]],
            stress[[1, 2]],
            stress[[0, 2]],
            stress[[0, 1]],
        ])
    }
}

impl ElasticTensor {
    pub fn from_voigt(tensor: [[Real; 6]; 6]) -> Self {
        Self { tensor }
    }

    pub fn tensor(&self) -> &[[Real; 6]; 6] {
        &self.tensor
    }

    pub fn voigt_bulk_modulus(&self) -> Real {
        let c = &self.tensor;
        (c[0][0] + c[1][1] + c[2][2] + 2.0 * (c[0][1] + c[0][2] + c[1][2])) / 9.0
    }

    pub fn voigt_shear_modulus(&self) -> Real {
        let c = &self.tensor;
        (c[0][0] + c[1][1] + c[2][2] - c[0][1] - c[0][2] - c[1][2]
            + 3.0 * (c[3][3] + c[4][4] + c[5][5]))
            / 15.0
    }

    pub fn youngs_modulus_voigt(&self) -> Real {
        let bulk = self.voigt_bulk_modulus();
        let shear = self.voigt_shear_modulus();
        9.0 * bulk * shear / (3.0 * bulk + shear)
    }

    pub fn poisson_ratio_voigt(&self) -> Real {
        let bulk = self.voigt_bulk_modulus();
        let shear = self.voigt_shear_modulus();
        (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
    }

    pub fn is_cubic_stable(&self) -> bool {
        let c11 = (self.tensor[0][0] + self.tensor[1][1] + self.tensor[2][2]) / 3.0;
        let c12 = (self.tensor[0][1] + self.tensor[0][2] + self.tensor[1][2]) / 3.0;
        let c44 = (self.tensor[3][3] + self.tensor[4][4] + self.tensor[5][5]) / 3.0;
        c11 - c12 > 0.0 && c11 + 2.0 * c12 > 0.0 && c44 > 0.0
    }

    fn symmetrized(mut self) -> Self {
        for i in 0..6 {
            for j in (i + 1)..6 {
                let value = 0.5 * (self.tensor[i][j] + self.tensor[j][i]);
                self.tensor[i][j] = value;
                self.tensor[j][i] = value;
            }
        }
        self
    }
}

fn strain_matrix(component: usize, value: Real) -> Matrix3<Real> {
    let mut strain = Matrix3::zeros();
    match component {
        0 => strain[(0, 0)] = value,
        1 => strain[(1, 1)] = value,
        2 => strain[(2, 2)] = value,
        3 => {
            strain[(1, 2)] = 0.5 * value;
            strain[(2, 1)] = 0.5 * value;
        }
        4 => {
            strain[(0, 2)] = 0.5 * value;
            strain[(2, 0)] = 0.5 * value;
        }
        5 => {
            strain[(0, 1)] = 0.5 * value;
            strain[(1, 0)] = 0.5 * value;
        }
        _ => unreachable!("elastic component is always in 0..6"),
    }
    strain
}
