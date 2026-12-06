//! Explicit non-electrostatic surface-area energy and analytic derivatives.
use super::dual::Jet;
use super::{DerivativeOrder, SmoothCavity, SolvationEvaluation};
use crate::{SolvationError, SolvationResult};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// `E = sum_i gamma_owner(i) * area_i * exposure_i + offset`.
/// Tensions use hartree/bohr². This is an area model with caller-supplied
/// coefficients; it carries no SMD atom typing or solvent parameterization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceEnergy {
    tensions: Vec<f64>,
    offset: f64,
}

impl SurfaceEnergy {
    pub fn new(tensions: Vec<f64>, offset: f64) -> SolvationResult<Self> {
        if tensions.is_empty() || !offset.is_finite() || tensions.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "surface coefficients must be finite and nonempty".into(),
            ));
        }
        Ok(Self { tensions, offset })
    }

    pub fn tensions(&self) -> &[f64] {
        &self.tensions
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Atom-resolved surface energy `sum_{i in owner=a} gamma_a * area_i * exposure_i + offset / N`.
    pub fn atom_energies(&self, cavity: &SmoothCavity) -> SolvationResult<Vec<f64>> {
        let n = cavity.spheres().len();
        if self.tensions.len() != n {
            return Err(SolvationError::InvalidInput(
                "one surface tension is required per sphere".into(),
            ));
        }
        let mut out = vec![self.offset / n as f64; n];
        for point in cavity.points() {
            out[point.owner] += self.tensions[point.owner] * point.area * point.exposure;
        }
        Ok(out)
    }

    fn point_weights(&self, cavity: &SmoothCavity) -> SolvationResult<Vec<f64>> {
        if self.tensions.len() != cavity.spheres().len() {
            return Err(SolvationError::InvalidInput(
                "one surface tension is required per sphere".into(),
            ));
        }
        Ok(cavity
            .points()
            .iter()
            .map(|p| self.tensions[p.owner] * p.area)
            .collect())
    }

    /// Analytic directional energy and derivatives `(E, dE/da, dE/db, d²E/da db)`.
    pub fn directional_ab(
        &self,
        cavity: &SmoothCavity,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<(f64, f64, f64, f64)> {
        let jet = self.directional(cavity, a, b)?;
        Ok((jet.v, jet.a, jet.b, jet.ab))
    }

    /// Single-pass analytic Hessian-vector product `H * direction` (`[n_atoms][3]`).
    pub fn directional_action(
        &self,
        cavity: &SmoothCavity,
        direction: &[[f64; 3]],
    ) -> SolvationResult<Vec<[f64; 3]>> {
        let weights = self.point_weights(cavity)?;
        let mut action = vec![[0.0; 3]; cavity.spheres().len()];
        cavity.accumulate_exposure_directional_hessian(&weights, direction, &mut action)?;
        if action.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "surface energy directional Hessian exceeds finite precision".into(),
            ));
        }
        Ok(action)
    }

    fn directional(
        &self,
        cavity: &SmoothCavity,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<Jet> {
        if self.tensions.len() != cavity.spheres().len() {
            return Err(SolvationError::InvalidInput(
                "one surface tension is required per sphere".into(),
            ));
        }
        let mut energy = Jet::from(self.offset);
        for (point, jet) in cavity.points().iter().zip(cavity.directional(a, b)?) {
            energy = energy + jet.exposure * (self.tensions[point.owner] * point.area);
        }
        if [energy.v, energy.a, energy.b, energy.ab]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "surface energy exceeds finite precision".into(),
            ));
        }
        Ok(energy)
    }

    pub fn evaluate(
        &self,
        cavity: &SmoothCavity,
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        let n = cavity.spheres().len();
        let weights = self.point_weights(cavity)?;
        let energy: f64 = self.offset
            + cavity
                .points()
                .iter()
                .zip(&weights)
                .map(|(point, &w)| w * point.exposure)
                .sum::<f64>();
        if !energy.is_finite() {
            return Err(SolvationError::InvalidInput(
                "surface energy exceeds finite precision".into(),
            ));
        }
        let mut out = SolvationEvaluation {
            energy,
            gradient: None,
            hessian: None,
        };
        if order == DerivativeOrder::Energy {
            return Ok(out);
        }
        let mut gradient = vec![[0.0; 3]; n];
        cavity.accumulate_exposure_gradient(&weights, &mut gradient);
        if gradient.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "surface energy gradient exceeds finite precision".into(),
            ));
        }
        out.gradient = Some(gradient);
        if order == DerivativeOrder::Hessian {
            let mut hessian = DMatrix::zeros(3 * n, 3 * n);
            let mut dir = vec![[0.0; 3]; n];
            let mut col = vec![[0.0; 3]; n];
            for x in 0..3 * n {
                dir[x / 3][x % 3] = 1.0;
                col.fill([0.0; 3]);
                cavity.accumulate_exposure_directional_hessian(&weights, &dir, &mut col)?;
                for y in 0..3 * n {
                    hessian[(y, x)] = col[y / 3][y % 3];
                }
                dir[x / 3][x % 3] = 0.0;
            }
            // Symmetrize floating-point accumulation rounding.
            for x in 0..3 * n {
                for y in 0..x {
                    let avg = 0.5 * (hessian[(x, y)] + hessian[(y, x)]);
                    hessian[(x, y)] = avg;
                    hessian[(y, x)] = avg;
                }
            }
            if hessian.iter().any(|v| !v.is_finite()) {
                return Err(SolvationError::InvalidInput(
                    "surface energy Hessian exceeds finite precision".into(),
                ));
            }
            out.hessian = Some(hessian);
        }
        Ok(out)
    }
}
