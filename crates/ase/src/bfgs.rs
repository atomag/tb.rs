use crate::optimize::{
    dot, max_abs, Optimizable, OptimizerCore, OptimizerRunResult, OptimizerTraceEntry,
};
use crate::{Error, Result};
use mctc::env::Real;
use nalgebra::{DMatrix, DVector, SymmetricEigen};

const DEFAULT_MAXSTEP_BOHR: Real = 0.2 / 0.529_177_210_92;

#[derive(Debug, Clone)]
pub struct Bfgs {
    max_steps: usize,
    fmax: Real,
    maxstep_bohr: Real,
    alpha: Real,
    hessian: Option<DMatrix<Real>>,
    pos0: Option<Vec<Real>>,
    forces0: Option<Vec<Real>>,
}

pub type BFGS = Bfgs;

impl Default for Bfgs {
    fn default() -> Self {
        Self::new()
    }
}

impl Bfgs {
    pub fn new() -> Self {
        Self {
            max_steps: 250,
            fmax: 1.0e-4,
            maxstep_bohr: DEFAULT_MAXSTEP_BOHR,
            alpha: 70.0,
            hessian: None,
            pos0: None,
            forces0: None,
        }
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_fmax(mut self, fmax: Real) -> Self {
        self.fmax = fmax;
        self
    }

    pub fn with_maxstep_bohr(mut self, maxstep_bohr: Real) -> Self {
        self.maxstep_bohr = maxstep_bohr;
        self
    }

    pub fn with_maxstep_angstrom(mut self, maxstep_angstrom: Real) -> Self {
        self.maxstep_bohr = maxstep_angstrom / 0.529_177_210_92;
        self
    }

    pub fn with_alpha(mut self, alpha: Real) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn run<O: Optimizable>(&mut self, optimizable: &mut O) -> Result<OptimizerRunResult> {
        if self.max_steps == 0 {
            return Err(Error::InvalidInput(
                "BFGS max_steps must be positive".to_string(),
            ));
        }
        if self.fmax <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS fmax must be positive".to_string(),
            ));
        }
        if self.maxstep_bohr <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS maxstep must be positive".to_string(),
            ));
        }
        if self.alpha <= 0.0 {
            return Err(Error::InvalidInput(
                "BFGS alpha must be positive".to_string(),
            ));
        }

        let ndofs = optimizable.ndofs();
        if self.hessian.is_none() {
            self.hessian = Some(DMatrix::identity(ndofs, ndofs) * self.alpha);
        }

        let mut trace = Vec::new();
        let mut gradient = optimizable.get_gradient()?;
        OptimizerCore::validate_x_len(ndofs, gradient.len(), "BFGS gradient")?;
        let mut fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
        if optimizable.converged(&gradient, self.fmax) {
            let energy = optimizable.get_value()?;
            return Ok(OptimizerRunResult {
                converged: true,
                steps: 0,
                final_energy: energy,
                final_fmax: fmax,
                trace,
            });
        }

        let mut steps = 0;
        for step in 0..self.max_steps {
            let pos = optimizable.get_x();
            let (dpos, max_step) = self.prepare_step(optimizable, &pos, &gradient)?;
            let new_pos = pos
                .iter()
                .zip(dpos.iter())
                .map(|(position, displacement)| position + displacement)
                .collect::<Vec<_>>();
            optimizable.set_x(&new_pos)?;

            steps = step + 1;
            gradient = optimizable.get_gradient()?;
            fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
            let energy = optimizable.get_value()?;
            trace.push(OptimizerTraceEntry {
                step: steps,
                energy,
                fmax,
                max_step,
            });
            if optimizable.converged(&gradient, self.fmax) {
                return Ok(OptimizerRunResult {
                    converged: true,
                    steps,
                    final_energy: energy,
                    final_fmax: fmax,
                    trace,
                });
            }
        }

        let final_energy = optimizable.get_value()?;
        Ok(OptimizerRunResult {
            converged: false,
            steps,
            final_energy,
            final_fmax: fmax,
            trace,
        })
    }

    fn prepare_step<O: Optimizable>(
        &mut self,
        optimizable: &O,
        pos: &[Real],
        gradient: &[Real],
    ) -> Result<(Vec<Real>, Real)> {
        let forces = gradient.iter().map(|value| -*value).collect::<Vec<_>>();
        self.update(pos, &forces)?;

        let hessian = self
            .hessian
            .as_ref()
            .expect("BFGS Hessian initialized before prepare_step");
        let eig = SymmetricEigen::new(hessian.clone());
        let gradient_vector = DVector::from_column_slice(gradient);
        let projected = eig.eigenvectors.transpose() * gradient_vector;
        let mut scaled = projected;
        for (value, omega) in scaled.iter_mut().zip(eig.eigenvalues.iter()) {
            *value = -*value / omega.abs();
        }
        let raw_step = eig.eigenvectors * scaled;
        let mut dpos = raw_step.as_slice().to_vec();
        let steplengths = optimizable.gradient_norms(&dpos);
        let max_step = steplengths.into_iter().fold(0.0, Real::max);
        if max_step >= self.maxstep_bohr {
            let scale = self.maxstep_bohr / max_step;
            for value in &mut dpos {
                *value *= scale;
            }
            Ok((dpos, self.maxstep_bohr))
        } else {
            Ok((dpos, max_step))
        }
    }

    fn update(&mut self, pos: &[Real], forces: &[Real]) -> Result<()> {
        let hessian = self
            .hessian
            .as_mut()
            .expect("BFGS Hessian initialized before update");

        let Some(pos0) = self.pos0.as_ref() else {
            self.pos0 = Some(pos.to_vec());
            self.forces0 = Some(forces.to_vec());
            return Ok(());
        };
        let forces0 = self
            .forces0
            .as_ref()
            .expect("BFGS forces0 is initialized together with pos0");

        let dpos = pos
            .iter()
            .zip(pos0.iter())
            .map(|(position, old)| position - old)
            .collect::<Vec<_>>();
        if max_abs(&dpos) < 1.0e-7 {
            return Ok(());
        }

        let dforces = forces
            .iter()
            .zip(forces0.iter())
            .map(|(force, old)| force - old)
            .collect::<Vec<_>>();
        let a = dot(&dpos, &dforces);
        let dpos_vector = DVector::from_column_slice(&dpos);
        let dg = hessian.clone() * &dpos_vector;
        let b = dot(&dpos, dg.as_slice());

        let dforces_vector = DVector::from_column_slice(&dforces);
        *hessian -= (&dforces_vector * dforces_vector.transpose()) / a + (&dg * dg.transpose()) / b;

        self.pos0 = Some(pos.to_vec());
        self.forces0 = Some(forces.to_vec());
        Ok(())
    }
}
