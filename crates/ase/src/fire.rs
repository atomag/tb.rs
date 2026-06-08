use crate::optimize::{dot, Optimizable, OptimizerCore, OptimizerRunResult, OptimizerTraceEntry};
use crate::{Error, Result};
use mctc::env::Real;

const DEFAULT_MAXSTEP_BOHR: Real = 0.2 / 0.529_177_210_92;

#[derive(Debug, Clone)]
pub struct Fire {
    max_steps: usize,
    fmax: Real,
    dt: Real,
    dtmax: Real,
    maxstep_bohr: Real,
    nmin: usize,
    finc: Real,
    fdec: Real,
    astart: Real,
    fa: Real,
}

pub type FIRE = Fire;

#[derive(Debug, Clone)]
pub struct MdMin {
    max_steps: usize,
    fmax: Real,
    dt: Real,
    maxstep_bohr: Real,
}

pub type MDMin = MdMin;

impl Default for Fire {
    fn default() -> Self {
        Self::new()
    }
}

impl Fire {
    pub fn new() -> Self {
        Self {
            max_steps: 250,
            fmax: 1.0e-4,
            dt: 0.1,
            dtmax: 1.0,
            maxstep_bohr: DEFAULT_MAXSTEP_BOHR,
            nmin: 5,
            finc: 1.1,
            fdec: 0.5,
            astart: 0.1,
            fa: 0.99,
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

    pub fn with_dt(mut self, dt: Real) -> Self {
        self.dt = dt;
        self
    }

    pub fn with_dtmax(mut self, dtmax: Real) -> Self {
        self.dtmax = dtmax;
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

    pub fn run<O: Optimizable>(&self, optimizable: &mut O) -> Result<OptimizerRunResult> {
        validate_controls(self.max_steps, self.fmax, self.dt, self.maxstep_bohr)?;
        if self.dtmax <= 0.0 {
            return Err(Error::InvalidInput(
                "FIRE dtmax must be positive".to_string(),
            ));
        }

        let ndofs = optimizable.ndofs();
        let mut x = optimizable.get_x();
        OptimizerCore::validate_x_len(ndofs, x.len(), "FIRE position")?;
        let mut gradient = optimizable.get_gradient()?;
        OptimizerCore::validate_x_len(ndofs, gradient.len(), "FIRE gradient")?;
        let mut fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
        let mut trace = Vec::new();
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

        let mut velocity = vec![0.0; ndofs];
        let mut dt = self.dt;
        let mut alpha = self.astart;
        let mut positive_steps = 0usize;
        let mut steps = 0usize;

        for step in 0..self.max_steps {
            let forces = gradient.iter().map(|value| -*value).collect::<Vec<_>>();
            let power = dot(&velocity, &forces);
            if power > 0.0 {
                mix_velocity_with_force(&mut velocity, &forces, alpha);
                positive_steps += 1;
                if positive_steps > self.nmin {
                    dt = (dt * self.finc).min(self.dtmax);
                    alpha *= self.fa;
                }
            } else {
                velocity.fill(0.0);
                dt *= self.fdec;
                alpha = self.astart;
                positive_steps = 0;
            }

            for (vel, force) in velocity.iter_mut().zip(forces.iter()) {
                *vel += dt * force;
            }
            let mut dpos = velocity.iter().map(|vel| dt * vel).collect::<Vec<_>>();
            let max_step = limit_step(optimizable, &mut dpos, self.maxstep_bohr);
            for (xi, step_i) in x.iter_mut().zip(dpos.iter()) {
                *xi += *step_i;
            }
            optimizable.set_x(&x)?;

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
}

impl Default for MdMin {
    fn default() -> Self {
        Self::new()
    }
}

impl MdMin {
    pub fn new() -> Self {
        Self {
            max_steps: 250,
            fmax: 1.0e-4,
            dt: 0.2,
            maxstep_bohr: DEFAULT_MAXSTEP_BOHR,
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

    pub fn with_dt(mut self, dt: Real) -> Self {
        self.dt = dt;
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

    pub fn run<O: Optimizable>(&self, optimizable: &mut O) -> Result<OptimizerRunResult> {
        validate_controls(self.max_steps, self.fmax, self.dt, self.maxstep_bohr)?;

        let ndofs = optimizable.ndofs();
        let mut x = optimizable.get_x();
        OptimizerCore::validate_x_len(ndofs, x.len(), "MDMin position")?;
        let mut gradient = optimizable.get_gradient()?;
        OptimizerCore::validate_x_len(ndofs, gradient.len(), "MDMin gradient")?;
        let mut fmax = OptimizerCore::max_gradient_norm(optimizable, &gradient);
        let mut trace = Vec::new();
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

        let mut velocity = vec![0.0; ndofs];
        let mut steps = 0usize;
        for step in 0..self.max_steps {
            let forces = gradient.iter().map(|value| -*value).collect::<Vec<_>>();
            let vf = dot(&velocity, &forces);
            if vf <= 0.0 {
                velocity.fill(0.0);
            } else {
                let ff = dot(&forces, &forces);
                if ff > 0.0 {
                    for (vel, force) in velocity.iter_mut().zip(forces.iter()) {
                        *vel = *force * vf / ff;
                    }
                }
            }
            for (vel, force) in velocity.iter_mut().zip(forces.iter()) {
                *vel += self.dt * force;
            }
            let mut dpos = velocity
                .iter()
                .map(|velocity| self.dt * velocity)
                .collect::<Vec<_>>();
            let max_step = limit_step(optimizable, &mut dpos, self.maxstep_bohr);
            for (xi, step_i) in x.iter_mut().zip(dpos.iter()) {
                *xi += *step_i;
            }
            optimizable.set_x(&x)?;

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
}

fn validate_controls(max_steps: usize, fmax: Real, dt: Real, maxstep_bohr: Real) -> Result<()> {
    if max_steps == 0 {
        return Err(Error::InvalidInput(
            "optimizer max_steps must be positive".to_string(),
        ));
    }
    if fmax <= 0.0 {
        return Err(Error::InvalidInput(
            "optimizer fmax must be positive".to_string(),
        ));
    }
    if dt <= 0.0 {
        return Err(Error::InvalidInput(
            "optimizer timestep must be positive".to_string(),
        ));
    }
    if maxstep_bohr <= 0.0 {
        return Err(Error::InvalidInput(
            "optimizer maxstep must be positive".to_string(),
        ));
    }
    Ok(())
}

fn mix_velocity_with_force(velocity: &mut [Real], forces: &[Real], alpha: Real) {
    let vnorm = dot(velocity, velocity).sqrt();
    let fnorm = dot(forces, forces).sqrt();
    if vnorm <= 0.0 || fnorm <= 0.0 {
        return;
    }
    for (vel, force) in velocity.iter_mut().zip(forces.iter()) {
        *vel = (1.0 - alpha) * *vel + alpha * *force * vnorm / fnorm;
    }
}

fn limit_step<O: Optimizable>(optimizable: &O, dpos: &mut [Real], maxstep_bohr: Real) -> Real {
    let max_step = optimizable
        .gradient_norms(dpos)
        .into_iter()
        .fold(0.0, Real::max);
    if max_step > maxstep_bohr {
        let scale = maxstep_bohr / max_step;
        for value in dpos.iter_mut() {
            *value *= scale;
        }
        maxstep_bohr
    } else {
        max_step
    }
}
