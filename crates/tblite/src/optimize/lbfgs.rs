use mctc::env::Real;

use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct LbfgsSettings {
    pub max_iterations: usize,
    pub history_size: usize,
    pub armijo: Real,
    pub step_decrease: Real,
    pub max_line_search_steps: usize,
    pub min_step: Real,
    pub curvature_epsilon: Real,
}

impl Default for LbfgsSettings {
    fn default() -> Self {
        Self {
            max_iterations: 250,
            history_size: 10,
            armijo: 1.0e-4,
            step_decrease: 0.5,
            max_line_search_steps: 20,
            min_step: 1.0e-8,
            curvature_epsilon: 1.0e-12,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LbfgsEvaluation<T> {
    pub value: Real,
    pub gradient: Vec<Real>,
    pub aux: T,
}

#[derive(Debug, Clone)]
pub struct LbfgsResult<T> {
    pub x: Vec<Real>,
    pub value: Real,
    pub gradient: Vec<Real>,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
    pub aux: T,
}

pub trait StepController {
    fn scale_direction(&self, x: &[Real], direction: &mut [Real]) -> Result<()>;
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    s: Vec<Real>,
    y: Vec<Real>,
    rho: Real,
}

fn dot(lhs: &[Real], rhs: &[Real]) -> Real {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

fn norm(values: &[Real]) -> Real {
    dot(values, values).sqrt()
}

fn axpy(dst: &mut [Real], alpha: Real, src: &[Real]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

fn scale(values: &mut [Real], alpha: Real) {
    for value in values {
        *value *= alpha;
    }
}

fn difference(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a - b).collect()
}

fn compute_direction(gradient: &[Real], history: &[HistoryEntry]) -> Vec<Real> {
    if history.is_empty() {
        return gradient.iter().map(|value| -value).collect();
    }

    let mut q = gradient.to_vec();
    let mut alpha_values = Vec::with_capacity(history.len());
    for entry in history.iter().rev() {
        let alpha = entry.rho * dot(&entry.s, &q);
        alpha_values.push(alpha);
        axpy(&mut q, -alpha, &entry.y);
    }

    let gamma = history
        .last()
        .map(|entry| {
            let sy = dot(&entry.s, &entry.y);
            let yy = dot(&entry.y, &entry.y);
            if yy.abs() > 1.0e-20 {
                sy / yy
            } else {
                1.0
            }
        })
        .unwrap_or(1.0);
    scale(&mut q, gamma);

    for (entry, alpha) in history.iter().zip(alpha_values.iter().rev()) {
        let beta = entry.rho * dot(&entry.y, &q);
        axpy(&mut q, alpha - beta, &entry.s);
    }

    scale(&mut q, -1.0);
    q
}

fn line_search<T, F>(
    x: &[Real],
    value: Real,
    gradient: &[Real],
    direction: &[Real],
    settings: &LbfgsSettings,
    objective: &mut F,
    evaluations: &mut usize,
) -> Result<Option<(Vec<Real>, LbfgsEvaluation<T>)>>
where
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
{
    let directional_derivative = dot(gradient, direction);
    if !directional_derivative.is_finite() {
        return Err(Error::Numerical(
            "invalid line-search directional derivative".to_string(),
        ));
    }
    if directional_derivative >= 0.0 {
        return Ok(None);
    }

    let mut alpha = 1.0;
    let mut last_error = None;
    for _ in 0..settings.max_line_search_steps {
        if alpha < settings.min_step {
            break;
        }

        let mut trial_x = x.to_vec();
        axpy(&mut trial_x, alpha, direction);
        match objective(&trial_x) {
            Ok(trial) => {
                *evaluations += 1;
                let sufficient_decrease =
                    trial.value <= value + settings.armijo * alpha * directional_derivative;
                if sufficient_decrease {
                    return Ok(Some((trial_x, trial)));
                }
            }
            Err(err) => {
                last_error = Some(err);
            }
        }
        alpha *= settings.step_decrease;
    }

    if let Some(err) = last_error {
        match err {
            Error::Convergence(_) | Error::ScfSolver(_) | Error::Numerical(_) => Ok(None),
            other => Err(other),
        }
    } else {
        Ok(None)
    }
}

pub fn minimize<T, F, C, G>(
    x0: &[Real],
    initial: LbfgsEvaluation<T>,
    settings: &LbfgsSettings,
    controller: &C,
    mut objective: F,
    mut converged: G,
) -> Result<LbfgsResult<T>>
where
    T: Clone,
    F: FnMut(&[Real]) -> Result<LbfgsEvaluation<T>>,
    C: StepController,
    G: FnMut(&LbfgsEvaluation<T>, Real, usize) -> bool,
{
    if x0.len() != initial.gradient.len() {
        return Err(Error::InvalidInput(format!(
            "optimizer dimension mismatch: x={} grad={}",
            x0.len(),
            initial.gradient.len()
        )));
    }
    if settings.max_iterations == 0 {
        return Err(Error::InvalidInput(
            "L-BFGS requires max_iterations > 0".to_string(),
        ));
    }

    let mut x = x0.to_vec();
    let mut accepted = initial;
    let mut history = Vec::<HistoryEntry>::new();
    let mut evaluations = 1usize;
    let mut last_step_norm = Real::INFINITY;

    for iteration in 0..settings.max_iterations {
        if converged(&accepted, last_step_norm, iteration) {
            let converged_now = true;
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration,
                evaluations,
                converged: converged_now,
                aux: accepted.aux,
            });
        }

        let mut direction = compute_direction(&accepted.gradient, &history);
        if !direction.iter().all(|value| value.is_finite()) {
            history.clear();
            direction = accepted.gradient.iter().map(|value| -value).collect();
        }
        controller.scale_direction(&x, &mut direction)?;
        if norm(&direction) < settings.min_step {
            let converged_now = converged(&accepted, 0.0, iteration);
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration,
                evaluations,
                converged: converged_now,
                aux: accepted.aux,
            });
        }

        let accepted_trial = match line_search(
            &x,
            accepted.value,
            &accepted.gradient,
            &direction,
            settings,
            &mut objective,
            &mut evaluations,
        )? {
            Some(result) => Some(result),
            None => {
                history.clear();
                let mut steepest = accepted
                    .gradient
                    .iter()
                    .map(|value| -value)
                    .collect::<Vec<_>>();
                controller.scale_direction(&x, &mut steepest)?;
                line_search(
                    &x,
                    accepted.value,
                    &accepted.gradient,
                    &steepest,
                    settings,
                    &mut objective,
                    &mut evaluations,
                )?
            }
        };

        let Some((trial_x, trial)) = accepted_trial else {
            return Ok(LbfgsResult {
                x,
                value: accepted.value,
                gradient: accepted.gradient,
                iterations: iteration + 1,
                evaluations,
                converged: false,
                aux: accepted.aux,
            });
        };

        let s = difference(&trial_x, &x);
        let y = difference(&trial.gradient, &accepted.gradient);
        let curvature = dot(&s, &y);
        if curvature > settings.curvature_epsilon {
            let rho = 1.0 / curvature;
            history.push(HistoryEntry { s, y, rho });
            if history.len() > settings.history_size {
                history.remove(0);
            }
        } else {
            history.clear();
        }

        last_step_norm = norm(&difference(&trial_x, &x));
        x = trial_x;
        accepted = trial;
    }

    let converged_now = converged(&accepted, last_step_norm, settings.max_iterations);
    Ok(LbfgsResult {
        x,
        value: accepted.value,
        gradient: accepted.gradient,
        iterations: settings.max_iterations,
        evaluations,
        converged: converged_now,
        aux: accepted.aux,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct IdentityController;

    impl StepController for IdentityController {
        fn scale_direction(&self, _x: &[Real], _direction: &mut [Real]) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_lbfgs_converges_quadratic_bowl() {
        let x0 = vec![3.0, -2.0];
        let eval = LbfgsEvaluation {
            value: 13.0,
            gradient: vec![6.0, -4.0],
            aux: (),
        };
        let result = minimize(
            &x0,
            eval,
            &LbfgsSettings::default(),
            &IdentityController,
            |x| {
                Ok(LbfgsEvaluation {
                    value: x.iter().map(|value| value * value).sum(),
                    gradient: x.iter().map(|value| 2.0 * value).collect(),
                    aux: (),
                })
            },
            |eval, step_norm, _| norm(&eval.gradient) < 1.0e-8 || step_norm < 1.0e-10,
        )
        .unwrap();
        assert!(result.converged);
        assert!(norm(&result.gradient) < 1.0e-6);
    }
}
