//! Deterministic trust-region-like optimizer used as a lightweight NEWUOA substitute.

use mctc::env::Real;

/// Control options for `newuoa`.
#[derive(Debug, Clone)]
pub struct NewuoaOptions {
    pub max_iterations: usize,
    pub initial_step: Real,
    pub min_step: Real,
    pub step_decrease: Real,
}

impl Default for NewuoaOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            initial_step: 0.25,
            min_step: 1e-6,
            step_decrease: 0.5,
        }
    }
}

/// Returned state from the optimizer.
#[derive(Debug, Clone)]
pub struct NewuoaResult {
    pub x: Vec<Real>,
    pub value: Real,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
}

impl NewuoaResult {
    fn new(x: Vec<Real>, value: Real) -> Self {
        Self {
            x,
            value,
            iterations: 0,
            evaluations: 1,
            converged: false,
        }
    }
}

fn clip_value(value: Real, lower: Real, upper: Real) -> Real {
    value.max(lower).min(upper)
}

fn evaluate<F: Fn(&[Real]) -> Real>(f: &F, x: &[Real]) -> Real {
    f(x)
}

/// Run a minimal coordinate-wise search with simple step adaptation.
pub fn newuoa<F>(
    objective: F,
    x0: &[Real],
    lower: &[Real],
    upper: &[Real],
    options: &NewuoaOptions,
) -> NewuoaResult
where
    F: Fn(&[Real]) -> Real,
{
    let dim = x0.len();
    let mut x = x0
        .iter()
        .enumerate()
        .map(|(i, value)| clip_value(*value, lower[i], upper[i]))
        .collect::<Vec<_>>();
    let mut step = options.initial_step.max(options.min_step);
    let fx = evaluate(&objective, &x);
    let mut result = NewuoaResult::new(x.clone(), fx);
    result.evaluations = 1;

    for iteration in 0..options.max_iterations {
        result.iterations = iteration + 1;
        let mut improved = false;
        for i in 0..dim {
            let mut candidate = x.clone();
            candidate[i] = clip_value(candidate[i] + step, lower[i], upper[i]);
            let mut fc = evaluate(&objective, &candidate);
            result.evaluations += 1;
            if fc < result.value {
                x = candidate;
                result.value = fc;
                result.x = x.clone();
                improved = true;
                continue;
            }

            let mut candidate = x.clone();
            candidate[i] = clip_value(candidate[i] - step, lower[i], upper[i]);
            fc = evaluate(&objective, &candidate);
            result.evaluations += 1;
            if fc < result.value {
                x = candidate;
                result.value = fc;
                result.x = x.clone();
                improved = true;
            }
        }

        let drift = (x.iter().zip(x0.iter()))
            .map(|(a, b)| (a - b).abs())
            .sum::<Real>();
        if drift < options.min_step {
            result.converged = true;
            break;
        }
        if !improved {
            step *= options.step_decrease;
            if step < options.min_step {
                result.converged = true;
                break;
            }
        }
        if result.value.is_sign_negative() && result.value.abs() < 1.0e-12 {
            result.converged = true;
            break;
        }
    }

    result
}
