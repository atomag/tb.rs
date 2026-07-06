use crate::error::{Error, Result};
use crate::lapack;
use ndarray::{s, Array1, Array2};

#[derive(Debug, Clone)]
pub(crate) struct DiisCoefficientSolver {
    max_vectors: usize,
    b_workspace: Array2<f64>,
    rhs_workspace: Array1<f64>,
}

impl DiisCoefficientSolver {
    pub(crate) fn new(max_vectors: usize) -> Self {
        let max_vectors = max_vectors.max(1);
        Self {
            max_vectors,
            b_workspace: Array2::zeros((max_vectors + 1, max_vectors + 1)),
            rhs_workspace: Array1::zeros(max_vectors + 1),
        }
    }

    pub(crate) fn solve_with_ridge(
        &mut self,
        errors: &[Array1<f64>],
        ridge: f64,
    ) -> Result<Array1<f64>> {
        let n = errors.len();
        if n == 0 {
            return Err(Error::InvalidInput(
                "DIIS coefficient solve needs at least one history vector".to_string(),
            ));
        }
        if n > self.max_vectors {
            return Err(Error::InvalidInput(format!(
                "DIIS coefficient solve got {n} vectors but workspace holds {}",
                self.max_vectors
            )));
        }
        validate_error_dimensions(errors)?;

        {
            let mut b = self.b_workspace.slice_mut(s![..n + 1, ..n + 1]);
            b.fill(0.0);
            for i in 0..n {
                for j in 0..n {
                    b[[i, j]] = errors[i].dot(&errors[j]);
                }
                b[[i, i]] += ridge.max(0.0);
            }
            for i in 0..n {
                b[[i, n]] = 1.0;
                b[[n, i]] = 1.0;
            }

            let mut rhs = self.rhs_workspace.slice_mut(s![..n + 1]);
            rhs.fill(0.0);
            rhs[n] = 1.0;
        }

        let solution = lapack::solve_linear(
            &self.b_workspace.slice(s![..n + 1, ..n + 1]),
            &self.rhs_workspace.slice(s![..n + 1]),
        )?;
        Ok(solution.slice(s![..n]).to_owned())
    }

    pub(crate) fn reset(&mut self) {
        self.b_workspace.fill(0.0);
        self.rhs_workspace.fill(0.0);
    }
}

pub(crate) fn coefficient_abs_sum(coefficients: &Array1<f64>) -> f64 {
    coefficients.iter().map(|value| value.abs()).sum()
}

pub(crate) struct DiisGuardConfig<'a> {
    pub(crate) coefficient_cap: f64,
    pub(crate) gap_factor: f64,
    pub(crate) ridge_gap: f64,
    pub(crate) ridge_attempts: usize,
    pub(crate) continue_after_zero_ridge_error: bool,
    pub(crate) label: &'a str,
}

pub(crate) fn solve_guarded_coefficients(
    solver: &mut DiisCoefficientSolver,
    errors: &[Array1<f64>],
    config: DiisGuardConfig<'_>,
) -> Result<Array1<f64>> {
    match solver.solve_with_ridge(errors, 0.0) {
        Ok(coeffs) => {
            let abs_sum = coefficient_abs_sum(&coeffs);
            if abs_sum.is_finite() && abs_sum <= config.coefficient_cap {
                return Ok(coeffs);
            }
        }
        Err(err) if !config.continue_after_zero_ridge_error => return Err(err),
        Err(_) => {}
    }

    let s = config.gap_factor;
    let mut ridge = (config.ridge_gap * (1.0 - s).powi(2)).max(1.0e-14);
    let cap = (16.0 + s * (config.coefficient_cap - 16.0)).min(config.coefficient_cap);
    for _ in 0..config.ridge_attempts {
        let coeffs = solver.solve_with_ridge(errors, ridge)?;
        let abs_sum = coefficient_abs_sum(&coeffs);
        if abs_sum.is_finite() && abs_sum <= cap {
            return Ok(coeffs);
        }
        ridge *= 100.0;
    }
    Err(Error::InvalidInput(format!(
        "{} coefficient guard rejected ill-conditioned history",
        config.label
    )))
}

fn validate_error_dimensions(errors: &[Array1<f64>]) -> Result<()> {
    let expected = errors
        .first()
        .map(|error| error.len())
        .ok_or_else(|| Error::InvalidInput("empty DIIS error history".to_string()))?;
    for (idx, error) in errors.iter().enumerate() {
        if error.len() != expected {
            return Err(Error::InvalidInput(format!(
                "DIIS error vector {idx} dimension {} does not match expected {expected}",
                error.len()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn diis_coefficients_minimize_orthogonal_errors() {
        let mut solver = DiisCoefficientSolver::new(4);
        let errors = vec![array![1.0, 0.0], array![0.0, 1.0]];

        let coeffs = solver.solve_with_ridge(&errors, 0.0).unwrap();

        assert!((coeffs[0] - 0.5).abs() < 1.0e-14);
        assert!((coeffs[1] - 0.5).abs() < 1.0e-14);
        assert!((coefficient_abs_sum(&coeffs) - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn diis_coefficients_reject_mismatched_error_dimensions() {
        let mut solver = DiisCoefficientSolver::new(4);
        let errors = vec![array![1.0, 0.0], array![0.0, 1.0, 2.0]];

        let message = solver
            .solve_with_ridge(&errors, 0.0)
            .unwrap_err()
            .to_string();

        assert!(message.contains("dimension"));
    }

    #[test]
    fn guarded_coefficients_can_regularize_singular_history() {
        let mut solver = DiisCoefficientSolver::new(4);
        let errors = vec![array![1.0], array![1.0]];

        let coeffs = solve_guarded_coefficients(
            &mut solver,
            &errors,
            DiisGuardConfig {
                coefficient_cap: 2.0,
                gap_factor: 0.0,
                ridge_gap: 1.0e-8,
                ridge_attempts: 2,
                continue_after_zero_ridge_error: true,
                label: "test DIIS",
            },
        )
        .unwrap();

        assert!((coeffs[0] + coeffs[1] - 1.0).abs() < 1.0e-10);
    }
}
