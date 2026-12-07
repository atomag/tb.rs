use tb_core::error::{Error, Result};
use tb_core::lapack;
use ndarray::{s, Array1, Array2};

#[derive(Debug, Clone)]
pub struct DiisCoefficientSolver {
    max_vectors: usize,
    b_workspace: Array2<f64>,
    rhs_workspace: Array1<f64>,
}

impl DiisCoefficientSolver {
    pub fn new(max_vectors: usize) -> Self {
        let max_vectors = max_vectors.max(1);
        Self {
            max_vectors,
            b_workspace: Array2::zeros((max_vectors + 1, max_vectors + 1)),
            rhs_workspace: Array1::zeros(max_vectors + 1),
        }
    }

    pub fn solve_with_ridge(
        &mut self,
        errors: &[Array1<f64>],
        ridge: f64,
    ) -> Result<Array1<f64>> {
        validate_error_dimensions(errors)?;
        self.solve_with_gram(errors.len(), ridge, |i, j| errors[i].dot(&errors[j]))
    }

    pub fn solve_with_gram(
        &mut self,
        n: usize,
        ridge: f64,
        mut dot: impl FnMut(usize, usize) -> f64,
    ) -> Result<Array1<f64>> {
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

        {
            let mut b = self.b_workspace.slice_mut(s![..n + 1, ..n + 1]);
            b.fill(0.0);
            for i in 0..n {
                for j in 0..n {
                    b[[i, j]] = dot(i, j);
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

        let system = self.b_workspace.slice(s![..n + 1, ..n + 1]).to_owned();
        let rhs = self.rhs_workspace.slice(s![..n + 1]).to_owned();
        let solution = lapack::solve_linear(&system, &rhs).map_err(|error| {
            if std::env::var_os("TB_DEBUG_FOCK_DIIS").is_some() {
                eprintln!("DBG_DIIS_SINGULAR n={n} ridge={ridge:e} system={system:?} rhs={rhs:?}");
            }
            error
        })?;
        Ok(solution.slice(s![..n]).to_owned())
    }


    /// Preserve ordinary LU coefficients; quotient only exactly duplicated
    /// histories when that solve reports a singular augmented system.
    pub fn solve_fock_with_gram(
        &mut self,
        n: usize,
        dot: impl FnMut(usize, usize) -> f64,
    ) -> Result<Array1<f64>> {
        let outcome = self.solve_with_gram(n, 0.0, dot);
        match outcome {
            Ok(coefficients) => {
                if !coefficients.iter().all(|value| value.is_finite())
                    || !self
                        .b_workspace
                        .slice(s![..n + 1, ..n + 1])
                        .iter()
                        .all(|value| value.is_finite())
                {
                    return Err(Error::Numerical("nonfinite Fock DIIS system".into()));
                }
                Ok(coefficients)
            }
            Err(Error::Numerical(message))
                if message.contains("solve_linear: LU decomposition failed") =>
            {
                let system = self.b_workspace.slice(s![..n + 1, ..n + 1]).to_owned();
                let rhs = self.rhs_workspace.slice(s![..n + 1]).to_owned();
                let solution = solve_duplicate_diis_histories(&system, &rhs)?;
                Ok(solution.slice(s![..n]).to_owned())
            }
            Err(error) => Err(error),
        }
    }

    pub fn reset(&mut self) {
        self.b_workspace.fill(0.0);
        self.rhs_workspace.fill(0.0);
    }
}


/// Exact quotient of the released augmented DIIS equations B c + lambda = 0,
/// sum(c) = 1 (see released_mno2_diis_gram_uses_dgetrf_dgetrs_solution).
/// The captured tight Li cycle-6 system duplicates cycle-5's last history:
/// target/public-li-certificate-20261002/tight-li-cpu-red-gram.json.
/// Keep the first identical row/column; a removed coefficient is exactly zero.
/// This changes neither the quadratic objective nor its affine constraint.
/// There is no ridge, approximate rank decision, or acceptance-threshold change.
fn solve_duplicate_diis_histories(system: &Array2<f64>, rhs: &Array1<f64>) -> Result<Array1<f64>> {
    let size = system.nrows();
    if size < 2 || system.ncols() != size || rhs.len() != size {
        return Err(Error::InvalidInput(
            "invalid Fock DIIS augmented system".into(),
        ));
    }
    if !system
        .iter()
        .chain(rhs.iter())
        .all(|value| value.is_finite())
    {
        return Err(Error::Numerical("nonfinite Fock DIIS system".into()));
    }
    let n = size - 1;
    let mut retained: Vec<usize> = Vec::with_capacity(size);
    for row in 0..n {
        let duplicate = retained.iter().any(|&other| {
            rhs[row] == rhs[other]
                && (0..size).all(|column| {
                    system[[row, column]] == system[[other, column]]
                        && system[[column, row]] == system[[column, other]]
                })
        });
        if !duplicate {
            retained.push(row);
        }
    }
    if retained.len() == n {
        if let Some(zero_row) = (0..n).rev().find(|&r| {
            rhs[r] == 0.0
                && (0..n).all(|c| system[[r, c]] == 0.0 && system[[c, r]] == 0.0)
        }) {
            retained.clear();
            retained.push(zero_row);
        } else {
            return Err(Error::Numerical(
                "singular Fock DIIS system has no exact duplicate histories".into(),
            ));
        }
    }
    retained.push(n);
    let reduced = Array2::from_shape_fn((retained.len(), retained.len()), |(i, j)| {
        system[[retained[i], retained[j]]]
    });
    let reduced_rhs = Array1::from_iter(retained.iter().map(|&i| rhs[i]));
    let reduced_solution = match lapack::solve_linear(&reduced, &reduced_rhs) {
        Ok(sol) => sol,
        Err(err) => {
            if let Some(zero_idx) = (0..retained.len() - 1).rev().find(|&idx| {
                let r = retained[idx];
                rhs[r] == 0.0
                    && (0..n).all(|c| system[[r, c]] == 0.0 && system[[c, r]] == 0.0)
            }) {
                let zero_row = retained[zero_idx];
                retained.clear();
                retained.push(zero_row);
                retained.push(n);
                let red2 = Array2::from_shape_fn((2, 2), |(i, j)| {
                    system[[retained[i], retained[j]]]
                });
                let rhs2 = Array1::from_iter(retained.iter().map(|&i| rhs[i]));
                lapack::solve_linear(&red2, &rhs2)?
            } else {
                return Err(err);
            }
        }
    };
    let mut solution = Array1::zeros(size);
    for (&row, &value) in retained.iter().zip(reduced_solution.iter()) {
        solution[row] = value;
    }
    if !solution.iter().all(|value| value.is_finite()) {
        return Err(Error::Numerical(
            "nonfinite reduced Fock DIIS solution".into(),
        ));
    }
    // Certify every ORIGINAL equation, including sum(c)=1, with a
    // dimensionless backward-error bound. Row/solution scaling prevents
    // overflow and makes the certificate independent of Gram magnitude.
    let solution_scale = solution.iter().fold(1.0_f64, |a, b| a.max(b.abs()));
    for row in 0..size {
        let row_scale = system
            .row(row)
            .iter()
            .fold(rhs[row].abs(), |a, b| a.max(b.abs()));
        if row_scale == 0.0 {
            continue;
        }
        let target = (rhs[row] / row_scale) / solution_scale;
        let mut value = 0.0;
        let mut magnitude = target.abs();
        for column in 0..size {
            let term = (system[[row, column]] / row_scale) * (solution[column] / solution_scale);
            value += term;
            magnitude += term.abs();
        }
        if (value - target).abs() > 64.0 * size as f64 * f64::EPSILON * magnitude {
            return Err(Error::Numerical(
                "exact-duplicate Fock DIIS solution failed original equations".into(),
            ));
        }
    }
    if std::env::var_os("TB_DEBUG_FOCK_DIIS").is_some() {
        eprintln!(
            "DBG_DIIS_EXACT_DUPLICATES histories={n} retained={}",
            retained.len() - 1
        );
    }
    Ok(solution)
}

pub fn coefficient_abs_sum(coefficients: &Array1<f64>) -> f64 {
    coefficients.iter().map(|value| value.abs()).sum()
}

pub struct DiisGuardConfig<'a> {
    pub coefficient_cap: f64,
    pub gap_factor: f64,
    pub ridge_gap: f64,
    pub ridge_attempts: usize,
    pub continue_after_zero_ridge_error: bool,
    pub label: &'a str,
}

pub fn solve_guarded_coefficients(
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
    fn fock_diis_exact_duplicate_quotient_contracts() {
        let mut solver = DiisCoefficientSolver::new(4);
        let normal = solver
            .solve_with_gram(2, 0.0, |i, j| f64::from(i == j))
            .unwrap();
        let fock = solver
            .solve_fock_with_gram(2, |i, j| f64::from(i == j))
            .unwrap();
        assert_eq!(normal, fock);
        assert!(solver.solve_with_gram(3, 0.0, |_, _| 0.0).is_err());
        for scale in [0.0, 1e-200, 1e-20, 1.0, 1e20, 1e200] {
            let coefficients = solver.solve_fock_with_gram(3, |_, _| scale).unwrap();
            assert_eq!(coefficients, array![1.0, 0.0, 0.0]);
            assert_eq!(coefficients.sum(), 1.0);
        }
        assert!(solver
            .solve_fock_with_gram(3, |i, j| ((i + 1) * (j + 1)) as f64)
            .is_err());
        assert!(solver.solve_fock_with_gram(2, |_, _| f64::NAN).is_err());
        assert!(solver.solve_fock_with_gram(0, |_, _| 0.0).is_err());
        assert!(solver.solve_fock_with_gram(5, |_, _| 0.0).is_err());
        let system = array![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        assert!(solve_duplicate_diis_histories(&system, &array![0.0, 1.0, 1.0]).is_err());
        assert!(solve_duplicate_diis_histories(&system, &array![0.0, f64::INFINITY, 1.0]).is_err());
    }

    #[test]
    fn fock_diis_exact_duplicate_quotient_replays_tight_li_cycle_six() {
        let gram = array![
            [
                0.010286052708098566,
                0.008228842166478843,
                2.729947348006428e-16,
                2.729947348006428e-16
            ],
            [
                0.008228842166478843,
                0.006583073733183066,
                2.1839578784051396e-16,
                2.1839578784051396e-16
            ],
            [
                2.729947348006428e-16,
                2.1839578784051396e-16,
                8.248535004537016e-30,
                8.248535004537016e-30
            ],
            [
                2.729947348006428e-16,
                2.1839578784051396e-16,
                8.248535004537016e-30,
                8.248535004537016e-30
            ],
        ];
        let mut solver = DiisCoefficientSolver::new(4);
        assert!(solver.solve_with_gram(4, 0.0, |i, j| gram[[i, j]]).is_err());
        let previous = solver.solve_with_gram(3, 0.0, |i, j| gram[[i, j]]).unwrap();
        let actual = solver.solve_fock_with_gram(4, |i, j| gram[[i, j]]).unwrap();
        assert_eq!(actual.slice(s![..3]), previous.view());
        assert_eq!(actual[3], 0.0);
        assert!((actual.sum() - 1.0).abs() < 1e-14);
        let residual = gram.dot(&actual);
        assert!(residual.iter().all(|v| v.abs() < 1e-16));
        solver.reset();
        assert_eq!(
            solver.solve_fock_with_gram(2, |_, _| 0.0).unwrap(),
            array![1.0, 0.0]
        );
        let h2_cycle5_gram = array![
            [0.03693749658606228, 0.029549997268849826, 0.0],
            [0.029549997268849826, 0.02363999781507986, 0.0],
            [0.0, 0.0, 0.0],
        ];
        assert_eq!(
            solver
                .solve_fock_with_gram(3, |i, j| h2_cycle5_gram[[i, j]])
                .unwrap(),
            array![0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn diis_coefficients_minimize_orthogonal_errors() {
        for n in [2usize, 8] {
            let mut solver = DiisCoefficientSolver::new(n.max(4));
            let errors = (0..n)
                .map(|row| Array1::from_shape_fn(n, |column| f64::from(row == column)))
                .collect::<Vec<_>>();

            let coeffs = solver.solve_with_ridge(&errors, 0.0).unwrap();

            assert_eq!(coeffs.len(), n);
            for coefficient in coeffs.iter() {
                assert!((coefficient - 1.0 / n as f64).abs() < 1.0e-14);
            }
            assert!((coefficient_abs_sum(&coeffs) - 1.0).abs() < 1.0e-14);
        }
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
