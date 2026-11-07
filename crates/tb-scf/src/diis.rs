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

/// Reproduce the AVX2 reduction tree used to collect the released Fock-DIIS
/// Gram matrix.
///
/// Static boundary `tblite_scf_mixer_diis_mp_collect_.V` in released ELF
/// SHA-256 `1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`
/// uses four independent four-lane FMA accumulators at
/// `0x1d5a279..0x1d5a2a8`, combines them pairwise at
/// `0x1d5a2b8..0x1d5a2c0`, and then performs the 4->2->1 lane reduction at
/// `0x1d5a2c8..0x1d5a2d6`.  The remaining four-wide blocks use separate
/// multiply/add instructions at `0x1d5a353..0x1d5a37b`, followed by a scalar
/// tail.  Released allocatable error vectors are 32-byte aligned, so their
/// alignment prefix is empty; model that stable boundary explicitly instead
/// of making the result depend on the native Rust allocation address.
#[cfg(test)]
fn dot_released_fock_avx2(lhs: &Array1<f64>, rhs: &Array1<f64>) -> f64 {
    debug_assert_eq!(lhs.len(), rhs.len());
    let len = lhs.len();
    if len < 29 {
        let mut sum = 0.0;
        for index in 0..len {
            sum += lhs[index] * rhs[index];
        }
        return sum;
    }

    let main_end = len & !15;
    let mut accumulators = [[0.0_f64; 4]; 4];
    for base in (0..main_end).step_by(16) {
        for group in 0..4 {
            for lane in 0..4 {
                let index = base + 4 * group + lane;
                accumulators[group][lane] =
                    lhs[index].mul_add(rhs[index], accumulators[group][lane]);
            }
        }
    }

    let mut lanes = [0.0_f64; 4];
    for lane in 0..4 {
        lanes[lane] = (accumulators[0][lane] + accumulators[1][lane])
            + (accumulators[2][lane] + accumulators[3][lane]);
    }
    let mut sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);

    let vector_tail_end = main_end + ((len - main_end) & !3);
    if vector_tail_end > main_end {
        lanes = [sum, 0.0, 0.0, 0.0];
        for base in (main_end..vector_tail_end).step_by(4) {
            for lane in 0..4 {
                lanes[lane] += lhs[base + lane] * rhs[base + lane];
            }
        }
        sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }
    for index in vector_tail_end..len {
        sum += lhs[index] * rhs[index];
    }
    sum
}

/// Dispatch the released Fock-DIIS coefficient solve without extrapolating a
/// captured kernel beyond its proven dimension.
///
/// The released TbO2Cl2 boundary below proves the MKL small-kernel order only
/// for the full seven-vector history, whose augmented system is 8x8.  Earlier
/// histories dispatch to distinct size-specialized MKL entry points.  Until
/// those entry points are independently pinned, retain the pre-existing Rust
/// coefficient solve for augmented dimensions below eight.  Fock DIIS has a
/// released maximum of seven history vectors, so dimensions above eight are a
/// call-topology error rather than an implicit fallback.
#[cfg(test)]
#[allow(dead_code)]
fn solve_released_fock_diis_lu(system: &Array2<f64>, rhs: &Array1<f64>) -> Result<Array1<f64>> {
    match system.nrows() {
        8 => solve_released_mkl_small_lu(system, rhs),
        0..=7 => lapack::solve_linear(system, rhs),
        n => Err(Error::InvalidInput(format!(
            "released Fock DIIS supports augmented systems through 8x8, got {n}x{}",
            system.ncols()
        ))),
    }
}

/// Solve a DIIS augmented system with the released MKL small-kernel order.
///
/// This is deliberately separate from the checked-in `ref/lapack` translation.
/// The named released-binary capture
/// `var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/
/// z065_tbo2cl2/released_diis_tb_c55_mkl_small_v3.raw.jsonl`
/// (SHA-256 `3aee609c3fa6c81ecdf41e4b7e48b394971a3e5ecfe05e1ada2ff82e4cdadb69`)
/// proves that TbO2Cl2 cycle 55 dispatches the 8x8 factorization and solve to
/// `mkl_lapack_ps_avx2_dgetrf_small` at `0x22ae300` and
/// `mkl_lapack_ps_avx2_dgetrs_small` at `0x29951c0`. Those released kernels
/// use right-looking unblocked LU with reciprocal column scaling and fused
/// Schur/triangular updates. The fused order is observable on this captured
/// ill-conditioned system, so it is binary behavior, not a paper-theory term.
#[cfg(test)]
#[allow(dead_code)]
fn solve_released_mkl_small_lu(system: &Array2<f64>, rhs: &Array1<f64>) -> Result<Array1<f64>> {
    if rhs.len() != system.nrows() {
        return Err(Error::InvalidInput(
            "released small LU system and rhs dimensions differ".to_string(),
        ));
    }
    let (factors, pivots) = factor_released_mkl_small_lu(system)?;
    Ok(solve_released_mkl_small_factors(&factors, &pivots, rhs))
}

#[cfg(test)]
#[allow(dead_code)]
fn factor_released_mkl_small_lu(system: &Array2<f64>) -> Result<(Array2<f64>, Vec<usize>)> {
    if system.nrows() != system.ncols() {
        return Err(Error::InvalidInput(
            "released small LU requires a square system".to_string(),
        ));
    }
    let n = system.nrows();
    if n > 8 {
        return Err(Error::InvalidInput(format!(
            "released DIIS small LU supports at most 8 rows, got {n}"
        )));
    }

    let mut factors = system.to_owned();
    let mut pivots = vec![0_usize; n];
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = factors[[k, k]].abs();
        for row in (k + 1)..n {
            let candidate_abs = factors[[row, k]].abs();
            if candidate_abs > pivot_abs {
                pivot = row;
                pivot_abs = candidate_abs;
            }
        }
        pivots[k] = pivot + 1;
        if pivot_abs == 0.0 {
            return Err(Error::Numerical(format!(
                "released DIIS small LU has a zero pivot at row {}",
                k + 1
            )));
        }
        if pivot != k {
            for col in 0..n {
                factors.swap((k, col), (pivot, col));
            }
        }
        if k + 1 == n {
            continue;
        }

        let reciprocal = 1.0 / factors[[k, k]];
        for row in (k + 1)..n {
            factors[[row, k]] *= reciprocal;
        }
        for col in (k + 1)..n {
            let upper = factors[[k, col]];
            for row in (k + 1)..n {
                factors[[row, col]] = (-factors[[row, k]]).mul_add(upper, factors[[row, col]]);
            }
        }
    }

    Ok((factors, pivots))
}

#[cfg(test)]
#[allow(dead_code)]
fn solve_released_mkl_small_factors(
    factors: &Array2<f64>,
    pivots: &[usize],
    rhs: &Array1<f64>,
) -> Array1<f64> {
    let n = factors.nrows();
    debug_assert_eq!(factors.ncols(), n);
    debug_assert_eq!(pivots.len(), n);
    debug_assert_eq!(rhs.len(), n);
    let mut solution = rhs.to_owned();
    for (row, &pivot) in pivots.iter().enumerate() {
        let pivot = pivot - 1;
        if pivot != row {
            solution.swap(row, pivot);
        }
    }
    for k in 0..n {
        let value = solution[k];
        for row in (k + 1)..n {
            solution[row] = (-factors[[row, k]]).mul_add(value, solution[row]);
        }
    }
    for k in (0..n).rev() {
        solution[k] /= factors[[k, k]];
        let value = solution[k];
        for row in 0..k {
            solution[row] = (-factors[[row, k]]).mul_add(value, solution[row]);
        }
    }
    solution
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
    #![allow(dead_code)]
    use super::*;
    use ndarray::array;
    #[cfg(any(feature = "binary-audit-tests", feature = "diagnostic-tests"))]
    use serde_json::Value;
    #[cfg(any(feature = "binary-audit-tests", feature = "diagnostic-tests"))]
    use std::collections::BTreeMap;
    #[cfg(any(feature = "binary-audit-tests", feature = "diagnostic-tests"))]
    use std::fs;
    #[cfg(any(feature = "binary-audit-tests", feature = "diagnostic-tests"))]
    use std::path::Path;


    #[test]
    fn fock_diis_exact_duplicate_quotient_preserves_normal_lu_and_generic_errors() {
        let mut solver = DiisCoefficientSolver::new(4);
        let normal = solver
            .solve_with_gram(2, 0.0, |i, j| f64::from(i == j))
            .unwrap();
        let fock = solver
            .solve_fock_with_gram(2, |i, j| f64::from(i == j))
            .unwrap();
        assert_eq!(normal, fock);
        assert!(solver.solve_with_gram(3, 0.0, |_, _| 0.0).is_err());
        assert_eq!(
            solver.solve_fock_with_gram(3, |_, _| 0.0).unwrap(),
            array![1.0, 0.0, 0.0]
        );
        assert!(solver
            .solve_fock_with_gram(3, |i, j| ((i + 1) * (j + 1)) as f64)
            .is_err());
        assert!(solver.solve_fock_with_gram(2, |_, _| f64::NAN).is_err());
        assert!(solver.solve_fock_with_gram(0, |_, _| 0.0).is_err());
        assert!(solver.solve_fock_with_gram(5, |_, _| 0.0).is_err());
    }

    #[test]
    fn fock_diis_exact_duplicate_quotient_is_scale_invariant() {
        let mut solver = DiisCoefficientSolver::new(4);
        for scale in [1e-200, 1e-20, 1.0, 1e20, 1e200] {
            let coefficients = solver.solve_fock_with_gram(3, |_, _| scale).unwrap();
            assert_eq!(coefficients, array![1.0, 0.0, 0.0]);
            assert_eq!(coefficients.sum(), 1.0);
        }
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
        let mut solver = DiisCoefficientSolver::new(4);
        let errors = vec![array![1.0, 0.0], array![0.0, 1.0]];

        let coeffs = solver.solve_with_ridge(&errors, 0.0).unwrap();

        assert!((coeffs[0] - 0.5).abs() < 1.0e-14);
        assert!((coeffs[1] - 0.5).abs() < 1.0e-14);
        assert!((coefficient_abs_sum(&coeffs) - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn generic_diis_supports_eight_history_vectors() {
        let mut solver = DiisCoefficientSolver::new(8);
        let errors = (0..8)
            .map(|row| Array1::from_shape_fn(8, |column| f64::from(row == column)))
            .collect::<Vec<_>>();

        let coeffs = solver.solve_with_ridge(&errors, 0.0).unwrap();

        assert_eq!(coeffs.len(), 8);
        for coefficient in coeffs {
            assert!((coefficient - 0.125).abs() < 1.0e-14);
        }
    }

    #[test]
    fn released_fock_dot_matches_avx2_reduction_order() {
        let lhs = Array1::ones(32);
        let mut rhs = Array1::zeros(32);
        rhs[0] = 1.0e16;
        rhs[1] = 1.0;
        rhs[2] = -1.0e16;

        let actual = dot_released_fock_avx2(&lhs, &rhs);

        // `tblite_scf_mixer_diis_mp_collect_.V` at 0x1d5a279--0x1d5a2d6
        // accumulates four AVX2 lanes independently, combines its four vector
        // accumulators pairwise, and only then reduces the lanes.  That order
        // preserves the unit term here; a left-to-right scalar sum loses it.
        assert_eq!(actual.to_bits(), 1.0_f64.to_bits());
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

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: released-capture DIIS/LAPACK recovery audit; run with --features binary-audit-tests
    fn released_mno2_diis_gram_uses_dgetrf_dgetrs_solution() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o13_alignment/mno2_diis_gram.raw.jsonl");
        let mut grams = BTreeMap::new();
        let mut solutions = BTreeMap::new();
        for line in fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
            .lines()
        {
            let record: Value = serde_json::from_str(line).expect("released DIIS JSONL record");
            let cycle = record["cycle"].as_u64().expect("released DIIS cycle") as usize;
            match record["tag"].as_str().expect("released DIIS tag") {
                "O13_MNO2_DIIS_GRAM" => {
                    let shape = record["gram"]["shape"]
                        .as_array()
                        .expect("released Gram shape");
                    assert_eq!(shape[0].as_u64(), Some(8));
                    assert_eq!(shape[1].as_u64(), Some(8));
                    let values = record["gram"]["values"]
                        .as_array()
                        .expect("released Gram values")
                        .iter()
                        .map(|value| value.as_f64().expect("finite released Gram value"))
                        .collect::<Vec<_>>();
                    let gram = Array2::from_shape_fn((8, 8), |(row, col)| values[col * 8 + row]);
                    grams.insert(cycle, gram);
                }
                "O13_MNO2_DIIS_SOLUTION" => {
                    let solution = record["solution"]["values"]
                        .as_array()
                        .expect("released DIIS solution")
                        .iter()
                        .map(|value| value.as_f64().expect("finite released DIIS coefficient"))
                        .collect::<Vec<_>>();
                    solutions.insert(cycle, Array1::from_vec(solution));
                }
                tag => panic!("unexpected released DIIS tag {tag}"),
            }
        }
        assert_eq!(grams.len(), 6, "cycles 18 through 23 Gram captures");
        assert_eq!(solutions.len(), 6, "cycles 18 through 23 solutions");

        for (cycle, gram) in grams {
            let expected = &solutions[&cycle];
            let mut rhs = Array1::zeros(8);
            // The released worker stores -1 in the constraint row/column and
            // solves against a terminal -1.  This is coefficient-equivalent
            // to the Rust +1/+1 convention but preserves the captured linear
            // system exactly for the solver-boundary test.
            rhs[7] = -1.0;
            let actual =
                solve_released_mkl_small_lu(&gram, &rhs).expect("released DIIS Gram solve");
            let max_error = actual
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_error <= 1.0e-12,
                "cycle {cycle} generic LU differs from released DGETRF/DGETRS by {max_error:.3e}"
            );
        }
    }

    #[test]
    #[cfg(feature = "diagnostic-tests")]
    // Opt-in: diagnostic decomposition of the named Fe3O4 cycle-10 DIIS boundary
    fn compare_fe3o4_cycle10_diis_components() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/fe3o4_cycles1_11_diis_x86_A.jsonl");
        let mut records = BTreeMap::new();
        for line in fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
            .lines()
        {
            let record: Value = serde_json::from_str(line).expect("Fe3O4 DIIS JSONL record");
            let cycle = record["cycle"].as_u64().expect("Fe3O4 cycle") as usize;
            let label = record["label"].as_str().expect("Fe3O4 label").to_string();
            records.insert((cycle, label), record);
        }
        let descriptor = |cycle: usize, label: &str, field: &str| -> Vec<f64> {
            records[&(cycle, label.to_string())]["payload"][field]["values"]
                .as_array()
                .unwrap_or_else(|| panic!("Fe3O4 cycle {cycle} {label}.{field}"))
                .iter()
                .map(|value| value.as_f64().expect("finite Fe3O4 value"))
                .collect()
        };

        let mut errors = Vec::new();
        for cycle in 4..=10 {
            let raw = descriptor(cycle, "raw_pre_fock_mixer", "fock");
            let previous_mixed = descriptor(cycle - 1, "solve_input", "fock");
            assert_eq!(raw.len(), previous_mixed.len());
            errors.push(Array1::from_iter(
                raw.into_iter()
                    .zip(previous_mixed)
                    .map(|(raw, previous)| raw - previous),
            ));
        }

        let captured_values = descriptor(10, "diis_gram", "gram");
        assert_eq!(captured_values.len(), 64);
        let captured = Array2::from_shape_fn((8, 8), |(row, col)| captured_values[col * 8 + row]);
        let expected = descriptor(10, "diis_solution", "solution");
        assert_eq!(expected.len(), 8);
        let expected = Array1::from_vec(expected);
        let mut rhs = Array1::zeros(8);
        rhs[7] = -1.0;

        let generic_solution = lapack::solve_linear(&captured, &rhs).unwrap();
        let released_small_solution = solve_released_mkl_small_lu(&captured, &rhs).unwrap();
        let solution_error = |actual: &Array1<f64>| {
            actual
                .iter()
                .zip(&expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max)
        };

        let mut current_gram = Array2::zeros((8, 8));
        let mut released_dot_gram = Array2::zeros((8, 8));
        for row in 0..7 {
            for col in 0..7 {
                current_gram[[row, col]] = errors[row].dot(&errors[col]);
                released_dot_gram[[row, col]] = dot_released_fock_avx2(&errors[row], &errors[col]);
            }
            current_gram[[row, 7]] = -1.0;
            current_gram[[7, row]] = -1.0;
            released_dot_gram[[row, 7]] = -1.0;
            released_dot_gram[[7, row]] = -1.0;
        }
        let matrix_error = |actual: &Array2<f64>| {
            actual
                .iter()
                .zip(captured.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max)
        };
        let current_solution = lapack::solve_linear(&current_gram, &rhs).unwrap();
        let released_dot_solution = lapack::solve_linear(&released_dot_gram, &rhs).unwrap();
        eprintln!(
            "Fe3O4 cycle-10 DIIS component errors: current_gram={:.16e} released_dot_gram={:.16e} captured_generic_solution={:.16e} captured_small_solution={:.16e} current_solution={:.16e} released_dot_solution={:.16e}",
            matrix_error(&current_gram),
            matrix_error(&released_dot_gram),
            solution_error(&generic_solution),
            solution_error(&released_small_solution),
            solution_error(&current_solution),
            solution_error(&released_dot_solution),
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: released-capture bitwise DIIS recovery audit; run with --features binary-audit-tests
    fn released_tb_cycle55_diis_solution_matches_mkl_small_kernel_bitwise() {
        fn decimal_array<'a>(line: &'a str, marker: &str) -> Vec<&'a str> {
            let tail = line
                .split_once(marker)
                .unwrap_or_else(|| panic!("capture marker {marker}"))
                .1;
            let payload = tail.split_once(']').expect("terminated capture array").0;
            if payload.is_empty() {
                Vec::new()
            } else {
                payload.split(',').collect()
            }
        }

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/\
             z065_tbo2cl2/released_diis_tb_c55_mkl_small_v3.raw.jsonl",
        );
        let capture = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let line = |tag: &str| -> &str {
            capture
                .lines()
                .find(|line| line.contains(&format!("\"tag\":\"{tag}\"")))
                .unwrap_or_else(|| panic!("Tb cycle-55 {tag} record"))
        };
        // Parse original decimal lexemes directly. `serde_json::Value::as_f64()`
        // can round long payloads one ULP away from the captured binary value
        // and therefore is not a valid bit oracle.
        let values = decimal_array(line("DIIS_GRAM"), "\"values\":[")
            .into_iter()
            .map(|value| value.parse::<f64>().expect("Tb cycle-55 Gram decimal"))
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 64);
        let gram = Array2::from_shape_fn((8, 8), |(row, col)| values[col * 8 + row]);
        let expected = decimal_array(line("DIIS_SOLUTION"), "\"solution\":[")
            .into_iter()
            .map(|value| value.parse::<f64>().expect("Tb cycle-55 solution decimal"))
            .collect::<Vec<_>>();
        let mut rhs = Array1::zeros(8);
        rhs[7] = -1.0;

        let (actual_factors, actual_pivots) =
            factor_released_mkl_small_lu(&gram).expect("Tb cycle-55 factorization");
        let factor_line = line("DIIS_FACTOR");
        let expected_factor_values = decimal_array(factor_line, "\"values\":[")
            .into_iter()
            .map(|value| value.parse::<f64>().expect("Tb cycle-55 factor decimal"))
            .collect::<Vec<_>>();
        let pivot_tail = factor_line
            .split_once("\"pivots\":")
            .expect("Tb cycle-55 pivot payload")
            .1;
        let expected_pivots = decimal_array(pivot_tail, "\"values\":[")
            .into_iter()
            .map(|value| value.parse::<usize>().expect("Tb cycle-55 pivot integer"))
            .collect::<Vec<_>>();
        assert_eq!(actual_pivots, expected_pivots);
        for col in 0..8 {
            for row in 0..8 {
                let expected = expected_factor_values[col * 8 + row];
                let actual = actual_factors[[row, col]];
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "Tb cycle-55 released small-kernel factor[{row},{col}]: actual={actual:.17e} expected={expected:.17e}"
                );
            }
        }

        let actual = solve_released_mkl_small_lu(&gram, &rhs).expect("Tb cycle-55 DIIS solve");

        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Tb cycle-55 released small-kernel solution[{index}]: actual={actual:.17e} expected={expected:.17e}"
            );
        }
    }

    fn reference_dgetrf2_region(
        factors: &mut Array2<f64>,
        row_start: usize,
        col_start: usize,
        m: usize,
        n: usize,
        pivots: &mut [usize],
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if m == 1 {
            pivots[0] = 1;
            assert_ne!(factors[[row_start, col_start]], 0.0);
            return;
        }
        if n == 1 {
            let mut pivot = 0;
            let mut max_abs = factors[[row_start, col_start]].abs();
            for row in 1..m {
                let value = factors[[row_start + row, col_start]].abs();
                if value > max_abs {
                    pivot = row;
                    max_abs = value;
                }
            }
            pivots[0] = pivot + 1;
            assert_ne!(max_abs, 0.0);
            if pivot != 0 {
                factors.swap((row_start, col_start), (row_start + pivot, col_start));
            }
            let scale = 1.0 / factors[[row_start, col_start]];
            for row in 1..m {
                factors[[row_start + row, col_start]] *= scale;
            }
            return;
        }

        // Exact DGETRF2 recursive split from ref/lapack/SRC/dgetrf2.f.
        let n1 = m.min(n) / 2;
        let n2 = n - n1;
        let (left_pivots, right_pivots) = pivots.split_at_mut(n1);
        reference_dgetrf2_region(factors, row_start, col_start, m, n1, left_pivots);

        // DLASWP on [A12; A22].
        for row in 0..n1 {
            let pivot = left_pivots[row] - 1;
            if pivot != row {
                for col in (col_start + n1)..(col_start + n) {
                    factors.swap((row_start + row, col), (row_start + pivot, col));
                }
            }
        }

        // Reference DTRSM('L','L','N','U') update order for A12.
        for rhs_col in 0..n2 {
            let col = col_start + n1 + rhs_col;
            for k in 0..n1 {
                let value = factors[[row_start + k, col]];
                if value != 0.0 {
                    for row in (k + 1)..n1 {
                        factors[[row_start + row, col]] -=
                            value * factors[[row_start + row, col_start + k]];
                    }
                }
            }
        }

        // Reference DGEMM('N','N') update order for A22.
        for rhs_col in 0..n2 {
            let col = col_start + n1 + rhs_col;
            for k in 0..n1 {
                let temp = -factors[[row_start + k, col]];
                for row in 0..(m - n1) {
                    factors[[row_start + n1 + row, col]] +=
                        temp * factors[[row_start + n1 + row, col_start + k]];
                }
            }
        }

        reference_dgetrf2_region(
            factors,
            row_start + n1,
            col_start + n1,
            m - n1,
            n2,
            right_pivots,
        );
        for pivot in right_pivots.iter_mut() {
            *pivot += n1;
        }

        // DLASWP on A21 after the recursive factorization of A22.
        for row in n1..m.min(n) {
            let pivot = pivots[row] - 1;
            if pivot != row {
                for col in col_start..(col_start + n1) {
                    factors.swap((row_start + row, col), (row_start + pivot, col));
                }
            }
        }
    }

    fn reference_lapack_dgetrf_dgetrs(matrix: &Array2<f64>, rhs: &Array1<f64>) -> Array1<f64> {
        assert_eq!(matrix.nrows(), matrix.ncols());
        assert_eq!(matrix.nrows(), rhs.len());
        let n = matrix.nrows();
        let mut factors = matrix.to_owned();
        let mut pivots = vec![0; n];
        reference_dgetrf2_region(&mut factors, 0, 0, n, n, &mut pivots);

        let mut solution = rhs.to_owned();
        // DGETRS: DLASWP followed by the exact two reference DTRSM update
        // orders, for one right-hand side.
        for (row, &pivot) in pivots.iter().enumerate() {
            let pivot = pivot - 1;
            if pivot != row {
                solution.swap(row, pivot);
            }
        }
        for k in 0..n {
            let value = solution[k];
            if value != 0.0 {
                for row in (k + 1)..n {
                    solution[row] -= value * factors[[row, k]];
                }
            }
        }
        for k in (0..n).rev() {
            if solution[k] != 0.0 {
                solution[k] /= factors[[k, k]];
                let value = solution[k];
                for row in 0..k {
                    solution[row] -= value * factors[[row, k]];
                }
            }
        }
        solution
    }

    #[test]
    #[cfg(feature = "diagnostic-tests")]
    // Opt-in: diagnostic comparison for the named late-DIIS boundary
    fn compare_late_f_element_diis_solvers_to_released_boundary() {
        for (case, relative_path) in [
            (
                "TmO2Cl2",
                "../../var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/z069_tmo2cl2/released_diis_gram_v.raw.jsonl",
            ),
            (
                "TbO2Cl2",
                "../../var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/z065_tbo2cl2/released_diis_gram_v.raw.jsonl",
            ),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path);
            let mut grams = BTreeMap::new();
            let mut solutions = BTreeMap::new();
            for line in fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
                .lines()
            {
                let record: Value =
                    serde_json::from_str(line).expect("released DIIS JSONL record");
                let cycle = record["cycle"].as_u64().expect("released DIIS cycle") as usize;
                match record["tag"].as_str().expect("released DIIS tag") {
                    "O13_F_DIIS_GRAM" => {
                        let values = record["gram"]["values"]
                            .as_array()
                            .expect("released Gram values")
                            .iter()
                            .map(|value| value.as_f64().expect("finite released Gram value"))
                            .collect::<Vec<_>>();
                        assert_eq!(values.len(), 64);
                        grams.insert(
                            cycle,
                            Array2::from_shape_fn((8, 8), |(row, col)| values[col * 8 + row]),
                        );
                    }
                    "O13_F_DIIS_SOLUTION" => {
                        let values = record["solution"]["values"]
                            .as_array()
                            .expect("released solution values")
                            .iter()
                            .map(|value| value.as_f64().expect("finite released solution value"))
                            .collect::<Vec<_>>();
                        assert_eq!(values.len(), 8);
                        solutions.insert(cycle, Array1::from_vec(values));
                    }
                    tag => panic!("unexpected released DIIS tag {tag}"),
                }
            }
            assert_eq!(grams.len(), solutions.len());

            let mut generic_worst = (0_usize, 0.0_f64);
            let mut translated_worst = (0_usize, 0.0_f64);
            let mut reference_worst = (0_usize, 0.0_f64);
            for (cycle, gram) in grams {
                let expected = &solutions[&cycle];
                let mut rhs = Array1::zeros(8);
                rhs[7] = -1.0;
                let generic = lapack::solve_linear(&gram, &rhs).expect("generic LU solve");
                let translated = solve_released_mkl_small_lu(&gram, &rhs)
                    .expect("released small-kernel solve");
                let reference = reference_lapack_dgetrf_dgetrs(&gram, &rhs);
                let generic_error = generic
                    .iter()
                    .zip(expected)
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                let translated_error = translated
                    .iter()
                    .zip(expected)
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                let reference_error = reference
                    .iter()
                    .zip(expected)
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                if generic_error > generic_worst.1 {
                    generic_worst = (cycle, generic_error);
                }
                if translated_error > translated_worst.1 {
                    translated_worst = (cycle, translated_error);
                }
                if reference_error > reference_worst.1 {
                    reference_worst = (cycle, reference_error);
                }
                eprintln!(
                    "{case} cycle {cycle}: generic={generic_error:.16e} translated={translated_error:.16e} reference={reference_error:.16e}"
                );
            }
            eprintln!(
                "{case} worst: generic cycle {} {:.16e}; translated cycle {} {:.16e}; reference cycle {} {:.16e}",
                generic_worst.0,
                generic_worst.1,
                translated_worst.0,
                translated_worst.1,
                reference_worst.0,
                reference_worst.1
            );
        }
    }
}
