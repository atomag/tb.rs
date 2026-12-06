use super::{factor_dense, DenseLowerFactor, MetricFactor};
use crate::IntegralError;
use std::sync::OnceLock;

fn packed_lower_index(row: usize, column: usize) -> usize {
    row * (row + 1) / 2 + column
}

fn fixture_lower(packed: &[f64], n: usize) -> DenseLowerFactor {
    DenseLowerFactor::from_fn(n, n, |r, c| {
        if r < c {
            0.
        } else {
            packed[packed_lower_index(r, c)]
        }
    })
}
fn fixture_factor(packed: &[f64], n: usize) -> Result<DenseLowerFactor, IntegralError> {
    let mut matrix = fixture_lower(packed, n);
    factor_dense(&mut matrix)
        .map_err(|e| e.into_error(&mut matrix, |m| *m = fixture_lower(packed, n)))?;
    Ok(matrix)
}

#[test]
fn blocked_metric_factor_matches_the_pyscf_dense_cholesky_contract() {
    // Source pair: `pyscf/df/incore.py::cholesky_eri` calls
    // `scipy.linalg.cholesky(j2c, lower=True)` for this SPD metric.
    let packed = vec![
        4.0, // row 0
        1.0, 5.0, // row 1
        -0.5, 0.75, 3.0, // row 2
        0.25, -0.4, 0.6, 2.5, // row 3
    ];
    let lower = fixture_factor(&packed, 4).expect("PySCF-shaped metric factor");
    for row in 0..4 {
        for column in 0..4 {
            let reconstructed = (0..=row.min(column))
                .map(|inner| lower[(row, inner)] * lower[(column, inner)])
                .sum::<f64>();
            let expected = packed[packed_lower_index(row.max(column), row.min(column))];
            assert!(
                (reconstructed - expected).abs() <= 1.0e-13,
                "blocked metric reconstruction failed at ({row}, {column})"
            );
        }
    }
}

#[test]
fn cholesky_snapshot_matches_forward_triangular_solves() {
    let packed = vec![
        4.0, // row 0
        1.0, 5.0, // row 1
        -0.5, 0.75, 3.0, // row 2
        0.25, -0.4, 0.6, 2.5, // row 3
    ];
    let factor = MetricFactor {
        lower: fixture_factor(&packed, 4).unwrap(),
        naux: 4,
        inverse_2_norm_bound: OnceLock::new(),
        diagonal_shift: 0.0,
        regularized: false,
    };

    let snapshot = factor.cholesky_snapshot();
    for column in 0..4 {
        let mut expected = vec![0.0; 4];
        expected[column] = 1.0;
        factor
            .forward_solve_batch_in_place(&mut expected, 1)
            .expect("forward triangular solve");
        let mut actual = vec![0.0; 4];
        actual[column] = 1.0;
        for row in 0..4 {
            let row_offset = row * (row + 1) / 2;
            for previous in 0..row {
                let index = row_offset + previous;
                let lower = f64::from(snapshot.lower_high[index])
                    + f64::from(snapshot.lower_low[index])
                    + f64::from(snapshot.lower_tail[index]);
                actual[row] -= lower * actual[previous];
            }
            let diagonal = f64::from(snapshot.lower_high[row_offset + row])
                + f64::from(snapshot.lower_low[row_offset + row])
                + f64::from(snapshot.lower_tail[row_offset + row]);
            actual[row] /= diagonal;
            assert!(
                (actual[row] - expected[row]).abs() <= 2.0e-14,
                "forward solve mismatch at ({row}, {column})"
            );
        }
    }
}

#[test]
fn regularized_metric_success_skips_discarded_pivot_diagnostics() {
    let shell = crate::Shell::new(0, [0.0; 3], vec![1.0], vec![1.0]).unwrap();
    let basis = crate::Basis::new(vec![shell.clone(), shell]);
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| calls.set(0));
    let factor = basis
        .factor_coulomb_metric_with_regularization(super::MetricRegularization::default())
        .expect("duplicate auxiliary shells are recoverable by the existing shift");
    assert!(factor.regularized);
    assert!(factor.diagonal_shift > 0.0);
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    let full = basis.eri_2c();
    let mut shifted = vec![full[0], full[2], full[3]];
    for row in 0..2 {
        shifted[packed_lower_index(row, row)] += factor.diagonal_shift;
    }
    let reference = fixture_factor(&shifted, 2).unwrap();
    for row in 0..2 {
        for column in 0..2 {
            assert_eq!(
                factor.lower[(row, column)].to_bits(),
                reference[(row, column)].to_bits()
            );
        }
    }
}

#[test]
fn deferred_metric_failure_preserves_terminal_diagnostics() {
    let metric = [1.0, 2.0, 1.0];
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| calls.set(0));
    let mut matrix = fixture_lower(&metric, 2);
    let failure = factor_dense(&mut matrix).unwrap_err();
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    assert_eq!(
        failure.into_error(&mut matrix, |m| *m = fixture_lower(&metric, 2)),
        IntegralError::MetricNotPositiveDefinite {
            pivot: 1,
            value: -3.0
        }
    );
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| assert_eq!(calls.get(), 1));

    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| calls.set(0));
        let failure = fixture_factor(&[value], 1).unwrap_err();
        let IntegralError::MetricNotPositiveDefinite {
            pivot,
            value: actual,
        } = failure
        else {
            panic!("unexpected error");
        };
        assert_eq!(pivot, 0);
        assert_eq!(actual.to_bits(), value.to_bits());
        super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    }
}

#[test]
fn unregularized_duplicate_metric_returns_original_failure() {
    let shell = crate::Shell::new(0, [0.0; 3], vec![1.0], vec![1.0]).unwrap();
    let basis = crate::Basis::new(vec![shell.clone(), shell]);
    let full = basis.eri_2c();
    let metric = [full[0], full[2], full[3]];
    let expected = fixture_factor(&metric, 2).unwrap_err();
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| calls.set(0));
    let actual = basis
        .factor_coulomb_metric_with_regularization(super::MetricRegularization::none())
        .unwrap_err();
    assert_eq!(actual, expected);
    super::PIVOT_DIAGNOSTIC_CALLS.with(|calls| assert_eq!(calls.get(), 1));
}

#[test]
fn blocked_metric_factor_reports_the_failed_schur_pivot() {
    let packed = vec![1.0, 2.0, 1.0];
    let error = fixture_factor(&packed, 2).expect_err("indefinite metric must fail");
    assert_eq!(
        error,
        IntegralError::MetricNotPositiveDefinite {
            pivot: 1,
            value: -3.0,
        }
    );
}
