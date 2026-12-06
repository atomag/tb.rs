//! Partial eigenvalue decomposition for symmetric matrices
//!
//! Uses the translated DSYEVR selected-index path, reducing the
//! tridiagonal solve and back-transform to the requested low roots.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};

use super::dstemr::EigenRange;
use super::dsyevr::{dsyevr_with_range_and_scratch, DsyevrScratch};

/// Compute the lowest `k` eigenpairs of a symmetric matrix.
///
/// This uses the in-tree Rust translation of LAPACK DSYEVR with a
/// LAPACK-compatible 1-based inclusive index range.
///
/// # Arguments
/// * `matrix` - Symmetric matrix (only upper triangle is used)
/// * `k` - Number of lowest eigenpairs to compute
///
/// # Returns
/// * `eigenvalues` - Lowest k eigenvalues in ascending order
/// * `eigenvectors` - Corresponding eigenvectors as columns
pub fn symmetric_partial_eigenpairs_upper(
    matrix: &Array2<Real>,
    k: usize,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symmetric_partial_eigenpairs_upper: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }
    let k = k.min(n);
    if k == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((n, 0))));
    }

    let mut work = matrix.to_owned();
    let mut scratch = DsyevrScratch::new();
    let (found, eigenvalues, eigenvectors) = dsyevr_with_range_and_scratch(
        'V',
        EigenRange::Index { il: 1, iu: k },
        'U',
        &mut work,
        &mut scratch,
        usize::MAX,
    )?;
    if found != k {
        return Err(Error::Numerical(format!(
            "symmetric_partial_eigenpairs_upper: DSYEVR returned {found} eigenpairs but {k} were requested"
        )));
    }

    Ok((eigenvalues, eigenvectors))
}

/// Compute upper-symmetric eigenpairs whose eigenvalues are in `(vl, vu]`.
///
/// This follows LAPACK's value-range convention and uses the translated DSYEVR
/// path used by the selected-index routine.
pub fn symmetric_eigenpairs_upper_in_value_range(
    matrix: &Array2<Real>,
    vl: Real,
    vu: Real,
) -> Result<(Array1<Real>, Array2<Real>)> {
    symmetric_partial_eigenpairs_upper_in_value_range(matrix, usize::MAX, vl, vu)
}

pub(super) fn symmetric_partial_eigenpairs_upper_in_value_range(
    matrix: &Array2<Real>,
    k: usize,
    vl: Real,
    vu: Real,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symmetric_eigenpairs_upper_in_value_range: matrix must be square".to_string(),
        ));
    }
    if vl.is_nan() || vu.is_nan() || vl >= vu {
        return Err(Error::InvalidInput(format!(
            "symmetric_eigenpairs_upper_in_value_range: invalid value range VL={vl} VU={vu}"
        )));
    }

    let n = matrix.nrows();
    if n == 0 || k == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((n, 0))));
    }

    let mut work = matrix.to_owned();
    let mut scratch = DsyevrScratch::new();
    let (_found, eigenvalues, eigenvectors) = dsyevr_with_range_and_scratch(
        'V',
        EigenRange::Value { vl, vu },
        'U',
        &mut work,
        &mut scratch,
        k,
    )?;

    Ok((eigenvalues, eigenvectors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn bounded_value_range_preserves_open_left_closed_right_and_count() {
        for scale in [1.0e-240, 1.0, 1.0e240] {
            let diagonal = [-3.0, -1.0, 0.0, 0.0, 0.5, 0.5, 1.0, 2.0];
            let mut matrix = Array2::zeros((diagonal.len(), diagonal.len()));
            for i in 0..diagonal.len() {
                matrix[[i, i]] = scale * diagonal[i];
                for j in 0..i {
                    matrix[[i, j]] = Real::NAN;
                }
            }
            for k in [0, 1, 2, 3, 5, usize::MAX] {
                let (values, vectors) =
                    symmetric_partial_eigenpairs_upper_in_value_range(&matrix, k, 0.0, scale)
                        .unwrap();
                let expected = [0.5, 0.5, 1.0];
                assert_eq!(values.len(), k.min(expected.len()));
                assert_eq!(vectors.dim(), (diagonal.len(), values.len()));
                for j in 0..values.len() {
                    assert!(
                        (values[j] / scale - expected[j]).abs() < 1.0e-13,
                        "scale={scale:e} k={k} index={j} value={:e} expected={:e}",
                        values[j] / scale,
                        expected[j]
                    );
                    for i in 0..diagonal.len() {
                        assert!(
                            ((diagonal[i] - values[j] / scale) * vectors[[i, j]]).abs() < 1.0e-12
                        );
                    }
                }
            }
        }
        let single = array![[2.0]];
        assert_eq!(
            symmetric_partial_eigenpairs_upper_in_value_range(&single, 1, 0.0, 2.0)
                .unwrap()
                .0
                .len(),
            1
        );
        assert!(
            symmetric_partial_eigenpairs_upper_in_value_range(&single, 1, 2.0, 3.0)
                .unwrap()
                .0
                .is_empty()
        );
        assert!(
            symmetric_partial_eigenpairs_upper_in_value_range(&single, 1, Real::NAN, 3.0).is_err()
        );
        assert_eq!(
            symmetric_partial_eigenpairs_upper_in_value_range(&Array2::zeros((0, 0)), 2, 0.0, 1.0)
                .unwrap()
                .1
                .dim(),
            (0, 0)
        );
    }

    #[test]
    fn bounded_value_range_matches_dense_spectrum_with_clustered_roots() {
        let n = 64;
        let q = Array2::from_shape_fn((n, n), |(i, j)| {
            let factor = if j == 0 {
                (1.0 / n as Real).sqrt()
            } else {
                (2.0 / n as Real).sqrt()
            };
            factor * (std::f64::consts::PI * (i as Real + 0.5) * j as Real / n as Real).cos()
        });
        let diagonal: Vec<Real> = (0..n)
            .map(|i| {
                if i < 6 {
                    -0.5 + i as Real * 0.02
                } else if i < 12 {
                    0.2 + (i - 6) as Real * 1.0e-7
                } else {
                    0.4 + (i - 12) as Real * 0.03
                }
            })
            .collect();
        let mut matrix = Array2::from_shape_fn((n, n), |(i, j)| {
            (0..n)
                .map(|k| q[[i, k]] * diagonal[k] * q[[j, k]])
                .sum::<Real>()
        });
        for i in 0..n {
            for j in 0..i {
                matrix[[i, j]] = Real::NAN;
            }
        }
        let (reference, _) =
            symmetric_eigenpairs_upper_in_value_range(&matrix, -0.45, 0.75).unwrap();
        for k in [1, 4, 10, 20] {
            let (values, vectors) =
                symmetric_partial_eigenpairs_upper_in_value_range(&matrix, k, -0.45, 0.75).unwrap();
            assert_eq!(values.len(), k.min(reference.len()));
            assert_eq!(vectors.dim(), (n, values.len()));
            for j in 0..values.len() {
                assert!((values[j] - reference[j]).abs() < 1.0e-12);
                let mut residual = 0.0;
                for i in 0..n {
                    let product: Real = (0..n)
                        .map(|p| matrix[[i.min(p), i.max(p)]] * vectors[[p, j]])
                        .sum();
                    residual += (product - values[j] * vectors[[i, j]]).powi(2);
                }
                assert!(residual.sqrt() < 1.0e-11);
                for p in 0..values.len() {
                    let dot: Real = (0..n).map(|i| vectors[[i, j]] * vectors[[i, p]]).sum();
                    let expected = if j == p { 1.0 } else { 0.0 };
                    assert!((dot - expected).abs() < 1.0e-10);
                }
            }
        }
    }

    fn symmetric_test_matrix() -> Array2<Real> {
        // A symmetric matrix with known eigenvalues
        // This is a tridiagonal matrix for easier debugging
        // Eigenvalues should be approximately: 0.2679, 1.0000, 2.0000, 5.7320
        array![
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
        ]
    }

    #[test]
    fn test_partial_eigenvalues_match_full() {
        let a = symmetric_test_matrix();
        let n = a.nrows();

        // Known eigenvalues for this test matrix (from numpy)
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];

        // Compute partial decomposition for all eigenvalues
        let (vals_partial, _vecs_partial) = symmetric_partial_eigenpairs_upper(&a, n).unwrap();

        // Should match expected values
        for i in 0..n {
            assert!(
                (expected[i] - vals_partial[i]).abs() < 1e-10,
                "eigenvalue {} mismatch: expected {} vs got {}",
                i,
                expected[i],
                vals_partial[i]
            );
        }
    }

    #[test]
    fn test_partial_eigenvalues_lowest_k() {
        let a = symmetric_test_matrix();

        // Known eigenvalues for this test matrix (from numpy)
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];

        // Compute partial for k=2
        let (vals_partial, vecs_partial) = symmetric_partial_eigenpairs_upper(&a, 2).unwrap();

        // Lowest 2 should match expected
        for i in 0..2 {
            assert!(
                (expected[i] - vals_partial[i]).abs() < 1e-10,
                "partial eigenvalue {} mismatch: expected {} vs got {}",
                i,
                expected[i],
                vals_partial[i]
            );
        }

        // Check orthonormality of partial eigenvectors
        for i in 0..2 {
            for j in 0..2 {
                let dot: Real = (0..4)
                    .map(|k| vecs_partial[[k, i]] * vecs_partial[[k, j]])
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "orthonormality check failed at ({}, {}): {}",
                    i,
                    j,
                    dot
                );
            }
        }
    }

    #[test]
    fn test_value_range_eigenpairs_selects_open_closed_interval() {
        let a = symmetric_test_matrix();

        let (values, vectors) = symmetric_eigenpairs_upper_in_value_range(&a, 1.0, 3.0).unwrap();

        assert_eq!(values.len(), 2);
        assert_eq!(vectors.dim(), (4, 2));
        assert!((values[0] - 1.381966011250105).abs() < 1.0e-10);
        assert!((values[1] - 2.618033988749895).abs() < 1.0e-10);
    }

    #[test]
    fn test_partial_eigenvector_accuracy() {
        // Test that partial eigenvectors satisfy A * v = lambda * v
        let a = symmetric_test_matrix();
        let k = 2;

        let (vals, vecs) = symmetric_partial_eigenpairs_upper(&a, k).unwrap();

        // Check eigenvalue equation for each computed eigenpair
        for j in 0..k {
            let lambda = vals[j];
            let v = vecs.column(j);

            // Compute A * v
            let mut av: Array1<Real> = Array1::zeros(4);
            for i in 0..4 {
                for l in 0..4 {
                    av[i] += a[[i, l]] * v[l];
                }
            }

            // Compute lambda * v
            let lv = v.mapv(|x| x * lambda);

            // Check residual
            let mut residual: Real = 0.0;
            for i in 0..4 {
                residual += (av[i] as Real - lv[i] as Real).abs();
            }
            assert!(
                residual < 1e-10,
                "eigenvalue equation failed for eigenvalue {}: residual = {}",
                j,
                residual
            );
        }
    }
}
