//! DSYTD2: Reduce a symmetric matrix to real symmetric tridiagonal form.
//!
//! Translated from LAPACK's `dsytd2.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::daxpy::daxpy;
use super::ddot::ddot;
use super::dlarfg::dlarfg;
use super::dsymv::dsymv;
use super::dsyr2::dsyr2;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;

/// Reduce a real symmetric matrix to tridiagonal form.
///
/// On exit, `d` contains the diagonal of the tridiagonal matrix and `e`
/// contains the first super/sub-diagonal. `tau` stores the Householder scalar
/// factors.
pub(crate) fn dsytd2(
    uplo: char,
    a: &mut Array2<Real>,
    d: &mut [Real],
    e: &mut [Real],
    tau: &mut [Real],
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "DSYTD2: matrix must be square".to_string(),
        ));
    }
    if d.len() != n {
        return Err(Error::InvalidInput(format!(
            "DSYTD2: D length {0} does not match matrix order {1}",
            d.len(),
            n,
        )));
    }

    let offdiag_count = n.saturating_sub(1);
    if e.len() < offdiag_count {
        return Err(Error::InvalidInput(format!(
            "DSYTD2: E length {0} is less than required {1}",
            e.len(),
            offdiag_count,
        )));
    }
    if tau.len() < offdiag_count {
        return Err(Error::InvalidInput(format!(
            "DSYTD2: TAU length {0} is less than required {1}",
            tau.len(),
            offdiag_count,
        )));
    }

    let upper = lsame(uplo, 'U');
    let lower = lsame(uplo, 'L');
    if !upper && !lower {
        return Err(xerbla("DSYTD2", -1));
    }

    if n == 0 {
        return Ok(());
    }

    let e = &mut e[..offdiag_count];
    let tau = &mut tau[..offdiag_count];

    if upper {
        for i in (0..offdiag_count).rev() {
            let mut x = vec![ZERO; i];
            for row in 0..i {
                x[row] = a[[row, i + 1]];
            }

            let mut alpha = a[[i, i + 1]];
            let taui = dlarfg(i + 1, &mut alpha, &mut x, 1);
            a[[i, i + 1]] = alpha;
            for row in 0..i {
                a[[row, i + 1]] = x[row];
            }

            e[i] = a[[i, i + 1]];

            if taui != ZERO {
                a[[i, i + 1]] = ONE;

                let mut v = Vec::with_capacity(i + 1);
                for row in 0..=i {
                    v.push(a[[row, i + 1]]);
                }

                // x := tau * A * v
                dsymv('U', i + 1, taui, a, &v, 1, ZERO, &mut tau[..=i], 1)?;

                // w := x - 1/2 * tau * (x**T * v) * v
                let alpha = -HALF * taui * ddot(i + 1, &tau[..=i], 1, &v, 1);
                daxpy(i + 1, alpha, &v, 1, &mut tau[..=i], 1);

                // A := A - v * w^T - w * v^T
                dsyr2('U', i + 1, -ONE, &v, 1, &tau[..=i], 1, a)?;

                a[[i, i + 1]] = e[i];
            }

            d[i + 1] = a[[i + 1, i + 1]];
            tau[i] = taui;
        }
        d[0] = a[[0, 0]];
        return Ok(());
    }

    for i in 0..offdiag_count {
        let len = n - i - 1;

        let mut x = vec![ZERO; len.saturating_sub(1)];
        for row in (i + 2)..n {
            x[row - (i + 2)] = a[[row, i]];
        }

        let mut alpha = a[[i + 1, i]];
        let taui = dlarfg(len, &mut alpha, &mut x, 1);
        a[[i + 1, i]] = alpha;
        for row in (i + 2)..n {
            a[[row, i]] = x[row - (i + 2)];
        }

        e[i] = a[[i + 1, i]];

        if taui != ZERO {
            a[[i + 1, i]] = ONE;

            let mut v = Vec::with_capacity(len);
            for row in (i + 1)..n {
                v.push(a[[row, i]]);
            }

            // x := tau * A * v
            let mut sub_a = copy_square_submatrix(a, i + 1, len)?;
            dsymv('L', len, taui, &sub_a, &v, 1, ZERO, &mut tau[i..i + len], 1)?;

            // w := x - 1/2 * tau * (x**T * v) * v
            let alpha = -HALF * taui * ddot(len, &tau[i..i + len], 1, &v, 1);
            daxpy(len, alpha, &v, 1, &mut tau[i..i + len], 1);

            // A := A - v * w^T - w * v**T
            dsyr2('L', len, -ONE, &v, 1, &tau[i..i + len], 1, &mut sub_a)?;
            write_square_submatrix(a, i + 1, &sub_a)?;

            a[[i + 1, i]] = e[i];
        }

        d[i] = a[[i, i]];
        tau[i] = taui;
    }

    d[n - 1] = a[[n - 1, n - 1]];
    Ok(())
}

fn copy_square_submatrix(a: &Array2<Real>, offset: usize, n: usize) -> Result<Array2<Real>> {
    let nrows = a.nrows();
    let ncols = a.ncols();
    if nrows < offset + n || ncols < offset + n {
        return Err(Error::InvalidInput(
            "DSYTD2: cannot extract submatrix".to_string(),
        ));
    }

    let mut sub_a = Array2::zeros((n, n));
    for row in 0..n {
        for col in 0..n {
            sub_a[[row, col]] = a[[offset + row, offset + col]];
        }
    }
    Ok(sub_a)
}

fn write_square_submatrix(a: &mut Array2<Real>, offset: usize, sub_a: &Array2<Real>) -> Result<()> {
    let nrows = sub_a.nrows();
    let ncols = sub_a.ncols();
    if nrows != ncols {
        return Err(Error::InvalidInput(
            "DSYTD2: submatrix to write must be square".to_string(),
        ));
    }

    let matrix_nrows = a.nrows();
    let matrix_ncols = a.ncols();
    if matrix_nrows < offset + nrows || matrix_ncols < offset + nrows {
        return Err(Error::InvalidInput(
            "DSYTD2: cannot write submatrix".to_string(),
        ));
    }

    for row in 0..nrows {
        for col in 0..ncols {
            a[[offset + row, offset + col]] = sub_a[[row, col]];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::support::lsame;
    use super::*;

    fn mat_mul(left: &Array2<Real>, right: &Array2<Real>) -> Array2<Real> {
        let n = left.nrows();
        let mut out = Array2::zeros((n, right.ncols()));
        for i in 0..n {
            for k in 0..n {
                let left_ik = left[[i, k]];
                for j in 0..right.ncols() {
                    out[[i, j]] += left_ik * right[[k, j]];
                }
            }
        }
        out
    }

    fn transpose_times(left: &Array2<Real>, right: &Array2<Real>) -> Array2<Real> {
        let n = left.nrows();
        let mut out = Array2::zeros((n, right.ncols()));
        for i in 0..n {
            for k in 0..n {
                let left_ki = left[[k, i]];
                for j in 0..right.ncols() {
                    out[[i, j]] += left_ki * right[[k, j]];
                }
            }
        }
        out
    }

    fn apply_reflector_right(q: &mut Array2<Real>, v: &[Real], tau: Real) {
        let n = q.nrows();
        for row in 0..n {
            let mut w = ZERO;
            for col in 0..n {
                w += q[[row, col]] * v[col];
            }
            for col in 0..n {
                q[[row, col]] -= tau * w * v[col];
            }
        }
    }

    fn build_q(uplo: char, a: &Array2<Real>, tau: &[Real]) -> Array2<Real> {
        let n = a.nrows();
        let mut q = Array2::from_shape_fn((n, n), |(row, col)| if row == col { ONE } else { ZERO });

        if lsame(uplo, 'U') {
            for i in (0..(n - 1)).rev() {
                if tau[i] == ZERO {
                    continue;
                }
                let mut v = vec![ZERO; n];
                if i > 0 {
                    for row in 0..i {
                        v[row] = a[[row, i + 1]];
                    }
                }
                v[i] = ONE;
                apply_reflector_right(&mut q, &v, tau[i]);
            }
            return q;
        }

        for i in 0..(n - 1) {
            if tau[i] == ZERO {
                continue;
            }
            let mut v = vec![ZERO; n];
            v[i + 1] = ONE;
            for row in (i + 2)..n {
                v[row] = a[[row, i]];
            }
            apply_reflector_right(&mut q, &v, tau[i]);
        }

        q
    }

    fn assert_tridiagonal_form(a: &Array2<Real>, d: &[Real], e: &[Real], uplo: char) {
        let n = a.nrows();
        let tol = 1e-9;

        for i in 0..n {
            assert!((a[[i, i]] - d[i]).abs() < tol);
        }

        if lsame(uplo, 'U') {
            for i in 0..(n - 1) {
                assert!((a[[i, i + 1]] - e[i]).abs() < tol);
            }
        } else {
            for i in 0..(n - 1) {
                assert!((a[[i + 1, i]] - e[i]).abs() < tol);
            }
        }
    }

    fn assert_reduction_matches_q(
        a0: &Array2<Real>,
        a_out: &Array2<Real>,
        d: &[Real],
        e: &[Real],
        uplo: char,
        tau: &[Real],
    ) {
        let q = build_q(uplo, a_out, tau);
        let qt_a = transpose_times(&q, a0);
        let t = mat_mul(&qt_a, &q);

        let n = a_out.nrows();
        let tol = 1e-7;
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j {
                    d[i]
                } else if i + 1 == j {
                    e[i]
                } else if j + 1 == i {
                    e[j]
                } else {
                    ZERO
                };
                assert!((t[[i, j]] - expected).abs() < tol);
            }
        }

        assert_tridiagonal_form(a_out, d, e, uplo);
    }

    #[test]
    fn dsytd2_upper_3x3() {
        let a0 = Array2::from_shape_vec(
            (3, 3),
            vec![
                4.0, 1.0, -2.0, // row 0
                1.0, 3.0, 5.0, // row 1
                -2.0, 5.0, 6.0, // row 2
            ],
        )
        .expect("3x3 symmetric matrix");

        let mut a = a0.clone();
        let mut d = vec![ZERO; 3];
        let mut e = vec![ZERO; 2];
        let mut tau = vec![ZERO; 2];

        dsytd2('U', &mut a, &mut d, &mut e, &mut tau).expect("dsytd2 upper");

        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));

        assert_reduction_matches_q(&a0, &a, &d, &e, 'U', &tau);
    }

    #[test]
    fn dsytd2_lower_3x3() {
        let a0 = Array2::from_shape_vec(
            (3, 3),
            vec![
                4.0, 1.0, -2.0, // row 0
                1.0, 3.0, 5.0, // row 1
                -2.0, 5.0, 6.0, // row 2
            ],
        )
        .expect("3x3 symmetric matrix");

        let mut a = a0.clone();
        let mut d = vec![ZERO; 3];
        let mut e = vec![ZERO; 2];
        let mut tau = vec![ZERO; 2];

        dsytd2('L', &mut a, &mut d, &mut e, &mut tau).expect("dsytd2 lower");

        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));

        assert_reduction_matches_q(&a0, &a, &d, &e, 'L', &tau);
    }

    #[test]
    fn dsytd2_upper_4x4() {
        let a0 = Array2::from_shape_vec(
            (4, 4),
            vec![
                5.0, 2.0, 4.0, -1.0, // row 0
                2.0, 1.0, 1.0, 3.0, // row 1
                4.0, 1.0, 3.0, 0.5, // row 2
                -1.0, 3.0, 0.5, 2.0, // row 3
            ],
        )
        .expect("4x4 symmetric matrix");

        let mut a = a0.clone();
        let mut d = vec![ZERO; 4];
        let mut e = vec![ZERO; 3];
        let mut tau = vec![ZERO; 3];

        dsytd2('U', &mut a, &mut d, &mut e, &mut tau).expect("dsytd2 upper");

        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));

        assert_reduction_matches_q(&a0, &a, &d, &e, 'U', &tau);
    }

    #[test]
    fn dsytd2_lower_4x4() {
        let a0 = Array2::from_shape_vec(
            (4, 4),
            vec![
                5.0, 2.0, 4.0, -1.0, // row 0
                2.0, 1.0, 1.0, 3.0, // row 1
                4.0, 1.0, 3.0, 0.5, // row 2
                -1.0, 3.0, 0.5, 2.0, // row 3
            ],
        )
        .expect("4x4 symmetric matrix");

        let mut a = a0.clone();
        let mut d = vec![ZERO; 4];
        let mut e = vec![ZERO; 3];
        let mut tau = vec![ZERO; 3];

        dsytd2('L', &mut a, &mut d, &mut e, &mut tau).expect("dsytd2 lower");

        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));

        assert_reduction_matches_q(&a0, &a, &d, &e, 'L', &tau);
    }
}
