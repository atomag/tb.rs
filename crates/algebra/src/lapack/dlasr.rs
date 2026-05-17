//! DLASR: apply a sequence of real plane rotations.
//!
//! Translated from LAPACK's dlasr.f

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::support::{lsame, xerbla};

/// Apply plane rotations to a matrix, matching LAPACK's `DLASR`.
///
/// # Arguments
/// * `side` - `'L'` to apply rotations on the left (`A := P * A`), `'R'` on
///   the right (`A := A * P^T`).
/// * `pivot` - Pivoting form: `'V'`, `'T'`, or `'B'`.
/// * `direct` - Rotation order: `'F'` forward or `'B'` backward.
/// * `c` - Cosines of the rotations.
/// * `s` - Sines of the rotations.
/// * `a` - Matrix to rotate in-place.
pub(crate) fn dlasr(
    side: char,
    pivot: char,
    direct: char,
    c: &[Real],
    s: &[Real],
    a: &mut Array2<Real>,
) -> Result<()> {
    let (m, n) = a.dim();

    let mut info = 0;
    if !(lsame(side, 'L') || lsame(side, 'R')) {
        info = 1;
    } else if !(lsame(pivot, 'V') || lsame(pivot, 'T') || lsame(pivot, 'B')) {
        info = 2;
    } else if !(lsame(direct, 'F') || lsame(direct, 'B')) {
        info = 3;
    }

    if info != 0 {
        return Err(xerbla("DLASR", info));
    }

    if m == 0 || n == 0 {
        return Ok(());
    }

    let required = if lsame(side, 'L') {
        m.saturating_sub(1)
    } else {
        n.saturating_sub(1)
    };
    if c.len() < required || s.len() < required {
        return Err(Error::InvalidInput(format!(
            "DLASR: argument lengths C/S must be at least {required}"
        )));
    }

    const ONE: Real = 1.0;
    const ZERO: Real = 0.0;

    if lsame(side, 'L') {
        // A := P * A
        if lsame(pivot, 'V') {
            if lsame(direct, 'F') {
                for j in 0..m.saturating_sub(1) {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j + 1, i]];
                            let aj = a[[j, i]];
                            a[[j + 1, i]] = ct * temp - st * aj;
                            a[[j, i]] = st * temp + ct * aj;
                        }
                    }
                }
            } else {
                for j in (0..m.saturating_sub(1)).rev() {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j + 1, i]];
                            let aj = a[[j, i]];
                            a[[j + 1, i]] = ct * temp - st * aj;
                            a[[j, i]] = st * temp + ct * aj;
                        }
                    }
                }
            }
        } else if lsame(pivot, 'T') {
            if lsame(direct, 'F') {
                for j in 1..m {
                    let ct = c[j - 1];
                    let st = s[j - 1];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j, i]];
                            let a1 = a[[0, i]];
                            a[[j, i]] = ct * temp - st * a1;
                            a[[0, i]] = st * temp + ct * a1;
                        }
                    }
                }
            } else {
                for j in (1..m).rev() {
                    let ct = c[j - 1];
                    let st = s[j - 1];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j, i]];
                            let a1 = a[[0, i]];
                            a[[j, i]] = ct * temp - st * a1;
                            a[[0, i]] = st * temp + ct * a1;
                        }
                    }
                }
            }
        } else if lsame(pivot, 'B') {
            if lsame(direct, 'F') {
                for j in 0..m.saturating_sub(1) {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j, i]];
                            let am = a[[m - 1, i]];
                            a[[j, i]] = st * am + ct * temp;
                            a[[m - 1, i]] = ct * am - st * temp;
                        }
                    }
                }
            } else {
                for j in (0..m.saturating_sub(1)).rev() {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..n {
                            let temp = a[[j, i]];
                            let am = a[[m - 1, i]];
                            a[[j, i]] = st * am + ct * temp;
                            a[[m - 1, i]] = ct * am - st * temp;
                        }
                    }
                }
            }
        }
    } else {
        // A := A * P^T
        if lsame(pivot, 'V') {
            if lsame(direct, 'F') {
                for j in 0..n.saturating_sub(1) {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j + 1]];
                            let aj = a[[i, j]];
                            a[[i, j + 1]] = ct * temp - st * aj;
                            a[[i, j]] = st * temp + ct * aj;
                        }
                    }
                }
            } else {
                for j in (0..n.saturating_sub(1)).rev() {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j + 1]];
                            let aj = a[[i, j]];
                            a[[i, j + 1]] = ct * temp - st * aj;
                            a[[i, j]] = st * temp + ct * aj;
                        }
                    }
                }
            }
        } else if lsame(pivot, 'T') {
            if lsame(direct, 'F') {
                for j in 1..n {
                    let ct = c[j - 1];
                    let st = s[j - 1];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j]];
                            let a1 = a[[i, 0]];
                            a[[i, j]] = ct * temp - st * a1;
                            a[[i, 0]] = st * temp + ct * a1;
                        }
                    }
                }
            } else {
                for j in (1..n).rev() {
                    let ct = c[j - 1];
                    let st = s[j - 1];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j]];
                            let a1 = a[[i, 0]];
                            a[[i, j]] = ct * temp - st * a1;
                            a[[i, 0]] = st * temp + ct * a1;
                        }
                    }
                }
            }
        } else if lsame(pivot, 'B') {
            if lsame(direct, 'F') {
                for j in 0..n.saturating_sub(1) {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j]];
                            let an = a[[i, n - 1]];
                            a[[i, j]] = st * an + ct * temp;
                            a[[i, n - 1]] = ct * an - st * temp;
                        }
                    }
                }
            } else {
                for j in (0..n.saturating_sub(1)).rev() {
                    let ct = c[j];
                    let st = s[j];
                    if (ct != ONE) || (st != ZERO) {
                        for i in 0..m {
                            let temp = a[[i, j]];
                            let an = a[[i, n - 1]];
                            a[[i, j]] = st * an + ct * temp;
                            a[[i, n - 1]] = ct * an - st * temp;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    use ndarray::array;

    fn assert_matrix_close(lhs: &Array2<Real>, rhs: &Array2<Real>, tol: Real) {
        assert_eq!(lhs.dim(), rhs.dim());
        for (l, r) in lhs.iter().zip(rhs.iter()) {
            assert!((l - r).abs() <= tol, "lhs={l}, rhs={r}");
        }
    }

    fn dlasr_reference(
        side: char,
        pivot: char,
        direct: char,
        c: &[Real],
        s: &[Real],
        a: &Array2<Real>,
    ) -> Array2<Real> {
        let (m, n) = a.dim();
        let z = if lsame(side, 'L') { m } else { n };
        let mut p = DMatrix::<Real>::identity(z, z);
        let len = z.saturating_sub(1);
        let order: Vec<usize> = match (pivot.to_ascii_uppercase(), direct.to_ascii_uppercase()) {
            ('V', 'F') | ('T', 'F') | ('B', 'F') => (0..len).collect(),
            ('V', 'B') | ('T', 'B') | ('B', 'B') => (0..len).rev().collect(),
            _ => Vec::new(),
        };

        for j in order {
            let ct = c[j];
            let st = s[j];
            let mut r = DMatrix::<Real>::identity(z, z);
            match pivot.to_ascii_uppercase() {
                'V' => {
                    r[(j, j)] = ct;
                    r[(j, j + 1)] = st;
                    r[(j + 1, j)] = -st;
                    r[(j + 1, j + 1)] = ct;
                }
                'T' => {
                    let k = j + 1;
                    r[(0, 0)] = ct;
                    r[(0, k)] = st;
                    r[(k, 0)] = -st;
                    r[(k, k)] = ct;
                }
                'B' => {
                    let k = z - 1;
                    r[(j, j)] = ct;
                    r[(j, k)] = st;
                    r[(k, j)] = -st;
                    r[(k, k)] = ct;
                }
                _ => {}
            }
            p = r * p;
        }

        let flat_in: Vec<Real> = a.iter().copied().collect();
        let a_mat = DMatrix::<Real>::from_row_slice(m, n, &flat_in);
        let result = if lsame(side, 'L') {
            p * a_mat
        } else {
            a_mat * p.transpose()
        };
        let mut out = Array2::<Real>::zeros((m, n));
        for row in 0..m {
            for col in 0..n {
                out[[row, col]] = result[(row, col)];
            }
        }
        out
    }

    #[test]
    fn dlasr_right_variable_backward_matches_reference() {
        let mut a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let c = [0.6, 0.8];
        let s = [0.8, 0.6];
        let expected = dlasr_reference('R', 'V', 'B', &c, &s, &a);

        dlasr('R', 'V', 'B', &c, &s, &mut a).unwrap();

        assert_matrix_close(&a, &expected, 1.0e-12);
    }

    #[test]
    fn dlasr_left_top_backward_matches_reference() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let c = [0.8, 0.6];
        let s = [0.6, -0.8];
        let expected = dlasr_reference('L', 'T', 'B', &c, &s, &a);

        dlasr('L', 'T', 'B', &c, &s, &mut a).unwrap();

        assert_matrix_close(&a, &expected, 1.0e-12);
    }

    #[test]
    fn dlasr_rejects_invalid_character() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        assert!(dlasr('X', 'V', 'B', &[1.0], &[0.0], &mut a).is_err());
    }

    #[test]
    fn dlasr_is_noop_for_identity_rotation() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let expected = a.clone();
        let c = [1.0, 1.0];
        let s = [0.0, 0.0];

        dlasr('L', 'V', 'F', &c, &s, &mut a).unwrap();

        assert_eq!(a, expected);
    }

    #[test]
    fn dlasr_single_row_with_no_rotations_is_unchanged() {
        let mut a = array![[1.0, 2.0, 3.0]];
        let expected = a.clone();

        dlasr('L', 'V', 'B', &[], &[], &mut a).unwrap();

        assert_eq!(a, expected);
    }

    #[test]
    fn dlasr_single_row_matches_reference() {
        let mut a = array![[1.0, 2.0, 3.0]];
        let c = [0.6, 0.8];
        let s = [0.8, 0.6];
        let expected = dlasr_reference('R', 'V', 'B', &c, &s, &a);

        dlasr('R', 'V', 'B', &c, &s, &mut a).unwrap();

        assert_matrix_close(&a, &expected, 1.0e-12);
    }

    #[test]
    fn dlasr_rejects_short_rotation_arrays() {
        let mut a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert!(dlasr('R', 'V', 'B', &[1.0], &[0.0], &mut a).is_err());
    }
}
