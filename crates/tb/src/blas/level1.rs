//! Reference: tblite/src/tblite/blas/level1.f90
//!
//! This module provides Level 1 BLAS operations (vector-vector operations).
//! These are thin wrappers around simple vector operations using ndarray.

use mctc::env::Real;
use ndarray::Array1;

/// Sum of absolute values: asum = sum(|xi|)
pub fn asum(x: &Array1<Real>) -> Real {
    x.iter().map(|&xi| xi.abs()).sum()
}

/// Compute y = ax + y (axpy operation)
pub fn axpy(a: Real, x: &Array1<Real>, y: &mut Array1<Real>) {
    assert_eq!(x.len(), y.len(), "axpy: vector lengths must match");
    for i in 0..x.len() {
        y[i] = a * x[i] + y[i];
    }
}

/// Copy vector x to y
pub fn copy(x: &Array1<Real>) -> Array1<Real> {
    x.to_owned()
}

/// Dot product of two vectors (real-valued)
pub fn dot(x: &Array1<Real>, y: &Array1<Real>) -> Real {
    assert_eq!(x.len(), y.len(), "dot: vector lengths must match");
    x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum()
}

/// Index of max absolute value (0-based)
pub fn iamax(x: &Array1<Real>) -> usize {
    x.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Euclidean norm: nrm2 = sqrt(sum(xi^2))
pub fn nrm2(x: &Array1<Real>) -> Real {
    x.iter().map(|&xi| xi * xi).sum::<Real>().sqrt()
}

/// Apply plane rotation: (x, y) = (c*x + s*y, -s*x + c*y)
pub fn rot(x: &mut Array1<Real>, y: &mut Array1<Real>, c: Real, s: Real) {
    assert_eq!(x.len(), y.len(), "rot: vector lengths must match");
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        let xi_val = *xi;
        let yi_val = *yi;
        *xi = c * xi_val + s * yi_val;
        *yi = -s * xi_val + c * yi_val;
    }
}

/// Generate plane rotation: given (a, b), compute (c, s, r) such that
/// `[ c  s ] [ a ]   [ r ]`
/// `[ -s c ] [ b ] = [ 0 ]`
pub fn rotg(a: Real, b: Real) -> (Real, Real, Real, Real) {
    let ro = (a * a + b * b).sqrt();
    let c = if ro == 0.0 { 1.0 } else { a / ro };
    let s = if ro == 0.0 { 0.0 } else { b / ro };
    let r = if c == 0.0 && s == 0.0 { b } else { ro };
    let z = if c.abs() > s.abs() { 1.0 } else { 1.0 / c };
    (c, s, r, z)
}

/// Scale vector: x = alpha * x
pub fn scal(alpha: Real, x: &mut Array1<Real>) {
    for xi in x.iter_mut() {
        *xi *= alpha;
    }
}

/// Swap vectors x and y
pub fn swap(x: &mut Array1<Real>, y: &mut Array1<Real>) {
    assert_eq!(x.len(), y.len(), "swap: vector lengths must match");
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        std::mem::swap(xi, yi);
    }
}

/// Dot product (unconjugated) - for real numbers, same as dot
pub fn dotu(x: &Array1<Real>, y: &Array1<Real>) -> Real {
    dot(x, y)
}

/// Dot product (conjugated) - for real numbers, same as dot
pub fn dotc(x: &Array1<Real>, y: &Array1<Real>) -> Real {
    dot(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_asum() {
        let x = array![-1.0, 2.0, -3.0, 4.0];
        assert_eq!(asum(&x), 10.0);
    }

    #[test]
    fn test_axpy() {
        let mut y = array![1.0, 2.0, 3.0];
        axpy(2.0, &array![1.0, 1.0, 1.0], &mut y);
        assert_eq!(y[0], 3.0);
        assert_eq!(y[1], 4.0);
        assert_eq!(y[2], 5.0);
    }

    #[test]
    fn test_copy() {
        let x = array![1.0, 2.0, 3.0];
        let y = copy(&x);
        assert_eq!(y, x);
    }

    #[test]
    fn test_dot() {
        let x = array![1.0, 2.0, 3.0];
        let y = array![4.0, 5.0, 6.0];
        assert_eq!(dot(&x, &y), 32.0);
    }

    #[test]
    fn test_iamax() {
        let x = array![-1.0, 3.0, -5.0, 2.0];
        assert_eq!(iamax(&x), 2); // index of |-5.0|
    }

    #[test]
    fn test_nrm2() {
        let x = array![3.0, 4.0];
        assert_eq!(nrm2(&x), 5.0);
    }

    #[test]
    fn test_rot() {
        let mut x = array![1.0, 2.0];
        let mut y = array![3.0, 4.0];
        rot(&mut x, &mut y, 1.0, 0.0); // c=1, s=0 should leave x unchanged, y zeroed
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_rotg() {
        let (c, s, r, z) = rotg(3.0, 4.0);
        // For a=3, b=4: r=5, c=3/5, s=4/5
        assert!((c - 0.6).abs() < 1e-10);
        assert!((s - 0.8).abs() < 1e-10);
        assert!((r - 5.0).abs() < 1e-10);
        assert!((z - 1.0 / c).abs() < 1e-10);
    }

    #[test]
    fn test_scal() {
        let mut x = array![1.0, 2.0, 3.0];
        scal(2.0, &mut x);
        assert_eq!(x, array![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_swap() {
        let mut x = array![1.0, 2.0, 3.0];
        let mut y = array![4.0, 5.0, 6.0];
        swap(&mut x, &mut y);
        assert_eq!(x, array![4.0, 5.0, 6.0]);
        assert_eq!(y, array![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_dotu_dotc() {
        let x = array![1.0, 2.0, 3.0];
        let y = array![4.0, 5.0, 6.0];
        assert_eq!(dotu(&x, &y), 32.0);
        assert_eq!(dotc(&x, &y), 32.0);
    }
}
