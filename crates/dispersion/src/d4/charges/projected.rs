//! Projected neutral-subspace CG for the EEQ2019 charge-constrained KKT system.
//! Source equation: ref/multicharge/src/multicharge/model/eeq.f90,
//! A=[J 1;1ᵀ 0]. Eliminating lambda leaves P J P on sum(q)=Q.
//! The projected operator is positive only when the physical constrained
//! quadratic is convex; nonpositive curvature is returned as an error.
use nalgebra::{DMatrix, DVector};

pub(super) struct ProjectedCg {
    pub a: DMatrix<f64>,
    pub iterations: usize,
    pub tolerance: f64,
}
fn project(values: &mut [f64]) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for v in values {
        *v -= mean;
    }
}
impl ProjectedCg {
    pub fn solve(&self, rhs: &DVector<f64>, charge: f64) -> Option<DVector<f64>> {
        let n = rhs.len().checked_sub(1)?;
        if n == 0 || self.a.nrows() != n + 1 || self.a.ncols() != n + 1 || !charge.is_finite() {
            return None;
        }
        let q0 = charge / n as f64;
        let mut q = vec![q0; n];
        let mut r = vec![0.0; n];
        let mut p = vec![0.0; n];
        let mut ap = vec![0.0; n];
        for i in 0..n {
            let mut v = rhs[i];
            for j in 0..n {
                v -= self.a[(i, j)] * q0;
            }
            r[i] = v;
        }
        project(&mut r);
        p.copy_from_slice(&r);
        let scale = (1.0 + rhs.as_slice()[..n].iter().map(|x| x * x).sum::<f64>()).sqrt();
        let tolerance = self.tolerance * scale;
        let mut r2 = r.iter().map(|x| x * x).sum::<f64>();
        let mut solved = r2.sqrt() <= tolerance;
        for _ in 0..self.iterations {
            if solved {
                break;
            }
            for i in 0..n {
                let mut v = 0.0;
                for j in 0..n {
                    v += self.a[(i, j)] * p[j];
                }
                ap[i] = v;
            }
            project(&mut ap);
            let denom = p.iter().zip(&ap).map(|(x, y)| x * y).sum::<f64>();
            if !denom.is_finite() || denom <= 0.0 {
                return None;
            }
            let alpha = r2 / denom;
            for i in 0..n {
                q[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            project(&mut r);
            let next = r.iter().map(|x| x * x).sum::<f64>();
            if !next.is_finite() {
                return None;
            }
            solved = next.sqrt() <= tolerance;
            if solved {
                break;
            }
            let beta = next / r2;
            for i in 0..n {
                p[i] = r[i] + beta * p[i];
            }
            r2 = next;
        }
        if !solved {
            return None;
        }
        // Check the full constrained KKT residual, including the recovered lambda.
        let mut lambda = 0.0;
        for i in 0..n {
            let mut a = 0.0;
            for j in 0..n {
                a += self.a[(i, j)] * q[j];
            }
            lambda += rhs[i] - a;
        }
        lambda /= n as f64;
        let max_error = (0..n)
            .map(|i| {
                let mut a = lambda;
                for j in 0..n {
                    a += self.a[(i, j)] * q[j];
                }
                (a - rhs[i]).abs()
            })
            .fold(0.0_f64, f64::max);
        if !max_error.is_finite()
            || max_error > self.tolerance * scale * 10.0
            || (q.iter().sum::<f64>() - charge).abs() > 1e-9 * (1.0 + charge.abs())
        {
            return None;
        }
        let mut x = DVector::zeros(n + 1);
        x.as_mut_slice()[..n].copy_from_slice(&q);
        x[n] = lambda;
        Some(x)
    }
}
