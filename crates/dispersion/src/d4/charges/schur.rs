//! Exact charge constraint eliminated with a Schur complement of SPD EEQ J.
//! The generic KKT LU is retained as the reference and for non-SPD matrices.
//! Reference: EEQ2019 KKT matrix in ref/multicharge/model/eeq.f90.

use nalgebra::{linalg::Cholesky, DMatrix, DVector, Dyn};

pub(super) struct ConstrainedCholesky {
    factor: Cholesky<f64, Dyn>,
    inv_one: DVector<f64>,
    denom: f64,
}

impl ConstrainedCholesky {
    pub fn factor(matrix: &DMatrix<f64>) -> Option<Self> {
        let n = matrix.nrows().checked_sub(1)?;
        if n == 0 || matrix.ncols() != n + 1 {
            return None;
        }
        let j = matrix.view((0, 0), (n, n)).into_owned();
        let factor = j.cholesky()?;
        let inv_one = factor.solve(&DVector::from_element(n, 1.0));
        let denom = inv_one.iter().sum::<f64>();
        if !denom.is_finite() || denom <= 0.0 {
            return None;
        }
        Some(Self {
            factor,
            inv_one,
            denom,
        })
    }

    pub fn solve(&self, rhs: &DVector<f64>, charge: f64) -> Option<DVector<f64>> {
        let n = self.inv_one.len();
        if rhs.len() != n + 1 || !charge.is_finite() {
            return None;
        }
        let mut q = self.factor.solve(&rhs.rows(0, n).into_owned());
        let lambda = (q.iter().sum::<f64>() - charge) / self.denom;
        for i in 0..n {
            q[i] -= lambda * self.inv_one[i];
        }
        if q.iter().any(|v| !v.is_finite())
            || (q.iter().sum::<f64>() - charge).abs() > 1e-9 * (1.0 + charge.abs())
        {
            return None;
        }
        let mut result = DVector::zeros(n + 1);
        result.as_mut_slice()[..n].copy_from_slice(q.as_slice());
        result[n] = lambda;
        Some(result)
    }

    pub fn solve_zero_sum_batch_atomic(&self, rhs_atomic: &DMatrix<f64>) -> Option<DMatrix<f64>> {
        let n = self.inv_one.len();
        if rhs_atomic.nrows() != n {
            return None;
        }
        let ncols = rhs_atomic.ncols();
        if ncols == 0 {
            return Some(DMatrix::zeros(n, 0));
        }
        let mut q = rhs_atomic.clone();
        self.factor.solve_mut(&mut q);
        for col in 0..ncols {
            let sum_q: f64 = q.column(col).iter().sum();
            let lambda = sum_q / self.denom;
            if !lambda.is_finite() {
                return None;
            }
            let mut constrained_sum = 0.0;
            let mut abs_sum = 0.0;
            for i in 0..n {
                let qi = q[(i, col)] - lambda * self.inv_one[i];
                if !qi.is_finite() {
                    return None;
                }
                q[(i, col)] = qi;
                constrained_sum += qi;
                abs_sum += qi.abs();
            }
            if constrained_sum.abs() > 1e-9 * (1.0 + abs_sum) {
                return None;
            }
        }
        Some(q)
    }

    pub fn storage_bytes(&self) -> u64 {
        let n = self.inv_one.len() as u64;
        8 * n * n + 8 * n
    }
}
