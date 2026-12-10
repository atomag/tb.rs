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

/// Jacobi-preconditioned Projected CG for the constrained EEQ KKT system
/// `A q + lambda * 1 = rhs`, `sum(q) = total_charge`, using a matrix-free
/// symmetric operator `apply_a`.
///
/// Uses the exact Schur-projected diagonal preconditioner
/// `M^{-1} r = D^{-1} r - ((1^T D^{-1} r) / (1^T D^{-1} 1)) D^{-1} 1`,
/// which is symmetric positive definite on the neutral subspace `{x : 1^T x = 0}`.
/// Returns `None` if curvature is nonpositive or the exact KKT residual does not
/// converge within tolerances so the caller can fall back to dense factorization.
pub(crate) fn solve_projected_cg_operator<F>(
    n: usize,
    diag: &[f64],
    apply_a: F,
    rhs: &[f64],
    total_charge: f64,
    initial_guess: Option<&[f64]>,
) -> Option<(Vec<f64>, f64)>
where
    F: Fn(&[f64], &mut [f64]),
{
    if n == 0
        || diag.len() != n
        || rhs.len() != n
        || !total_charge.is_finite()
        || diag.iter().any(|x| !x.is_finite())
        || rhs.iter().any(|x| !x.is_finite())
    {
        return None;
    }

    // Project initial guess onto the exact constraint hyperplane sum(q) = total_charge.
    let mut q = match initial_guess {
        Some(guess) if guess.len() == n && guess.iter().all(|x| x.is_finite()) => {
            let sum: f64 = guess.iter().sum();
            let shift = (total_charge - sum) / n as f64;
            guess.iter().map(|&g| g + shift).collect::<Vec<f64>>()
        }
        _ => vec![total_charge / n as f64; n],
    };

    let mut ap = vec![0.0; n];
    apply_a(&q, &mut ap);
    if ap.iter().any(|x| !x.is_finite()) {
        return None;
    }

    if n == 1 {
        let lambda = rhs[0] - ap[0];
        return lambda.is_finite().then_some((q, lambda));
    }

    // Strictly positive diagonal inverse for Schur-projected Jacobi preconditioner.
    // Because P (A + c * 1 1^T) P = P A P, a uniform positive floor shift preserves
    // relative atomic hardness ratios even when Ewald self-image shifts diag[i] near zero.
    let d_min = diag.iter().copied().fold(f64::INFINITY, f64::min);
    let shift = (0.1 - d_min).max(0.0);
    let inv_d: Vec<f64> = diag.iter().map(|&d| 1.0 / (d + shift)).collect();
    let inv_d_sum: f64 = inv_d.iter().sum();
    if !inv_d_sum.is_finite() || inv_d_sum <= 0.0 {
        return None;
    }
    let inv_d_sum_recip = 1.0 / inv_d_sum;

    let apply_precond = |r: &[f64], z: &mut [f64]| {
        let mut dot_one = 0.0;
        for i in 0..n {
            let val = inv_d[i] * r[i];
            z[i] = val;
            dot_one += val;
        }
        let mu = dot_one * inv_d_sum_recip;
        for i in 0..n {
            z[i] -= mu * inv_d[i];
        }
    };

    let mut r = vec![0.0; n];
    for i in 0..n {
        r[i] = rhs[i] - ap[i];
    }
    project(&mut r);

    let rhs_inf = rhs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    // Stop tighter than the 5e-11 KKT gate so exact KKT verification passes cleanly.
    let target_tol = if rhs_inf == 0.0 {
        1.0e-14
    } else {
        (1.0e-12 * rhs_inf).clamp(1.0e-30, 1.0e-11)
    };

    let r_inf = r.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let mut converged = r_inf <= target_tol;
    let mut ran_iterations = false;

    if !converged {
        let mut z = vec![0.0; n];
        apply_precond(&r, &mut z);
        let mut p = z.clone();
        project(&mut p);

        let mut rz: f64 = r.iter().zip(&z).map(|(&ri, &zi)| ri * zi).sum();
        if !rz.is_finite() || rz < 0.0 {
            return None;
        }
        if rz == 0.0 {
            converged = r_inf <= 5.0e-11;
        } else {
            let max_iter = (4 * n).max(64);
            for _ in 0..max_iter {
                ran_iterations = true;
                apply_a(&p, &mut ap);
                project(&mut ap);

                let denom: f64 = p.iter().zip(&ap).map(|(&pi, &api)| pi * api).sum();
                if !denom.is_finite() || denom <= 0.0 {
                    return None;
                }
                let alpha = rz / denom;
                if !alpha.is_finite() {
                    return None;
                }
                for i in 0..n {
                    q[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                project(&mut r);
                let next_r_inf = r.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                if !next_r_inf.is_finite() {
                    return None;
                }
                if next_r_inf <= target_tol {
                    converged = true;
                    break;
                }
                apply_precond(&r, &mut z);
                let rz_next: f64 = r.iter().zip(&z).map(|(&ri, &zi)| ri * zi).sum();
                if !rz_next.is_finite() || rz_next < 0.0 {
                    return None;
                }
                if rz_next == 0.0 {
                    converged = next_r_inf <= 5.0e-11;
                    break;
                }
                let beta = rz_next / rz;
                for i in 0..n {
                    p[i] = z[i] + beta * p[i];
                }
                project(&mut p);
                rz = rz_next;
            }
        }
    }

    if !converged {
        return None;
    }

    if ran_iterations {
        // Re-project q onto the exact total-charge hyperplane before final KKT verification.
        let q_shift = (total_charge - q.iter().sum::<f64>()) / n as f64;
        for qi in &mut q {
            *qi += q_shift;
        }
        apply_a(&q, &mut ap);
    }

    // Verify exact KKT residual: max_i |(A q + lambda 1 - rhs)_i| <= 5e-11 and |sum(q) - Q| <= 1e-11.
    let lambda = (0..n).map(|i| rhs[i] - ap[i]).sum::<f64>() / n as f64;
    let max_err = (0..n)
        .map(|i| (ap[i] + lambda - rhs[i]).abs())
        .fold(0.0_f64, f64::max);
    let charge_err = (q.iter().sum::<f64>() - total_charge).abs();
    if !lambda.is_finite()
        || !max_err.is_finite()
        || max_err > 5.0e-11
        || charge_err > 1.0e-11
        || q.iter().any(|x| !x.is_finite())
    {
        return None;
    }

    Some((q, lambda))
}
