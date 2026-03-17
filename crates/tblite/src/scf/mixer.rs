use crate::error::Result;
use crate::lapack;
use ndarray::{s, Array1, Array2};

/// Mixer trait for SCF convergence acceleration.
///
/// This mirrors tblite's mixer phase ordering:
/// 1. `next()` prepares the next mixed iterate from the previously stored state
/// 2. `get()` returns that mixed iterate to seed the current SCF cycle
/// 3. `set()` stores the iterate used to build the current Fock matrix
/// 4. `diff()` records the fresh post-diagonalization state and mixer residual
pub trait Mixer {
    /// Advance the internal mixer state to the next iterate.
    fn next(&mut self) -> Result<()>;

    /// Store the vector used as input for the current SCF cycle.
    fn set(&mut self, vector: &Array1<f64>);

    /// Store the fresh output state and residual against the stored input.
    fn diff(&mut self, vector: &Array1<f64>);

    /// Get the mixed vector prepared by `next()`.
    fn get(&self) -> Array1<f64>;

    /// Get the current mixer error estimate.
    fn get_error(&self) -> f64;

    /// Reset the mixer state.
    fn reset(&mut self);
}

fn rms_norm(vector: &Array1<f64>) -> f64 {
    if vector.is_empty() {
        0.0
    } else {
        (vector.dot(vector) / vector.len() as f64).sqrt()
    }
}

/// Modified Broyden mixer translated from tblite's `broyden.f90`.
pub struct BroydenMixer {
    ndim: usize,
    memory: usize,
    iter: usize,
    damp: f64,
    df: Array2<f64>,
    u: Array2<f64>,
    a: Array2<f64>,
    dq: Array1<f64>,
    dqlast: Array1<f64>,
    qlast_in: Array1<f64>,
    omega: Array1<f64>,
    q_in: Array1<f64>,
    // Workspace for linear solve (avoid allocations in update())
    beta_workspace: Array2<f64>,
    c_workspace: Array1<f64>,
}

impl BroydenMixer {
    pub fn new(dim: usize, memory: usize, damping: f64) -> Self {
        let memory = memory.max(1);
        Self {
            ndim: dim,
            memory,
            iter: 0,
            damp: damping,
            df: Array2::zeros((dim, memory)),
            u: Array2::zeros((dim, memory)),
            a: Array2::zeros((memory, memory)),
            dq: Array1::zeros(dim),
            dqlast: Array1::zeros(dim),
            qlast_in: Array1::zeros(dim),
            omega: Array1::zeros(memory),
            q_in: Array1::zeros(dim),
            beta_workspace: Array2::zeros((memory, memory)),
            c_workspace: Array1::zeros(memory),
        }
    }

    fn update(&mut self) -> Result<()> {
        const OMEGA0: f64 = 0.01;
        const MINW: f64 = 1.0;
        const MAXW: f64 = 100000.0;
        const WFAC: f64 = 0.01;

        let iter = self.iter;
        if iter == 1 {
            self.dqlast.assign(&self.dq);
            self.qlast_in.assign(&self.q_in);
            self.q_in = &self.q_in + &(self.damp * &self.dq);
            return Ok(());
        }

        let itn = iter - 1;
        let slot = (itn - 1) % self.memory;
        let start = if itn > self.memory {
            itn - self.memory + 1
        } else {
            1
        };
        let hist_len = self.memory.min(itn);

        let dq_norm = self.dq.dot(&self.dq).sqrt();
        let mut omega = if dq_norm > (WFAC / MAXW) {
            WFAC / dq_norm
        } else {
            MAXW
        };
        if omega < MINW {
            omega = MINW;
        }
        self.omega[slot] = omega;

        let delta_df = &self.dq - &self.dqlast;
        let mut inv = delta_df.dot(&delta_df).sqrt();
        inv = inv.max(f64::EPSILON);
        inv = 1.0 / inv;
        for idx in 0..self.ndim {
            self.df[[idx, slot]] = inv * delta_df[idx];
        }

        // Use workspace arrays (pre-allocated) instead of allocating each iteration
        let mut beta = self.beta_workspace.slice_mut(s![..hist_len, ..hist_len]);
        let mut c = self.c_workspace.slice_mut(s![..hist_len]);
        beta.fill(0.0);
        c.fill(0.0);

        for j in start..=itn {
            let i = (j - 1) % self.memory;
            let df_i = self.df.column(i);
            let df_slot = self.df.column(slot);
            let a_is = df_i.dot(&df_slot);
            self.a[[i, slot]] = a_is;
            self.a[[slot, i]] = a_is;
            c[i] = self.omega[i] * df_i.dot(&self.dq);
        }

        for j in start..=itn {
            let i = (j - 1) % self.memory;
            for row in 0..hist_len {
                beta[[row, i]] = self.omega[row] * self.omega[i] * self.a[[row, i]];
            }
            beta[[i, i]] += OMEGA0 * OMEGA0;
        }

        // Need to drop mutable borrows before calling solve_linear
        drop(beta);
        drop(c);
        let gamma = lapack::solve_linear(
            &self.beta_workspace.slice(s![..hist_len, ..hist_len]),
            &self.c_workspace.slice(s![..hist_len]),
        )?;

        let q_before = self.q_in.clone();
        let qlast = self.qlast_in.clone();
        for idx in 0..self.ndim {
            self.u[[idx, slot]] =
                self.damp * self.df[[idx, slot]] + inv * (q_before[idx] - qlast[idx]);
        }

        self.dqlast.assign(&self.dq);
        self.qlast_in.assign(&q_before);

        self.q_in = &q_before + &(self.damp * &self.dq);
        for j in start..=itn {
            let i = (j - 1) % self.memory;
            let coeff = self.omega[i] * gamma[i];
            for idx in 0..self.ndim {
                self.q_in[idx] -= coeff * self.u[[idx, i]];
            }
        }

        Ok(())
    }
}

impl Mixer for BroydenMixer {
    fn next(&mut self) -> Result<()> {
        self.iter += 1;
        self.update()
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.ndim);
        self.q_in.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.ndim);
        self.dq = vector - &self.q_in;
    }

    fn get(&self) -> Array1<f64> {
        self.q_in.clone()
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.dq)
    }

    fn reset(&mut self) {
        self.iter = 0;
        self.df.fill(0.0);
        self.u.fill(0.0);
        self.a.fill(0.0);
        self.dq.fill(0.0);
        self.dqlast.fill(0.0);
        self.qlast_in.fill(0.0);
        self.omega.fill(0.0);
        self.q_in.fill(0.0);
        self.beta_workspace.fill(0.0);
        self.c_workspace.fill(0.0);
    }
}

/// Pulay/DIIS mixer.
pub struct PulayMixer {
    max_vectors: usize,
    vectors: Vec<Array1<f64>>,
    errors: Vec<Array1<f64>>,
    damping: f64,
    mixed: Array1<f64>,
    current_input: Array1<f64>,
    latest_error: Array1<f64>,
    // Workspace for DIIS solve (avoid allocations)
    b_workspace: Array2<f64>,
    rhs_workspace: Array1<f64>,
}

impl PulayMixer {
    pub fn new(dim: usize, max_vectors: usize, damping: f64) -> Self {
        let max_vectors = max_vectors.max(1);
        Self {
            max_vectors,
            vectors: Vec::with_capacity(max_vectors),
            errors: Vec::with_capacity(max_vectors),
            damping,
            mixed: Array1::zeros(dim),
            current_input: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
            b_workspace: Array2::zeros((max_vectors + 1, max_vectors + 1)),
            rhs_workspace: Array1::zeros(max_vectors + 1),
        }
    }

    fn solve_diis_coefficients(&mut self) -> Result<Array1<f64>> {
        let n = self.errors.len();
        let mut b = self.b_workspace.slice_mut(s![..n + 1, ..n + 1]);
        b.fill(0.0);
        for i in 0..n {
            for j in 0..n {
                b[[i, j]] = self.errors[i].dot(&self.errors[j]);
            }
        }
        for i in 0..n {
            b[[i, n]] = 1.0;
            b[[n, i]] = 1.0;
        }

        let mut rhs = self.rhs_workspace.slice_mut(s![..n + 1]);
        rhs.fill(0.0);
        rhs[n] = 1.0;

        // Drop mutable borrows before calling solve_linear
        drop(b);
        drop(rhs);
        let coeffs = lapack::solve_linear(
            &self.b_workspace.slice(s![..n + 1, ..n + 1]),
            &self.rhs_workspace.slice(s![..n + 1]),
        )?;
        Ok(coeffs.slice(s![..n]).to_owned())
    }
}

impl Mixer for PulayMixer {
    fn next(&mut self) -> Result<()> {
        if self.vectors.is_empty() {
            self.mixed.fill(0.0);
            return Ok(());
        }

        if self.vectors.len() >= 2 {
            match self.solve_diis_coefficients() {
                Ok(coeffs) => {
                    self.mixed.fill(0.0);
                    for (i, c) in coeffs.iter().enumerate() {
                        self.mixed = &self.mixed + &(*c * &self.vectors[i]);
                    }
                }
                Err(_) => {
                    self.mixed
                        .assign(self.vectors.last().expect("non-empty vectors"));
                }
            }
        } else {
            self.mixed
                .assign(self.vectors.last().expect("non-empty vectors"));
        }
        Ok(())
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.current_input.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.latest_error = vector - &self.current_input;

        if self.vectors.len() >= self.max_vectors {
            self.vectors.remove(0);
            self.errors.remove(0);
        }

        let damped_vector = if self.damping < 1.0 {
            &self.current_input + &(self.damping * &self.latest_error)
        } else {
            vector.clone()
        };
        self.vectors.push(damped_vector);
        self.errors.push(self.latest_error.clone());
    }

    fn get(&self) -> Array1<f64> {
        self.mixed.clone()
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.latest_error)
    }

    fn reset(&mut self) {
        self.vectors.clear();
        self.errors.clear();
        self.mixed.fill(0.0);
        self.current_input.fill(0.0);
        self.latest_error.fill(0.0);
        self.b_workspace.fill(0.0);
        self.rhs_workspace.fill(0.0);
    }
}

/// Simple linear mixer.
pub struct LinearMixer {
    alpha: f64,
    mixed: Array1<f64>,
    current_input: Array1<f64>,
    latest_error: Array1<f64>,
}

impl LinearMixer {
    pub fn new(dim: usize, alpha: f64) -> Self {
        Self {
            alpha,
            mixed: Array1::zeros(dim),
            current_input: Array1::zeros(dim),
            latest_error: Array1::zeros(dim),
        }
    }
}

impl Mixer for LinearMixer {
    fn next(&mut self) -> Result<()> {
        self.mixed = &self.current_input + &(self.alpha * &self.latest_error);
        Ok(())
    }

    fn set(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.current_input.assign(vector);
    }

    fn diff(&mut self, vector: &Array1<f64>) {
        debug_assert_eq!(vector.len(), self.current_input.len());
        self.latest_error = vector - &self.current_input;
    }

    fn get(&self) -> Array1<f64> {
        self.mixed.clone()
    }

    fn get_error(&self) -> f64 {
        rms_norm(&self.latest_error)
    }

    fn reset(&mut self) {
        self.mixed.fill(0.0);
        self.current_input.fill(0.0);
        self.latest_error.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_broyden_first_step_matches_fortran_damping_form() {
        let mut mixer = BroydenMixer::new(2, 8, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        let expected = &q_in + &(0.4 * (&q_out - &q_in));
        assert!((mixed[0] - expected[0]).abs() < 1e-12);
        assert!((mixed[1] - expected[1]).abs() < 1e-12);
        assert!((mixer.get_error() - rms_norm(&(&q_out - &q_in))).abs() < 1e-12);
    }

    #[test]
    fn test_linear_mixer_phase_order() {
        let mut mixer = LinearMixer::new(2, 0.5);
        let q_in = array![1.0, 0.0];
        let q_out = array![2.0, 0.2];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        assert!((mixed[0] - 1.5).abs() < 1e-12);
        assert!((mixed[1] - 0.1).abs() < 1e-12);
    }

    #[test]
    fn test_pulay_first_step_matches_broyden_damping_form() {
        let mut mixer = PulayMixer::new(2, 4, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];

        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();

        let mixed = mixer.get();
        let expected = &q_in + &(0.4 * (&q_out - &q_in));
        assert!((mixed[0] - expected[0]).abs() < 1e-12);
        assert!((mixed[1] - expected[1]).abs() < 1e-12);
    }

    #[test]
    fn test_pulay_mixer_respects_history_limit() {
        let mut mixer = PulayMixer::new(2, 2, 0.3);
        let q0 = array![0.0, 0.0];
        let q1 = array![0.1, 0.1];
        let q2 = array![1.0, 0.0];
        let q3 = array![1.2, 0.1];

        mixer.set(&q0);
        mixer.diff(&q1);
        mixer.next().unwrap();

        mixer.set(&mixer.get());
        mixer.diff(&q2);
        mixer.next().unwrap();

        mixer.set(&mixer.get());
        mixer.diff(&q3);

        assert_eq!(mixer.vectors.len(), 2);
        assert_eq!(mixer.errors.len(), 2);
    }

    #[test]
    fn test_mixer_reset() {
        let mut mixer = BroydenMixer::new(2, 4, 0.4);
        let q_in = array![0.5, 0.3];
        let q_out = array![1.0, 0.5];
        mixer.set(&q_in);
        mixer.diff(&q_out);
        mixer.next().unwrap();
        mixer.reset();

        assert_eq!(mixer.iter, 0);
        assert_eq!(mixer.get_error(), 0.0);
        assert!(mixer.get().iter().all(|v| v.abs() < 1e-12));
    }
}
