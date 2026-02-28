use crate::error::Result;
use crate::lapack;
use ndarray::{s, Array1, Array2};

/// Mixer trait for SCF convergence acceleration
pub trait Mixer {
    /// Add a new density/potential vector to the mixer
    fn add(&mut self, vector: &Array1<f64>, error: &Array1<f64>);

    /// Get the mixed vector
    fn get_mixed(&self) -> Array1<f64>;

    /// Get the DIIS error estimate
    fn get_error(&self) -> f64;

    /// Reset the mixer
    fn reset(&mut self);
}

/// Pulay/DIIS mixer
pub struct PulayMixer {
    /// Maximum number of vectors to keep
    max_vectors: usize,
    /// Storage of previous vectors (densities or potentials)
    vectors: Vec<Array1<f64>>,
    /// Storage of error vectors
    errors: Vec<Array1<f64>>,
    /// Damping factor (0 = no damping, 1 = full new vector)
    damping: f64,
    /// Mixed vector (output)
    mixed: Array1<f64>,
}

impl PulayMixer {
    pub fn new(dim: usize, max_vectors: usize, damping: f64) -> Self {
        Self {
            max_vectors: max_vectors.max(1),
            vectors: Vec::with_capacity(max_vectors),
            errors: Vec::with_capacity(max_vectors),
            damping,
            mixed: Array1::zeros(dim),
        }
    }

    /// Solve DIIS equations to find optimal mixing coefficients
    fn solve_diis_coefficients(&self) -> Result<Array1<f64>> {
        let n = self.errors.len();

        // Build DIIS matrix B where B_ij = <e_i | e_j>
        let mut b = Array2::zeros((n + 1, n + 1));
        for i in 0..n {
            for j in 0..n {
                b[[i, j]] = self.errors[i].dot(&self.errors[j]);
            }
        }

        // Add constraint sum(c_i) = 1
        for i in 0..n {
            b[[i, n]] = 1.0;
            b[[n, i]] = 1.0;
        }
        b[[n, n]] = 0.0;

        // Build RHS vector
        let mut rhs = Array1::zeros(n + 1);
        rhs[n] = 1.0;

        // Solve linear system B * c = rhs
        let coeffs = lapack::solve_linear(&b, &rhs)?;

        // Return only the first n coefficients (exclude Lagrange multiplier)
        Ok(coeffs.slice(s![..n]).to_owned())
    }
}

impl Mixer for PulayMixer {
    fn add(&mut self, vector: &Array1<f64>, error: &Array1<f64>) {
        // If storage is full, remove oldest vector
        if self.vectors.len() >= self.max_vectors {
            self.vectors.remove(0);
            self.errors.remove(0);
        }

        // Fortran Broyden first step updates as q <- q + alpha*dq.
        // Here vector is q_new and error is dq = q_new - q_old, so:
        // q_old + alpha*dq = q_new - (1-alpha)*dq.
        let damped_vector = if self.damping < 1.0 {
            vector - (1.0 - self.damping) * error
        } else {
            vector.clone()
        };

        self.vectors.push(damped_vector);
        self.errors.push(error.clone());

        // Update mixed vector using DIIS
        if self.vectors.len() >= 2 {
            match self.solve_diis_coefficients() {
                Ok(coeffs) => {
                    self.mixed = Array1::zeros(self.mixed.len());
                    for (i, c) in coeffs.iter().enumerate() {
                        self.mixed = self.mixed.clone() + *c * &self.vectors[i];
                    }
                }
                Err(_) => {
                    // Fall back to simple mixing if DIIS fails
                    self.mixed = self.vectors[self.vectors.len() - 1].clone();
                }
            }
        } else {
            self.mixed = self.vectors[0].clone();
        }
    }

    fn get_mixed(&self) -> Array1<f64> {
        self.mixed.clone()
    }

    fn get_error(&self) -> f64 {
        if self.errors.is_empty() {
            return 0.0;
        }
        // Return RMS norm of most recent error vector
        let latest = &self.errors[self.errors.len() - 1];
        (latest.dot(latest) / latest.len() as f64).sqrt()
    }

    fn reset(&mut self) {
        self.vectors.clear();
        self.errors.clear();
        self.mixed.fill(0.0);
    }
}

/// Simple linear mixer (for comparison/debugging)
pub struct LinearMixer {
    alpha: f64,
    previous: Array1<f64>,
    initialized: bool,
}

impl LinearMixer {
    pub fn new(dim: usize, alpha: f64) -> Self {
        Self {
            alpha,
            previous: Array1::zeros(dim),
            initialized: false,
        }
    }
}

impl Mixer for LinearMixer {
    fn add(&mut self, vector: &Array1<f64>, _error: &Array1<f64>) {
        if !self.initialized {
            self.previous = vector.clone();
            self.initialized = true;
            return;
        }

        self.previous = (1.0 - self.alpha) * &self.previous + self.alpha * vector;
    }

    fn get_mixed(&self) -> Array1<f64> {
        self.previous.clone()
    }

    fn get_error(&self) -> f64 {
        0.0
    }

    fn reset(&mut self) {
        self.previous.fill(0.0);
        self.initialized = false;
    }
}

/// Solve linear system A * x = b
#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_pulay_mixer() {
        let dim = 2;
        let mut mixer = PulayMixer::new(dim, 3, 0.0);

        // Simple convergence test
        let v1 = array![1.0, 0.0];
        let e1 = array![0.5, 0.1];
        mixer.add(&v1, &e1);

        let v2 = array![1.1, 0.1];
        let e2 = array![0.3, 0.05];
        mixer.add(&v2, &e2);

        let v3 = array![1.05, 0.05];
        let e3 = array![0.1, 0.02];
        mixer.add(&v3, &e3);

        let mixed = mixer.get_mixed();
        assert_eq!(mixed.len(), dim);

        let error = mixer.get_error();
        assert!(error > 0.0);
    }

    #[test]
    fn test_pulay_first_step_matches_broyden_damping_form() {
        let mut mixer = PulayMixer::new(2, 4, 0.4);
        let q_new = array![1.0, 0.5];
        let dq = array![0.5, 0.2];

        mixer.add(&q_new, &dq);
        let mixed = mixer.get_mixed();

        // q_old + alpha*dq with q_old = q_new - dq
        let expected = &q_new - 0.6 * &dq;
        assert!((mixed[0] - expected[0]).abs() < 1e-12);
        assert!((mixed[1] - expected[1]).abs() < 1e-12);
    }

    #[test]
    fn test_pulay_mixer_respects_history_limit() {
        let mut mixer = PulayMixer::new(2, 2, 0.3);
        let v1 = array![0.0, 0.0];
        let e1 = array![0.1, 0.1];
        let v2 = array![1.0, 0.0];
        let e2 = array![0.05, 0.05];
        let v3 = array![1.2, 0.1];
        let e3 = array![0.01, 0.02];

        mixer.add(&v1, &e1);
        mixer.add(&v2, &e2);
        mixer.add(&v3, &e3);

        assert_eq!(mixer.vectors.len(), 2);
        assert_eq!(mixer.errors.len(), 2);
    }

    #[test]
    fn test_linear_mixer() {
        let dim = 2;
        let mut mixer = LinearMixer::new(dim, 0.5);

        let v1 = array![1.0, 0.0];
        let e1 = array![0.5, 0.1];
        mixer.add(&v1, &e1);
        let _mixed1 = mixer.get_mixed();

        let v2 = array![2.0, 0.0];
        let e2 = array![0.3, 0.05];
        mixer.add(&v2, &e2);
        let mixed2 = mixer.get_mixed();

        // Should be average of previous and new
        assert!((mixed2[0] - 1.5).abs() < 1e-10);
        assert!((mixed2[1] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_mixer_reset() {
        let dim = 2;
        let mut mixer = PulayMixer::new(dim, 3, 0.0);

        let v1 = array![1.0, 0.0];
        let e1 = array![0.5, 0.1];
        mixer.add(&v1, &e1);

        mixer.reset();
        assert!(mixer.get_error() == 0.0);
    }
}
