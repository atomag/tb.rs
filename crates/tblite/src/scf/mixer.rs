use ndarray::{Array1, Array2, s};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Numerical error: {0}")]
    Numerical(String),
    #[error("Linalg error: {0}")]
    Linalg(#[from] ndarray_linalg::error::LinalgError),
}

pub type Result<T> = std::result::Result<T, Error>;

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
            max_vectors,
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
        let coeffs = solve_linear_system(&b, &rhs)?;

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

        // Apply damping if specified
        let damped_vector = if self.damping > 0.0 && !self.vectors.is_empty() {
            (1.0 - self.damping) * &self.vectors[self.vectors.len() - 1] + self.damping * vector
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
}

impl LinearMixer {
    pub fn new(dim: usize, alpha: f64) -> Self {
        Self {
            alpha,
            previous: Array1::zeros(dim),
        }
    }
}

impl Mixer for LinearMixer {
    fn add(&mut self, vector: &Array1<f64>, _error: &Array1<f64>) {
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
    }
}

/// Solve linear system A * x = b
fn solve_linear_system(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>> {
    // Use ndarray-linalg's solve_into method
    use ndarray_linalg::Solve;
    a.solve_into(b.clone()).map_err(|e| Error::Numerical(format!("Failed to solve linear system: {:?}", e)))
}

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
