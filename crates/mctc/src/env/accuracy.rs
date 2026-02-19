//! Accuracy and precision settings

/// Default real precision (64-bit)
pub type Real = f64;

/// Accuracy settings for numerical operations
#[derive(Debug, Clone, Copy)]
pub struct Accuracy {
    /// Energy convergence threshold
    pub energy: Real,
    /// Density convergence threshold
    pub density: Real,
    /// Gradient convergence threshold
    pub gradient: Real,
    /// Integral cutoff
    pub integral_cutoff: Real,
    /// SCF convergence threshold
    pub scf_convergence: Real,
}

impl Default for Accuracy {
    fn default() -> Self {
        Self {
            energy: 1e-6,
            density: 2e-5,
            gradient: 1e-4,
            integral_cutoff: 1e-10,
            scf_convergence: 1e-6,
        }
    }
}
