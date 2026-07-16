use ndarray::Array2;

/// Convergence criteria for SCF
#[derive(Debug, Clone)]
pub struct ConvergenceCriteria {
    /// Energy convergence threshold (Hartree)
    pub energy: f64,
    /// Density convergence threshold
    pub density: f64,
    /// Maximum number of iterations
    pub max_iter: usize,
    /// DIIS error threshold
    pub diis_error: f64,
}

impl Default for ConvergenceCriteria {
    fn default() -> Self {
        Self {
            energy: 1e-6,
            density: 1e-5,
            max_iter: 250,
            diis_error: 1e-3,
        }
    }
}

/// Convergence status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceStatus {
    /// Not yet converged
    NotConverged,
    /// Converged by energy criterion
    EnergyConverged,
    /// Converged by density criterion
    DensityConverged,
    /// Converged by both criteria
    FullyConverged,
    /// Maximum iterations reached without convergence
    MaxIterationsReached,
}

impl ConvergenceStatus {
    /// Check if convergence status indicates fully converged
    pub fn is_fully_converged(&self) -> bool {
        *self == ConvergenceStatus::FullyConverged
            || *self == ConvergenceStatus::EnergyConverged
            || *self == ConvergenceStatus::DensityConverged
    }
}

/// Check SCF convergence
pub fn check_convergence(
    energy: f64,
    energy_prev: f64,
    density: &Array2<f64>,
    density_prev: &Array2<f64>,
    criteria: &ConvergenceCriteria,
) -> (ConvergenceStatus, f64, f64) {
    // Compute energy change
    let delta_e = (energy - energy_prev).abs();

    // Compute density change (RMS)
    let delta_p = density - density_prev;
    let rms_density = (delta_p.mapv(|x| x * x).sum() / delta_p.len() as f64).sqrt();

    // Check convergence criteria
    let energy_converged = delta_e < criteria.energy;
    let density_converged = rms_density < criteria.density;

    let status = match (energy_converged, density_converged) {
        (true, true) => ConvergenceStatus::FullyConverged,
        (true, false) => ConvergenceStatus::EnergyConverged,
        (false, true) => ConvergenceStatus::DensityConverged,
        (false, false) => ConvergenceStatus::NotConverged,
    };

    (status, delta_e, rms_density)
}
