use ndarray::Array2;

/// Convergence criteria for SCF
#[derive(Debug, Clone)]
pub struct ConvergenceCriteria {
    /// Energy convergence tolerance, in Hartree.
    pub energy_tolerance: f64,
    /// Density convergence tolerance.
    pub density_tolerance: f64,
    /// Maximum number of iterations.
    pub max_iter: usize,
    /// DIIS error tolerance.
    pub diis_tolerance: f64,
}

impl Default for ConvergenceCriteria {
    fn default() -> Self {
        Self {
            energy_tolerance: 1e-6,
            density_tolerance: 1e-5,
            max_iter: 250,
            diis_tolerance: 1e-3,
        }
    }
}

/// Method-resolved convergence parameters shared by host and resident executors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfConvergenceSpec {
    pub max_iter: usize,
    /// Energy convergence tolerance, in Hartree.
    pub energy_tolerance: f64,
    pub density_tolerance: f64,
}

impl ScfConvergenceSpec {
    /// Apply the method's threshold transform exactly once while retaining the common cycle budget.
    #[inline]
    pub fn from_criteria_with(
        criteria: &ConvergenceCriteria,
        transform: impl FnOnce(f64, f64) -> (f64, f64),
    ) -> Self {
        let (energy_threshold, density_threshold) = transform(criteria.energy_tolerance, criteria.density_tolerance);
        Self {
            max_iter: criteria.max_iter,
            energy_tolerance: energy_threshold,
            density_tolerance: density_threshold,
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
    let energy_converged = delta_e < criteria.energy_tolerance;
    let density_converged = rms_density < criteria.density_tolerance;

    let status = match (energy_converged, density_converged) {
        (true, true) => ConvergenceStatus::FullyConverged,
        (true, false) => ConvergenceStatus::EnergyConverged,
        (false, true) => ConvergenceStatus::DensityConverged,
        (false, false) => ConvergenceStatus::NotConverged,
    };

    (status, delta_e, rms_density)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convergence_spec_applies_method_transform_once() {
        let criteria = ConvergenceCriteria {
            energy_tolerance: 2.0e-6,
            density_tolerance: 3.0e-5,
            max_iter: 73,
            diis_tolerance: 1.0e-3,
        };
        let mut calls = 0usize;
        let spec = ScfConvergenceSpec::from_criteria_with(&criteria, |energy, density| {
            calls += 1;
            (energy * 0.5, density * 2.0)
        });

        assert_eq!(calls, 1);
        assert_eq!(spec.max_iter, 73);
        assert_eq!(spec.energy_tolerance, 1.0e-6);
        assert_eq!(spec.density_tolerance, 6.0e-5);
    }
}
