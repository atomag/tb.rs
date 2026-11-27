//! Solver context for electronic structure calculations
//!
//! Reference: tblite/src/tblite/context/solver.f90

use crate::scf::solver::ScfEigensolver;
use crate::scf::ConvergenceCriteria;
use ndarray::Array2;

/// Electronic solver trait for creating solver instances
pub trait SolverFactory {
    /// Create a new electronic solver
    fn new_solver(
        &mut self,
        overlap: &Array2<f64>,
        nel: &[f64],
        kt: f64,
    ) -> crate::error::Result<Box<dyn ElectronicSolver>>;

    /// Delete an electronic solver instance
    fn delete_solver(&mut self, _solver: Box<dyn ElectronicSolver>) {}
}

/// Electronic solver trait - represents an instance of an electronic solver
pub trait ElectronicSolver {
    /// Get the convergence criteria
    fn convergence(&self) -> &ConvergenceCriteria;

    /// Get the eigensolver type
    fn eigensolver(&self) -> ScfEigensolver;
}

/// Configuration for the solver context
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Maximum number of SCF iterations
    pub max_iterations: usize,
    /// Convergence threshold for the density
    pub density_threshold: f64,
    /// Convergence threshold for the energy
    pub energy_threshold: f64,
    /// Electronic temperature (in Hartree)
    pub electronic_temperature: f64,
    /// SCF eigensolver algorithm
    pub eigensolver: ScfEigensolver,
    /// Mixing parameter for SCF
    pub mixing_parameter: f64,
    /// Number of historical steps for mixing
    pub mixing_history: usize,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 250,
            density_threshold: 1e-6,
            energy_threshold: 1e-6,
            electronic_temperature: 9.5e-6, // ~300K in Hartree
            eigensolver: ScfEigensolver::default(),
            mixing_parameter: 0.5,
            mixing_history: 10,
        }
    }
}

impl SolverConfig {
    /// Create a new solver configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Set maximum number of iterations
    pub fn with_max_iterations(mut self, max_iter: usize) -> Self {
        self.max_iterations = max_iter;
        self
    }

    /// Set density convergence threshold
    pub fn with_density_threshold(mut self, threshold: f64) -> Self {
        self.density_threshold = threshold;
        self
    }

    /// Set energy convergence threshold
    pub fn with_energy_threshold(mut self, threshold: f64) -> Self {
        self.energy_threshold = threshold;
        self
    }

    /// Set electronic temperature
    pub fn with_electronic_temperature(mut self, kt: f64) -> Self {
        self.electronic_temperature = kt;
        self
    }

    /// Set eigensolver algorithm
    pub fn with_eigensolver(mut self, solver: ScfEigensolver) -> Self {
        self.eigensolver = solver;
        self
    }

    /// Get the convergence criteria
    pub fn convergence_criteria(&self) -> ConvergenceCriteria {
        ConvergenceCriteria {
            energy_tolerance: self.energy_threshold,
            density_tolerance: self.density_threshold,
            max_iter: self.max_iterations,
            diis_tolerance: 1e-3, // default DIIS error threshold
        }
    }
}

/// Update solver settings (equivalent to Fortran solver_update)
pub fn solver_update(
    config: &mut SolverConfig,
    max_iter: Option<usize>,
    density_thresh: Option<f64>,
    energy_thresh: Option<f64>,
) {
    if let Some(iter) = max_iter {
        config.max_iterations = iter;
    }
    if let Some(dens) = density_thresh {
        config.density_threshold = dens;
    }
    if let Some(en) = energy_thresh {
        config.energy_threshold = en;
    }
}

/// Create a solver factory from configuration
pub fn solver_create(config: &SolverConfig) -> impl SolverFactory + '_ {
    struct DefaultSolverFactory {
        config: SolverConfig,
    }

    impl SolverFactory for DefaultSolverFactory {
        fn new_solver(
            &mut self,
            _overlap: &Array2<f64>,
            _nel: &[f64],
            _kt: f64,
        ) -> crate::error::Result<Box<dyn ElectronicSolver>> {
            // Placeholder - actual solver creation would involve
            // setting up the eigensolver with the given parameters
            Ok(Box::new(DefaultElectronicSolver {
                criteria: self.config.convergence_criteria(),
                eigensolver: self.config.eigensolver,
            }))
        }
    }

    DefaultSolverFactory {
        config: config.clone(),
    }
}

/// Default electronic solver implementation
#[derive(Debug, Clone)]
struct DefaultElectronicSolver {
    criteria: ConvergenceCriteria,
    eigensolver: ScfEigensolver,
}

impl ElectronicSolver for DefaultElectronicSolver {
    fn convergence(&self) -> &ConvergenceCriteria {
        &self.criteria
    }

    fn eigensolver(&self) -> ScfEigensolver {
        self.eigensolver
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solver_config_default() {
        let config = SolverConfig::default();
        assert_eq!(config.max_iterations, 250);
        assert_eq!(config.density_threshold, 1e-6);
    }

    #[test]
    fn test_solver_config_builder() {
        let config = SolverConfig::new()
            .with_max_iterations(100)
            .with_density_threshold(1e-4)
            .with_energy_threshold(1e-5)
            .with_electronic_temperature(0.001);

        assert_eq!(config.max_iterations, 100);
        assert_eq!(config.density_threshold, 1e-4);
        assert_eq!(config.energy_threshold, 1e-5);
        assert_eq!(config.electronic_temperature, 0.001);
    }

    #[test]
    fn test_solver_update() {
        let mut config = SolverConfig::default();
        solver_update(&mut config, Some(500), Some(1e-8), None);
        assert_eq!(config.max_iterations, 500);
        assert_eq!(config.density_threshold, 1e-8);
    }

    #[test]
    fn test_solver_create() {
        let config = SolverConfig::new();
        let factory = solver_create(&config);
        drop(factory); // Just ensure it builds
    }

    #[test]
    fn test_convergence_criteria() {
        let config = SolverConfig::new();
        let criteria = config.convergence_criteria();
        assert_eq!(criteria.max_iter, 250);
    }
}
