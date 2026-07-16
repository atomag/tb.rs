use crate::error::{Error, Result};
use crate::scf::diis::{coefficient_abs_sum, DiisCoefficientSolver};
use crate::scf::orbital_rotation::{scale_to_trust_radius, OrbitalRotationProblem};
use crate::scf::types::ScfKdiisSettings;
use ndarray::Array1;

#[derive(Debug, Clone)]
pub(crate) struct KdiisSettings {
    pub max_vectors: usize,
    pub coefficient_cap: f64,
    pub ridge: f64,
}

impl Default for KdiisSettings {
    fn default() -> Self {
        Self {
            max_vectors: 8,
            coefficient_cap: 64.0,
            ridge: 1.0e-14,
        }
    }
}

impl From<&ScfKdiisSettings> for KdiisSettings {
    fn from(settings: &ScfKdiisSettings) -> Self {
        Self {
            max_vectors: settings.max_vectors.max(1),
            coefficient_cap: settings.coefficient_cap,
            ridge: settings.ridge,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct KdiisHistory {
    dimension: usize,
    settings: KdiisSettings,
    candidates: Vec<Array1<f64>>,
    errors: Vec<Array1<f64>>,
    coefficient_solver: DiisCoefficientSolver,
}

impl KdiisHistory {
    pub(crate) fn new(dimension: usize, settings: KdiisSettings) -> Self {
        let max_vectors = settings.max_vectors.max(1);
        Self {
            dimension,
            settings: KdiisSettings {
                max_vectors,
                ..settings
            },
            candidates: Vec::with_capacity(max_vectors),
            errors: Vec::with_capacity(max_vectors),
            coefficient_solver: DiisCoefficientSolver::new(max_vectors),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.candidates.len()
    }

    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    pub(crate) fn clear(&mut self) {
        self.candidates.clear();
        self.errors.clear();
        self.coefficient_solver.reset();
    }

    pub(crate) fn push_candidate(
        &mut self,
        candidate: Array1<f64>,
        error: Array1<f64>,
    ) -> Result<()> {
        if candidate.len() != self.dimension {
            return Err(Error::InvalidInput(format!(
                "KDIIS candidate dimension {} does not match expected {}",
                candidate.len(),
                self.dimension
            )));
        }
        if error.len() != self.dimension {
            return Err(Error::InvalidInput(format!(
                "KDIIS error dimension {} does not match expected {}",
                error.len(),
                self.dimension
            )));
        }
        if self.candidates.len() >= self.settings.max_vectors {
            self.candidates.remove(0);
            self.errors.remove(0);
        }
        self.candidates.push(candidate);
        self.errors.push(error);
        Ok(())
    }

    pub(crate) fn solve_coefficients(&mut self) -> Result<Array1<f64>> {
        let n = self.errors.len();
        if n == 0 {
            return Err(Error::InvalidInput(
                "KDIIS coefficient solve needs at least one history vector".to_string(),
            ));
        }
        let ridge = self.settings.ridge.max(0.0);
        let coeffs = self.solve_coefficients_with_ridge(ridge)?;
        let abs_sum = coefficient_abs_sum(&coeffs);
        if !abs_sum.is_finite() || abs_sum > self.settings.coefficient_cap {
            return Err(Error::Numerical(format!(
                "KDIIS coefficient guard rejected abs-sum {abs_sum:.6e}"
            )));
        }
        Ok(coeffs)
    }

    pub(crate) fn extrapolate_candidate(&mut self) -> Result<Array1<f64>> {
        let coeffs = self.solve_coefficients()?;
        let mut mixed = Array1::<f64>::zeros(self.dimension);
        for (coeff, candidate) in coeffs.iter().zip(self.candidates.iter()) {
            mixed = &mixed + &(*coeff * candidate);
        }
        Ok(mixed)
    }

    fn solve_coefficients_with_ridge(&mut self, ridge: f64) -> Result<Array1<f64>> {
        self.coefficient_solver
            .solve_with_ridge(&self.errors, ridge)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct KdiisOrbitalController {
    settings: ScfKdiisSettings,
    history: Option<KdiisHistory>,
}

impl KdiisOrbitalController {
    pub(crate) fn new(settings: ScfKdiisSettings) -> Self {
        Self {
            settings,
            history: None,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.settings.enabled
    }

    pub(crate) fn proposed_step(
        &mut self,
        problem: &OrbitalRotationProblem,
    ) -> Result<Option<Array1<f64>>> {
        if !self.settings.enabled || problem.layout.is_empty() {
            return Ok(None);
        }
        let dimension = problem.layout.len();
        let needs_new_history = self
            .history
            .as_ref()
            .map(|history| history.dimension() != dimension)
            .unwrap_or(true);
        if needs_new_history {
            self.history = Some(KdiisHistory::new(
                dimension,
                KdiisSettings::from(&self.settings),
            ));
        }

        let candidate = problem.perturbative_update(self.settings.max_rotation_norm);
        if !candidate.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "KDIIS perturbative orbital step produced non-finite values".to_string(),
            ));
        }
        let gradient = problem.gradient.clone();
        let history = self.history.as_mut().expect("KDIIS history initialized");
        history.push_candidate(candidate.clone(), gradient)?;
        if history.len() < 2 {
            return Ok(Some(candidate));
        }

        let mut step = match history.extrapolate_candidate() {
            Ok(step) => step,
            Err(Error::Numerical(_)) => {
                history.clear();
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        if !step.iter().all(|value| value.is_finite()) {
            return Err(Error::Numerical(
                "KDIIS extrapolated orbital step produced non-finite values".to_string(),
            ));
        }
        scale_to_trust_radius(&mut step, self.settings.max_rotation_norm);
        Ok(Some(step))
    }

    pub(crate) fn reset(&mut self) {
        if let Some(history) = self.history.as_mut() {
            history.clear();
        }
        self.history = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn kdiis_coefficients_minimize_orthogonal_gradient_errors() {
        let mut history = KdiisHistory::new(
            2,
            KdiisSettings {
                max_vectors: 4,
                ..KdiisSettings::default()
            },
        );
        history
            .push_candidate(array![10.0, 0.0], array![1.0, 0.0])
            .unwrap();
        history
            .push_candidate(array![0.0, 20.0], array![0.0, 1.0])
            .unwrap();

        let coeffs = history.solve_coefficients().unwrap();
        let candidate = history.extrapolate_candidate().unwrap();

        assert_eq!(history.len(), 2);
        assert!((coeffs[0] - 0.5).abs() < 1.0e-14);
        assert!((coeffs[1] - 0.5).abs() < 1.0e-14);
        assert_eq!(candidate, array![5.0, 10.0]);
    }

    #[test]
    fn kdiis_history_keeps_only_newest_vectors() {
        let mut history = KdiisHistory::new(
            2,
            KdiisSettings {
                max_vectors: 2,
                ..KdiisSettings::default()
            },
        );
        history
            .push_candidate(array![100.0, 100.0], array![-1.0, -1.0])
            .unwrap();
        history
            .push_candidate(array![4.0, 0.0], array![1.0, 0.0])
            .unwrap();
        history
            .push_candidate(array![0.0, 6.0], array![0.0, 1.0])
            .unwrap();

        let candidate = history.extrapolate_candidate().unwrap();

        assert_eq!(history.len(), 2);
        assert_eq!(candidate, array![2.0, 3.0]);
    }

    #[test]
    fn kdiis_rejects_wrong_candidate_dimension() {
        let mut history = KdiisHistory::new(2, KdiisSettings::default());

        let error = history
            .push_candidate(array![1.0, 2.0, 3.0], array![0.0, 0.0])
            .unwrap_err()
            .to_string();

        assert!(error.contains("candidate dimension"));
    }

    #[test]
    fn kdiis_controller_uses_perturbative_step_before_history_is_ready() {
        use crate::scf::orbital_rotation::OrbitalRotationProblem;
        use ndarray::Array2;

        let fock = array![[0.0, 0.2], [0.2, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut controller = KdiisOrbitalController::new(ScfKdiisSettings {
            enabled: true,
            max_rotation_norm: 1.0,
            ..ScfKdiisSettings::default()
        });

        let step = controller.proposed_step(&problem).unwrap().unwrap();

        assert_eq!(step.len(), 1);
        assert!((step[0] + 0.2).abs() < 1.0e-14);
    }

    #[test]
    fn kdiis_controller_falls_back_when_coefficient_guard_rejects_extrapolation() {
        use crate::scf::orbital_rotation::OrbitalRotationProblem;
        use ndarray::Array2;

        let fock = array![[0.0, 0.2], [0.2, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut controller = KdiisOrbitalController::new(ScfKdiisSettings {
            enabled: true,
            max_rotation_norm: 1.0,
            coefficient_cap: 0.5,
            ..ScfKdiisSettings::default()
        });

        assert!(controller.proposed_step(&problem).unwrap().is_some());
        assert!(controller.proposed_step(&problem).unwrap().is_none());
    }
}
