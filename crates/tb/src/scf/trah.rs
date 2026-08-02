use crate::error::{Error, Result};
use crate::lapack;
use crate::scf::orbital_rotation::{scale_to_trust_radius, vector_norm, OrbitalRotationProblem};
use crate::scf::types::{ScfTrahPreconditioner, ScfTrahSettings};
use ndarray::{s, Array1, Array2, ArrayView1};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MIN_VECTOR_NORM: f64 = 1.0e-12;
const ALPHA_BISECTION_STEPS: usize = 18;
const PSEUDO_RANDOM_SEED: u64 = 0x6a09_e667_f3bc_c909;
static RANDOM_SEED_COUNTER: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

pub(crate) trait TrahAoResponse {
    fn response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        step: ArrayView1<'_, f64>,
    ) -> Result<Vec<Array2<f64>>>;
}

pub(crate) struct TrahSigmaOperator<'a> {
    problem: &'a OrbitalRotationProblem,
    ao_response: Option<&'a mut dyn TrahAoResponse>,
}

impl<'a> TrahSigmaOperator<'a> {
    pub(crate) fn with_ao_response(
        problem: &'a OrbitalRotationProblem,
        ao_response: Option<&'a mut dyn TrahAoResponse>,
    ) -> Self {
        Self {
            problem,
            ao_response,
        }
    }

    pub(crate) fn dimension(&self) -> usize {
        self.problem.hessian_diagonal.len()
    }

    pub(crate) fn sigma(&mut self, vector: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if vector.len() != self.problem.hessian_diagonal.len() {
            return Err(Error::InvalidInput(format!(
                "TRAH sigma vector dimension {} does not match operator dimension {}",
                vector.len(),
                self.problem.hessian_diagonal.len()
            )));
        }
        if let Some(response) = self.ao_response.as_deref_mut() {
            let response_focks = response.response_focks(self.problem, vector)?;
            self.problem
                .sigma_from_response_focks(vector, &response_focks)
        } else {
            self.problem.fixed_fock_sigma(vector)
        }
    }

    fn diagonal(&self) -> &Array1<f64> {
        &self.problem.hessian_diagonal
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TrahMicroResult {
    pub step: Array1<f64>,
    pub residual_norm: f64,
    pub iterations: usize,
    pub alpha: f64,
    pub trust_radius_hit: bool,
    pub predicted_reduction: f64,
    sigma_step: Array1<f64>,
}

#[derive(Debug, Clone)]
pub(crate) struct TrahOrbitalController {
    settings: ScfTrahSettings,
}

impl TrahOrbitalController {
    pub(crate) fn new(settings: ScfTrahSettings) -> Self {
        Self { settings }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.settings.enabled
    }

    pub(crate) fn solve<'a>(
        &self,
        problem: &'a OrbitalRotationProblem,
        ao_response: Option<&'a mut dyn TrahAoResponse>,
    ) -> Result<Option<TrahMicroResult>> {
        if !self.settings.enabled || problem.layout.is_empty() {
            return Ok(None);
        }
        solve_augmented_hessian(problem, self.settings, ao_response).map(Some)
    }
}

pub(crate) fn solve_augmented_hessian<'a>(
    problem: &'a OrbitalRotationProblem,
    settings: ScfTrahSettings,
    ao_response: Option<&'a mut dyn TrahAoResponse>,
) -> Result<TrahMicroResult> {
    let mut operator = TrahSigmaOperator::with_ao_response(problem, ao_response);
    let gradient_norm = problem.gradient_norm();
    if gradient_norm <= 0.0 || !gradient_norm.is_finite() {
        return Ok(TrahMicroResult {
            step: Array1::zeros(problem.gradient.len()),
            residual_norm: 0.0,
            iterations: 0,
            alpha: settings.alpha_min.max(0.0),
            trust_radius_hit: false,
            predicted_reduction: 0.0,
            sigma_step: Array1::zeros(problem.gradient.len()),
        });
    }

    let trust_radius = settings.trust_radius.max(0.0);
    let alpha_min = settings.alpha_min.max(0.0);
    let alpha_max = settings.alpha_max.max(alpha_min);
    let mut low = alpha_min;
    let mut high = alpha_max;
    let seed = DavidsonSeed::build(problem.gradient.view(), &mut operator, settings)?;
    let mut best;
    if problem.gradient_norm() < settings.quadratic_region_start {
        let alpha = 1.0_f64.clamp(alpha_min, alpha_max);
        best = davidson_for_alpha_with_seed(
            problem.gradient.view(),
            &mut operator,
            settings,
            alpha,
            &seed,
        )?;
    } else {
        best = davidson_for_alpha_with_seed(
            problem.gradient.view(),
            &mut operator,
            settings,
            low,
            &seed,
        )?;
        for _ in 0..ALPHA_BISECTION_STEPS {
            let alpha = 0.5 * (low + high);
            let trial = davidson_for_alpha_with_seed(
                problem.gradient.view(),
                &mut operator,
                settings,
                alpha,
                &seed,
            )?;
            let norm = vector_norm(trial.step.view());
            if trust_radius > 0.0 && norm > trust_radius {
                high = alpha;
            } else {
                low = alpha;
                best = trial;
            }
        }
    }

    let mut step = best.step;
    let mut sigma_step = best.sigma_step;
    let before_scale_norm = vector_norm(step.view());
    scale_to_trust_radius(&mut step, trust_radius);
    if before_scale_norm.is_finite() && before_scale_norm > 0.0 {
        let after_scale_norm = vector_norm(step.view());
        let scale = after_scale_norm / before_scale_norm;
        if scale.is_finite() {
            sigma_step.mapv_inplace(|value| value * scale);
        }
    }
    let trust_radius_hit = trust_radius > 0.0 && before_scale_norm > trust_radius * (1.0 + 1.0e-10);
    let predicted_reduction = quadratic_model_predicted_reduction(
        problem.gradient.view(),
        step.view(),
        sigma_step.view(),
    );
    Ok(TrahMicroResult {
        step,
        residual_norm: best.residual_norm,
        iterations: best.iterations,
        alpha: best.alpha,
        trust_radius_hit,
        predicted_reduction,
        sigma_step,
    })
}

fn quadratic_model_predicted_reduction(
    gradient: ArrayView1<'_, f64>,
    step: ArrayView1<'_, f64>,
    sigma_step: ArrayView1<'_, f64>,
) -> f64 {
    if gradient.len() != step.len() || step.len() != sigma_step.len() {
        return f64::NAN;
    }
    let linear = gradient.dot(&step);
    let quadratic = 0.5 * step.dot(&sigma_step);
    -(linear + quadratic)
}

#[derive(Debug, Clone)]
struct DavidsonSeed {
    basis: Vec<Array1<f64>>,
    sigma_basis: Vec<Array1<f64>>,
    max_dim: usize,
}

impl DavidsonSeed {
    fn build(
        gradient: ArrayView1<'_, f64>,
        operator: &mut TrahSigmaOperator<'_>,
        settings: ScfTrahSettings,
    ) -> Result<Self> {
        let dimension = operator.dimension();
        if gradient.len() != dimension {
            return Err(Error::InvalidInput(format!(
                "TRAH gradient dimension {} does not match sigma dimension {dimension}",
                gradient.len()
            )));
        }
        let max_dim = settings
            .max_reduced_dimension
            .max(settings.nstart.max(1))
            .min(dimension);
        let basis = initial_basis(gradient, operator.diagonal(), settings, max_dim);
        let mut sigma_basis = Vec::with_capacity(max_dim);
        for vector in &basis {
            sigma_basis.push(operator.sigma(vector.view())?);
        }
        Ok(Self {
            basis,
            sigma_basis,
            max_dim,
        })
    }
}

fn davidson_for_alpha_with_seed(
    gradient: ArrayView1<'_, f64>,
    operator: &mut TrahSigmaOperator<'_>,
    settings: ScfTrahSettings,
    alpha: f64,
    seed: &DavidsonSeed,
) -> Result<TrahMicroResult> {
    let dimension = operator.dimension();
    if gradient.len() != dimension {
        return Err(Error::InvalidInput(format!(
            "TRAH gradient dimension {} does not match sigma dimension {dimension}",
            gradient.len()
        )));
    }
    let threshold = (settings.tol_fac_micro.max(0.0) * vector_norm(gradient))
        .max(settings.min_tol_micro.max(0.0));
    let max_dim = seed.max_dim.min(dimension);
    let mut basis = seed.basis.clone();
    let mut sigma_basis = seed.sigma_basis.clone();
    if basis.len() != sigma_basis.len() {
        return Err(Error::InvalidInput(format!(
            "TRAH Davidson seed has basis={} sigma={}",
            basis.len(),
            sigma_basis.len()
        )));
    }
    let mut last = None;

    for iter in 1..=settings.max_reduced_dimension.max(1) {
        let reduced = solve_reduced_augmented_hessian(
            &basis,
            &sigma_basis,
            operator.dimension(),
            gradient,
            alpha,
        )?;
        let residual = augmented_residual_from_cached_sigma(
            reduced.step.view(),
            reduced.basis_step.view(),
            &sigma_basis,
            gradient,
            reduced.eigenvalue,
            alpha,
        )?;
        let sigma_step = sigma_from_cached_basis_step(
            reduced.step.len(),
            reduced.basis_step.view(),
            &sigma_basis,
        )?;
        let residual_norm = vector_norm(residual.view());
        last = Some(TrahMicroResult {
            step: reduced.step.clone(),
            residual_norm,
            iterations: iter,
            alpha,
            trust_radius_hit: false,
            predicted_reduction: f64::NAN,
            sigma_step,
        });
        if residual_norm <= threshold || basis.len() >= max_dim {
            break;
        }

        let mut correction =
            precondition_residual(residual.view(), operator, reduced.eigenvalue, settings)?;
        orthogonalize_against(&mut correction, &basis);
        let norm = vector_norm(correction.view());
        if norm <= MIN_VECTOR_NORM || !norm.is_finite() {
            break;
        }
        correction.mapv_inplace(|value| value / norm);
        let correction_sigma = operator.sigma(correction.view())?;
        basis.push(correction);
        sigma_basis.push(correction_sigma);
    }

    last.ok_or_else(|| Error::Numerical("TRAH Davidson did not produce a micro step".to_string()))
}

#[derive(Debug, Clone)]
struct ReducedAhResult {
    step: Array1<f64>,
    basis_step: Array1<f64>,
    eigenvalue: f64,
}

fn solve_reduced_augmented_hessian(
    basis: &[Array1<f64>],
    sigma_basis: &[Array1<f64>],
    dimension: usize,
    gradient: ArrayView1<'_, f64>,
    alpha: f64,
) -> Result<ReducedAhResult> {
    let m = basis.len();
    if m == 0 {
        return Err(Error::InvalidInput(
            "TRAH reduced AH solve needs at least one basis vector".to_string(),
        ));
    }
    if sigma_basis.len() != m {
        return Err(Error::InvalidInput(format!(
            "TRAH reduced AH solve needs one sigma per basis vector, got basis={} sigma={}",
            m,
            sigma_basis.len()
        )));
    }
    let mut reduced = Array2::<f64>::zeros((m + 1, m + 1));

    for i in 0..m {
        reduced[[0, i + 1]] = alpha * basis[i].dot(&gradient);
        reduced[[i + 1, 0]] = reduced[[0, i + 1]];
        for j in 0..m {
            reduced[[i + 1, j + 1]] = basis[i].dot(&sigma_basis[j]);
        }
    }

    let (eigenvalues, eigenvectors) = lapack::eigenvalues_eigenvectors(&reduced)?;
    if eigenvectors.ncols() != eigenvalues.len() {
        return Err(Error::Numerical(format!(
            "TRAH reduced eigensolver returned {} vectors for {} eigenvalues",
            eigenvectors.ncols(),
            eigenvalues.len()
        )));
    }
    let mut selected_root = None;
    for root_idx in 0..eigenvalues.len() {
        let root = eigenvectors.column(root_idx);
        let scalar = root[0];
        if eigenvalues[root_idx].is_finite() && scalar.is_finite() && scalar.abs() > MIN_VECTOR_NORM
        {
            selected_root = Some((eigenvalues[root_idx], root_idx, scalar));
            break;
        }
    }
    let (eigenvalue, root_idx, scalar) = selected_root.ok_or_else(|| {
        Error::Numerical(
            "TRAH reduced AH solve found no root with a finite scalar component".to_string(),
        )
    })?;
    let root = eigenvectors.column(root_idx);
    let reduced_step = root.slice(s![1..]).to_owned() / scalar;
    let mut full_step = Array1::<f64>::zeros(dimension);
    for (coeff, basis_vector) in reduced_step.iter().zip(basis.iter()) {
        full_step = &full_step + &(*coeff * basis_vector);
    }

    Ok(ReducedAhResult {
        step: full_step,
        basis_step: reduced_step,
        eigenvalue,
    })
}

fn augmented_residual_from_cached_sigma(
    step: ArrayView1<'_, f64>,
    basis_step: ArrayView1<'_, f64>,
    sigma_basis: &[Array1<f64>],
    gradient: ArrayView1<'_, f64>,
    eigenvalue: f64,
    alpha: f64,
) -> Result<Array1<f64>> {
    let sigma = sigma_from_cached_basis_step(step.len(), basis_step, sigma_basis)?;
    Ok(&sigma + &(alpha * &gradient) - &(eigenvalue * &step))
}

fn sigma_from_cached_basis_step(
    step_len: usize,
    basis_step: ArrayView1<'_, f64>,
    sigma_basis: &[Array1<f64>],
) -> Result<Array1<f64>> {
    if basis_step.len() != sigma_basis.len() {
        return Err(Error::InvalidInput(format!(
            "TRAH cached residual needs one coefficient per sigma vector, got coeff={} sigma={}",
            basis_step.len(),
            sigma_basis.len()
        )));
    }
    let mut sigma = Array1::<f64>::zeros(step_len);
    for (coefficient, sigma_vector) in basis_step.iter().zip(sigma_basis.iter()) {
        if sigma_vector.len() != step_len {
            return Err(Error::InvalidInput(format!(
                "TRAH cached sigma vector length {} does not match step length {}",
                sigma_vector.len(),
                step_len
            )));
        }
        sigma.scaled_add(*coefficient, sigma_vector);
    }
    Ok(sigma)
}

fn precondition_residual(
    residual: ArrayView1<'_, f64>,
    operator: &mut TrahSigmaOperator<'_>,
    eigenvalue: f64,
    settings: ScfTrahSettings,
) -> Result<Array1<f64>> {
    match settings.preconditioner {
        ScfTrahPreconditioner::None => Ok(-&residual),
        ScfTrahPreconditioner::Diag => Ok(precondition_residual_diagonal(
            residual,
            operator.diagonal(),
            eigenvalue,
            settings.min_gap,
        )),
        ScfTrahPreconditioner::Full => {
            precondition_residual_full(residual, operator, eigenvalue, settings)
        }
    }
}

fn precondition_residual_diagonal(
    residual: ArrayView1<'_, f64>,
    diagonal: &Array1<f64>,
    eigenvalue: f64,
    min_gap: f64,
) -> Array1<f64> {
    assert_eq!(
        residual.len(),
        diagonal.len(),
        "TRAH diagonal preconditioner length mismatch"
    );
    let min_gap = min_gap.abs().max(1.0e-8);
    let mut correction = Array1::<f64>::zeros(residual.len());
    for idx in 0..residual.len() {
        let denom = (diagonal[idx] - eigenvalue).abs().max(min_gap);
        correction[idx] = -residual[idx] / denom;
    }
    correction
}

fn precondition_residual_full(
    residual: ArrayView1<'_, f64>,
    operator: &mut TrahSigmaOperator<'_>,
    eigenvalue: f64,
    settings: ScfTrahSettings,
) -> Result<Array1<f64>> {
    let dimension = residual.len().min(operator.dimension());
    if dimension == 0 {
        return Ok(Array1::zeros(residual.len()));
    }
    let max_red = settings
        .preconditioner_max_reduced_dimension
        .max(1)
        .min(dimension);
    let mut selected: Vec<usize> = (0..dimension).collect();
    selected.sort_by(|&lhs, &rhs| {
        residual[rhs]
            .abs()
            .partial_cmp(&residual[lhs].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    selected.truncate(max_red);
    selected.sort_unstable();

    let mut correction =
        precondition_residual_diagonal(residual, operator.diagonal(), eigenvalue, settings.min_gap);
    if selected.is_empty() {
        return Ok(correction);
    }

    let nred = selected.len();
    let mut hessian = Array2::<f64>::zeros((nred, nred));
    for (col, &source_idx) in selected.iter().enumerate() {
        let mut unit = Array1::<f64>::zeros(operator.dimension());
        unit[source_idx] = 1.0;
        let sigma = operator.sigma(unit.view())?;
        for (row, &target_idx) in selected.iter().enumerate() {
            hessian[[row, col]] = sigma[target_idx];
        }
    }
    for idx in 0..nred {
        hessian[[idx, idx]] -= eigenvalue;
    }
    let rhs = Array1::from_iter(selected.iter().map(|&idx| -residual[idx]));
    let reduced = lapack::solve_linear(&hessian, &rhs)?;
    for (value, &idx) in reduced.iter().zip(selected.iter()) {
        correction[idx] = *value;
    }
    Ok(correction)
}

fn initial_basis(
    gradient: ArrayView1<'_, f64>,
    diagonal: &Array1<f64>,
    settings: ScfTrahSettings,
    max_dim: usize,
) -> Vec<Array1<f64>> {
    assert_eq!(
        gradient.len(),
        diagonal.len(),
        "TRAH initial-basis diagonal length mismatch"
    );
    let mut basis = Vec::new();
    let nstart = settings.nstart.max(1);
    let mut noise = DavidsonStartNoise::from_settings(settings);
    let mut first = Array1::<f64>::zeros(gradient.len());
    match settings.preconditioner {
        ScfTrahPreconditioner::None => {
            for idx in 0..gradient.len() {
                first[idx] = -gradient[idx];
            }
        }
        ScfTrahPreconditioner::Diag | ScfTrahPreconditioner::Full => {
            for idx in 0..gradient.len() {
                first[idx] = -gradient[idx] / diagonal[idx].abs().max(1.0e-8);
            }
        }
    }
    if let Some(noise) = noise.as_mut() {
        noise.apply(&mut first);
    }
    push_normalized(&mut basis, first, max_dim);

    let mut ranked: Vec<usize> = (0..gradient.len()).collect();
    ranked.sort_by(|&lhs, &rhs| {
        gradient[rhs]
            .abs()
            .partial_cmp(&gradient[lhs].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for idx in ranked {
        if basis.len() >= nstart || basis.len() >= max_dim {
            break;
        }
        let mut unit = Array1::<f64>::zeros(gradient.len());
        unit[idx] = if gradient[idx] >= 0.0 { -1.0 } else { 1.0 };
        if let Some(noise) = noise.as_mut() {
            noise.apply(&mut unit);
        }
        orthogonalize_against(&mut unit, &basis);
        push_normalized(&mut basis, unit, max_dim);
    }
    if basis.is_empty() && !gradient.is_empty() {
        let mut unit = Array1::<f64>::zeros(gradient.len());
        unit[0] = 1.0;
        basis.push(unit);
    }
    basis
}

#[derive(Debug, Clone)]
struct DavidsonStartNoise {
    state: u64,
    max_noise: f64,
}

impl DavidsonStartNoise {
    fn from_settings(settings: ScfTrahSettings) -> Option<Self> {
        let max_noise = settings.max_noise.abs();
        if !settings.randomize || max_noise == 0.0 || !max_noise.is_finite() {
            return None;
        }
        let seed = if settings.pseudo_random {
            PSEUDO_RANDOM_SEED
        } else {
            let time_seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos() as u64)
                .unwrap_or(PSEUDO_RANDOM_SEED);
            time_seed ^ RANDOM_SEED_COUNTER.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
        };
        Some(Self {
            state: seed,
            max_noise,
        })
    }

    fn apply(&mut self, vector: &mut Array1<f64>) {
        for value in vector.iter_mut() {
            *value += self.next_noise();
        }
    }

    fn next_noise(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let unit = (z as f64) / (u64::MAX as f64);
        (2.0 * unit - 1.0) * self.max_noise
    }
}

fn push_normalized(basis: &mut Vec<Array1<f64>>, mut vector: Array1<f64>, max_dim: usize) {
    if basis.len() >= max_dim {
        return;
    }
    orthogonalize_against(&mut vector, basis);
    let norm = vector_norm(vector.view());
    if norm > MIN_VECTOR_NORM && norm.is_finite() {
        vector.mapv_inplace(|value| value / norm);
        basis.push(vector);
    }
}

fn orthogonalize_against(vector: &mut Array1<f64>, basis: &[Array1<f64>]) {
    for existing in basis {
        let projection = existing.dot(vector);
        *vector = &*vector - &(projection * existing);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::orbital_rotation::OrbitalRotationProblem;
    use crate::scf::types::ScfTrahPreconditioner;
    use ndarray::array;

    #[test]
    fn trah_sigma_applies_diagonal_hessian() {
        let fock = array![[0.0, 0.0], [0.0, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut operator = TrahSigmaOperator::with_ao_response(&problem, None);

        let sigma = operator.sigma(array![3.0].view()).unwrap();

        assert_eq!(sigma, array![12.0]);
    }

    #[test]
    fn trah_sigma_uses_ao_response_provider() {
        struct FixedAoResponse {
            focks: Vec<Array2<f64>>,
            calls: usize,
        }

        impl TrahAoResponse for FixedAoResponse {
            fn response_focks(
                &mut self,
                problem: &OrbitalRotationProblem,
                step: ArrayView1<'_, f64>,
            ) -> Result<Vec<Array2<f64>>> {
                let density_response = problem.density_response(step)?;
                assert!((density_response[0][[0, 1]] - 1.0).abs() < 1.0e-14);
                self.calls += 1;
                Ok(self.focks.clone())
            }
        }

        let fock = array![[0.0, 0.0], [0.0, 2.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 2.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut response = FixedAoResponse {
            focks: vec![array![[0.0, 0.25], [0.25, 0.0]]],
            calls: 0,
        };
        let mut operator = TrahSigmaOperator::with_ao_response(&problem, Some(&mut response));

        let sigma = operator.sigma(array![0.5].view()).unwrap();

        assert!((sigma[0] - 5.0).abs() < 1.0e-14);
        assert_eq!(response.calls, 1);
    }

    #[test]
    fn trah_augmented_hessian_respects_trust_radius() {
        let fock = array![[0.0, 0.3], [0.3, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let result = solve_augmented_hessian(
            &problem,
            ScfTrahSettings {
                enabled: true,
                trust_radius: 0.1,
                alpha_min: 0.1,
                alpha_max: 100.0,
                min_tol_micro: 1.0e-12,
                ..ScfTrahSettings::default()
            },
            None,
        )
        .unwrap();

        assert!(vector_norm(result.step.view()) <= 0.1 * (1.0 + 1.0e-10));
        assert!(result.iterations >= 1);
    }

    #[test]
    fn trah_davidson_reduces_to_newton_step_when_inside_trust_region() {
        let fock = array![[0.0, 0.05], [0.05, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let result = solve_augmented_hessian(
            &problem,
            ScfTrahSettings {
                enabled: true,
                trust_radius: 1.0,
                alpha_min: 0.1,
                alpha_max: 100.0,
                min_tol_micro: 1.0e-12,
                quadratic_region_start: 10.0,
                ..ScfTrahSettings::default()
            },
            None,
        )
        .unwrap();

        assert!((result.step[0] + 0.05).abs() < 5.0e-3);
    }

    #[test]
    fn trah_none_preconditioner_uses_raw_residual_direction() {
        let fock = array![[0.0, 0.0], [0.0, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut operator = TrahSigmaOperator::with_ao_response(&problem, None);
        let correction = precondition_residual(
            array![2.0].view(),
            &mut operator,
            0.0,
            ScfTrahSettings {
                preconditioner: ScfTrahPreconditioner::None,
                ..ScfTrahSettings::default()
            },
        )
        .unwrap();

        assert_eq!(correction, array![-2.0]);
    }

    #[test]
    fn trah_full_preconditioner_uses_sigma_couplings_for_selected_pairs() {
        struct CoupledAoResponse {
            coupling: Array2<f64>,
        }

        impl TrahAoResponse for CoupledAoResponse {
            fn response_focks(
                &mut self,
                _problem: &OrbitalRotationProblem,
                step: ArrayView1<'_, f64>,
            ) -> Result<Vec<Array2<f64>>> {
                let response = self.coupling.dot(&step.to_owned());
                Ok(vec![array![
                    [0.0, 0.0, 0.0],
                    [0.25 * response[0], 0.0, 0.0],
                    [0.25 * response[1], 0.0, 0.0],
                ]])
            }
        }

        let fock = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let coeff = Array2::eye(3);
        let energies = vec![array![0.0, 1.0, 2.0]];
        let occupations = vec![array![2.0, 0.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut response = CoupledAoResponse {
            coupling: array![[0.0, 1.0], [1.0, 0.0]],
        };
        let mut operator = TrahSigmaOperator::with_ao_response(&problem, Some(&mut response));
        let settings = ScfTrahSettings {
            preconditioner: ScfTrahPreconditioner::Full,
            preconditioner_max_reduced_dimension: 2,
            ..ScfTrahSettings::default()
        };

        let correction =
            precondition_residual(array![1.0, 2.0].view(), &mut operator, 0.0, settings).unwrap();
        let expected =
            crate::lapack::solve_linear(&array![[4.0, 1.0], [1.0, 8.0]], &array![-1.0, -2.0])
                .unwrap();

        assert!((&correction - &expected)
            .iter()
            .all(|value| value.abs() < 1.0e-12));
    }

    #[test]
    fn trah_davidson_reuses_sigma_for_existing_basis_vectors() {
        struct CountingAoResponse {
            coupling: Array2<f64>,
            calls: usize,
        }

        impl TrahAoResponse for CountingAoResponse {
            fn response_focks(
                &mut self,
                _problem: &OrbitalRotationProblem,
                step: ArrayView1<'_, f64>,
            ) -> Result<Vec<Array2<f64>>> {
                self.calls += 1;
                let response = self.coupling.dot(&step.to_owned());
                Ok(vec![array![
                    [0.0, 0.0, 0.0],
                    [0.25 * response[0], 0.0, 0.0],
                    [0.25 * response[1], 0.0, 0.0],
                ]])
            }
        }

        let fock = array![[0.0, 0.25, 0.10], [0.25, 1.0, 0.0], [0.10, 0.0, 2.0]];
        let coeff = Array2::eye(3);
        let energies = vec![array![0.0, 1.0, 2.0]];
        let occupations = vec![array![2.0, 0.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut response = CountingAoResponse {
            coupling: array![[0.0, 1.0], [1.0, 0.0]],
            calls: 0,
        };
        let result = {
            let mut operator = TrahSigmaOperator::with_ao_response(&problem, Some(&mut response));
            let seed = DavidsonSeed::build(
                problem.gradient.view(),
                &mut operator,
                ScfTrahSettings {
                    max_reduced_dimension: 2,
                    nstart: 1,
                    min_tol_micro: 0.0,
                    tol_fac_micro: 0.0,
                    randomize: false,
                    preconditioner: ScfTrahPreconditioner::Diag,
                    ..ScfTrahSettings::default()
                },
            )
            .unwrap();
            davidson_for_alpha_with_seed(
                problem.gradient.view(),
                &mut operator,
                ScfTrahSettings {
                    max_reduced_dimension: 2,
                    nstart: 1,
                    min_tol_micro: 0.0,
                    tol_fac_micro: 0.0,
                    randomize: false,
                    preconditioner: ScfTrahPreconditioner::Diag,
                    ..ScfTrahSettings::default()
                },
                1.0,
                &seed,
            )
            .unwrap()
        };

        assert_eq!(result.iterations, 2);
        assert_eq!(
            response.calls, 2,
            "linear sigma should be evaluated once per Davidson basis vector"
        );
    }

    #[test]
    fn trah_alpha_bisection_reuses_alpha_independent_start_sigma() {
        struct CountingAoResponse {
            calls: usize,
        }

        impl TrahAoResponse for CountingAoResponse {
            fn response_focks(
                &mut self,
                _problem: &OrbitalRotationProblem,
                _step: ArrayView1<'_, f64>,
            ) -> Result<Vec<Array2<f64>>> {
                self.calls += 1;
                Ok(vec![Array2::<f64>::zeros((2, 2))])
            }
        }

        let fock = array![[0.0, 0.5], [0.5, 1.0]];
        let coeff = Array2::eye(2);
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let mut response = CountingAoResponse { calls: 0 };
        let result = solve_augmented_hessian(
            &problem,
            ScfTrahSettings {
                enabled: true,
                max_reduced_dimension: 1,
                nstart: 1,
                trust_radius: 0.01,
                quadratic_region_start: 0.0,
                min_tol_micro: 0.0,
                tol_fac_micro: 0.0,
                randomize: false,
                ..ScfTrahSettings::default()
            },
            Some(&mut response),
        )
        .unwrap();

        assert_eq!(result.iterations, 1);
        assert_eq!(
            response.calls, 1,
            "alpha bisection should reuse the alpha-independent start sigma"
        );
    }

    #[test]
    fn trah_reduced_ah_skips_scalar_singular_roots() {
        struct DestabilizingAoResponse;

        impl TrahAoResponse for DestabilizingAoResponse {
            fn response_focks(
                &mut self,
                _problem: &OrbitalRotationProblem,
                step: ArrayView1<'_, f64>,
            ) -> Result<Vec<Array2<f64>>> {
                Ok(vec![array![
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [-5.0 * step[1], 0.0, 0.0],
                ]])
            }
        }

        let fock = array![[0.0, 0.25, 0.0], [0.25, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let coeff = Array2::eye(3);
        let energies = vec![array![0.0, 1.0, 2.0]];
        let occupations = vec![array![2.0, 0.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, 1, 1.0e-8)
                .unwrap();
        let basis = vec![array![1.0, 0.0], array![0.0, 1.0]];
        let mut response = DestabilizingAoResponse;
        let mut operator = TrahSigmaOperator::with_ao_response(&problem, Some(&mut response));
        let sigma_basis = basis
            .iter()
            .map(|vector| operator.sigma(vector.view()))
            .collect::<Result<Vec<_>>>()
            .unwrap();

        let reduced = solve_reduced_augmented_hessian(
            &basis,
            &sigma_basis,
            operator.dimension(),
            problem.gradient.view(),
            1.0,
        )
        .unwrap();

        assert!(reduced.eigenvalue > -12.0);
        assert!(reduced.step[0].is_finite());
        assert!(reduced.step[1].abs() < 1.0e-10);
    }

    #[test]
    fn trah_pseudorandom_starts_are_reproducible_and_distinct_from_ranked_units() {
        let gradient = array![3.0, -2.0, 1.0];
        let diagonal = array![6.0, 4.0, 2.0];
        let deterministic = initial_basis(
            gradient.view(),
            &diagonal,
            ScfTrahSettings {
                randomize: false,
                nstart: 3,
                ..ScfTrahSettings::default()
            },
            3,
        );
        let randomized_a = initial_basis(
            gradient.view(),
            &diagonal,
            ScfTrahSettings {
                randomize: true,
                pseudo_random: true,
                max_noise: 1.0e-2,
                nstart: 3,
                ..ScfTrahSettings::default()
            },
            3,
        );
        let randomized_b = initial_basis(
            gradient.view(),
            &diagonal,
            ScfTrahSettings {
                randomize: true,
                pseudo_random: true,
                max_noise: 1.0e-2,
                nstart: 3,
                ..ScfTrahSettings::default()
            },
            3,
        );

        assert_eq!(randomized_a, randomized_b);
        assert_eq!(randomized_a.len(), deterministic.len());
        assert!(randomized_a
            .iter()
            .zip(deterministic.iter())
            .any(|(lhs, rhs)| (lhs - rhs).iter().any(|value| value.abs() > 1.0e-8)));
    }
}
