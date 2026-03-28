//! Geometry optimization workflow for xTB calculators.

use std::cell::RefCell;

use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::Array2;

use crate::calculator::Calculator;
use crate::error::{Error, Result};
use crate::optimize::lbfgs::{minimize, LbfgsEvaluation, LbfgsSettings, StepController};
use crate::wavefunction::Wavefunction;
use crate::xtb::singlepoint::{
    xtb_singlepoint, xtb_singlepoint_with_runtime, AccuracySettings, SinglepointResult,
    SinglepointRuntime,
};

/// Settings controlling the geometry-optimization loop.
#[derive(Debug, Clone)]
pub struct OptimizationSettings {
    pub max_cycles: usize,
    pub optimize_cell: bool,
    pub history_size: usize,
    pub max_line_search_steps: usize,
    pub min_step: Real,
    pub armijo: Real,
    pub max_atom_step: Real,
    pub max_cell_step_fraction: Real,
    pub force_rms_tolerance: Real,
    pub force_max_tolerance: Real,
    pub cell_rms_tolerance: Real,
    pub cell_max_tolerance: Real,
    pub accuracy: AccuracySettings,
}

impl Default for OptimizationSettings {
    fn default() -> Self {
        let mut accuracy = AccuracySettings::default();
        accuracy.compute_gradient = true;
        Self {
            max_cycles: 250,
            optimize_cell: true,
            history_size: 10,
            max_line_search_steps: 20,
            min_step: 1.0e-8,
            armijo: 1.0e-4,
            max_atom_step: 0.2,
            max_cell_step_fraction: 0.05,
            force_rms_tolerance: 1.0e-4,
            force_max_tolerance: 2.0e-4,
            cell_rms_tolerance: 1.0e-4,
            cell_max_tolerance: 2.0e-4,
            accuracy,
        }
    }
}

/// Final convergence metrics from the optimization.
#[derive(Debug, Clone, Default)]
pub struct OptimizationMetrics {
    pub force_rms: Real,
    pub force_max: Real,
    pub cell_gradient_rms: Real,
    pub cell_gradient_max: Real,
}

/// Result of a geometry optimization run.
#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub structure: Structure,
    pub final_singlepoint: SinglepointResult,
    pub converged: bool,
    pub cycles: usize,
    pub final_gradient_norm: Real,
    pub final_cell_gradient_norm: Real,
    pub metrics: OptimizationMetrics,
}

#[derive(Debug, Clone)]
struct ObjectiveState {
    structure: Structure,
    wavefunction: Wavefunction,
    singlepoint: SinglepointResult,
    metrics: OptimizationMetrics,
}

struct OptimizationWorkspace {
    trial_structure: Structure,
    accepted_wfn: Wavefunction,
    trial_wfn: Wavefunction,
    runtime: SinglepointRuntime,
}

#[derive(Debug, Clone)]
enum CoordinateMode {
    Cartesian,
    Reduced {
        active_columns: Vec<usize>,
        base_lattice: Matrix3<Real>,
    },
}

#[derive(Debug, Clone)]
struct CoordinateMapper {
    mode: CoordinateMode,
    natoms: usize,
}

impl CoordinateMapper {
    fn new(structure: &Structure, optimize_cell: bool) -> Result<Self> {
        let mode = match structure.periodic {
            PeriodicBoundary::None => CoordinateMode::Cartesian,
            periodic => {
                let lattice = structure.lattice.as_ref().ok_or_else(|| {
                    Error::InvalidInput("periodic structure has no lattice".to_string())
                })?;
                CoordinateMode::Reduced {
                    active_columns: if optimize_cell {
                        active_columns(periodic)
                    } else {
                        Vec::new()
                    },
                    base_lattice: lattice.vectors,
                }
            }
        };
        Ok(Self {
            mode,
            natoms: structure.natoms,
        })
    }

    #[cfg(test)]
    fn has_cell_dofs(&self) -> bool {
        matches!(
            self.mode,
            CoordinateMode::Reduced {
                ref active_columns,
                ..
            } if !active_columns.is_empty()
        )
    }

    fn dimension(&self) -> usize {
        match &self.mode {
            CoordinateMode::Cartesian => 3 * self.natoms,
            CoordinateMode::Reduced { active_columns, .. } => {
                3 * self.natoms + 3 * active_columns.len()
            }
        }
    }

    fn encode(&self, structure: &Structure) -> Result<Vec<Real>> {
        match &self.mode {
            CoordinateMode::Cartesian => Ok(structure
                .positions
                .iter()
                .flat_map(|position| [position.x, position.y, position.z])
                .collect()),
            CoordinateMode::Reduced { active_columns, .. } => {
                let lattice = structure.lattice.as_ref().ok_or_else(|| {
                    Error::InvalidInput("periodic structure has no lattice".to_string())
                })?;
                let inverse = lattice.vectors.try_inverse().ok_or_else(|| {
                    Error::InvalidInput("periodic lattice is singular".to_string())
                })?;
                let mut encoded = Vec::with_capacity(self.dimension());
                for position in &structure.positions {
                    let reduced = inverse * position.coords;
                    encoded.extend([reduced[0], reduced[1], reduced[2]]);
                }
                for &column in active_columns {
                    encoded.extend([
                        lattice.vectors[(0, column)],
                        lattice.vectors[(1, column)],
                        lattice.vectors[(2, column)],
                    ]);
                }
                Ok(encoded)
            }
        }
    }

    fn apply(&self, structure: &mut Structure, x: &[Real]) -> Result<()> {
        if x.len() != self.dimension() {
            return Err(Error::InvalidInput(format!(
                "optimization coordinate mismatch: got {} expected {}",
                x.len(),
                self.dimension()
            )));
        }

        match &self.mode {
            CoordinateMode::Cartesian => {
                for (iat, position) in structure.positions.iter_mut().enumerate() {
                    let offset = 3 * iat;
                    position.x = x[offset];
                    position.y = x[offset + 1];
                    position.z = x[offset + 2];
                }
            }
            CoordinateMode::Reduced {
                active_columns,
                base_lattice,
            } => {
                let lattice = self.lattice_from_state(x, active_columns, *base_lattice)?;
                structure.lattice = Some(Lattice::new(lattice));
                let mut offset = 0usize;
                for position in &mut structure.positions {
                    let reduced = Vector3::new(x[offset], x[offset + 1], x[offset + 2]);
                    let cartesian = lattice * reduced;
                    *position = Point3::new(cartesian[0], cartesian[1], cartesian[2]);
                    offset += 3;
                }
            }
        }
        Ok(())
    }

    fn flatten_gradient(
        &self,
        structure: &Structure,
        gradient: &Array2<Real>,
        stress: Option<&Array2<Real>>,
    ) -> Result<Vec<Real>> {
        match &self.mode {
            CoordinateMode::Cartesian => Ok(gradient.iter().copied().collect()),
            CoordinateMode::Reduced { active_columns, .. } => {
                let lattice = structure.lattice.as_ref().ok_or_else(|| {
                    Error::InvalidInput("periodic structure has no lattice".to_string())
                })?;
                let mut packed = Vec::with_capacity(self.dimension());
                let a_t = lattice.vectors.transpose();
                for iat in 0..self.natoms {
                    let cart =
                        Vector3::new(gradient[[iat, 0]], gradient[[iat, 1]], gradient[[iat, 2]]);
                    let reduced = a_t * cart;
                    packed.extend([reduced[0], reduced[1], reduced[2]]);
                }

                let stress = stress.ok_or_else(|| {
                    Error::InvalidInput(
                        "periodic cell optimization requires stress information".to_string(),
                    )
                })?;
                let inverse_t = lattice
                    .vectors
                    .try_inverse()
                    .ok_or_else(|| Error::InvalidInput("periodic lattice is singular".to_string()))?
                    .transpose();
                let sigma = ndarray_to_matrix(stress)?;
                let lattice_gradient = sigma * inverse_t;
                for &column in active_columns {
                    packed.extend([
                        lattice_gradient[(0, column)],
                        lattice_gradient[(1, column)],
                        lattice_gradient[(2, column)],
                    ]);
                }
                Ok(packed)
            }
        }
    }

    fn metrics(
        &self,
        structure: &Structure,
        gradient: &Array2<Real>,
        stress: Option<&Array2<Real>>,
    ) -> Result<(OptimizationMetrics, Real, Real)> {
        let force_sum_sq = gradient.iter().map(|value| value * value).sum::<Real>();
        let force_rms = if self.natoms > 0 {
            (force_sum_sq / (3 * self.natoms) as Real).sqrt()
        } else {
            0.0
        };
        let mut force_max: Real = 0.0;
        for iat in 0..self.natoms {
            let atom_norm = (gradient[[iat, 0]].powi(2)
                + gradient[[iat, 1]].powi(2)
                + gradient[[iat, 2]].powi(2))
            .sqrt();
            force_max = force_max.max(atom_norm);
        }

        let mut cell_sum_sq = 0.0;
        let mut cell_max: Real = 0.0;
        if let CoordinateMode::Reduced { active_columns, .. } = &self.mode {
            if !active_columns.is_empty() {
                let lattice = structure.lattice.as_ref().ok_or_else(|| {
                    Error::InvalidInput("periodic structure has no lattice".to_string())
                })?;
                let inverse_t = lattice
                    .vectors
                    .try_inverse()
                    .ok_or_else(|| Error::InvalidInput("periodic lattice is singular".to_string()))?
                    .transpose();
                let sigma = ndarray_to_matrix(stress.ok_or_else(|| {
                    Error::InvalidInput(
                        "periodic cell optimization requires stress information".to_string(),
                    )
                })?)?;
                let lattice_gradient = sigma * inverse_t;
                for &column in active_columns {
                    for row in 0..3 {
                        let value = lattice_gradient[(row, column)];
                        cell_sum_sq += value * value;
                        cell_max = cell_max.max(value.abs());
                    }
                }
            }
        }

        let cell_gradient_rms = match &self.mode {
            CoordinateMode::Reduced { active_columns, .. } if !active_columns.is_empty() => {
                (cell_sum_sq / (3 * active_columns.len()) as Real).sqrt()
            }
            _ => 0.0,
        };

        Ok((
            OptimizationMetrics {
                force_rms,
                force_max,
                cell_gradient_rms,
                cell_gradient_max: cell_max,
            },
            force_sum_sq.sqrt(),
            cell_sum_sq.sqrt(),
        ))
    }

    fn scale_direction(
        &self,
        x: &[Real],
        direction: &mut [Real],
        max_atom_step: Real,
        max_cell_step_fraction: Real,
    ) -> Result<()> {
        let mut scale: Real = 1.0;
        match &self.mode {
            CoordinateMode::Cartesian => {
                for iat in 0..self.natoms {
                    let offset = 3 * iat;
                    let step = Vector3::new(
                        direction[offset],
                        direction[offset + 1],
                        direction[offset + 2],
                    );
                    let norm = step.norm();
                    if norm > max_atom_step {
                        scale = scale.min(max_atom_step / norm);
                    }
                }
            }
            CoordinateMode::Reduced {
                active_columns,
                base_lattice,
            } => {
                let lattice = self.lattice_from_state(x, active_columns, *base_lattice)?;
                let mut offset = 0usize;
                for _iat in 0..self.natoms {
                    let reduced_step = Vector3::new(
                        direction[offset],
                        direction[offset + 1],
                        direction[offset + 2],
                    );
                    let cart_step = lattice * reduced_step;
                    let norm = cart_step.norm();
                    if norm > max_atom_step {
                        scale = scale.min(max_atom_step / norm);
                    }
                    offset += 3;
                }
                for &column in active_columns {
                    let column_step = Vector3::new(
                        direction[offset],
                        direction[offset + 1],
                        direction[offset + 2],
                    );
                    let current = lattice.column(column).norm();
                    let max_step = max_cell_step_fraction * current.max(1.0e-12);
                    let norm = column_step.norm();
                    if norm > max_step {
                        scale = scale.min(max_step / norm);
                    }
                    offset += 3;
                }
            }
        }

        if scale.is_finite() && scale < 1.0 {
            for value in direction.iter_mut() {
                *value *= scale;
            }
        }
        Ok(())
    }

    fn lattice_from_state(
        &self,
        x: &[Real],
        active_columns: &[usize],
        base_lattice: Matrix3<Real>,
    ) -> Result<Matrix3<Real>> {
        let mut lattice = base_lattice;
        let mut offset = 3 * self.natoms;
        for &column in active_columns {
            lattice[(0, column)] = x[offset];
            lattice[(1, column)] = x[offset + 1];
            lattice[(2, column)] = x[offset + 2];
            offset += 3;
        }
        let det = lattice.determinant();
        if !det.is_finite() || det.abs() < 1.0e-10 {
            return Err(Error::InvalidInput(
                "trial periodic lattice is singular".to_string(),
            ));
        }
        for column in 0..3 {
            let norm = lattice.column(column).norm();
            if !norm.is_finite() || norm < 1.0e-6 {
                return Err(Error::InvalidInput(format!(
                    "trial lattice column {} is degenerate",
                    column
                )));
            }
        }
        Ok(lattice)
    }
}

#[derive(Debug, Clone)]
struct XtbStepController {
    mapper: CoordinateMapper,
    max_atom_step: Real,
    max_cell_step_fraction: Real,
}

impl StepController for XtbStepController {
    fn scale_direction(&self, x: &[Real], direction: &mut [Real]) -> Result<()> {
        self.mapper.scale_direction(
            x,
            direction,
            self.max_atom_step,
            self.max_cell_step_fraction,
        )
    }
}

fn active_columns(periodic: PeriodicBoundary) -> Vec<usize> {
    match periodic {
        PeriodicBoundary::None => Vec::new(),
        PeriodicBoundary::Chain => vec![0],
        PeriodicBoundary::Slab => vec![0, 1],
        PeriodicBoundary::Bulk => vec![0, 1, 2],
    }
}

fn ndarray_to_matrix(array: &Array2<Real>) -> Result<Matrix3<Real>> {
    if array.shape() != [3, 3] {
        return Err(Error::InvalidInput(format!(
            "expected 3x3 matrix, got {:?}",
            array.shape()
        )));
    }
    Ok(Matrix3::new(
        array[[0, 0]],
        array[[0, 1]],
        array[[0, 2]],
        array[[1, 0]],
        array[[1, 1]],
        array[[1, 2]],
        array[[2, 0]],
        array[[2, 1]],
        array[[2, 2]],
    ))
}

fn evaluate_state(
    calculator: &dyn Calculator,
    template: &Structure,
    mapper: &CoordinateMapper,
    coordinates: &[Real],
    restart_wfn: &Wavefunction,
    settings: &OptimizationSettings,
) -> Result<LbfgsEvaluation<ObjectiveState>> {
    let mut structure = template.clone();
    mapper.apply(&mut structure, coordinates)?;

    let mut accuracy = settings.accuracy.clone();
    accuracy.compute_gradient = true;
    let mut wavefunction = restart_wfn.clone();
    let singlepoint = xtb_singlepoint(&structure, calculator, &mut wavefunction, accuracy)?;
    if !singlepoint.converged {
        return Err(Error::Convergence(
            "trial geometry SCF did not converge".to_string(),
        ));
    }
    let gradient = singlepoint
        .gradient
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing gradient for optimization".to_string()))?;
    let (metrics, force_norm, cell_norm) =
        mapper.metrics(&structure, gradient, singlepoint.stress.as_ref())?;
    let packed_gradient =
        mapper.flatten_gradient(&structure, gradient, singlepoint.stress.as_ref())?;
    if !packed_gradient.iter().all(|value| value.is_finite())
        || !singlepoint.energy.is_finite()
        || !force_norm.is_finite()
        || !cell_norm.is_finite()
    {
        return Err(Error::Numerical(
            "non-finite optimization objective state".to_string(),
        ));
    }

    Ok(LbfgsEvaluation {
        value: singlepoint.energy,
        gradient: packed_gradient,
        aux: ObjectiveState {
            structure,
            wavefunction,
            singlepoint,
            metrics,
        },
    })
}

fn evaluate_state_with_workspace(
    calculator: &dyn Calculator,
    template: &Structure,
    mapper: &CoordinateMapper,
    coordinates: &[Real],
    workspace: &mut OptimizationWorkspace,
    settings: &OptimizationSettings,
) -> Result<LbfgsEvaluation<ObjectiveState>> {
    workspace.trial_structure.clone_from(template);
    mapper.apply(&mut workspace.trial_structure, coordinates)?;

    let mut accuracy = settings.accuracy.clone();
    accuracy.compute_gradient = true;
    workspace
        .trial_wfn
        .copy_from_compatible(&workspace.accepted_wfn);
    let singlepoint = xtb_singlepoint_with_runtime(
        &workspace.trial_structure,
        calculator,
        &mut workspace.trial_wfn,
        accuracy,
        &mut workspace.runtime,
    )?;
    if !singlepoint.converged {
        return Err(Error::Convergence(
            "trial geometry SCF did not converge".to_string(),
        ));
    }
    let gradient = singlepoint
        .gradient
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing gradient for optimization".to_string()))?;
    let (metrics, force_norm, cell_norm) = mapper.metrics(
        &workspace.trial_structure,
        gradient,
        singlepoint.stress.as_ref(),
    )?;
    let packed_gradient = mapper.flatten_gradient(
        &workspace.trial_structure,
        gradient,
        singlepoint.stress.as_ref(),
    )?;
    if !packed_gradient.iter().all(|value| value.is_finite())
        || !singlepoint.energy.is_finite()
        || !force_norm.is_finite()
        || !cell_norm.is_finite()
    {
        return Err(Error::Numerical(
            "non-finite optimization objective state".to_string(),
        ));
    }

    Ok(LbfgsEvaluation {
        value: singlepoint.energy,
        gradient: packed_gradient,
        aux: ObjectiveState {
            structure: workspace.trial_structure.clone(),
            wavefunction: workspace.trial_wfn.clone(),
            singlepoint,
            metrics,
        },
    })
}

fn optimization_converged(
    settings: &OptimizationSettings,
    eval: &LbfgsEvaluation<ObjectiveState>,
    step_norm: Real,
) -> bool {
    let metrics = &eval.aux.metrics;
    let ionic_ok = metrics.force_rms <= settings.force_rms_tolerance
        && metrics.force_max <= settings.force_max_tolerance;
    let cell_ok = eval.aux.structure.periodic == PeriodicBoundary::None
        || !settings.optimize_cell
        || (metrics.cell_gradient_rms <= settings.cell_rms_tolerance
            && metrics.cell_gradient_max <= settings.cell_max_tolerance);
    let tiny_step = step_norm <= 1.0e-6;
    ionic_ok && cell_ok
        || (tiny_step
            && eval.gradient.iter().map(|v| v * v).sum::<Real>().sqrt()
                <= settings.force_max_tolerance)
}

/// Run a geometry optimization using analytical gradients from xTB.
pub fn xtb_optimize(
    calculator: &dyn Calculator,
    structure: &mut Structure,
    settings: &OptimizationSettings,
) -> Result<OptimizationResult> {
    if settings.max_cycles == 0 {
        return Err(Error::InvalidInput(
            "geometry optimization requires max_cycles > 0".to_string(),
        ));
    }
    if settings.min_step <= 0.0
        || settings.armijo <= 0.0
        || settings.max_atom_step <= 0.0
        || settings.max_cell_step_fraction <= 0.0
        || settings.force_rms_tolerance <= 0.0
        || settings.force_max_tolerance <= 0.0
        || settings.cell_rms_tolerance <= 0.0
        || settings.cell_max_tolerance <= 0.0
    {
        return Err(Error::InvalidInput(
            "geometry optimization settings must be positive".to_string(),
        ));
    }

    let xtb_calc = calculator
        .as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    let mapper = CoordinateMapper::new(structure, settings.optimize_cell)?;
    let x0 = mapper.encode(structure)?;
    let initial_wfn = Wavefunction::new(&xtb_calc.basis, structure)?;
    let initial = evaluate_state(calculator, structure, &mapper, &x0, &initial_wfn, settings)?;

    let workspace = RefCell::new(OptimizationWorkspace {
        trial_structure: structure.clone(),
        accepted_wfn: initial.aux.wavefunction.clone(),
        trial_wfn: initial.aux.wavefunction.clone(),
        runtime: SinglepointRuntime::default(),
    });
    let lbfgs_settings = LbfgsSettings {
        max_iterations: settings.max_cycles,
        history_size: settings.history_size,
        armijo: settings.armijo,
        max_line_search_steps: settings.max_line_search_steps,
        min_step: settings.min_step,
        ..LbfgsSettings::default()
    };
    let controller = XtbStepController {
        mapper: mapper.clone(),
        max_atom_step: settings.max_atom_step,
        max_cell_step_fraction: settings.max_cell_step_fraction,
    };

    let result = minimize(
        &x0,
        initial,
        &lbfgs_settings,
        &controller,
        |coordinates| {
            let mut workspace = workspace.borrow_mut();
            evaluate_state_with_workspace(
                calculator,
                structure,
                &mapper,
                coordinates,
                &mut workspace,
                settings,
            )
        },
        |eval, step_norm, _| {
            let mut workspace = workspace.borrow_mut();
            workspace
                .accepted_wfn
                .copy_from_compatible(&eval.aux.wavefunction);
            optimization_converged(settings, eval, step_norm)
        },
    )?;

    *structure = result.aux.structure.clone();
    let final_gradient_norm = result
        .aux
        .singlepoint
        .gradient
        .as_ref()
        .map(|gradient| {
            gradient
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt()
        })
        .unwrap_or(0.0);
    let final_cell_gradient_norm = match &mapper.mode {
        CoordinateMode::Reduced { active_columns, .. } if !active_columns.is_empty() => {
            result.aux.metrics.cell_gradient_rms * ((3 * active_columns.len()) as Real).sqrt()
        }
        _ => 0.0,
    };

    Ok(OptimizationResult {
        structure: result.aux.structure,
        final_singlepoint: result.aux.singlepoint,
        converged: result.converged,
        cycles: result.iterations,
        final_gradient_norm,
        final_cell_gradient_norm,
        metrics: result.aux.metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::calculator::XtbCalculator;
    use mctc::io::Element;
    use std::path::PathBuf;

    #[test]
    fn test_periodic_roundtrip_preserves_structure() {
        let mut structure = Structure::new(
            vec![Element::Titanium, Element::Oxygen],
            vec![Point3::new(0.1, 0.2, 0.3), Point3::new(1.0, 1.1, 1.2)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(4.0, 0.1, 0.0, 0.0, 4.5, 0.0, 0.0, 0.0, 5.0)),
            PeriodicBoundary::Bulk,
        );
        let mapper = CoordinateMapper::new(&structure, true).unwrap();
        let encoded = mapper.encode(&structure).unwrap();
        let original = structure.clone();
        mapper.apply(&mut structure, &encoded).unwrap();
        assert!((structure.positions[0] - original.positions[0]).norm() < 1.0e-10);
        assert!(
            (structure.lattice.as_ref().unwrap().vectors
                - original.lattice.as_ref().unwrap().vectors)
                .amax()
                < 1.0e-10
        );
    }

    #[test]
    fn test_xtb_optimize_rejects_singular_lattice_step() {
        let structure = Structure::new(vec![Element::Titanium], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(Lattice::new(Matrix3::identity()), PeriodicBoundary::Bulk);
        let mapper = CoordinateMapper::new(&structure, true).unwrap();
        let mut x = mapper.encode(&structure).unwrap();
        x[3] = 0.0;
        x[4] = 0.0;
        x[5] = 0.0;
        let mut working = structure.clone();
        let err = mapper.apply(&mut working, &x).unwrap_err();
        assert!(err.to_string().contains("singular"));
    }

    #[test]
    fn test_active_columns_follow_periodicity() {
        assert_eq!(active_columns(PeriodicBoundary::None), Vec::<usize>::new());
        assert_eq!(active_columns(PeriodicBoundary::Chain), vec![0]);
        assert_eq!(active_columns(PeriodicBoundary::Slab), vec![0, 1]);
        assert_eq!(active_columns(PeriodicBoundary::Bulk), vec![0, 1, 2]);
    }

    #[test]
    fn test_periodic_fixed_cell_mapper_keeps_lattice() {
        let original_lattice = Matrix3::new(4.0, 0.1, 0.2, 0.0, 5.0, 0.3, 0.0, 0.0, 6.0);
        let mut structure = Structure::new(
            vec![Element::Titanium, Element::Oxygen],
            vec![Point3::new(0.1, 0.2, 0.3), Point3::new(1.0, 1.1, 1.2)],
        )
        .unwrap()
        .with_lattice(Lattice::new(original_lattice), PeriodicBoundary::Slab);
        let mapper = CoordinateMapper::new(&structure, false).unwrap();
        assert_eq!(mapper.dimension(), 3 * structure.natoms);
        assert!(!mapper.has_cell_dofs());

        let mut encoded = mapper.encode(&structure).unwrap();
        encoded[0] += 0.05;
        encoded[4] -= 0.03;
        mapper.apply(&mut structure, &encoded).unwrap();

        assert!((structure.lattice.as_ref().unwrap().vectors - original_lattice).amax() < 1.0e-12);
    }

    #[test]
    fn test_xtb_optimize_co2_lowers_energy() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity_systems/CO2.xyz");
        let mut structure =
            mctc::io::read_structure(&path, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
        let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
        let initial = {
            let mut wfn = Wavefunction::default();
            xtb_singlepoint(
                &structure,
                &calculator,
                &mut wfn,
                AccuracySettings {
                    compute_gradient: true,
                    ..AccuracySettings::default()
                },
            )
            .unwrap()
        };
        let result = xtb_optimize(
            &calculator,
            &mut structure,
            &OptimizationSettings {
                max_cycles: 25,
                optimize_cell: false,
                ..OptimizationSettings::default()
            },
        )
        .unwrap();
        assert!(result.final_singlepoint.energy <= initial.energy + 1.0e-8);
    }
}
