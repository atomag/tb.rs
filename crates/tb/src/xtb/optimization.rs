//! Geometry optimization workflow for xTB calculators.

#![deny(missing_docs)]

use std::cell::RefCell;

use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::Array2;

use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::optimize::lbfgs::{
    minimize, LbfgsEvaluation, LbfgsSettings, LbfgsTraceEntry, LineSearchMode, StepController,
};
use crate::xtb::common::PreparedXtbSystem;
use crate::xtb::singlepoint::{
    xtb_singlepoint, xtb_singlepoint_with_runtime, ScfOptions, SinglepointExecutionRuntime,
    SinglepointOutput,
};
use crate::xtb::{gradient_from_raw, GradientResult};

/// Settings controlling the geometry-optimization loop.
#[derive(Debug, Clone)]
pub struct OptimizationSettings {
    /// Maximum accepted geometry-optimization cycles.
    pub max_cycles: usize,
    /// Optimize enabled lattice deformations for periodic structures.
    pub optimize_cell: bool,
    /// Number of retained displacement/gradient pairs in L-BFGS history.
    pub history_size: usize,
    /// Line-search acceptance algorithm for the proposed geometry direction.
    pub line_search: LineSearchMode,
    /// Initial inverse-Hessian scale for the mixed optimization coordinates.
    pub lbfgs_alpha: Real,
    /// Update the inverse-Hessian scale using accepted displacement/gradient pairs.
    pub lbfgs_adaptive_scaling: bool,
    /// Multiplicative damping of the proposed optimization step.
    pub damping: Real,
    /// Maximum trial evaluations in a line search.
    pub max_line_search_steps: usize,
    /// Smallest line-search multiplier before reporting an unsuccessful search.
    pub min_step: Real,
    /// Sufficient-decrease coefficient for the Armijo line search.
    pub armijo: Real,
    /// Sufficient-decrease coefficient for the Wolfe line search.
    pub wolfe_c1: Real,
    /// Curvature coefficient for the Wolfe line search.
    pub wolfe_c2: Real,
    /// Maximum Wolfe line-search multiplier along the proposed direction.
    pub wolfe_step_max: Real,
    /// Maximum Cartesian displacement of one atom in Bohr per proposed step.
    pub max_atom_step: Real,
    /// Maximum lattice-vector displacement relative to that vector's current length.
    pub max_cell_step_fraction: Real,
    /// Enabled deformation components in `(xx, yy, zz, yz, xz, xy)` order.
    ///
    /// `None` selects the periodicity-dependent mask. An off-diagonal flag enables
    /// both corresponding matrix entries. Fixed atoms follow the cell deformation.
    pub cell_mask: Option<[bool; 6]>,
    /// Positive scale applied to dimensionless deformation coordinates.
    ///
    /// `None` uses `max(natoms, 1)`. Cell gradients and their convergence thresholds
    /// are expressed with respect to these scaled coordinates.
    pub cell_factor: Option<Real>,
    /// RMS Cartesian force-component convergence threshold in Hartree/Bohr.
    pub force_rms_tolerance: Real,
    /// Maximum Cartesian force-component convergence threshold in Hartree/Bohr.
    pub force_max_tolerance: Real,
    /// RMS derivative threshold for active, scaled cell coordinates, in Hartree.
    pub cell_rms_tolerance: Real,
    /// Maximum derivative threshold for active, scaled cell coordinates, in Hartree.
    pub cell_max_tolerance: Real,
    /// Input-order atom mask: `true` excludes an atom from independent displacement.
    ///
    /// Empty enables all atoms. A nonempty mask must contain exactly `natoms` flags.
    pub fixed_atoms: Vec<bool>,
    /// SCF convergence and numerical controls used for every geometry evaluation.
    pub accuracy: ScfOptions,
}

impl Default for OptimizationSettings {
    fn default() -> Self {
        let accuracy = ScfOptions {
            compute_gradient: true,
            ..ScfOptions::default()
        };
        Self {
            max_cycles: 250,
            optimize_cell: true,
            history_size: 10,
            line_search: LineSearchMode::Armijo,
            lbfgs_alpha: 1.0,
            lbfgs_adaptive_scaling: true,
            damping: 1.0,
            max_line_search_steps: 20,
            min_step: 1.0e-8,
            armijo: 1.0e-4,
            wolfe_c1: 0.23,
            wolfe_c2: 0.46,
            wolfe_step_max: 50.0,
            max_atom_step: 0.2,
            max_cell_step_fraction: 0.05,
            cell_mask: None,
            cell_factor: None,
            force_rms_tolerance: 1.0e-4,
            force_max_tolerance: 2.0e-4,
            cell_rms_tolerance: 1.0e-4,
            cell_max_tolerance: 2.0e-4,
            fixed_atoms: Vec::new(),
            accuracy,
        }
    }
}

/// Final convergence metrics from the optimization.
#[derive(Debug, Clone, Default)]
pub struct OptimizationMetrics {
    /// RMS active Cartesian force component, in Hartree/Bohr.
    pub force_rms: Real,
    /// Largest active Cartesian force component magnitude, in Hartree/Bohr.
    pub force_max: Real,
    /// RMS derivative over active scaled cell coordinates, in Hartree.
    pub cell_gradient_rms: Real,
    /// Largest derivative magnitude over active scaled cell coordinates, in Hartree.
    pub cell_gradient_max: Real,
}

/// Result of a geometry optimization run.
#[derive(Debug)]
pub struct OptimizationResult {
    /// Final structure with coordinates and lattice vectors in Bohr.
    pub structure: Structure,
    /// Energy, derivatives and electronic convergence from the final evaluation.
    pub final_result: GradientResult,
    /// Whether the geometry force/cell convergence criteria were satisfied.
    pub converged: bool,
    /// Number of completed optimizer cycles.
    pub cycles: usize,
    /// Number of energy/gradient evaluations, including rejected line-search trials.
    pub evaluations: usize,
    /// Accepted-step trace with optimizer diagnostics in iteration order.
    pub trace: Vec<LbfgsTraceEntry>,
    /// Euclidean norm of all final Cartesian gradient components, in Hartree/Bohr.
    pub final_gradient_norm: Real,
    /// Euclidean norm of active scaled-cell gradient components, in Hartree.
    pub final_cell_gradient_norm: Real,
    /// Final force and cell metrics used to assess geometry convergence.
    pub metrics: OptimizationMetrics,
}

#[derive(Debug, Clone)]
struct ObjectiveState {
    structure: Structure,
    wavefunction: ElectronicState,
    singlepoint: SinglepointOutput,
    metrics: OptimizationMetrics,
}

struct OptimizationWorkspace {
    trial_structure: Structure,
    accepted_wfn: ElectronicState,
    trial_wfn: ElectronicState,
    runtime: SinglepointExecutionRuntime,
}

#[derive(Debug, Clone)]
enum CoordinateMode {
    Cartesian,
    UnitCell {
        active_entries: Vec<(usize, usize)>,
        base_lattice: Matrix3<Real>,
        cell_factor: Real,
    },
}

#[derive(Debug, Clone)]
struct CoordinateMapper {
    mode: CoordinateMode,
    fixed_atoms: Vec<bool>,
    active_atoms: Vec<usize>,
}

impl CoordinateMapper {
    fn new(
        structure: &Structure,
        optimize_cell: bool,
        fixed_atoms: &[bool],
        cell_mask: Option<[bool; 6]>,
        cell_factor: Option<Real>,
    ) -> Result<Self> {
        if !fixed_atoms.is_empty() && fixed_atoms.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "fixed_atoms length mismatch: got {}, expected {}",
                fixed_atoms.len(),
                structure.natoms
            )));
        }
        let fixed_atoms = if fixed_atoms.is_empty() {
            vec![false; structure.natoms]
        } else {
            fixed_atoms.to_vec()
        };
        let active_atoms = fixed_atoms
            .iter()
            .enumerate()
            .filter_map(|(iat, fixed)| (!fixed).then_some(iat))
            .collect::<Vec<_>>();
        let mode = match structure.periodic {
            PeriodicBoundary::None => CoordinateMode::Cartesian,
            periodic => {
                if optimize_cell {
                    let lattice = structure.lattice.as_ref().ok_or_else(|| {
                        Error::InvalidInput("periodic structure has no lattice".to_string())
                    })?;
                    let mask = cell_mask.unwrap_or_else(|| default_cell_mask(periodic));
                    let active_entries = active_deformation_entries(mask);
                    if active_entries.is_empty() {
                        CoordinateMode::Cartesian
                    } else {
                        let cell_factor = cell_factor.unwrap_or(structure.natoms.max(1) as Real);
                        if !cell_factor.is_finite() || cell_factor <= 0.0 {
                            return Err(Error::InvalidInput(
                                "cell_factor must be positive".to_string(),
                            ));
                        }
                        CoordinateMode::UnitCell {
                            active_entries,
                            base_lattice: lattice.vectors,
                            cell_factor,
                        }
                    }
                } else {
                    CoordinateMode::Cartesian
                }
            }
        };
        Ok(Self {
            mode,
            fixed_atoms,
            active_atoms,
        })
    }

    fn deformation_gradient(
        &self,
        structure: &Structure,
        base_lattice: Matrix3<Real>,
    ) -> Result<Matrix3<Real>> {
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("periodic structure has no lattice".to_string()))?;
        let inverse = base_lattice
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("periodic base lattice is singular".to_string()))?;
        Ok(lattice.vectors * inverse)
    }

    fn deformation_from_state(
        &self,
        x: &[Real],
        active_entries: &[(usize, usize)],
        cell_factor: Real,
    ) -> Matrix3<Real> {
        let mut deformation = Matrix3::identity();
        let mut offset = 3 * self.active_atoms.len();
        for &(row, column) in active_entries {
            deformation[(row, column)] = x[offset] / cell_factor;
            offset += 1;
        }
        deformation
    }

    fn deformation_step_from_direction(
        &self,
        direction: &[Real],
        active_entries: &[(usize, usize)],
        cell_factor: Real,
    ) -> Matrix3<Real> {
        let mut step = Matrix3::zeros();
        let mut offset = 3 * self.active_atoms.len();
        for &(row, column) in active_entries {
            step[(row, column)] = direction[offset] / cell_factor;
            offset += 1;
        }
        step
    }

    fn validate_lattice(lattice: Matrix3<Real>) -> Result<Matrix3<Real>> {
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

    #[cfg(test)]
    fn has_cell_dofs(&self) -> bool {
        matches!(
            self.mode,
            CoordinateMode::UnitCell {
                ref active_entries,
                ..
            } if !active_entries.is_empty()
        )
    }

    fn dimension(&self) -> usize {
        match &self.mode {
            CoordinateMode::Cartesian => 3 * self.active_atoms.len(),
            CoordinateMode::UnitCell { active_entries, .. } => {
                3 * self.active_atoms.len() + active_entries.len()
            }
        }
    }

    fn encode(&self, structure: &Structure) -> Result<Vec<Real>> {
        match &self.mode {
            CoordinateMode::Cartesian => Ok(structure
                .positions
                .iter()
                .enumerate()
                .filter(|(iat, _)| !self.fixed_atoms[*iat])
                .flat_map(|(_, position)| [position.x, position.y, position.z])
                .collect()),
            CoordinateMode::UnitCell {
                active_entries,
                base_lattice,
                cell_factor,
            } => {
                let deformation = self.deformation_gradient(structure, *base_lattice)?;
                let inverse_deformation = deformation.try_inverse().ok_or_else(|| {
                    Error::InvalidInput("periodic deformation gradient is singular".to_string())
                })?;
                let mut encoded = Vec::with_capacity(self.dimension());
                for &iat in &self.active_atoms {
                    let position = &structure.positions[iat];
                    let undeformed = inverse_deformation * position.coords;
                    encoded.extend([undeformed[0], undeformed[1], undeformed[2]]);
                }
                for &(row, column) in active_entries {
                    encoded.push(deformation[(row, column)] * *cell_factor);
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
                for (active_index, &iat) in self.active_atoms.iter().enumerate() {
                    let offset = 3 * active_index;
                    let position = &mut structure.positions[iat];
                    position.x = x[offset];
                    position.y = x[offset + 1];
                    position.z = x[offset + 2];
                }
            }
            CoordinateMode::UnitCell {
                active_entries,
                base_lattice,
                cell_factor,
            } => {
                let deformation = self.deformation_from_state(x, active_entries, *cell_factor);
                let lattice = Self::validate_lattice(deformation * *base_lattice)?;
                structure.lattice = Some(Lattice::new(lattice));
                let mut offset = 0usize;
                for &iat in &self.active_atoms {
                    let undeformed = Vector3::new(x[offset], x[offset + 1], x[offset + 2]);
                    let cartesian = deformation * undeformed;
                    structure.positions[iat] =
                        Point3::new(cartesian[0], cartesian[1], cartesian[2]);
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
            CoordinateMode::Cartesian => Ok(self
                .active_atoms
                .iter()
                .flat_map(|&iat| [gradient[[iat, 0]], gradient[[iat, 1]], gradient[[iat, 2]]])
                .collect()),
            CoordinateMode::UnitCell {
                active_entries,
                base_lattice,
                cell_factor,
            } => {
                let deformation = self.deformation_gradient(structure, *base_lattice)?;
                let mut packed = Vec::with_capacity(self.dimension());
                let deformation_t = deformation.transpose();
                for &iat in &self.active_atoms {
                    let cart =
                        Vector3::new(gradient[[iat, 0]], gradient[[iat, 1]], gradient[[iat, 2]]);
                    let undeformed = deformation_t * cart;
                    packed.extend([undeformed[0], undeformed[1], undeformed[2]]);
                }

                let stress = stress.ok_or_else(|| {
                    Error::InvalidInput(
                        "periodic cell optimization requires stress information".to_string(),
                    )
                })?;
                let lattice = structure.lattice.as_ref().ok_or_else(|| {
                    Error::InvalidInput("periodic structure has no lattice".to_string())
                })?;
                let inverse_t = lattice
                    .vectors
                    .try_inverse()
                    .ok_or_else(|| Error::InvalidInput("periodic lattice is singular".to_string()))?
                    .transpose();
                let sigma = ndarray_to_matrix(stress)?;
                let lattice_gradient = sigma * inverse_t;
                let deformation_gradient = lattice_gradient * base_lattice.transpose();
                for &(row, column) in active_entries {
                    packed.push(deformation_gradient[(row, column)] / *cell_factor);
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
        let force_sum_sq = self
            .active_atoms
            .iter()
            .flat_map(|&iat| [gradient[[iat, 0]], gradient[[iat, 1]], gradient[[iat, 2]]])
            .map(|value| value * value)
            .sum::<Real>();
        let force_rms = if !self.active_atoms.is_empty() {
            (force_sum_sq / (3 * self.active_atoms.len()) as Real).sqrt()
        } else {
            0.0
        };
        let mut force_max: Real = 0.0;
        for &iat in &self.active_atoms {
            let atom_norm = (gradient[[iat, 0]].powi(2)
                + gradient[[iat, 1]].powi(2)
                + gradient[[iat, 2]].powi(2))
            .sqrt();
            force_max = force_max.max(atom_norm);
        }

        let mut cell_sum_sq = 0.0;
        let mut cell_max: Real = 0.0;
        if let CoordinateMode::UnitCell {
            active_entries,
            base_lattice,
            cell_factor,
        } = &self.mode
        {
            if !active_entries.is_empty() {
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
                let deformation_gradient = lattice_gradient * base_lattice.transpose();
                for &(row, column) in active_entries {
                    let value = deformation_gradient[(row, column)] / *cell_factor;
                    cell_sum_sq += value * value;
                    cell_max = cell_max.max(value.abs());
                }
            }
        }

        let cell_gradient_rms = match &self.mode {
            CoordinateMode::UnitCell { active_entries, .. } if !active_entries.is_empty() => {
                (cell_sum_sq / active_entries.len() as Real).sqrt()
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
        let scale = self.max_step_alpha(x, direction, max_atom_step, max_cell_step_fraction)?;
        if scale.is_finite() && scale < 1.0 {
            for value in direction.iter_mut() {
                *value *= scale;
            }
        }
        Ok(())
    }

    fn max_step_alpha(
        &self,
        x: &[Real],
        direction: &[Real],
        max_atom_step: Real,
        max_cell_step_fraction: Real,
    ) -> Result<Real> {
        let mut scale: Real = Real::INFINITY;
        match &self.mode {
            CoordinateMode::Cartesian => {
                for active_index in 0..self.active_atoms.len() {
                    let offset = 3 * active_index;
                    let step = Vector3::new(
                        direction[offset],
                        direction[offset + 1],
                        direction[offset + 2],
                    );
                    let norm = step.norm();
                    if norm > 0.0 {
                        scale = scale.min(max_atom_step / norm);
                    }
                }
            }
            CoordinateMode::UnitCell {
                active_entries,
                base_lattice,
                cell_factor,
            } => {
                let deformation = self.deformation_from_state(x, active_entries, *cell_factor);
                let lattice = Self::validate_lattice(deformation * *base_lattice)?;
                let mut offset = 0usize;
                for _ in &self.active_atoms {
                    let undeformed_step = Vector3::new(
                        direction[offset],
                        direction[offset + 1],
                        direction[offset + 2],
                    );
                    let cart_step = deformation * undeformed_step;
                    let norm = cart_step.norm();
                    if norm > 0.0 {
                        scale = scale.min(max_atom_step / norm);
                    }
                    offset += 3;
                }
                let deformation_step =
                    self.deformation_step_from_direction(direction, active_entries, *cell_factor);
                let lattice_step = deformation_step * *base_lattice;
                for column in 0..3 {
                    let current = lattice.column(column).norm();
                    let max_step = max_cell_step_fraction * current.max(1.0e-12);
                    let norm = lattice_step.column(column).norm();
                    if norm > 0.0 {
                        scale = scale.min(max_step / norm);
                    }
                }
            }
        }
        Ok(scale)
    }

    fn max_atom_displacement(&self, x: &[Real], step: &[Real]) -> Result<Real> {
        let mut max_norm: Real = 0.0;
        match &self.mode {
            CoordinateMode::Cartesian => {
                for active_index in 0..self.active_atoms.len() {
                    let offset = 3 * active_index;
                    let norm =
                        Vector3::new(step[offset], step[offset + 1], step[offset + 2]).norm();
                    max_norm = max_norm.max(norm);
                }
            }
            CoordinateMode::UnitCell {
                active_entries,
                base_lattice: _,
                cell_factor,
            } => {
                let deformation = self.deformation_from_state(x, active_entries, *cell_factor);
                let mut offset = 0usize;
                for _ in &self.active_atoms {
                    let undeformed_step =
                        Vector3::new(step[offset], step[offset + 1], step[offset + 2]);
                    max_norm = max_norm.max((deformation * undeformed_step).norm());
                    offset += 3;
                }
            }
        }
        Ok(max_norm)
    }

    fn active_atom_vector_norm(&self, vector: &[Real]) -> Real {
        let mut max_norm: Real = 0.0;
        for active_index in 0..self.active_atoms.len() {
            let offset = 3 * active_index;
            if offset + 2 >= vector.len() {
                break;
            }
            let norm = Vector3::new(vector[offset], vector[offset + 1], vector[offset + 2]).norm();
            max_norm = max_norm.max(norm);
        }
        max_norm
    }
}

#[derive(Debug, Clone)]
struct XtbStepController {
    mapper: CoordinateMapper,
    max_atom_step: Real,
    max_cell_step_fraction: Real,
}

impl StepController for XtbStepController {
    fn max_step_alpha(&self, x: &[Real], direction: &[Real]) -> Result<Real> {
        self.mapper.max_step_alpha(
            x,
            direction,
            self.max_atom_step,
            self.max_cell_step_fraction,
        )
    }

    fn scale_direction(&self, x: &[Real], direction: &mut [Real]) -> Result<()> {
        self.mapper.scale_direction(
            x,
            direction,
            self.max_atom_step,
            self.max_cell_step_fraction,
        )
    }

    fn step_norm(&self, x: &[Real], step: &[Real]) -> Result<Real> {
        self.mapper.max_atom_displacement(x, step)
    }

    fn gradient_norm(&self, gradient: &[Real]) -> Result<Real> {
        Ok(self.mapper.active_atom_vector_norm(gradient))
    }
}

fn default_cell_mask(periodic: PeriodicBoundary) -> [bool; 6] {
    match periodic {
        PeriodicBoundary::None => [false; 6],
        PeriodicBoundary::Chain => [true, false, false, false, false, false],
        PeriodicBoundary::Slab => [true, true, false, false, false, true],
        PeriodicBoundary::Bulk => [true; 6],
    }
}

fn active_deformation_entries(mask: [bool; 6]) -> Vec<(usize, usize)> {
    let full = strain_mask_matrix(mask);
    let mut entries = Vec::new();
    for row in 0..3 {
        for column in 0..3 {
            if full[(row, column)] != 0.0 {
                entries.push((row, column));
            }
        }
    }
    entries
}

fn strain_mask_matrix(mask: [bool; 6]) -> Matrix3<Real> {
    let value = |active: bool| if active { 1.0 } else { 0.0 };
    Matrix3::new(
        value(mask[0]),
        value(mask[5]),
        value(mask[4]),
        value(mask[5]),
        value(mask[1]),
        value(mask[3]),
        value(mask[4]),
        value(mask[3]),
        value(mask[2]),
    )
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
    calculator: &impl PreparedXtbSystem,
    template: &Structure,
    mapper: &CoordinateMapper,
    coordinates: &[Real],
    restart_wfn: &ElectronicState,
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

fn evaluate_state_with_calculator_factory<S, F>(
    calculator_factory: &mut F,
    template: &Structure,
    mapper: &CoordinateMapper,
    coordinates: &[Real],
    restart_wavefunction: Option<&ElectronicState>,
    settings: &OptimizationSettings,
) -> Result<LbfgsEvaluation<ObjectiveState>>
where
    S: PreparedXtbSystem,
    F: FnMut(&Structure) -> Result<S>,
{
    let mut structure = template.clone();
    mapper.apply(&mut structure, coordinates)?;

    let calculator = calculator_factory(&structure)?;
    let mut wavefunction = ElectronicState::new(&calculator.basis, &structure)?;
    if let Some(restart) = restart_wavefunction {
        // Source contract: checked-in tblite
        // `api/calculator.f90::check_wavefunction` retains the full restart
        // state across geometry updates when nat/nsh/nao/nspin match. The
        // calculator/basis is rebuilt above; line-search trials start from the
        // last accepted state rather than from another rejected trial.
        wavefunction.copy_from_compatible(restart);
    }
    let mut accuracy = settings.accuracy.clone();
    accuracy.compute_gradient = true;
    let singlepoint = xtb_singlepoint(&structure, &calculator, &mut wavefunction, accuracy)?;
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
    calculator: &impl PreparedXtbSystem,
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

fn validate_optimization_inputs(
    structure: &Structure,
    settings: &OptimizationSettings,
) -> Result<()> {
    if settings.max_cycles == 0 {
        return Err(Error::InvalidInput(
            "geometry optimization requires max_cycles > 0".to_string(),
        ));
    }
    if settings.min_step <= 0.0
        || settings.armijo <= 0.0
        || settings.lbfgs_alpha <= 0.0
        || settings.damping <= 0.0
        || settings.max_atom_step <= 0.0
        || settings.max_cell_step_fraction <= 0.0
        || settings
            .cell_factor
            .is_some_and(|cell_factor| cell_factor <= 0.0 || !cell_factor.is_finite())
        || settings.force_rms_tolerance <= 0.0
        || settings.force_max_tolerance <= 0.0
        || settings.cell_rms_tolerance <= 0.0
        || settings.cell_max_tolerance <= 0.0
    {
        return Err(Error::InvalidInput(
            "geometry optimization settings must be positive".to_string(),
        ));
    }
    if settings.wolfe_c1 <= 0.0
        || settings.wolfe_c2 <= settings.wolfe_c1
        || settings.wolfe_c2 >= 1.0
    {
        return Err(Error::InvalidInput(
            "Wolfe line-search constants must satisfy 0 < c1 < c2 < 1".to_string(),
        ));
    }
    if !settings.fixed_atoms.is_empty() && settings.fixed_atoms.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "fixed_atoms length mismatch: got {}, expected {}",
            settings.fixed_atoms.len(),
            structure.natoms
        )));
    }
    Ok(())
}

fn lbfgs_settings(settings: &OptimizationSettings) -> LbfgsSettings {
    LbfgsSettings {
        max_iterations: settings.max_cycles,
        history_size: settings.history_size,
        line_search: settings.line_search,
        armijo: settings.armijo,
        wolfe_c1: settings.wolfe_c1,
        wolfe_c2: settings.wolfe_c2,
        wolfe_step_max: settings.wolfe_step_max,
        max_line_search_steps: settings.max_line_search_steps,
        min_step: settings.min_step,
        initial_inverse_hessian: 1.0 / settings.lbfgs_alpha,
        adaptive_initial_inverse_hessian: settings.lbfgs_adaptive_scaling,
        damping: settings.damping,
        ..LbfgsSettings::default()
    }
}

/// Use the existing coordinate mapper, cell filter and L-BFGS implementation
/// with the sampled periodic functional. The declared mesh stays fixed for
/// every accepted and rejected geometry; no Gamma-state transport is used.
pub(crate) fn optimize_sampled_periodic(
    method:&crate::xtb::gxtb::Gxtb,structure:&Structure,settings:&OptimizationSettings,
    kt: Real,
)->Result<OptimizationResult> {
    validate_optimization_inputs(structure,settings)?;
    let sampling=method.periodic_sampling().ok_or_else(||Error::InvalidInput("missing periodic sampling".into()))?;
    let controls=crate::xtb::gxtb::exchange::bloch::ScfControls {max_iterations:settings.accuracy.max_iterations,
        energy_tolerance:settings.accuracy.energy_threshold,residual_tolerance:settings.accuracy.density_threshold.min(1e-6),history:6};
    let mapper=CoordinateMapper::new(structure,settings.optimize_cell,&settings.fixed_atoms,settings.cell_mask,settings.cell_factor)?;
    let x0=mapper.encode(structure)?;
    struct State {structure:Structure,result:GradientResult,metrics:OptimizationMetrics,force_norm:f64,cell_norm:f64}
    impl Clone for State {
        fn clone(&self)->Self {Self {structure:self.structure.clone(),metrics:self.metrics.clone(),force_norm:self.force_norm,cell_norm:self.cell_norm,
            result:GradientResult {energy:self.result.energy.clone(),gradient:self.result.gradient.clone(),stress:self.result.stress.clone(),
                deformation_derivative:self.result.deformation_derivative.clone()}}}
    }
    let evaluate=|coordinates:&[f64]|->Result<LbfgsEvaluation<State>> {
        let mut trial=structure.clone();mapper.apply(&mut trial,coordinates)?;
        let mut calculation=method.clone().prepare_periodic(trial.clone(),sampling)?;
        let result=calculation.gradient_at_temperature(&controls,kt)?;
        let(metrics,force_norm,cell_norm)=mapper.metrics(&trial,&result.gradient,result.deformation_derivative.as_ref())?;
        let gradient=mapper.flatten_gradient(&trial,&result.gradient,result.deformation_derivative.as_ref())?;
        if !result.energy.total.is_finite() || gradient.iter().any(|x|!x.is_finite()) {return Err(Error::Numerical("nonfinite sampled optimization objective".into()));}
        Ok(LbfgsEvaluation {value:result.energy.total,gradient,aux:State {structure:trial,result,metrics,force_norm,cell_norm}})
    };
    let initial=evaluate(&x0)?;
    let controller=XtbStepController {mapper:mapper.clone(),max_atom_step:settings.max_atom_step,max_cell_step_fraction:settings.max_cell_step_fraction};
    let result=minimize(&x0,initial,&lbfgs_settings(settings),&controller,evaluate,|eval,_,_|{
        let m=&eval.aux.metrics;
        m.force_rms<=settings.force_rms_tolerance && m.force_max<=settings.force_max_tolerance
            && (!settings.optimize_cell || m.cell_gradient_rms<=settings.cell_rms_tolerance && m.cell_gradient_max<=settings.cell_max_tolerance)
    })?;
    Ok(OptimizationResult {structure:result.aux.structure,final_result:result.aux.result,converged:result.converged,
        cycles:result.iterations,evaluations:result.evaluations,trace:result.trace,final_gradient_norm:result.aux.force_norm,
        final_cell_gradient_norm:result.aux.cell_norm,metrics:result.aux.metrics})
}

fn finish_optimization(
    structure: &mut Structure,
    mapper: &CoordinateMapper,
    result: crate::optimize::lbfgs::LbfgsResult<ObjectiveState>,
) -> Result<OptimizationResult> {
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
        CoordinateMode::UnitCell { active_entries, .. } if !active_entries.is_empty() => {
            result.aux.metrics.cell_gradient_rms * (active_entries.len() as Real).sqrt()
        }
        _ => 0.0,
    };

    let final_result = gradient_from_raw(result.aux.singlepoint, &result.aux.structure)?;
    Ok(OptimizationResult {
        structure: result.aux.structure,
        final_result,
        converged: result.converged,
        cycles: result.iterations,
        evaluations: result.evaluations,
        trace: result.trace,
        final_gradient_norm,
        final_cell_gradient_norm,
        metrics: result.aux.metrics,
    })
}

/// Optimize with a calculator rebuilt for every trial geometry.
///
/// This is the required route for geometry-dependent bases such as g-xTB's
/// q-vSZP lowering. Every line-search evaluation owns a matching calculator,
/// basis, and runtime. The last accepted compatible wavefunction is transported
/// as the SCF restart, matching tblite's geometry-update contract; rejected
/// trial states never become the next restart.
fn xtb_optimize_with_calculator_factory<S, F>(
    structure: &mut Structure,
    settings: &OptimizationSettings,
    mut calculator_factory: F,
) -> Result<OptimizationResult>
where
    S: PreparedXtbSystem,
    F: FnMut(&Structure) -> Result<S>,
{
    validate_optimization_inputs(structure, settings)?;
    let mapper = CoordinateMapper::new(
        structure,
        settings.optimize_cell,
        &settings.fixed_atoms,
        settings.cell_mask,
        settings.cell_factor,
    )?;
    let x0 = mapper.encode(structure)?;
    let initial = evaluate_state_with_calculator_factory(
        &mut calculator_factory,
        structure,
        &mapper,
        &x0,
        None,
        settings,
    )?;
    let accepted_wavefunction = RefCell::new(initial.aux.wavefunction.clone());
    let controller = XtbStepController {
        mapper: mapper.clone(),
        max_atom_step: settings.max_atom_step,
        max_cell_step_fraction: settings.max_cell_step_fraction,
    };
    let result = minimize(
        &x0,
        initial,
        &lbfgs_settings(settings),
        &controller,
        |coordinates| {
            let accepted_wavefunction = accepted_wavefunction.borrow();
            evaluate_state_with_calculator_factory(
                &mut calculator_factory,
                structure,
                &mapper,
                coordinates,
                Some(&accepted_wavefunction),
                settings,
            )
        },
        |eval, step_norm, _| {
            accepted_wavefunction
                .borrow_mut()
                .copy_from_compatible(&eval.aux.wavefunction);
            optimization_converged(settings, eval, step_norm)
        },
    )?;
    finish_optimization(structure, &mapper, result)
}

/// Run a geometry optimization using analytical gradients from xTB.
pub(crate) fn xtb_optimize<S: PreparedXtbSystem>(
    calculator: &S,
    structure: &mut Structure,
    settings: &OptimizationSettings,
) -> Result<OptimizationResult> {
    validate_optimization_inputs(structure, settings)?;

    let xtb_calc = calculator;
    if xtb_calc.h0.is_gxtb() {
        return xtb_optimize_with_calculator_factory(structure, settings, |geometry| {
            xtb_calc.rebuild(geometry)
        });
    }
    let mapper = CoordinateMapper::new(
        structure,
        settings.optimize_cell,
        &settings.fixed_atoms,
        settings.cell_mask,
        settings.cell_factor,
    )?;
    let x0 = mapper.encode(structure)?;
    let initial_wfn = ElectronicState::new(&xtb_calc.basis, structure)?;
    let initial = evaluate_state(calculator, structure, &mapper, &x0, &initial_wfn, settings)?;

    let workspace = RefCell::new(OptimizationWorkspace {
        trial_structure: structure.clone(),
        accepted_wfn: initial.aux.wavefunction.clone(),
        trial_wfn: initial.aux.wavefunction.clone(),
        runtime: SinglepointExecutionRuntime::default(),
    });
    let lbfgs_settings = lbfgs_settings(settings);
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

    finish_optimization(structure, &mapper, result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::common::PreparedXtbSystem;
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
        let mapper = CoordinateMapper::new(&structure, true, &[], None, None).unwrap();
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
        let mapper = CoordinateMapper::new(&structure, true, &[], None, None).unwrap();
        let mut x = mapper.encode(&structure).unwrap();
        x[3] = 0.0;
        x[4] = 0.0;
        x[5] = 0.0;
        let mut working = structure.clone();
        let err = mapper.apply(&mut working, &x).unwrap_err();
        assert!(err.to_string().contains("singular"));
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
        let mapper = CoordinateMapper::new(&structure, false, &[], None, None).unwrap();
        assert_eq!(mapper.dimension(), 3 * structure.natoms);
        assert!(!mapper.has_cell_dofs());

        let mut encoded = mapper.encode(&structure).unwrap();
        assert_eq!(encoded[0], 0.1);
        assert_eq!(encoded[1], 0.2);
        assert_eq!(encoded[2], 0.3);
        encoded[0] += 0.05;
        encoded[4] -= 0.03;
        mapper.apply(&mut structure, &encoded).unwrap();

        assert!((structure.positions[0].x - 0.15).abs() < 1.0e-12);
        assert!((structure.positions[0].y - 0.2).abs() < 1.0e-12);
        assert!((structure.positions[1].y - 1.07).abs() < 1.0e-12);
        assert!((structure.lattice.as_ref().unwrap().vectors - original_lattice).amax() < 1.0e-12);
    }

    #[test]
    fn test_periodic_cell_mapper_uses_unit_cell_filter_coordinates_when_cell_is_optimized() {
        let original_lattice = Matrix3::new(4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0);
        let structure = Structure::new(vec![Element::Titanium], vec![Point3::new(2.0, 2.5, 3.0)])
            .unwrap()
            .with_lattice(Lattice::new(original_lattice), PeriodicBoundary::Bulk);
        let mapper = CoordinateMapper::new(&structure, true, &[], None, None).unwrap();
        let encoded = mapper.encode(&structure).unwrap();

        assert_eq!(encoded[0], 2.0);
        assert_eq!(encoded[1], 2.5);
        assert_eq!(encoded[2], 3.0);
        assert!(mapper.has_cell_dofs());
    }

    #[test]
    fn test_cell_mask_limits_mapper_to_selected_axis_length() {
        let original_lattice = Matrix3::new(4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0);
        let mut structure =
            Structure::new(vec![Element::Titanium], vec![Point3::new(2.0, 2.5, 3.0)])
                .unwrap()
                .with_lattice(Lattice::new(original_lattice), PeriodicBoundary::Bulk);
        let mapper = CoordinateMapper::new(
            &structure,
            true,
            &[],
            Some([true, false, false, false, false, false]),
            Some(1.0),
        )
        .unwrap();
        assert_eq!(mapper.dimension(), 4);

        let mut encoded = mapper.encode(&structure).unwrap();
        encoded[3] = 1.25;
        mapper.apply(&mut structure, &encoded).unwrap();

        let cell = structure.lattice.as_ref().unwrap().vectors;
        assert!((cell.column(0).norm() / original_lattice.column(0).norm() - 1.25).abs() < 1.0e-12);
        assert!((cell.column(1).norm() / original_lattice.column(1).norm() - 1.0).abs() < 1.0e-12);
        assert!((cell.column(2).norm() / original_lattice.column(2).norm() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_default_cell_masks_follow_periodicity() {
        assert_eq!(
            default_cell_mask(PeriodicBoundary::Chain),
            [true, false, false, false, false, false]
        );
        assert_eq!(
            default_cell_mask(PeriodicBoundary::Slab),
            [true, true, false, false, false, true]
        );
        assert_eq!(default_cell_mask(PeriodicBoundary::Bulk), [true; 6]);
    }

    #[test]
    fn test_gfn2_cell_optimization_moves_strained_periodic_cell() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity_systems/TiO2_rutile.poscar");
        let mut structure =
            mctc::io::read_structure(&path, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
        let scale = 1.04;
        for position in &mut structure.positions {
            position.coords *= scale;
        }
        structure.lattice.as_mut().unwrap().vectors *= scale;

        let initial_volume = structure
            .lattice
            .as_ref()
            .unwrap()
            .vectors
            .determinant()
            .abs();
        let calculator = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let initial = {
            let mut wfn = ElectronicState::default();
            xtb_singlepoint(
                &structure,
                &calculator,
                &mut wfn,
                ScfOptions {
                    compute_gradient: true,
                    energy_threshold: 1.0e-9,
                    density_threshold: 1.0e-7,
                    ..ScfOptions::default()
                },
            )
            .unwrap()
        };
        let initial_sigma = initial
            .stress
            .as_ref()
            .expect("periodic GFN2 must return sigma");
        let initial_sigma_norm = initial_sigma.iter().map(|x| x * x).sum::<Real>().sqrt();
        assert!(
            initial_sigma_norm > 1.0e-5,
            "strained cell must have a usable cell gradient"
        );

        let result = xtb_optimize(
            &calculator,
            &mut structure,
            &OptimizationSettings {
                max_cycles: 3,
                optimize_cell: true,
                cell_mask: Some([true, true, true, false, false, false]),
                cell_factor: Some(1.0),
                cell_rms_tolerance: 1.0e-10,
                cell_max_tolerance: 1.0e-10,
                accuracy: ScfOptions {
                    compute_gradient: true,
                    energy_threshold: 1.0e-9,
                    density_threshold: 1.0e-7,
                    ..ScfOptions::default()
                },
                ..OptimizationSettings::default()
            },
        )
        .unwrap();
        let final_volume = result
            .structure
            .lattice
            .as_ref()
            .unwrap()
            .vectors
            .determinant()
            .abs();
        assert!(
            ((final_volume - initial_volume) / initial_volume).abs() > 1.0e-5,
            "cell optimizer must change volume when the periodic strain derivative is nonzero"
        );
        assert!(result.final_result.energy.total <= initial.energy + 1.0e-8);
    }

    #[test]
    fn test_xtb_optimize_co2_lowers_energy() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity_systems/CO2.xyz");
        let mut structure =
            mctc::io::read_structure(&path, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
        let calculator = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let initial = {
            let mut wfn = ElectronicState::default();
            xtb_singlepoint(
                &structure,
                &calculator,
                &mut wfn,
                ScfOptions {
                    compute_gradient: true,
                    ..ScfOptions::default()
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
        assert!(result.final_result.energy.total <= initial.energy + 1.0e-8);
    }
}
