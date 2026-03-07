//! High-level CEH workflow helpers (geometry optimization, frequencies, MD).
//!
//! These routines mirror the legacy workflow modules in a minimal, deterministic way
//! and are intended to keep the API surface of the translated Fortran layout.

use mctc::env::Real;
use mctc::io::Structure;
use nalgebra::Point3;
use nalgebra::Vector3;
use ndarray::Array2;

use crate::calculator::Calculator;
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use crate::xtb::singlepoint::{xtb_singlepoint, AccuracySettings};

/// Settings for geometry optimization.
#[derive(Debug, Clone)]
pub struct OptimizationSettings {
    pub max_steps: usize,
    pub tolerance: Real,
    pub step_scale: Real,
    pub max_displacement: Real,
}

impl Default for OptimizationSettings {
    fn default() -> Self {
        Self {
            max_steps: 250,
            tolerance: 1e-4,
            step_scale: 0.05,
            max_displacement: 0.2,
        }
    }
}

/// Settings for finite-difference Hessian.
#[derive(Debug, Clone)]
pub struct FrequencySettings {
    pub step: Real,
    pub with_frequencies: bool,
}

impl Default for FrequencySettings {
    fn default() -> Self {
        Self {
            step: 0.005,
            with_frequencies: true,
        }
    }
}

/// Settings for molecular dynamics.
#[derive(Debug, Clone)]
pub struct DynamicsSettings {
    pub time_ps: Real,
    pub timestep_fs: Real,
    pub temperature: Real,
    pub max_steps: Option<usize>,
}

impl Default for DynamicsSettings {
    fn default() -> Self {
        Self {
            time_ps: 1.0,
            timestep_fs: 1.0,
            temperature: 298.15,
            max_steps: None,
        }
    }
}

/// Geometry optimization result.
#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub structure: Structure,
    pub converged: bool,
    pub steps: usize,
    pub final_energy: Real,
    pub final_gradient_norm: Real,
}

/// Frequency calculation result.
#[derive(Debug, Clone)]
pub struct FrequencyResult {
    pub hessian: Array2<Real>,
    pub frequencies: Vec<Real>,
}

/// Molecular dynamics result.
#[derive(Debug, Clone)]
pub struct DynamicsResult {
    pub structure: Structure,
    pub steps: usize,
    pub kinetic_energy: Real,
}

fn with_default_accuracy(compute_gradient: bool) -> AccuracySettings {
    let mut settings = AccuracySettings::default();
    settings.compute_gradient = compute_gradient;
    settings
}

/// Run a finite-difference optimization loop.
pub fn optimize(
    calculator: &dyn Calculator,
    structure: &mut Structure,
    settings: &OptimizationSettings,
) -> Result<OptimizationResult> {
    let accuracy = with_default_accuracy(true);
    let mut previous_energy = f64::MAX;
    let mut final_norm = f64::MAX;
    let mut converged = false;
    let mut converged_step = 0;

    for step in 1..=settings.max_steps {
        let mut wavefunction = Wavefunction::default();
        let single = xtb_singlepoint(structure, calculator, &mut wavefunction, accuracy.clone())?;
        let gradient = single
            .gradient
            .ok_or_else(|| Error::InvalidInput("missing gradient".to_string()))?;
        let norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        final_norm = norm;
        converged_step = step;
        if norm < settings.tolerance {
            converged = true;
            break;
        }
        let norm = norm.max(1e-12);
        for (i, pos) in structure.positions.iter_mut().enumerate() {
            let gx = gradient[[i, 0]] / norm;
            let gy = gradient[[i, 1]] / norm;
            let gz = gradient[[i, 2]] / norm;
            let step_x = -settings.step_scale * gx;
            let step_y = -settings.step_scale * gy;
            let step_z = -settings.step_scale * gz;

            pos.x += step_x
                .max(-settings.max_displacement)
                .min(settings.max_displacement);
            pos.y += step_y
                .max(-settings.max_displacement)
                .min(settings.max_displacement);
            pos.z += step_z
                .max(-settings.max_displacement)
                .min(settings.max_displacement);
        }

        let energy_change = (previous_energy - single.energy).abs();
        if energy_change < settings.tolerance * settings.tolerance {
            converged = true;
            break;
        }
        previous_energy = single.energy;
    }

    let mut wavefunction = Wavefunction::default();
    let final_single = xtb_singlepoint(
        structure,
        calculator,
        &mut wavefunction,
        with_default_accuracy(false),
    )?;
    Ok(OptimizationResult {
        structure: structure.clone(),
        converged,
        steps: converged_step,
        final_energy: final_single.energy,
        final_gradient_norm: final_norm,
    })
}

/// Compute a finite-difference Hessian.
pub fn frequencies(
    calculator: &dyn Calculator,
    structure: &Structure,
    settings: &FrequencySettings,
) -> Result<FrequencyResult> {
    let nat = structure.natoms;
    let n = 3 * nat;
    let base_settings = with_default_accuracy(false);
    let mut wavefunction = Wavefunction::default();
    let base = xtb_singlepoint(structure, calculator, &mut wavefunction, base_settings)?.energy;
    let mut hessian = Array2::<Real>::zeros((n, n));

    for i in 0..n {
        let atom_i = i / 3;
        let axis_i = i % 3;
        let displaced_plus =
            displace_energy(calculator, structure, atom_i, axis_i, settings.step, false)?;
        let displaced_minus =
            displace_energy(calculator, structure, atom_i, axis_i, -settings.step, false)?;
        hessian[[i, i]] =
            (displaced_plus - 2.0 * base + displaced_minus) / (settings.step * settings.step);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let atom_i = i / 3;
            let axis_i = i % 3;
            let atom_j = j / 3;
            let axis_j = j % 3;

            let e_pp = displace_two_energy(
                calculator,
                structure,
                (atom_i, axis_i, settings.step),
                (atom_j, axis_j, settings.step),
            )?;
            let e_pm = displace_two_energy(
                calculator,
                structure,
                (atom_i, axis_i, settings.step),
                (atom_j, axis_j, -settings.step),
            )?;
            let e_mp = displace_two_energy(
                calculator,
                structure,
                (atom_i, axis_i, -settings.step),
                (atom_j, axis_j, settings.step),
            )?;
            let e_mm = displace_two_energy(
                calculator,
                structure,
                (atom_i, axis_i, -settings.step),
                (atom_j, axis_j, -settings.step),
            )?;
            let value = (e_pp - e_pm - e_mp + e_mm) / (4.0 * settings.step * settings.step);
            hessian[[i, j]] = value;
            hessian[[j, i]] = value;
        }
    }

    let frequencies = if settings.with_frequencies {
        let eigs = crate::lapack::eigenvalues(&hessian)?;
        eigs.iter().map(|value| value.max(0.0).sqrt()).collect()
    } else {
        Vec::new()
    };

    Ok(FrequencyResult {
        hessian,
        frequencies,
    })
}

/// Run a minimal velocity-Verlet molecular dynamics loop.
pub fn dynamics(
    calculator: &dyn Calculator,
    structure: &mut Structure,
    settings: &DynamicsSettings,
) -> Result<DynamicsResult> {
    const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
    const AMU_TO_ME: Real = 1822.888_486_192;

    let dt = settings.timestep_fs * FS_TO_AU;
    let n_steps = settings
        .max_steps
        .unwrap_or(((settings.time_ps * 1000.0) / settings.timestep_fs).round() as usize);
    if n_steps == 0 {
        return Err(Error::InvalidInput(
            "zero-length trajectory requested".to_string(),
        ));
    }

    let mut velocities: Vec<Vector3<Real>> = vec![Vector3::zeros(); structure.natoms];
    let masses = structure
        .elements
        .iter()
        .map(|element| element.mass() * AMU_TO_ME)
        .collect::<Vec<_>>();
    let mut settings_energy = with_default_accuracy(true);
    settings_energy.max_iterations = 80;
    let mut final_kinetic = 0.0;
    let mut steps_done = 0;

    for step in 1..=n_steps {
        let mut wf = Wavefunction::default();
        let forward = xtb_singlepoint(structure, calculator, &mut wf, settings_energy.clone())?;
        let gradient = forward
            .gradient
            .ok_or_else(|| Error::InvalidInput("missing gradient".to_string()))?;

        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * gradient[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * gradient[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * gradient[[iat, 2]] / masses[iat];

            structure.positions[iat].x += velocity.x * dt;
            structure.positions[iat].y += velocity.y * dt;
            structure.positions[iat].z += velocity.z * dt;
        }

        let mut wf_next = Wavefunction::default();
        let backward =
            xtb_singlepoint(structure, calculator, &mut wf_next, settings_energy.clone())?;
        let gradient_next = backward
            .gradient
            .ok_or_else(|| Error::InvalidInput("missing gradient".to_string()))?;

        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * gradient_next[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * gradient_next[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * gradient_next[[iat, 2]] / masses[iat];
        }

        final_kinetic = 0.5
            * velocities
                .iter()
                .zip(masses.iter())
                .map(|(v, m)| m * (v.x * v.x + v.y * v.y + v.z * v.z))
                .sum::<Real>();
        steps_done = step;
    }

    Ok(DynamicsResult {
        structure: structure.clone(),
        steps: steps_done,
        kinetic_energy: final_kinetic,
    })
}

fn displace_energy(
    calculator: &dyn Calculator,
    structure: &Structure,
    atom: usize,
    axis: usize,
    delta: Real,
    compute_gradient: bool,
) -> Result<Real> {
    let mut displaced = structure.clone();
    let pos = displaced
        .positions
        .get_mut(atom)
        .ok_or_else(|| Error::InvalidInput(format!("invalid atom index {atom}")))?;
    match axis {
        0 => pos.x += delta,
        1 => pos.y += delta,
        2 => pos.z += delta,
        _ => {
            return Err(Error::InvalidInput("axis must be 0, 1, or 2".to_string()));
        }
    };
    let mut wfn = Wavefunction::default();
    let mut accuracy = with_default_accuracy(compute_gradient);
    accuracy.max_iterations = 80;
    Ok(xtb_singlepoint(&displaced, calculator, &mut wfn, accuracy)?.energy)
}

fn displace_two_energy(
    calculator: &dyn Calculator,
    structure: &Structure,
    first: (usize, usize, Real),
    second: (usize, usize, Real),
) -> Result<Real> {
    let mut displaced = structure.clone();
    let (atom_1, axis_1, delta_1) = first;
    let (atom_2, axis_2, delta_2) = second;
    if atom_1 >= displaced.positions.len() {
        return Err(Error::InvalidInput(format!("invalid atom index {atom_1}")));
    }
    if atom_2 >= displaced.positions.len() {
        return Err(Error::InvalidInput(format!("invalid atom index {atom_2}")));
    }

    if atom_1 == atom_2 {
        let pos = displaced
            .positions
            .get_mut(atom_1)
            .ok_or_else(|| Error::InvalidInput(format!("invalid atom index {atom_1}")))?;
        apply_axis_delta(pos, axis_1, delta_1)?;
        apply_axis_delta(pos, axis_2, delta_2)?;
    } else {
        let (left, right) = if atom_1 < atom_2 {
            let (l, r) = displaced.positions.split_at_mut(atom_2);
            (&mut l[atom_1], &mut r[0])
        } else {
            let (l, r) = displaced.positions.split_at_mut(atom_1);
            (&mut r[0], &mut l[atom_2])
        };
        apply_axis_delta(left, axis_1, delta_1)?;
        apply_axis_delta(right, axis_2, delta_2)?;
    }

    let mut wfn = Wavefunction::default();
    let mut accuracy = with_default_accuracy(false);
    accuracy.max_iterations = 80;
    Ok(xtb_singlepoint(&displaced, calculator, &mut wfn, accuracy)?.energy)
}

fn apply_axis_delta(position: &mut Point3<Real>, axis: usize, delta: Real) -> Result<()> {
    match axis {
        0 => position.x += delta,
        1 => position.y += delta,
        2 => position.z += delta,
        _ => return Err(Error::InvalidInput("axis must be 0, 1, or 2".to_string())),
    }
    Ok(())
}
