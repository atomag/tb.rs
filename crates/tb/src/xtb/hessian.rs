//! Central differences of analytical nuclear gradients on independent work.
//!
//! The stencil and common-reference restart policy follow `numdiff_grad` in
//! `ref/tblite/test/unit/test_gfn1_xtb.f90:62-94`, applied to each gradient
//! component instead of energy. Periodic derivatives hold the lattice fixed.
//! No physical energy or gradient formula changes.

use std::ops::DerefMut;

use crate::container::ContainerCache;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::common::{PreparedXtbSystem, XtbCommon};
use crate::xtb::session::{run_energy, run_gradient};
use crate::xtb::singlepoint::{ScfOptions, SinglepointExecutionRuntime};
use crate::xtb::{EnergyResult, GradientResult};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

pub(crate) fn require_converged(energy: &EnergyResult, location: &str) -> Result<()> {
    if !energy.convergence.converged {
        return Err(Error::Convergence(format!(
            "nuclear Hessian {location} after {} iterations",
            energy.convergence.iterations
        )));
    }
    if !energy.total.is_finite() {
        return Err(Error::Numerical(format!(
            "nonfinite nuclear Hessian energy at {location}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_step(structure: &Structure, step: Real) -> Result<()> {
    if !step.is_finite() || step <= 0.0 {
        return Err(Error::InvalidInput(
            "nuclear Hessian step must be finite and positive, in Bohr".into(),
        ));
    }
    for position in &structure.positions {
        for &coordinate in position.coords.iter() {
            if !coordinate.is_finite()
                || !((coordinate + step).is_finite() && (coordinate - step).is_finite())
                || coordinate + step == coordinate
                || coordinate - step == coordinate
            {
                return Err(Error::InvalidInput(
                    "nuclear Hessian displacement must be finite and resolvable at every coordinate"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

/// Backend-independent stencil; the evaluator owns common-reference initialization.
pub(crate) fn differentiate_gradients(
    structure: &Structure,
    step: Real,
    mut evaluate: impl FnMut(&Structure) -> Result<GradientResult>,
) -> Result<Array2<Real>> {
    validate_step(structure, step)?;
    let dimension = 3 * structure.natoms;
    let mut hessian = Array2::<Real>::zeros((dimension, dimension));
    let mut displaced = structure.clone();
    for column in 0..dimension {
        let atom = column / 3;
        let axis = column % 3;
        for sign in [1.0, -1.0] {
            displaced.positions[atom][axis] = structure.positions[atom][axis] + sign * step;
            let result = evaluate(&displaced)?;
            let location = format!("coordinate {column}, displacement {sign:+}h");
            require_converged(&result.energy, &location)?;
            if result.gradient.dim() != (structure.natoms, 3)
                || result.gradient.iter().any(|value| !value.is_finite())
            {
                return Err(Error::Numerical(format!(
                    "invalid nuclear Hessian gradient at {location}"
                )));
            }
            for (row, &value) in result.gradient.iter().enumerate() {
                hessian[[row, column]] += sign * value;
            }
        }
        displaced.positions[atom][axis] = structure.positions[atom][axis];
        for row in 0..dimension {
            hessian[[row, column]] = 0.5 * hessian[[row, column]] / step;
            if !hessian[[row, column]].is_finite() {
                return Err(Error::Numerical(format!(
                    "nonfinite nuclear Hessian element ({row}, {column})"
                )));
            }
        }
    }
    // Retain raw reciprocity and acoustic-sum errors for callers to assess.
    Ok(hessian)
}

pub(crate) fn nuclear_hessian<S>(
    system: &mut S,
    structure: &Structure,
    state: Option<&ElectronicState>,
    options: &ScfOptions,
    step: Real,
    mut work: SinglepointExecutionRuntime,
    prepare: impl Fn(Structure, &SinglepointExecutionRuntime) -> Result<S>,
) -> Result<Array2<Real>>
where
    S: PreparedXtbSystem + DerefMut<Target = XtbCommon>,
{
    validate_step(structure, step)?;
    // The caller's state and work are never mutated. A GPU work context shares
    // only its device/pipelines, not resident graphs or geometry buffer pools.
    let mut reference = state.cloned();
    let energy = run_energy(system, structure, &mut reference, &mut work, options)?;
    require_converged(&energy, "reference")?;
    let reference = reference.expect("successful reference SCF installs a state");
    let mut displaced_state = Some(reference.clone());
    // Bulk resident gradients consume the device state directly. Keep their
    // final orbitals resident; each next displacement restores the host reference
    // rather than consuming this trial's unmaterialized matrices. Finite GPU
    // gradients still materialize the X-matrix their CPU writer requires.
    work.defer_resident_state = true;
    differentiate_gradients(structure, step, |displaced| {
        displaced_state
            .as_mut()
            .expect("SCF retains the owned state slot")
            .copy_from_compatible(&reference);
        // Release the old geometry before preparing into the private context's
        // reusable device buffers. Its converged reference is retained on host.
        work.replace_geometry(ContainerCache::new());
        #[cfg(feature = "webgpu")]
        if let Some(context) = work.gxtb_preparation_context() {
            context.begin_gxtb_geometry_update();
        }
        let preparation = prepare(displaced.clone(), &work);
        #[cfg(feature = "webgpu")]
        if let Some(context) = work.gxtb_preparation_context() {
            if preparation.is_ok() {
                context.commit_gxtb_geometry_update();
            } else {
                context.abort_gxtb_geometry_update();
            }
        }
        let mut displaced_system = preparation?;

        // Installed interactions need not be cloneable. Return their owners
        // before propagating any preparation/SCF/derivative error.
        std::mem::swap(&mut system.interactions, &mut displaced_system.interactions);
        let result = run_gradient(
            &displaced_system,
            displaced,
            &mut displaced_state,
            &mut work,
            options,
        );
        std::mem::swap(&mut system.interactions, &mut displaced_system.interactions);
        result
    })
}
