//! g-xTB adapter for the shared SPH relaxation.
use super::*;
pub(super) use mctc::sph::Bias;
pub use mctc::sph::SphResult;

pub(crate) fn optimize<S: PreparedXtbSystem>(
    system: &S,
    method: &crate::xtb::gxtb::Gxtb,
    original: &Structure,
    options: ScfOptions,
    target: f64,
) -> Result<(Structure, SphResult)> {
    if original.periodic != PeriodicBoundary::None
        || original.positions.is_empty()
        || !target.is_finite()
        || target <= 0.0
    {
        return Err(Error::InvalidInput(
            "SPH requires a nonempty molecule and positive finite target RMSD in Å".into(),
        ));
    }
    let settings = OptimizationSettings {
        accuracy: options,
        optimize_cell: false,
        // Resolve soft intermolecular motions before comparing RMSDs.
        force_rms_tolerance: 1e-5,
        force_max_tolerance: 2e-5,
        ..Default::default()
    };
    let (positions, result) =
        mctc::sph::relax_with_restraint(&original.positions, target, |bias| {
            if settings.accuracy.gxtb_execution.scf.uses_resident_scf() {
                return relax_device(method, original, &settings, bias);
            }
            let mut geometry = original.clone();
            let result = xtb_optimize_with_calculator_factory(
                &mut geometry,
                &settings,
                (bias.kpush() != 0.0).then_some(bias),
                |s| system.rebuild(s),
            )?;
            if !result.converged {
                return Err(Error::Convergence(format!(
                    "SPH optimization failed at kpush={}",
                    bias.kpush()
                )));
            }
            Ok(geometry.positions)
        })?;
    let mut geometry = original.clone();
    geometry.positions = positions;
    Ok((geometry, result))
}

// The scalar factory rebuilds only host descriptors. A device trial needs
// the session's prepared device geometry, including the gradient workspace.
fn relax_device(
    method: &crate::xtb::gxtb::Gxtb,
    original: &Structure,
    settings: &OptimizationSettings,
    bias: Bias<'_>,
) -> Result<Vec<Point3<f64>>> {
    use crate::xtb::StateReuse;
    let mut session = method.clone().prepare(original.clone())?;
    let mapper = CoordinateMapper::new(original, false, &[], None, None)?;
    let x0 = mapper.encode(original)?;
    let mut evaluate =
        |x: &[f64]| -> Result<LbfgsEvaluation<(Vec<Point3<f64>>, OptimizationMetrics)>> {
            let mut trial = original.clone();
            mapper.apply(&mut trial, x)?;
            // D4 splits coordinates into three normal f32 words. Remove
            // roundoff near zero below the range of the last (2^-52) word.
            for r in &mut trial.positions {
                for v in r.iter_mut() {
                    if v.abs() < 2.0_f64.powi(-74) {
                        *v = 0.0;
                    }
                }
            }
            session.replace_structure(trial.clone(), StateReuse::Reset)?;
            let mut result = session.gradient(&settings.accuracy)?;
            if !result.energy.convergence.converged {
                return Err(Error::Convergence(
                    "SPH trial GPU SCF did not converge".into(),
                ));
            }
            let value =
                result.energy.total + bias.add_gradient(&trial.positions, &mut result.gradient);
            let (metrics, _, _) = mapper.metrics(&trial, &result.gradient, None)?;
            let gradient = mapper.flatten_gradient(&trial, &result.gradient, None)?;
            Ok(LbfgsEvaluation {
                value,
                gradient,
                aux: (trial.positions, metrics),
            })
        };
    let initial = evaluate(&x0)?;
    let controller = XtbStepController {
        integrate_slopes: true,
        mapper: mapper.clone(),
        max_atom_step: settings.max_atom_step,
        max_cell_step_fraction: settings.max_cell_step_fraction,
    };
    let run = minimize(
        &x0,
        initial,
        &lbfgs_settings(settings),
        &controller,
        evaluate,
        |e, _, _| {
            e.aux.1.force_rms <= settings.force_rms_tolerance
                && e.aux.1.force_max <= settings.force_max_tolerance
        },
    )?;
    if !run.converged {
        return Err(Error::Convergence(format!(
            "GPU SPH stopped after {} steps at kpush={}, force RMS={:.3e}, max={:.3e}",
            run.iterations,
            bias.kpush(),
            run.aux.1.force_rms,
            run.aux.1.force_max
        )));
    }
    Ok(run.aux.0)
}
