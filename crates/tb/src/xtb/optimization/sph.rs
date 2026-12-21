//! g-xTB adapter for the shared molecular SPH relaxation.
use super::*;
pub(super) use mctc::sph::Bias;
pub use mctc::sph::SphResult;

pub(crate) fn optimize<S: PreparedXtbSystem>(
    system: &S,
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
