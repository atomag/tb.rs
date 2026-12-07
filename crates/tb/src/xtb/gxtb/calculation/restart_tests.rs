use super::*;
use mctc::io::{Element, Structure};

fn water() -> Structure {
    Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.1, -0.2, 0.05].into(),
            [1.55, 0.92, -0.2].into(),
            [-1.45, 0.85, 0.15].into(),
        ],
    )
    .unwrap()
}

fn options() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-11,
        density_tolerance: 1e-9,
        max_iter: 250,
        ..Default::default()
    }
}

fn max_abs_difference(a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// A preserved state is only a warm start: the converged result after a
/// geometry replacement must equal a cold solve at the new geometry.
fn assert_preserve_matches_reset(
    method: Gxtb,
    options: &ScfOptions,
    energy_tolerance: f64,
    gradient_tolerance: f64,
) -> Result<()> {
    let base = water();
    let mut displaced = base.clone();
    displaced.positions[1].x += 0.05;
    let mut preserved = method.clone().prepare(base.clone())?;
    let reference = preserved.energy(options)?;
    preserved.replace_structure(displaced.clone(), StateReuse::Preserve)?;
    let warm_energy = preserved.energy(options)?;
    let warm = preserved.gradient(options)?;
    let mut reset = method.prepare(base)?;
    reset.energy(options)?;
    reset.replace_structure(displaced, StateReuse::Reset)?;
    let cold = reset.gradient(options)?;
    for result in [&warm_energy, &warm.energy, &cold.energy] {
        assert!(result.convergence.converged);
    }
    assert!((reference.total - cold.energy.total).abs() > 1e-5, "displacement must change the energy");
    assert!((warm_energy.total - cold.energy.total).abs() < energy_tolerance,
        "preserved energy {} vs reset {}", warm_energy.total, cold.energy.total);
    assert!((warm.energy.total - cold.energy.total).abs() < energy_tolerance,
        "preserved gradient-call energy {} vs reset {}", warm.energy.total, cold.energy.total);
    let error = max_abs_difference(&warm.gradient, &cold.gradient);
    assert!(error < gradient_tolerance, "preserved gradient differs from reset by {error:e}");
    Ok(())
}

#[test]
fn preserve_matches_reset_after_displacement() -> Result<()> {
    assert_preserve_matches_reset(Gxtb::default(), &options(), 1e-9, 1e-7)
}

#[cfg(feature = "webgpu")]
#[test]
fn gpu_preserve_matches_reset_after_displacement() -> Result<()> {
    use crate::xtb::gxtb::scf;
    let method = Gxtb::default().with_execution(scf::ExecutionPolicy::resident_webgpu_required());
    assert_preserve_matches_reset(method, &ScfOptions::default(), 1e-5, 1e-4)
}

#[test]
fn image_density_selects_history() -> Result<()> {
    let base = water();
    let mut session = Gxtb::default().prepare(base.clone())?;
    session.energy(&options())?;
    let seed = session.image_restart()?;
    let mut target = base;
    target.positions[1].x += 0.08;
    let density = session.state()?.unwrap().density.clone();
    session.replace_structure(target.clone(), StateReuse::Reset)?;
    session.set_initial_density(&density, None)?;
    let chained = session.gradient(&options())?;
    let mut other = Gxtb::default().prepare(target)?;
    other.start_image(seed, None)?;
    let seeded = other.gradient(&options())?;
    assert_eq!(
        seeded.energy.convergence.iterations,
        chained.energy.convergence.iterations
    );
    assert!((seeded.energy.total - chained.energy.total).abs() < 1e-11);
    assert!((&seeded.gradient - &chained.gradient)
        .iter()
        .all(|v| v.abs() < 1e-10));
    Ok(())
}

#[test]
fn cpu_reference_reuse() -> Result<()> {
    let base = water();
    let mut session = Gxtb::default().prepare(base.clone())?;
    assert!(session.restore_independent_evaluation_state().is_err());
    assert!(session.begin_independent_evaluations().is_err());
    assert!(session.gradient(&options())?.energy.convergence.converged);
    let reference = session.state()?.unwrap().clone();
    session.begin_independent_evaluations()?;
    for displacement in [0.01, -0.01, 0.01] {
        let mut trial = base.clone();
        trial.positions[1].x += displacement;
        session.restore_independent_evaluation_state()?;
        session.replace_structure(trial.clone(), StateReuse::Preserve)?;
        let actual = session.gradient(&options())?;
        let mut oracle = Gxtb::default().prepare(trial)?;
        oracle.replace_state(reference.clone())?;
        let expected = oracle.gradient(&options())?;
        assert!(actual.energy.convergence.converged && expected.energy.convergence.converged);
        assert!((actual.energy.total - expected.energy.total).abs() < 1e-11);
        let error = actual
            .gradient
            .iter()
            .zip(&expected.gradient)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(error < 1e-10, "independent CPU gradient error {error:e}");
        assert!(actual.gradient.iter().any(|x| x.abs() > 1e-4));
    }
    session.end_independent_evaluations();
    assert!(session.restore_independent_evaluation_state().is_err());
    session.begin_independent_evaluations()?;
    session.reset_state();
    assert!(session.restore_independent_evaluation_state().is_err());
    Ok(())
}

#[cfg(feature = "webgpu")]
#[test]
fn gpu_reference_reuse() -> Result<()> {
    use crate::xtb::gxtb::{scf, ResponseLevel};
    let base = water();
    let mut session = Gxtb::default()
        .with_response_level(ResponseLevel::Energy)
        .with_execution(scf::ExecutionPolicy::resident_webgpu_required())
        .prepare(base.clone())?;
    let options = ScfOptions::default();
    let baseline = session.energy(&options)?;
    assert!(baseline.convergence.converged);
    assert!(session.has_pending_matrices());
    let before = session.gpu_telemetry().expect("unit-test telemetry");
    session.begin_independent_evaluations()?;
    session.restore_independent_evaluation_state()?;
    let capture = session.gpu_telemetry().unwrap().delta_since(before);
    assert_eq!(
        capture.readback_bytes, 0,
        "checkpoint published electronic matrices"
    );
    assert_eq!(
        capture.upload_bytes, 0,
        "checkpoint uploaded electronic matrices"
    );
    assert!(session.has_pending_matrices());
    let mut values = Vec::new();
    for displacement in [0.01, -0.01, 0.01, 0.01] {
        let mut trial = base.clone();
        trial.positions[1].x += displacement;
        // The final repeat uses the same graph; the reference must still replace
        // the previous live density without a geometry-triggered graph rebuild.
        if values.len() != 3 {
            session.restore_independent_evaluation_state()?;
            session.replace_structure(trial, StateReuse::Preserve)?;
        } else {
            session.restore_independent_evaluation_state()?;
        }
        let result = session.energy(&options)?;
        assert!(result.convergence.converged);
        assert!(session.has_pending_matrices());
        values.push(result.total);
    }
    assert!(
        (values[0] - values[1]).abs() > 1e-6,
        "displacements must change the energy"
    );
    assert!((values[0] - values[2]).abs() < 2e-6);
    assert!((values[0] - values[3]).abs() < 2e-6);
    // Reference products remain available for explicit publication after the
    // derivative sequence, and publication cannot mutate the saved device seed.
    let state = session.state()?.unwrap();
    assert!(state.density[0].iter().all(|x| x.is_finite()));
    session.restore_independent_evaluation_state()?;
    let materialized_repeat = session.energy(&options)?;
    assert!((materialized_repeat.total - values[0]).abs() < 2e-6);
    session.end_independent_evaluations();
    assert!(session.restore_independent_evaluation_state().is_err());
    Ok(())
}

#[cfg(feature = "webgpu")]
#[test]
fn gpu_open_shell_energy_then_gradient_and_structure_reuse() -> Result<()> {
    use crate::xtb::gxtb::scf;
    // Methyl radical (CH3, 9 electrons, 1 unpaired electron -> nspin = 2)
    let mut base = Structure::new(
        vec![Element::C, Element::H, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [2.039, 0.0, 0.0].into(),
            [-1.0195, 1.7658, 0.0].into(),
            [-1.0195, -1.7658, 0.0].into(),
        ],
    )
    .unwrap();
    base.num_unpaired = 1;

    let options = ScfOptions::default();
    let mut cpu_calc = Gxtb::default()
        .with_execution(scf::ExecutionPolicy::cpu_reference())
        .prepare(base.clone())?;
    let cpu_grad0 = cpu_calc.gradient(&options)?;
    assert!(cpu_grad0.energy.convergence.converged);

    let mut gpu_calc = Gxtb::default()
        .with_execution(scf::ExecutionPolicy::resident_webgpu_required())
        .prepare(base.clone())?;

    // 1. Call energy() first (leaves pending resident unrestricted state with force_stationarity = false)
    let gpu_e0 = gpu_calc.energy(&options)?;
    assert!(gpu_e0.convergence.converged);
    assert!(gpu_calc.has_pending_matrices());
    assert!(
        (gpu_e0.total - cpu_grad0.energy.total).abs() < 5e-5,
        "gpu_e0={} vs cpu={}",
        gpu_e0.total,
        cpu_grad0.energy.total
    );

    // 2. Call gradient() on the same geometry (upgrades to force_stationarity = true with resident restart)
    let gpu_grad0 = gpu_calc.gradient(&options)?;
    assert!(gpu_grad0.energy.convergence.converged);
    assert!((gpu_grad0.energy.total - cpu_grad0.energy.total).abs() < 5e-5);
    let max_grad_diff0 = gpu_grad0
        .gradient
        .iter()
        .zip(&cpu_grad0.gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        max_grad_diff0 < 2e-4,
        "open-shell gradient diff on initial geometry: {max_grad_diff0:e}"
    );

    // 3. Displace geometry with StateReuse::Preserve and repeat energy() -> gradient()
    let mut displaced = base.clone();
    displaced.positions[1].x += 0.02;
    cpu_calc.replace_structure(displaced.clone(), StateReuse::Preserve)?;
    let cpu_grad1 = cpu_calc.gradient(&options)?;

    gpu_calc.replace_structure(displaced, StateReuse::Preserve)?;
    let gpu_e1 = gpu_calc.energy(&options)?;
    assert!(gpu_e1.convergence.converged);
    let gpu_grad1 = gpu_calc.gradient(&options)?;
    assert!(gpu_grad1.energy.convergence.converged);
    assert!((gpu_grad1.energy.total - cpu_grad1.energy.total).abs() < 5e-5);
    let max_grad_diff1 = gpu_grad1
        .gradient
        .iter()
        .zip(&cpu_grad1.gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        max_grad_diff1 < 2e-4,
        "open-shell gradient diff on displaced geometry: {max_grad_diff1:e}"
    );
    Ok(())
}
