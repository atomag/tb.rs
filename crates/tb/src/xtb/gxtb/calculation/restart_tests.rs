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
    assert_eq!(a.dim(), b.dim());
    assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()));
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
fn assert_finite_resident_state(calc: &GxtbCalculation, nspin: usize) -> Result<()> {
    // Inspect the active SCF owner. Calling state() or overlap() would request a host copy.
    assert!(calc.has_pending_matrices());
    assert!(calc.state.get().is_none());
    assert_eq!(calc.pending_state.lock().unwrap().as_ref().unwrap().nspin, nspin);
    assert!(calc.work.prepared_overlap().is_none());
    let prepared = calc.work.prepared_gxtb_for_test().expect("active g-xTB geometry");
    let device = prepared.device_one_electron.as_ref().expect("resident one-electron buffers");
    // Inspect the finite buffer layout without reading the descriptor scratch space.
    let [_, atoms, normal, h0] = device.finite_basis_handoff()?;
    assert_eq!(atoms.1, 32 * calc.structure().natoms as u64);
    assert_eq!(normal.1, h0.1);
    assert!(normal.1 > 0);
    for integrals in [&prepared.integrals, &prepared.scf_integrals] {
        assert!(integrals.overlap.is_empty());
        assert!(integrals.multipole_values.is_empty());
    }
    let h = &prepared.one_electron;
    assert!(h.h_eht.is_empty() && h.h_h1_anisotropy.is_empty() && h.h_acp.is_empty());
    assert!(h.hamiltonian.is_empty());
    assert!(prepared.acp_source.is_none());
    assert!(prepared.internal_coordination_derivatives.is_none());
    Ok(())
}

#[cfg(feature = "webgpu")]
fn publish_preserved_orbitals(calc: &mut GxtbCalculation, spins: usize) -> Result<()> {
    assert!(calc.has_pending_matrices());
    let mut moved = calc.structure().clone();
    moved.positions[1].x += 0.01;
    let before = calc.gpu_telemetry().unwrap();
    let n = calc.nao();
    calc.replace_structure(moved, StateReuse::Preserve)?;
    let replaced = calc.gpu_telemetry().unwrap();
    let io = replaced.delta_since(before);
    assert_eq!(io.readback_calls, 0);
    assert_eq!(io.hard_waits, 0);
    let state = calc.state()?.expect("preserved orbitals");
    assert_eq!(state.nspin, spins);
    assert_eq!(state.density.len(), spins);
    assert_eq!(state.coeff.len(), spins);
    for matrix in state.density.iter().chain(&state.coeff) {
        assert_eq!(matrix.dim(), (n, n));
        assert!(matrix.iter().all(|x| x.is_finite()));
        assert!(matrix.iter().any(|&x| x != 0.0));
    }
    let published = calc.gpu_telemetry().unwrap().delta_since(replaced);
    assert_eq!(published.readback_calls, 1);
    assert_eq!(published.readback_bytes, (2 * spins * n * n * size_of::<f32>()) as u64);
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
    assert_finite_resident_state(&session, 1)?;
    let references = std::sync::Arc::clone(session.system.dispersion.resident()?);
    assert!(references.host.get().is_none());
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
        assert!(std::sync::Arc::ptr_eq(&references, session.system.dispersion.resident()?));
        assert!(references.host.get().is_none());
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
    assert!(session.has_pending_matrices());
    let report = session.atomic_energies(&options)?;
    assert!(report.energy.convergence.converged);
    assert!((report.energy.total - materialized_repeat.total).abs() < 2e-6);
    assert_eq!(report.per_atom.len(), base.natoms);
    assert!((report.per_atom.sum() - report.energy.total).abs() < 2e-6);
    assert!(session.has_pending_matrices());
    assert!(references.host.get().is_none());
    session.end_independent_evaluations();
    assert!(session.restore_independent_evaluation_state().is_err());
    publish_preserved_orbitals(&mut session, 1)
}

#[cfg(feature = "webgpu")]
#[test]
fn gpu_open_shell_energy_then_gradient_and_structure_reuse() -> Result<()> {
    use crate::xtb::gxtb::scf;
    // The methyl radical has one unpaired electron.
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

    // The energy call leaves both spin channels on the device.
    let gpu_e0 = gpu_calc.energy(&options)?;
    assert!(gpu_e0.convergence.converged);
    assert_finite_resident_state(&gpu_calc, 2)?;
    assert!(
        (gpu_e0.total - cpu_grad0.energy.total).abs() < 5e-5,
        "gpu_e0={} vs cpu={}",
        gpu_e0.total,
        cpu_grad0.energy.total
    );

    // The gradient call upgrades the same geometry to a stationary force state.
    let gpu_grad0 = gpu_calc.gradient(&options)?;
    assert!(gpu_grad0.energy.convergence.converged);
    assert!((gpu_grad0.energy.total - cpu_grad0.energy.total).abs() < 5e-5);
    assert_finite_resident_state(&gpu_calc, 2)?;
    assert!(gpu_calc.gpu_response_storage_bytes().is_some_and(|bytes| bytes > 0));
    assert_eq!(gpu_grad0.gradient.dim(), (base.natoms, 3));
    let max_grad_diff0 = max_abs_difference(&gpu_grad0.gradient, &cpu_grad0.gradient);
    assert!(
        max_grad_diff0 < 2e-4,
        "open-shell gradient diff on initial geometry: {max_grad_diff0:e}"
    );

    // Repeat the upgrade after a displacement with the saved electronic state.
    let mut displaced = base.clone();
    displaced.positions[1].x += 0.02;
    cpu_calc.replace_structure(displaced.clone(), StateReuse::Preserve)?;
    let cpu_grad1 = cpu_calc.gradient(&options)?;
    assert!(cpu_grad1.energy.convergence.converged);
    assert!(max_abs_difference(&cpu_grad1.gradient, &cpu_grad0.gradient) > 2e-4,
        "the reference force change must exceed the gradient tolerance");

    gpu_calc.replace_structure(displaced, StateReuse::Preserve)?;
    let gpu_e1 = gpu_calc.energy(&options)?;
    assert!(gpu_e1.convergence.converged);
    assert!((gpu_e1.total - cpu_grad1.energy.total).abs() < 5e-5);
    assert_finite_resident_state(&gpu_calc, 2)?;
    let gpu_grad1 = gpu_calc.gradient(&options)?;
    assert!(gpu_grad1.energy.convergence.converged);
    assert!((gpu_grad1.energy.total - cpu_grad1.energy.total).abs() < 5e-5);
    assert_finite_resident_state(&gpu_calc, 2)?;
    assert!(gpu_calc.gpu_response_storage_bytes().is_some_and(|bytes| bytes > 0));
    let max_grad_diff1 = max_abs_difference(&gpu_grad1.gradient, &cpu_grad1.gradient);
    assert!(
        max_grad_diff1 < 2e-4,
        "open-shell gradient diff on displaced geometry: {max_grad_diff1:e}"
    );
    // A scalar sum alone cannot detect an incorrect assignment to AO owners.
    let reference = cpu_calc.atomic_energies(&options)?;
    let report = gpu_calc.atomic_energies(&options)?;
    assert!(reference.energy.convergence.converged && report.energy.convergence.converged);
    assert_eq!(report.per_atom.len(), base.natoms);
    assert!((report.per_atom.sum() - report.energy.total).abs() < 2e-6);
    for (actual, expected) in report.per_atom.iter().zip(&reference.per_atom) {
        assert!((actual - expected).abs() < 5e-5);
    }
    assert!(gpu_calc.has_pending_matrices());
    assert!(gpu_calc.system.dispersion.resident()?.host.get().is_none());
    publish_preserved_orbitals(&mut gpu_calc, 2)
}
