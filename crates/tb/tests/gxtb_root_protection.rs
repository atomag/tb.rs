//! Root ordering and numerical convergence are independently checked.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, PeriodicBoundary, Structure};
use std::{fs::File, path::PathBuf};
use tb::electronic::ElectronicState;
use tb::scf::ScfGxtbPeriodicPulay;
use tb::xtb::gxtb::{CpuRootDecision, CpuRootSeed, CpuRootWork, GxtbCpuRootSearch};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn controls() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    }
}
fn doubled() -> Structure {
    let s = fixture("lic12");
    let mut cell = s.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = s.positions.clone();
    positions.extend(s.positions.iter().map(|p| p + shift));
    let mut elements = s.elements.clone();
    elements.extend_from_slice(&s.elements);
    cell.column_mut(0).scale_mut(2.0);
    Structure::new(elements, positions)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}
fn same_state(a: &ElectronicState, b: &ElectronicState) {
    assert_eq!(a.nspin, b.nspin);
    assert_eq!(a.nel, b.nel);
    assert_eq!(a.kt.to_bits(), b.kt.to_bits());
    for (x, y) in a
        .density
        .iter()
        .chain(&a.coeff)
        .chain(&a.dpat)
        .chain(&a.qpat)
        .zip(
            b.density
                .iter()
                .chain(&b.coeff)
                .chain(&b.dpat)
                .chain(&b.qpat),
        )
    {
        assert_eq!(x.dim(), y.dim());
        for (u, v) in x.iter().zip(y) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
    }
    for (x, y) in a
        .focc
        .iter()
        .chain(&a.emo)
        .chain(&a.qat)
        .chain(&a.qsh)
        .zip(b.focc.iter().chain(&b.emo).chain(&b.qat).chain(&b.qsh))
    {
        for (u, v) in x.iter().zip(y) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
    }
}
#[test]
fn root_primary_fast_path_preserves_exact_state_and_work() {
    for name in ["liBcc", "graphite", "lic6", "lic12"] {
        let s = fixture(name);
        let options = controls();
        let mut direct = Gxtb::default().prepare(s.clone()).unwrap();
        let expected = direct.energy(&options).unwrap();
        assert!(expected.convergence.converged);
        let mut protected = GxtbCpuRootSearch::new(Gxtb::default(), s, options).unwrap();
        assert_eq!(protected.solve_primary().unwrap(), &expected);
        let work = protected.work();
        assert_eq!(
            work,
            CpuRootWork {
                primary_cycles: expected.convergence.iterations,
                ..CpuRootWork::default()
            }
        );
        let result = protected.recover_if_needed(0).unwrap();
        assert_eq!(result.decision, CpuRootDecision::PrimaryPreserved);
        assert_eq!(protected.work(), work);
        assert!(protected.certificate().is_none());
        same_state(
            direct.state().unwrap().unwrap(),
            protected.calculation().state().unwrap().unwrap(),
        );
    }
}
#[test]
fn root_qualification_is_explicit_cached_and_nonmutating() {
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), fixture("lic6"), controls()).unwrap();
    search.solve_primary().unwrap();
    let before = search.calculation().state().unwrap().unwrap().clone();
    let certificate = search.qualify_current().unwrap().clone();
    assert_eq!(certificate.energy_threshold, 1e-11);
    assert_eq!(certificate.fock_threshold, 1e-12);
    assert_eq!(certificate.physical_tolerance, 1e-8);
    assert!(certificate.terminal_energy_change < 1e-11);
    assert!(certificate.terminal_fock_rms < 1e-12);
    assert!(certificate.restart_density_error < 1e-8);
    let work = search.work();
    assert_eq!(work.physical_fock_checks, 2);
    assert_eq!(work.restart_preparations, 1);
    assert_eq!(search.qualify_current().unwrap(), &certificate);
    assert_eq!(work, search.work());
    same_state(&before, search.calculation().state().unwrap().unwrap());
}
#[test]
fn root_failed_tied_and_invalid_candidates_preserve_the_incumbent() {
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), fixture("lic6"), controls()).unwrap();
    search.solve_primary().unwrap();
    assert!(search
        .try_candidate(CpuRootSeed::Configured, None, 250)
        .is_err());
    search.qualify_current().unwrap();
    let expected = search.result().unwrap().clone();
    let state = search.calculation().state().unwrap().unwrap().clone();
    let certificate = search.certificate().unwrap().clone();
    let failed = search
        .try_candidate(
            CpuRootSeed::Configured,
            Some(ScfGxtbPeriodicPulay::default()),
            250,
        )
        .unwrap();
    assert_eq!(failed.decision, CpuRootDecision::Nonconverged);
    assert!(failed.work.completed_cycles() <= 250);
    let tied = search
        .try_candidate(CpuRootSeed::Restart(state.clone()), None, 250)
        .unwrap();
    assert_eq!(tied.decision, CpuRootDecision::NotLower);
    assert_eq!(tied.work.physical_fock_checks, 0);
    assert_eq!(tied.work.restart_cycles, 0);
    let bad = search
        .try_candidate(CpuRootSeed::MagneticMoments(vec![f64::NAN; 7]), None, 250)
        .unwrap();
    assert_eq!(bad.decision, CpuRootDecision::Error);
    assert!(bad.reason.is_some());
    let mut corrupted = state.clone();
    corrupted.density[0][[0, 0]] = f64::NAN;
    let bad = search
        .try_candidate(CpuRootSeed::Restart(corrupted), None, 250)
        .unwrap();
    assert_eq!(bad.decision, CpuRootDecision::Error);
    assert_eq!(bad.work.candidate_preparations, 0);
    let before = search.work();
    assert!(search
        .try_candidate(CpuRootSeed::Configured, None, 8)
        .is_err());
    assert_eq!(search.work(), before);
    assert_eq!(search.result().unwrap(), &expected);
    assert_eq!(search.certificate().unwrap(), &certificate);
    same_state(&state, search.calculation().state().unwrap().unwrap());
}
#[test]
fn root_cold_recovery_qualifies_doubled_lic12_without_relaxing_accuracy() {
    let structure = doubled();
    let mut options = controls();
    options.initial_magnetic_moments = Some(
        (0..26)
            .map(|i| if i % 2 == 0 { 0.2 } else { -0.2 })
            .collect(),
    );
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), structure, options.clone()).unwrap();
    assert!(!search.solve_primary().unwrap().convergence.converged);
    let failed_state = search.calculation().state().unwrap().unwrap().clone();
    let insufficient = search.recover_if_needed(9).unwrap();
    assert_eq!(insufficient.decision, CpuRootDecision::Nonconverged);
    same_state(
        &failed_state,
        search.calculation().state().unwrap().unwrap(),
    );
    let recovered = search.recover_if_needed(250).unwrap();
    eprintln!("RECOVERY {recovered:?}");
    assert_eq!(recovered.decision, CpuRootDecision::Recovered);
    assert!(recovered.work.completed_cycles() <= 250);
    assert_eq!(recovered.work.candidate_cycles, 242);
    assert_eq!(recovered.work.restart_cycles, 3);
    let certificate = search.certificate().unwrap();
    assert!(certificate
        .state
        .iter()
        .all(|s| s.projector_error < 1e-8 && s.commutator_max < 1e-8));
    assert!((search.result().unwrap().total + 885.8571181533031).abs() < 1e-10);
    let selected = search.result().unwrap().total;
    let mut calc = search.into_calculation();
    let derivative = calc.gradient(&options).unwrap();
    assert!(derivative.energy.convergence.converged);
    assert!((derivative.energy.total - selected).abs() < 1e-10);
    assert!(derivative
        .stress
        .as_ref()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
    let sigma = derivative.deformation_derivative.unwrap();
    let analytic = (0..3).map(|i| sigma[[i, i]]).sum::<f64>();
    assert!(analytic.abs() > 1e-3);
    let seed = calc.state().unwrap().unwrap().clone();
    let original = calc.structure().clone();
    let mut prior: Option<f64> = None;
    for h in [1.25e-5, 6.25e-6] {
        let mut energy = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let scale = 1.0 + sign * h;
            let mut moved = original.clone();
            for position in &mut moved.positions {
                position.coords *= scale;
            }
            moved.lattice = Some(Lattice::new(
                original.lattice.as_ref().unwrap().vectors * scale,
            ));
            let mut trial = Gxtb::default().prepare(moved).unwrap();
            trial.replace_state(seed.clone()).unwrap();
            let value = trial.energy(&options).unwrap();
            assert!(value.convergence.converged);
            energy[index] = value.total;
        }
        let fd = (energy[1] - energy[0]) / (2.0 * h);
        assert!((fd - analytic).abs() < 2e-5);
        if let Some(value) = prior {
            assert!((fd - value).abs() < 2e-5);
        }
        prior = Some(fd);
        println!(
            "RECOVERED_STRAIN h={h:e} error_ha={:e}",
            (fd - analytic).abs()
        );
    }
}
#[test]
fn root_known_higher_state_is_rejected_and_lower_state_commits_atomically() {
    let structure = fixture("lic6");
    let options = controls();
    let mut lower =
        GxtbCpuRootSearch::new(Gxtb::default(), structure.clone(), options.clone()).unwrap();
    lower.solve_primary().unwrap();
    lower.qualify_current().unwrap();
    let low_energy = lower.result().unwrap().total;
    let low_state = lower.calculation().state().unwrap().unwrap().clone();
    let low_certificate = lower.certificate().unwrap().clone();
    let mut high_options = options.clone();
    high_options.initial_guess = Some(tb::scf::types::InitialGuess::Zero);
    let mut higher = GxtbCpuRootSearch::new(Gxtb::default(), structure, high_options).unwrap();
    higher.solve_primary().unwrap();
    higher.qualify_current().unwrap();
    let high_energy = higher.result().unwrap().total;
    let high_state = higher.calculation().state().unwrap().unwrap().clone();
    assert!((high_energy - low_energy - 0.06702594172006116).abs() < 1e-10);
    let rejected = lower
        .try_candidate(CpuRootSeed::Restart(high_state), None, 250)
        .unwrap();
    assert_eq!(rejected.decision, CpuRootDecision::NotLower);
    assert_eq!(rejected.work.physical_fock_checks, 0);
    assert_eq!(rejected.work.restart_cycles, 0);
    assert_eq!(
        lower.result().unwrap().total.to_bits(),
        low_energy.to_bits()
    );
    assert_eq!(lower.certificate().unwrap(), &low_certificate);
    same_state(&low_state, lower.calculation().state().unwrap().unwrap());
    let improved = higher
        .try_candidate(CpuRootSeed::Restart(low_state), None, 250)
        .unwrap();
    println!(
        "ORDERING difference_ha={} rejected={rejected:?} improved={improved:?}",
        high_energy - low_energy
    );
    assert_eq!(improved.decision, CpuRootDecision::Improved);
    assert!(improved.certificate.is_some());
    assert_eq!(
        higher.result().unwrap().total.to_bits(),
        low_energy.to_bits()
    );
    let mut low_calc = lower.into_calculation();
    let mut committed = higher.into_calculation();
    let expected = low_calc.gradient(&options).unwrap();
    let actual = committed.gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged);
    assert!((actual.energy.total - expected.energy.total).abs() < 1e-11);
    assert!(actual
        .gradient
        .iter()
        .zip(expected.gradient.iter())
        .all(|(a, b)| (a - b).abs() < 1e-8));
    assert!(actual
        .stress
        .unwrap()
        .iter()
        .zip(expected.stress.unwrap().iter())
        .all(|(a, b)| (a - b).abs() < 1e-8));
}
#[test]
fn root_solver_success_cannot_substitute_for_physical_qualification() {
    let mut options = controls();
    options.energy_threshold = 1e-10;
    options.density_threshold = 1e-8;
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), fixture("lic6"), options).unwrap();
    assert!(search.solve_primary().unwrap().convergence.converged);
    assert!(search.qualify_current().is_err());
    assert!(search.qualification_error().is_some());
    assert!(search.certificate().is_none());
    let work = search.work();
    assert!(search.qualify_current().is_err());
    assert_eq!(search.work(), work);
    let seed = search.calculation().state().unwrap().unwrap().clone();
    let trial = search
        .try_candidate(CpuRootSeed::Restart(seed), None, 250)
        .unwrap();
    println!("PHYSICAL_RETRY {trial:?}");
    assert_ne!(trial.decision, CpuRootDecision::PrimaryPreserved);
    if trial.decision == CpuRootDecision::Recovered {
        assert!(search.qualification_error().is_none());
        let c = search.certificate().unwrap();
        assert_eq!(c.physical_tolerance, 1e-8);
        assert_eq!(c.fock_threshold, 1e-8);
        assert!(c.state.iter().all(|s| s.projector_error < 1e-8));
    } else {
        assert!(search.certificate().is_none());
    }
}
#[test]
fn root_controls_fail_explicitly_before_scf() {
    for temperature in [1e-3, f64::NAN, -1.0] {
        let mut options = controls();
        options.electronic_temperature = ElectronicTemperature::Explicit(temperature);
        assert!(GxtbCpuRootSearch::new(Gxtb::default(), fixture("liBcc"), options).is_err());
    }
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut options = controls();
        options.energy_threshold = bad;
        assert!(GxtbCpuRootSearch::new(Gxtb::default(), fixture("liBcc"), options).is_err());
    }
    let mut options = controls();
    options.trah.enabled = true;
    assert!(GxtbCpuRootSearch::new(Gxtb::default(), fixture("liBcc"), options).is_err());
}
#[test]
#[ignore = "Explicit CPU seed comparison; all trials and costs retained"]
fn root_seed_comparison_probe() {
    for (label, seed) in [
        ("zero", CpuRootSeed::ZeroCharge),
        ("uniform", CpuRootSeed::MagneticMoments(vec![1.0 / 7.0; 7])),
        (
            "afm",
            CpuRootSeed::MagneticMoments(vec![1., -1., 1., -1., 1., -1., 1.]),
        ),
        (
            "opposite",
            CpuRootSeed::MagneticMoments(vec![1., 1., -1., 1., -1., 1., -1.]),
        ),
    ] {
        let mut search =
            GxtbCpuRootSearch::new(Gxtb::default(), fixture("lic6"), controls()).unwrap();
        search.solve_primary().unwrap();
        search.qualify_current().unwrap();
        let before = search.result().unwrap().total;
        let result = search.try_candidate(seed, None, 258).unwrap();
        println!("SEED {label} {result:?}");
        assert!(search.result().unwrap().total <= before);
    }
}
