//! Opt-in LiC6 SCF diagnosis; every run writes its full convergence trace.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};
use tb::electronic::ElectronicState;
use tb::scf::types::{InitialGuess, ScfProgressCallback};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

fn checksum(path: &std::path::Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}
fn structure(saved: &Value) -> Structure {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
    let mut s = read_poscar(fs::File::open(fixture).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let geom = &saved["relaxation"]["geometry"];
    for atom in 0..s.natoms {
        for axis in 0..3 {
            s.positions[atom][axis] = geom["positions_bohr"][atom][axis].as_f64().unwrap();
        }
    }
    let mut vectors = nalgebra::Matrix3::zeros();
    for col in 0..3 {
        for row in 0..3 {
            vectors[(row, col)] = geom["lattice_vectors_columns_bohr"][col][row]
                .as_f64()
                .unwrap();
        }
    }
    s.lattice = Some(Lattice::new(vectors));
    s
}
fn state_report(s: &ElectronicState) -> Value {
    json!({"kt":s.kt,"nocc":s.nocc,"nuhf":s.nuhf,"nspin":s.nspin,"nel":s.nel,
        "emo":s.emo.iter().map(|x|x.to_vec()).collect::<Vec<_>>(),
        "focc":s.focc.iter().map(|x|x.to_vec()).collect::<Vec<_>>(),
        "qat":s.qat.iter().map(|x|x.to_vec()).collect::<Vec<_>>()})
}
fn evaluate(
    s: &Structure,
    initial: Option<&ElectronicState>,
    mut opts: ScfOptions,
) -> (Value, ElectronicState) {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let history = trace.clone();
    opts.scf_progress = Some(ScfProgressCallback::new(move |p| {
        history.lock().unwrap().push(
            json!({"iteration":p.iteration,"temperature":p.electronic_temperature,
            "energy":p.energy,"delta_e":p.delta_e,"residual":p.density_rmsd,
            "orbital_gradient":p.orbital_gradient,"status":format!("{:?}",p.status)}),
        );
    }));
    let start = Instant::now();
    let mut calc = Gxtb::default().prepare(s.clone()).unwrap();
    if let Some(initial) = initial {
        calc.replace_state(initial.clone()).unwrap();
    }
    let result = calc.energy(&opts).unwrap();
    let state = calc.state().unwrap().unwrap().clone();
    let terminal = trace.lock().unwrap().last().cloned().unwrap();
    let strict_terminal_pass = terminal["delta_e"].as_f64().unwrap().abs() < opts.energy_threshold
        && terminal["residual"].as_f64().unwrap() < opts.density_threshold;
    let mut report = json!({"energy_hartree":result.total, "electronic_hartree":result.electronic,
        "converged":result.convergence.converged,"iterations":result.convergence.iterations,
        "elapsed_seconds":start.elapsed().as_secs_f64(), "trace":*trace.lock().unwrap(), "state":state_report(&state)});
    report["simultaneous_terminal_pass"] = json!(strict_terminal_pass);
    if result.convergence.converged {
        let mut derivative_opts = opts.clone();
        derivative_opts.scf_progress = None;
        let gradient = calc.gradient(&derivative_opts).unwrap();
        report["gradient_check"] = json!({"energy_hartree":gradient.energy.total,
            "converged":gradient.energy.convergence.converged,
            "gradient_hartree_per_bohr":gradient.gradient.iter().copied().collect::<Vec<_>>(),
            "gradient_max":gradient.gradient.iter().copied().map(f64::abs).fold(0.0_f64,f64::max),
            "deformation_derivative_hartree":gradient.deformation_derivative.as_ref().map(|x|x.iter().copied().collect::<Vec<_>>())});
    }
    (report, state)
}
#[test]
#[ignore = "explicit opt-in SCF diagnosis with GXTBTB_SAVED_REPORT, GXTBTB_OUTPUT and GXTBTB_SCF_MODE"]
fn saved_lic6_scf_diagnostic() {
    let input = PathBuf::from(std::env::var("GXTBTB_SAVED_REPORT").unwrap());
    let output = PathBuf::from(std::env::var("GXTBTB_OUTPUT").unwrap());
    let mode = std::env::var("GXTBTB_SCF_MODE").unwrap_or_else(|_| "baseline".into());
    let saved: Value = serde_json::from_slice(&fs::read(&input).unwrap()).unwrap();
    let s = structure(&saved);
    let binary = std::env::current_exe().unwrap();
    let mut report = json!({"source_report":input,"source_report_sha256":checksum(&input),
        "binary_path":binary,"binary_sha256":checksum(&binary),"mode":mode,
        "runner_source_sha256":format!("{:x}",Sha256::digest(include_bytes!("gxtb_lic6_scf_probe.rs"))),
        "energy_threshold_hartree":1e-11,"density_threshold":1e-9,"max_iterations":250,
        "accepted_physical_temperature_hartree":0.0,"physical_thermal_admitted":false});
    let mut opts = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-9,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut initial = None;
    match mode.as_str() {
        "baseline" => {}
        "full" => {
            opts.execution.range_i_enabled = false;
        }
        "zero" => {
            opts.initial_guess = Some(InitialGuess::Zero);
        }
        "sad" => {
            opts.initial_guess = Some(InitialGuess::Sad);
        }
        "seed_li" => {
            opts.initial_magnetic_moments = Some(vec![1., 0., 0., 0., 0., 0., 0.]);
        }
        "seed_uniform" => {
            opts.initial_magnetic_moments = Some(vec![1. / 7.; 7]);
        }
        "seed_afm" => {
            opts.initial_magnetic_moments = Some(vec![1., -1., 1., -1., 1., -1., 1.]);
        }
        "seed_afm_opposite" => {
            opts.initial_magnetic_moments = Some(vec![1., 1., -1., 1., -1., 1., -1.]);
        }
        "warm_fixture" => {
            let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
            let reference =
                read_poscar(fs::File::open(fixture).unwrap(), CoordinateUnit::Angstrom).unwrap();
            let (r, state) = evaluate(&reference, None, opts.clone());
            report["bootstrap"] = r;
            initial = Some(state);
        }
        "restart" => {
            let (r, state) = evaluate(&s, None, opts.clone());
            report["bootstrap"] = r;
            initial = Some(state);
        }
        _ if mode.starts_with("temperature:") || mode.starts_with("warm:") => {
            let t = mode.split(':').nth(1).unwrap().parse::<f64>().unwrap();
            let mut warm_opts = opts.clone();
            warm_opts.electronic_temperature = ElectronicTemperature::Explicit(t);
            let (r, state) = evaluate(&s, None, warm_opts);
            report["finite_temperature_diagnostic"] = r;
            if mode.starts_with("temperature:") {
                fs::write(
                    &output,
                    serde_json::to_string_pretty(&report).unwrap() + "\n",
                )
                .unwrap();
                println!(
                    "{}",
                    json!({"report":output,"result":report["finite_temperature_diagnostic"]["converged"]})
                );
                return;
            }
            initial = Some(state);
        }
        _ => panic!("unknown diagnostic mode {mode}"),
    }
    let (result, state) = evaluate(&s, initial.as_ref(), opts.clone());
    report["result"] = result;
    if report["result"]["converged"] == true {
        let (restart, _) = evaluate(&s, Some(&state), opts);
        report["same_branch_restart"] = restart;
    }
    report["cold_minus_optimizer_energy_hartree"] = json!(
        report["result"]["energy_hartree"].as_f64().unwrap()
            - saved["relaxation"]["result"]["energy_hartree"]
                .as_f64()
                .unwrap()
    );
    fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "{}",
        json!({"report":output,"result":report["result"]["converged"],"iterations":report["result"]["iterations"],
        "delta_optimizer":report["cold_minus_optimizer_energy_hartree"]})
    );
}

#[test]
fn saved_lic6_cold_scf_and_explicit_spin_roots_restart() {
    // Fixed geometry from a stalled optimization, not an equilibrium fixture.
    // Opposite carbon spin seeds distinguish two self-consistent roots, so
    // convergence and cold restart alone cannot certify the global ground state.
    let saved: Value = serde_json::from_str(include_str!(
        "fixtures/gxtb/battery_derivatives/lic6_stalled_scf.json"
    ))
    .unwrap();
    let s = structure(&saved);
    let defaults = ScfOptions::default();
    assert!(defaults.initial_magnetic_moments.is_none());
    assert_eq!(
        defaults.electronic_temperature,
        ElectronicTemperature::MethodDefault
    );
    // This same unseeded cold solve exhausted 250 cycles before the physical
    // AES reciprocal-rank correction. Keep the requested settings unchanged.
    let cold_options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-9,
        max_iterations: 250,
        ..defaults.clone()
    };
    let (cold, cold_state) = evaluate(&s, None, cold_options.clone());
    assert_eq!(cold["converged"], true);
    assert_eq!(cold["simultaneous_terminal_pass"], true);
    assert_eq!(cold_state.kt, 0.0);
    let cold_energy = cold["energy_hartree"].as_f64().unwrap();
    assert!(
        (cold_energy
            - saved["corrected_default_cold_energy_hartree"]
                .as_f64()
                .unwrap())
        .abs()
            < 1e-8
    );
    let (cold_restart, _) = evaluate(&s, Some(&cold_state), cold_options);
    assert_eq!(cold_restart["converged"], true);
    assert_eq!(cold_restart["simultaneous_terminal_pass"], true);
    assert!((cold_restart["energy_hartree"].as_f64().unwrap() - cold_energy).abs() < 1e-10);
    let mut energies = Vec::new();
    for branch in saved["branches"].as_array().unwrap() {
        let moments = branch["initial_physical_magnetic_moments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>();
        let opts = ScfOptions {
            energy_threshold: 1e-11,
            density_threshold: 1e-9,
            max_iterations: 250,
            initial_magnetic_moments: Some(moments),
            ..defaults.clone()
        };
        let (first, state) = evaluate(&s, None, opts.clone());
        assert_eq!(first["converged"], true, "{branch}: {first}");
        assert_eq!(first["simultaneous_terminal_pass"], true);
        assert_eq!(state.kt, 0.0);
        assert_eq!(state.nspin, 2);
        assert!((state.nel[0] - 13.0).abs() < 1e-8);
        assert!((state.nel[1] - 12.0).abs() < 1e-8);
        let energy = first["energy_hartree"].as_f64().unwrap();
        assert!((energy - branch["energy_hartree"].as_f64().unwrap()).abs() < 1e-8);
        let (restart, _) = evaluate(&s, Some(&state), opts);
        assert_eq!(restart["converged"], true);
        assert_eq!(restart["simultaneous_terminal_pass"], true);
        assert!((restart["energy_hartree"].as_f64().unwrap() - energy).abs() < 1e-10);
        assert_eq!(first["gradient_check"]["converged"], true);
        assert_eq!(restart["gradient_check"]["converged"], true);
        for key in [
            "gradient_hartree_per_bohr",
            "deformation_derivative_hartree",
        ] {
            let left = first["gradient_check"][key].as_array().unwrap();
            let right = restart["gradient_check"][key].as_array().unwrap();
            assert_eq!(left.len(), right.len());
            assert!(!left.is_empty());
            let delta = left
                .iter()
                .zip(right)
                .map(|(a, b)| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs())
                .fold(0.0_f64, f64::max);
            assert!(delta < 1e-7, "restart {key} delta {delta:e}");
        }
        // This saved geometry must not be mistaken for a force-converged minimum.
        assert!(first["gradient_check"]["gradient_max"].as_f64().unwrap() > 1e-3);
        energies.push(energy);
    }
    assert_eq!(energies.len(), 2);
    assert!((energies[1] - energies[0] - 0.0017238894676).abs() < 1e-8);
    assert!(energies.iter().all(|e| *e < cold_energy - 0.05));
}
