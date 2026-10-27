//! Periodic resident acceptance: CPU physical oracle and device-owned recurrence.
#[path = "pbc_response_fd_tests.rs"]
mod fd_convergence_tests;
#[path = "pbc_stress_physical_tests.rs"]
mod physical_stress_tests;

use crate::xtb::gxtb;
use crate::xtb::gxtb::ResponseLevel;
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions, StateReuse};
use mctc::io::{read_structure, CoordinateUnit, Structure};

fn tio2() -> Structure {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/TiO2_rutile.poscar");
    read_structure(&path, None, CoordinateUnit::Angstrom).expect("periodic TiO2 fixture")
}

fn certify_state(gpu: &GxtbCalculation, cpu: &GxtbCalculation, options: &ScfOptions) {
    let state = gpu.state().unwrap().expect("periodic public state");
    let before = gpu.gpu_telemetry().unwrap();
    assert!(std::ptr::eq(state, gpu.state().unwrap().unwrap()));
    assert_eq!(gpu.gpu_telemetry().unwrap().delta_since(before).readback_bytes, 0);
    let ledger = cpu.fixed_density_full_ledger_from_density(state.density[0].view(), options)
        .expect("independent periodic f64 Fock from accepted GPU density");
    let fock = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
    let overlap = gpu.overlap().unwrap();
    let coefficients = &state.coeff[0];
    let n = coefficients.ncols();
    let sc = overlap.dot(coefficients);
    let residual = fock.dot(coefficients) - &sc * &state.emo[0];
    let metric = coefficients.t().dot(&sc) - ndarray::Array2::<f64>::eye(n);
    let occupied = state.nel[0].round() as usize;
    let co = coefficients.slice(ndarray::s![.., ..occupied]);
    let projector = 2.0 * co.dot(&co.t()) - &state.density[0];
    let max_abs = |a: &ndarray::Array2<f64>| a.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let r = max_abs(&residual);
    let m = max_abs(&metric);
    let p = max_abs(&projector);
    let electrons = state.density[0].iter().zip(overlap.t().iter())
        .map(|(&p, &s)| p * s).sum::<f64>();
    let charge = (electrons - state.nel.iter().sum::<f64>()).abs();
    eprintln!("PBC_CANONICAL n={n} residual={r:e} metric={m:e} projector={p:e} electrons={charge:e}");
    assert!(residual.iter().chain(metric.iter()).chain(projector.iter())
        .chain(state.emo[0].iter()).all(|value| value.is_finite()));
    assert!(r <= 2.0e-5 && m <= 2.0e-6 && p <= 2.0e-6 && charge <= 5.0e-5);
    assert!(state.emo[0].windows(2).into_iter().all(|pair| pair[0] <= pair[1]));
}

fn resident_method() -> Gxtb {
    Gxtb::default()
        .with_response_level(ResponseLevel::Energy)
        .with_execution(gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired,
        })
}

#[test]
#[ignore = "release acceptance: full periodic force/stress and device-residency audit"]
fn periodic_resident_gradient_and_stress_match_cpu() {
    let mut structure = tio2();
    structure.positions[2].x += 0.037;
    structure.positions[4].y -= 0.021;
    let options = ScfOptions::default();
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let reference = cpu.gradient(&options).expect("CPU periodic analytical response");
    assert!(reference.energy.convergence.converged);
    assert!(reference.gradient.iter().any(|g| g.abs() > 1.0e-4), "non-vacuous force oracle");
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure).expect("resident periodic response preparation");
    let actual = gpu.gradient(&options).expect("resident periodic response");
    assert!(actual.energy.convergence.converged);
    let max_error = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        assert_eq!(a.dim(), b.dim());
        assert!(a.iter().chain(b.iter()).all(|x| x.is_finite()));
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    };
    let dg = max_error(&actual.gradient, &reference.gradient);
    let ds = max_error(actual.stress.as_ref().expect("GPU stress"), reference.stress.as_ref().expect("CPU stress"));
    eprintln!("PBC_RESIDENT_RESPONSE gradient_error={dg:e} stress_error={ds:e}");
    assert!(dg < 3.0e-5 && ds < 1.0e-4, "periodic response mismatch: gradient={dg:e} stress={ds:e}");
    gpu.reset_state();
    let before = gpu.gpu_telemetry().unwrap();
    let repeated = gpu.gradient(&options).expect("reset resident response");
    let io = gpu.gpu_telemetry().unwrap().delta_since(before);
    assert_eq!(actual.gradient, repeated.gradient);
    assert_eq!(actual.stress, repeated.stress);
    assert_eq!(io.device_requests, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert!(io.readback_bytes < (gpu.basis().nao().pow(2) * size_of::<f32>()) as u64,
        "response must not download square electronic matrices: {io:?}");
    let memory = gpu.gpu_response_storage_bytes().expect("prepared response footprint");
    let restarted = gpu.gradient(&options).expect("same-device gradient restart");
    assert!(max_error(&restarted.gradient, &reference.gradient) < 3.0e-5);
    assert!(max_error(restarted.stress.as_ref().unwrap(), reference.stress.as_ref().unwrap()) < 1.0e-4);
    assert_eq!(gpu.gpu_response_storage_bytes(), Some(memory));
    let before = gpu.gpu_telemetry().unwrap();
    certify_state(&gpu, &cpu, &options);
    assert!(gpu.gpu_telemetry().unwrap().delta_since(before).readback_bytes
        >= (2 * gpu.basis().nao().pow(2) * size_of::<f32>()) as u64,
        "explicit state observation must materialize its requested AO matrices");
    let after_observation = gpu.gradient(&options).expect("gradient after explicit state observation");
    assert!(max_error(&after_observation.gradient, &reference.gradient) < 3.0e-5);
    eprintln!("PBC_RESPONSE_REPLAY response_bytes={memory} reset_io={io:?}");
}

#[test]
#[ignore = "release acceptance: full periodic geometry and public-state audit"]
fn periodic_resident_tio2_matches_cpu_and_reuses_device_state() {
    let structure = tio2();
    let options = ScfOptions::default();
    let mut cpu = Gxtb::default().with_response_level(ResponseLevel::Energy)
        .prepare(structure.clone()).expect("CPU periodic preparation");
    let expected = cpu.energy(&options).expect("CPU periodic SCF");
    assert!(expected.convergence.converged);
    crate::disp::d4::reset_d4_nonsc_call_counts_for_tests();
    let mut gpu = resident_method().prepare(structure).expect("resident periodic preparation");
    let first = gpu.energy(&options).expect("resident periodic SCF");
    assert!(first.convergence.converged);
    assert!((first.total - expected.total).abs() < 2.0e-5,
        "periodic CPU/GPU energy: {} / {}", expected.total, first.total);
    let static_calls = crate::disp::d4::d4_nonsc_atomwise_energy_call_count_for_tests();
    assert_eq!(static_calls, 1, "periodic ATM must be prepared once");
    gpu.reset_state();
    let before = gpu.gpu_telemetry().expect("native GPU telemetry");
    let repeated = gpu.energy(&options).expect("resident periodic reset");
    let io = gpu.gpu_telemetry().unwrap().delta_since(before);
    assert_eq!(repeated.total, first.total);
    assert_eq!(repeated.convergence.iterations, first.convergence.iterations);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.device_requests, 0);
    assert!(io.dispatches > 0);
    let square_bytes = (gpu.basis().nao().pow(2) * size_of::<f32>()) as u64;
    assert!(io.readback_bytes < square_bytes);
    let restarted = gpu.energy(&options).expect("resident periodic device restart");
    assert!(restarted.convergence.converged);
    assert!((restarted.total - expected.total).abs() < 2.0e-5);
    assert_eq!(crate::disp::d4::d4_nonsc_atomwise_energy_call_count_for_tests(), static_calls,
        "reset/restart must reuse geometry-static periodic ATM");
    certify_state(&gpu, &cpu, &options);
    let state = gpu.state().unwrap().expect("materialized periodic state");
    assert!(state.density[0].iter().chain(state.coeff[0].iter()).all(|v| v.is_finite()));
    assert!(state.qat[0].sum().abs() < 2.0e-5);
    eprintln!("PBC_RESIDENT_TIO2 cpu_cycles={} gpu_cycles={} restart_cycles={} error={:e}",
        expected.convergence.iterations, first.convergence.iterations,
        restarted.convergence.iterations, (first.total - expected.total).abs());
}

#[test]
#[ignore = "release acceptance: explicit lattice/image and public-state lifecycle"]
fn periodic_resident_tio2_geometry_lattice_and_translation_invalidation() {
    let original = tio2();
    let options = ScfOptions::default();
    let mut gpu = resident_method().prepare(original.clone()).unwrap();
    let initial = gpu.energy(&options).unwrap();
    assert!(initial.convergence.converged);
    let mut displaced = original.clone();
    displaced.positions[2].x += 0.002;
    let mut strained = displaced.clone();
    let mut cell = strained.lattice.as_ref().unwrap().vectors;
    cell[(0, 0)] *= 1.002;
    cell[(0, 1)] += 0.01;
    strained.lattice = Some(mctc::io::Lattice::new(cell));
    let mut translated = strained.clone();
    translated.positions[2].coords += cell.column(1);
    let mut previous = initial.total;
    for (label, geometry) in [("displaced", displaced), ("strained", strained), ("translated", translated)] {
        let mut cpu = Gxtb::default().with_response_level(ResponseLevel::Energy)
            .prepare(geometry.clone()).unwrap();
        let reference = cpu.energy(&options).unwrap();
        crate::disp::d4::reset_d4_nonsc_call_counts_for_tests();
        gpu.replace_structure(geometry, StateReuse::Preserve).expect("periodic geometry replacement");
        let actual = gpu.energy(&options).expect("resident updated periodic SCF");
        let error = (actual.total - reference.total).abs();
        eprintln!("PBC_LIFECYCLE {label} error={error:e} cpu={} gpu={}",
            reference.convergence.iterations, actual.convergence.iterations);
        assert!(reference.convergence.converged && actual.convergence.converged && error < 2.0e-5);
        assert_eq!(crate::disp::d4::d4_nonsc_atomwise_energy_call_count_for_tests(), 1,
            "new periodic geometry needs exactly one new ATM image sum");
        if label == "translated" { assert!((actual.total - previous).abs() < 2.0e-5); }
        previous = actual.total;
        certify_state(&gpu, &cpu, &options);
        let first = gpu.energy(&options).expect("updated periodic device restart");
        assert!(first.convergence.converged && (first.total - reference.total).abs() < 2.0e-5);
    }
    let response = gpu.gradient(&options).expect("periodic resident force response after energy preparation");
    assert!(response.gradient.iter().all(|v| v.is_finite()));
    assert!(response.stress.as_ref().unwrap().iter().all(|v| v.is_finite()));
    assert!(gpu.energy(&options).unwrap().convergence.converged,
        "response must leave the energy session usable");
}

fn distorted_tio2() -> Structure {
    let mut structure = tio2();
    structure.positions[2].x += 0.037;
    structure.positions[4].y -= 0.021;
    structure
}

fn response_geometry_change(lattice_change: bool) {
    let original = distorted_tio2();
    let options = ScfOptions::default();
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(original.clone()).unwrap();
    let first = gpu.gradient(&options).unwrap();
    assert!(first.energy.convergence.converged);
    let mut changed = original;
    if lattice_change {
        let mut cell = changed.lattice.as_ref().unwrap().vectors;
        cell[(0,0)] *= 1.003;
        cell[(0,1)] += 0.013;
        changed.lattice = Some(mctc::io::Lattice::new(cell));
    } else {
        changed.positions[0].z += 0.014;
        changed.positions[4].coords += changed.lattice.as_ref().unwrap().vectors.column(1);
    }
    let mut cpu = Gxtb::default().prepare(changed.clone()).unwrap();
    let expected_default = cpu.gradient(&options).unwrap();
    let mut reference_options = options.clone();
    reference_options.energy_threshold = 1.0e-10;
    reference_options.density_threshold = 1.0e-8;
    cpu.reset_state();
    let expected = cpu.gradient(&reference_options).unwrap();
    gpu.replace_structure(changed, StateReuse::Preserve).unwrap();
    assert_eq!(gpu.gpu_response_storage_bytes(), None, "old response graph must be invalidated");
    let actual = gpu.gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged && expected.energy.convergence.converged);
    let error = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        assert!(a.iter().chain(b).all(|v| v.is_finite()));
        a.iter().zip(b).map(|(a,b)| (a-b).abs()).fold(0.0, f64::max)
    };
    let dg = error(&actual.gradient, &expected.gradient);
    let ds = error(actual.stress.as_ref().unwrap(), expected.stress.as_ref().unwrap());
    let oracle_shift = error(&expected.gradient, &expected_default.gradient);
    eprintln!("PBC_RESPONSE_GEOMETRY lattice={lattice_change} gradient_error={dg:e} stress_error={ds:e} cpu_oracle_shift={oracle_shift:e} cpu_cycles={} gpu_cycles={}", expected.energy.convergence.iterations, actual.energy.convergence.iterations);
    certify_state(&gpu, &cpu, &reference_options);
    eprintln!("PBC_RESPONSE_DETAIL actual={:?} expected={:?}", actual.gradient, expected.gradient);
    assert!(dg < 3.0e-5 && ds < 1.0e-4);
    assert!(error(&first.gradient, &expected.gradient) > 1.0e-5, "geometry change is non-vacuous");
}

#[test]
#[ignore = "release acceptance: response geometry and periodic-image invalidation"]
fn periodic_resident_response_geometry_and_image_invalidation() { response_geometry_change(false); }

#[test]
#[ignore = "release acceptance: response lattice and skew-cell invalidation"]
fn periodic_resident_response_lattice_invalidation() { response_geometry_change(true); }

#[test]
#[ignore = "release acceptance: independent converged CPU energy finite difference"]
fn periodic_resident_response_matches_energy_finite_difference() {
    let structure = distorted_tio2();
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure.clone()).unwrap();
    let actual = gpu.gradient(&ScfOptions::default()).unwrap();
    assert!(actual.energy.convergence.converged);
    let mut tight = ScfOptions::default();
    tight.energy_threshold = 1.0e-10;
    tight.density_threshold = 1.0e-8;
    let h = 2.0e-4;
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let cpu_analytic = cpu.gradient(&tight).unwrap();
    assert!(cpu_analytic.energy.convergence.converged);
    let mut maximum_cpu_error = 0.0_f64;
    let mut maximum_gpu_cpu_error = 0.0_f64;
    let mut maximum_error = 0.0_f64;
    let mut maximum_component = (0, 0);
    let mut maximum_numerical = 0.0_f64;
    for atom in 0..structure.natoms {
        for axis in 0..3 {
            let mut energies = [0.0; 2];
            for (slot, displacement) in [-h, h].into_iter().enumerate() {
                let mut moved = structure.clone();
                moved.positions[atom][axis] += displacement;
                let mut cpu = Gxtb::default().with_response_level(ResponseLevel::Energy).prepare(moved).unwrap();
                let energy = cpu.energy(&tight).unwrap();
                assert!(energy.convergence.converged && energy.total.is_finite());
                energies[slot] = energy.total;
            }
            let numerical = (energies[1]-energies[0])/(2.0*h);
            let analytic = actual.gradient[[atom,axis]];
            assert!(analytic.is_finite() && numerical.is_finite());
            let error = (analytic-numerical).abs();
            maximum_numerical = maximum_numerical.max(numerical.abs());
            if error > maximum_error { maximum_error = error; maximum_component = (atom, axis); }
            let cpu_value = cpu_analytic.gradient[[atom,axis]];
            let cpu_error = (cpu_value-numerical).abs();
            let gpu_cpu_error = (analytic-cpu_value).abs();
            maximum_cpu_error = maximum_cpu_error.max(cpu_error);
            maximum_gpu_cpu_error = maximum_gpu_cpu_error.max(gpu_cpu_error);
            eprintln!("PBC_RESPONSE_FD_COMPONENT atom={atom} axis={axis} gpu={analytic:e} cpu={cpu_value:e} numerical={numerical:e} gpu_fd={error:e} cpu_fd={cpu_error:e} gpu_cpu={gpu_cpu_error:e}");
        }
    }
    eprintln!("PBC_RESPONSE_FINITE_DIFFERENCE components={} h={h:e} maximum_error={maximum_error:e} maximum_component={maximum_component:?} cpu_fd_error={maximum_cpu_error:e} gpu_cpu_error={maximum_gpu_cpu_error:e}", 3*structure.natoms);
    assert!(maximum_numerical>1.0e-4);
    assert!(maximum_error<3.0e-5, "full Cartesian finite-difference acceptance failed: {maximum_error:e}");
}

#[test]
#[ignore = "explicit serialized CPU/GPU benchmark; select CTB_RESPONSE_BENCH_BACKEND"]
fn periodic_resident_response_benchmark() {
    use std::time::Instant;
    let backend = std::env::var("CTB_RESPONSE_BENCH_BACKEND").expect("explicit benchmark backend");
    assert!(matches!(backend.as_str(), "cpu" | "cpu-tight" | "gpu"));
    let system = std::env::var("CTB_RESPONSE_BENCH_SYSTEM").unwrap_or_else(|_| "primitive".into());
    let structure = match system.as_str() {
        "primitive" => distorted_tio2(),
        "1x1x2" | "4x4x2" => {
            let fixture = if system == "1x1x2" { "TiO2_1x1x2.poscar" } else { "TiO2_4x4x2.poscar" };
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench_data/pbc_supercells").join(fixture);
            let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            structure.positions[2].x += 0.037;
            structure.positions[4].y -= 0.021;
            structure
        }
        _ => panic!("unsupported response benchmark fixture: {system}"),
    };
    let samples: usize = std::env::var("CTB_RESPONSE_BENCH_SAMPLES")
        .map(|value| value.parse().expect("benchmark samples must be an integer"))
        .unwrap_or(5);
    assert!((1..=20).contains(&samples));
    let mut options = ScfOptions::default();
    if backend == "cpu-tight" {
        options.energy_threshold = 1.0e-8;
        options.density_threshold = 1.0e-6;
    }
    let method = if backend == "gpu" {
        resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
    } else { Gxtb::default() };
    let start = Instant::now();
    let mut calculation = method.prepare(structure).unwrap();
    let prepare_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let first = calculation.gradient(&options).unwrap();
    let first_gradient_seconds = start.elapsed().as_secs_f64();
    assert!(first.energy.convergence.converged);
    assert!(first.gradient.iter().any(|v| v.abs()>1.0e-4));
    let retained_response_bytes = calculation.gpu_response_storage_bytes();
    if backend == "gpu" && system == "4x4x2" {
        assert_eq!((calculation.structure().natoms, calculation.basis().nao()), (192, 1088));
        assert!(retained_response_bytes.expect("resident response storage") <= 256 * 1024 * 1024,
            "1088-AO retained response exceeds the compact-graph memory budget");
    }
    let mut warm_seconds = Vec::new();
    let mut warm_readback_bytes = Vec::new();
    let mut warm_dispatches = Vec::new();
    let mut warm_upload_bytes = Vec::new();
    let mut warm_submissions = Vec::new();
    let mut warm_hard_waits = Vec::new();
    for _ in 0..samples {
        calculation.reset_state();
        let before = calculation.gpu_telemetry();
        let start = Instant::now();
        let repeated = calculation.gradient(&options).unwrap();
        warm_seconds.push(start.elapsed().as_secs_f64());
        assert_eq!(first.gradient, repeated.gradient);
        assert_eq!(first.stress, repeated.stress);
        assert_eq!(first.energy.convergence.iterations, repeated.energy.convergence.iterations);
        assert_eq!(retained_response_bytes, calculation.gpu_response_storage_bytes(),
            "replay grew the retained response graph");
        if let Some(before) = before {
            let io = calculation.gpu_telemetry().unwrap().delta_since(before);
            assert_eq!(io.buffer_allocations,0); assert_eq!(io.pipeline_compilations,0);
            warm_readback_bytes.push(io.readback_bytes);
            warm_dispatches.push(io.dispatches);
            warm_upload_bytes.push(io.upload_bytes);
            warm_submissions.push(io.submissions);
            warm_hard_waits.push(io.hard_waits);
        }
    }
    println!("RESPONSE_BENCH {}", serde_json::json!({
        "backend":backend, "system":system,
        "natoms":calculation.structure().natoms, "nao":calculation.basis().nao(),
        "prepare_s":prepare_seconds, "first_gradient_s":first_gradient_seconds,
        "cold_total_s":prepare_seconds+first_gradient_seconds, "warm_gradient_s":warm_seconds,
        "scf_iterations":first.energy.convergence.iterations, "energy":first.energy.total,
        "response_storage_bytes":calculation.gpu_response_storage_bytes(),
        "gpu_buffer_bytes_cumulative":calculation.gpu_telemetry().map(|t| t.buffer_bytes),
        "warm_readback_bytes":warm_readback_bytes, "warm_dispatches":warm_dispatches,
        "warm_upload_bytes":warm_upload_bytes, "warm_submissions":warm_submissions,
        "warm_hard_waits":warm_hard_waits,
        "gradient":first.gradient.iter().copied().collect::<Vec<_>>(),
        "stress":first.stress.as_ref().map(|stress| stress.iter().copied().collect::<Vec<_>>()),
    }));
}

#[test]
#[ignore = "focused 68-AO response state-sensitivity diagnostic"]
fn periodic_resident_response_68_state_sensitivity() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench_data/pbc_supercells/TiO2_1x1x2.poscar");
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    structure.positions[2].x += 0.037;
    structure.positions[4].y -= 0.021;
    let default = ScfOptions::default();
    let mut tight = default.clone();
    tight.energy_threshold = 1.0e-8;
    tight.density_threshold = 1.0e-6;

    let mut cpu_default = Gxtb::default().prepare(structure.clone()).unwrap();
    let default_response = cpu_default.gradient(&default).unwrap();
    let default_density = cpu_default.state().unwrap().unwrap().density[0].clone();
    let mut cpu_tight = Gxtb::default().prepare(structure.clone()).unwrap();
    let tight_response = cpu_tight.gradient(&tight).unwrap();
    let tight_density = cpu_tight.state().unwrap().unwrap().density[0].clone();
    let mut gpu = resident_method().with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure).unwrap();
    let gpu_response = gpu.gradient(&default).unwrap();
    let gpu_density = gpu.state().unwrap().unwrap().density[0].clone();

    let max_matrix = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        a.iter().zip(b).map(|(x,y)| (x-y).abs()).fold(0.0_f64, f64::max)
    };
    let max_gradient = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        a.iter().zip(b).map(|(x,y)| (x-y).abs()).fold(0.0_f64, f64::max)
    };
    eprintln!(
        "PBC_RESPONSE_68_STATE density_gpu_default={:e} density_gpu_tight={:e} density_default_tight={:e} gradient_gpu_default={:e} gradient_gpu_tight={:e} gradient_default_tight={:e} cpu_default_cycles={} cpu_tight_cycles={} gpu_cycles={}",
        max_matrix(&gpu_density, &default_density),
        max_matrix(&gpu_density, &tight_density),
        max_matrix(&default_density, &tight_density),
        max_gradient(&gpu_response.gradient, &default_response.gradient),
        max_gradient(&gpu_response.gradient, &tight_response.gradient),
        max_gradient(&default_response.gradient, &tight_response.gradient),
        default_response.energy.convergence.iterations,
        tight_response.energy.convergence.iterations,
        gpu_response.energy.convergence.iterations,
    );
}

#[test]
#[ignore = "release acceptance: replicated PBC and upper-bound canonical certification"]
fn periodic_resident_replicated_tio2_certifies_stiff_response_and_upper_extent() {
    let options = ScfOptions::default();
    for (fixture, n) in [("TiO2_1x1x2.poscar", 68), ("TiO2_4x4x2.poscar", 1088)] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench_data/pbc_supercells").join(fixture);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let mut cpu = Gxtb::default().with_response_level(ResponseLevel::Energy)
            .prepare(structure.clone()).unwrap();
        let expected = cpu.energy(&options).unwrap();
        let mut gpu = resident_method().prepare(structure).unwrap();
        assert_eq!(gpu.basis().nao(), n);
        let first = gpu.energy(&options).expect("replicated resident SCF certificate");
        let tolerance = if n <= 528 {2e-5} else {5e-5};
        assert!(first.convergence.converged && expected.convergence.converged);
        assert!((first.total-expected.total).abs() < tolerance);
        certify_state(&gpu, &cpu, &options);
        gpu.reset_state();
        let before = gpu.gpu_telemetry().unwrap();
        let repeated = gpu.energy(&options).unwrap();
        let io = gpu.gpu_telemetry().unwrap().delta_since(before);
        assert_eq!(first.total, repeated.total);
        assert_eq!(first.convergence.iterations, repeated.convergence.iterations);
        assert_eq!(io.device_requests, 0);
        assert_eq!(io.pipeline_compilations, 0);
        assert_eq!(io.buffer_allocations, 0);
        assert!(io.dispatches > 0 && io.readback_bytes < (n*n*4) as u64);
        let restart = gpu.energy(&options).unwrap();
        assert!(restart.convergence.converged && (restart.total-expected.total).abs() < tolerance);
        certify_state(&gpu, &cpu, &options);
        eprintln!("PBC_REPLICATED n={n} cpu={} gpu={} restart={} energy_error={:e}",
            expected.convergence.iterations, first.convergence.iterations,
            restart.convergence.iterations, (first.total-expected.total).abs());
        if n == 1088 {
            // The first displaced fast-tier solve exhausts its 12 sweeps on
            // this fixture. A device-only restart has no host density payload.
            let original = gpu.structure().clone();
            for displacement in [0.002, 0.004, 0.006] {
                let mut moved = original.clone();
                moved.positions[0].x += displacement;
                let mut reference = Gxtb::default().with_response_level(ResponseLevel::Energy)
                    .prepare(moved.clone()).unwrap();
                let reference_energy = reference.energy(&options).unwrap();
                gpu.replace_structure(moved, StateReuse::Preserve).unwrap();
                let actual = gpu.energy(&options).expect("upper-extent periodic device retry");
                assert!(actual.convergence.converged && reference_energy.convergence.converged);
                let error = (actual.total-reference_energy.total).abs();
                assert!(error < tolerance, "upper-extent geometry energy error {error:e}");
                let before = gpu.gpu_telemetry().unwrap();
                let continued = gpu.energy(&options).expect("retain accepted robust solver tier");
                let io = gpu.gpu_telemetry().unwrap().delta_since(before);
                assert!(continued.convergence.converged && (continued.total-reference_energy.total).abs() < tolerance);
                assert_eq!(io.buffer_allocations, 0, "same-geometry restart rebuilt the accepted solver");
                certify_state(&gpu, &reference, &options);
                eprintln!("PBC_REPLICATED_GEOMETRY n={n} displacement={displacement} error={error:e}");
            }
        }
    }
}
