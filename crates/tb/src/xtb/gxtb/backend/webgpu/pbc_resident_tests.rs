//! Periodic resident acceptance: CPU physical oracle and device-owned recurrence.
use crate::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy};
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions, StateReuse};
use crate::xtb::gxtb::ResponseLevel;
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
    Gxtb::default().with_response_level(ResponseLevel::Energy).with_execution(GxtbExecutionPolicy {
        one_electron: ScfGxtbOneElectronPolicy::WebGpuF32Required,
        scf: ScfGxtbScfPolicy::WebGpuF32ResidentScfRequired,
    })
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
    let rejected = gpu.gradient(&options).expect_err("periodic resident force response remains explicit");
    assert!(rejected.to_string().contains("periodic resident nuclear gradients"));
    assert!(gpu.energy(&options).unwrap().convergence.converged,
        "rejected response must leave the energy session usable");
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
