use super::*;
use crate::xtb::wgxtb::execution_audit;
use crate::xtb::Gxtb;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

#[test]
fn wgxtb_periodic_webgpu_stress_preserves_reflection_symmetry() {
    use crate::xtb::wgxtb::WgxtbModel;
    use mctc::io::{Lattice, PeriodicBoundary};

    let structure = Structure::new(
        vec![Element::H; 2],
        vec![Point3::new(2.0, 2.0, 2.0), Point3::new(3.6, 2.0, 2.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(nalgebra::Matrix3::from_diagonal_element(16.0)),
        PeriodicBoundary::Bulk,
    );
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-11,
        max_iter: 200,
        ..Default::default()
    };
    let mut calculation = WgxtbModel::new()
        .with_gamma_exchange_truncation(2.0, 4.0)
        .unwrap()
        .with_physical_cc_metric()
        .with_webgpu(true)
        .prepare(structure)
        .unwrap();
    let result = calculation.gradient(&options).unwrap();
    assert!(result.energy.convergence.converged);
    let sigma = result.deformation_derivative.unwrap();
    let stress = result.stress.unwrap();
    assert!(sigma[[0, 0]].abs() > 1e-4);
    assert!((&sigma - &(stress * 16.0_f64.powi(3))).iter().all(|v| v.abs() < 1e-14));
    for i in 0..3 {
        assert!(result.gradient.column(i).sum().abs() < 1e-10);
        for j in 0..i {
            assert_eq!(sigma[[i, j]], sigma[[j, i]]);
            assert!(sigma[[i, j]].abs() < 1e-9);
        }
    }
}

#[test]
fn wgxtb_gpu_residency_audit() {
    let molecule = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::origin(),
            Point3::new(0.0, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-11,
        max_iter: 200,
        ..Default::default()
    };
    let mut native = Gxtb::default().prepare(molecule).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    let anchor = native.state().unwrap().unwrap();
    let cpu_space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let gpu_space = cpu_space
        .clone()
        .with_webgpu()
        .expect("hardware WebGPU required");
    let cpu =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &cpu_space).unwrap();
    let gpu =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &gpu_space).unwrap();
    let initial = vec![0.0; cpu.dimension()];
    execution_audit::reset();
    let (_, reference, _) = cpu.minimize(&initial, None, 1e-5, 80).unwrap();
    let baseline = execution_audit::snapshot();
    assert!(
        baseline.iter().all(|&n| n > 0),
        "CPU oracle counters: {baseline:?}"
    );
    execution_audit::reset();
    let device = gpu_space.physical.gpu.as_ref().unwrap();
    let before = device.execution_telemetry();
    let (_, actual, _, report) = gpu.minimize_resident_webgpu(&initial, 1e-5, 80).unwrap();
    assert_eq!(
        execution_audit::snapshot(),
        [0; 3],
        "CPU XC, CCSD and triples must remain unused"
    );
    let measured = device.execution_telemetry().delta_since(before);
    let n = gpu.physical.dimension();
    let n0 = gpu.native_coeff.nrows();
    let nq = gpu.frame.ncols() - n0;
    let spectra_len = n0 + gpu.nocc + nq;
    let terminal_bytes = 16 * gpu.dimension()
        + 32
        + 8 * n * n
        + 8 * n0 * n0
        + 4
        + 48 * gpu.n_frags.max(1)
        + 8 * spectra_len
        + 128 * report.coupled_cluster_fragments;
    assert_eq!(
        measured.readback_calls as usize,
        report.status_checkpoints + 1
    );
    assert_eq!(
        measured.readback_bytes as usize,
        report.control_readback_bytes + terminal_bytes
    );
    assert_eq!(measured.submissions as usize, report.status_checkpoints + 1);
    assert!((actual.energy_hartree - reference.energy_hartree).abs() < 1e-7);
    eprintln!("RESIDENCY CPU oracle calls={baseline:?}, GPU CPU-calls={:?}, readbacks={}, payload={} bytes, control={} bytes, submissions={}",
        execution_audit::snapshot(),measured.readback_calls,measured.readback_bytes,report.control_readback_bytes,measured.submissions);
    // The normal public entry point must select the same resident implementation.
    let routed =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &gpu_space).unwrap();
    execution_audit::reset();
    let (_, routed_result, _) = routed.minimize(&initial, None, 1e-5, 80).unwrap();
    assert_eq!(execution_audit::snapshot(), [0; 3]);
    assert!((actual.energy_hartree - routed_result.energy_hartree).abs() < 1e-12);
    let (_, repeated, _, _) = gpu.minimize_resident_webgpu(&initial, 1e-5, 80).unwrap();
    assert!((actual.energy_hartree - repeated.energy_hartree).abs() < 1e-12);
    // Explicit CC output is a terminal readback, with no CPU CC solver execution.
    let (cpu_cc, _, cpu_dm) = cpu.evaluate_ccsd_t_at(&initial).unwrap();
    execution_audit::reset();
    let (gpu_cc, _, gpu_dm) = gpu.evaluate_ccsd_t_at(&initial).unwrap();
    assert_eq!(execution_audit::snapshot(), [0; 3]);
    assert_eq!(cpu_cc.cycles, gpu_cc.cycles);
    assert_eq!(cpu_cc.converged, gpu_cc.converged);
    assert!((cpu_cc.e_corr - gpu_cc.e_corr).abs() < 2e-6);
    assert!((cpu_cc.e_t.unwrap() - gpu_cc.e_t.unwrap()).abs() < 2e-6);
    for (a, b) in cpu_dm.iter().zip(&gpu_dm) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
#[ignore = "explicit caffeine CPU vs GPU displaced convergence audit"]
fn wgxtb_caffeine_cpu_vs_gpu_displaced_convergence() {
    let bohr = 1.0 / 0.52917721092;
    let elements = [
        Element::Carbon, Element::Carbon, Element::Carbon, Element::Carbon,
        Element::Carbon, Element::Carbon, Element::Carbon, Element::Carbon,
        Element::H, Element::H, Element::H, Element::H, Element::H,
        Element::H, Element::H, Element::H, Element::H, Element::H,
        Element::Nitrogen, Element::Nitrogen, Element::Nitrogen, Element::Nitrogen,
        Element::Oxygen, Element::Oxygen,
    ];
    let coords_ang = [
        [8.985000, 8.938450, 8.661750],
        [8.516800, 7.652850, 8.662150],
        [8.157800, 10.101250, 8.661950],
        [6.221000, 8.429750, 8.662150],
        [10.630300, 7.479450, 8.662850],
        [6.699500, 5.983250, 8.663350],
        [11.319700, 9.885350, 8.662850],
        [5.830200, 10.867350, 8.663250],
        [11.643400, 7.100550, 8.663350],
        [7.082000, 5.481950, 7.768850],
        [5.608500, 5.919650, 8.663650],
        [7.082400, 5.482950, 9.558250],
        [12.326300, 9.459350, 8.662750],
        [11.173900, 10.488450, 7.763350],
        [11.173700, 10.487550, 9.562950],
        [6.318400, 11.844350, 8.662250],
        [5.194900, 10.781950, 9.550650],
        [5.192500, 10.781350, 7.777650],
        [7.158500, 7.366750, 8.662550],
        [10.345300, 8.820450, 8.662250],
        [6.779400, 9.758950, 8.662450],
        [9.539000, 6.742050, 8.662750],
        [8.597100, 11.248050, 8.663150],
        [5.000000, 8.235650, 8.662250],
    ];
    let molecule = Structure::new(
        elements.to_vec(),
        coords_ang.iter().map(|c| Point3::new(c[0] * bohr, c[1] * bohr, c[2] * bohr)).collect(),
    )
    .unwrap();
    let options = ScfOptions::default();
    let mut native = Gxtb::default().prepare(molecule).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    let anchor = native.state().unwrap().unwrap();
    let cpu_space = Wb97mVExternalSpace::from_native(&native, &[1.0], 1).unwrap();
    let gpu_space = cpu_space.clone().with_webgpu().expect("hardware WebGPU required");
    let cpu = MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &cpu_space).unwrap();
    let gpu = MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &gpu_space).unwrap();
    let mut geometry = crate::xtb::wgxtb::gaussian_integrals::canonicalize_periodic_with_margin(
        &gpu.physical.structure,
    )
    .unwrap();
    geometry.positions[0][1] -= 2e-3;
    let e_cpu = cpu.relaxed_increment_at(geometry.clone()).unwrap();
    let e_gpu = gpu.relaxed_increment_at(geometry).unwrap();
    assert!((e_cpu - e_gpu).abs() < 5e-7, "e_cpu={e_cpu} e_gpu={e_gpu}");
}
