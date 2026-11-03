use super::*;
use crate::xtb::revgxtb::execution_audit;
use crate::xtb::Gxtb;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

#[test]
fn revgxtb_gpu_residency_audit() {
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
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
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
    let terminal_bytes = 16 * gpu.dimension()
        + 32
        + 8 * n * n
        + 8 * n0 * n0
        + 4
        + 48 * gpu.n_frags.max(1)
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
    assert!((actual.energy_hartree - reference.energy_hartree).abs() < 1e-8);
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
    assert!((cpu_cc.e_corr - gpu_cc.e_corr).abs() < 1e-10);
    assert!((cpu_cc.e_t.unwrap() - gpu_cc.e_t.unwrap()).abs() < 1e-10);
    for (a, b) in cpu_dm.iter().zip(&gpu_dm) {
        assert!((a - b).abs() < 1e-8);
    }
}
