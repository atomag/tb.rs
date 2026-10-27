//! Corrected physical periodic operators must never mix backend generations.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use tb::xtb::gxtb::scf::{ExecutionPolicy, IterationPolicy, OneElectronPolicy};
use tb::xtb::Gxtb;

#[test]
fn public_bulk_gpu_rejects_the_unvalidated_operator_before_device_acquisition() {
    let structure = Structure::new(
        vec![Element::Hydrogen; 2],
        vec![Point3::origin(), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::identity() * 12.0),
        PeriodicBoundary::Bulk,
    );
    for execution in [
        ExecutionPolicy::webgpu_required(),
        ExecutionPolicy::resident_webgpu_required(),
        ExecutionPolicy::emulated_webgpu_required(),
        ExecutionPolicy {
            one_electron: OneElectronPolicy::WebGpuF32WithCpuFallback,
            scf: IterationPolicy::WebGpuF32WithCpuFallback,
        },
        ExecutionPolicy {
            one_electron: OneElectronPolicy::CpuF64,
            scf: IterationPolicy::WebGpuF32GenerationPipelineRequired,
        },
    ] {
        let error = match Gxtb::default()
            .with_execution(execution)
            .prepare(structure.clone())
        {
            Ok(_) => panic!("an incomplete periodic GPU operator was accepted"),
            Err(e) => e,
        };
        assert!(
            error
                .to_string()
                .contains("physical periodic g-xTB currently requires CPU f64"),
            "{error}"
        );
    }
    // Both documented geometry-resolved CPU policies still prepare the same
    // physical bulk system. This does not run SCF or claim sampling convergence.
    assert!(Gxtb::default().prepare(structure.clone()).is_ok());
    assert!(Gxtb::default()
        .with_execution(ExecutionPolicy::measured_crossover())
        .prepare(structure)
        .is_ok());
}
