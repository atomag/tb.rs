//! Corrected physical periodic operators must never mix backend generations.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use tb::xtb::gxtb::scf::{ExecutionPolicy, IterationPolicy, OneElectronPolicy};
use tb::xtb::Gxtb;

#[test]
fn public_bulk_gpu_validation() {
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
            .with_gamma_exchange_truncation(2.0, 3.0).unwrap()
            .with_execution(execution)
            .prepare(structure.clone())
        {
            Ok(_) => panic!("an incomplete periodic GPU operator was accepted"),
            Err(e) => e,
        };
        assert!(
            error
                .to_string()
                .contains("paired required resident preparation/SCF"),
            "{error}"
        );
    }
    // Both documented geometry-resolved CPU policies still prepare the same
    // physical bulk system. This does not run SCF or claim sampling convergence.
    let missing=Gxtb::default().prepare(structure.clone()).err().expect("implicit Gamma radii must be rejected");
    assert!(missing.to_string().contains("requires fixed exchange radii"));
    assert!(Gxtb::default().with_execution(ExecutionPolicy::resident_webgpu_required())
        .prepare(structure.clone()).is_err());
    assert!(Gxtb::default().with_gamma_exchange_truncation(2.0, 3.0).unwrap()
        .prepare(structure.clone()).is_ok());
    #[cfg(feature="webgpu")]
    assert!(Gxtb::default().with_gamma_exchange_truncation(2.0, 3.0).unwrap()
        .with_execution(ExecutionPolicy::resident_webgpu_required())
        .prepare(structure.clone()).is_ok());
    assert!(Gxtb::default().with_gamma_exchange_truncation(2.0, 3.0).unwrap()
        .with_execution(ExecutionPolicy::measured_crossover())
        .prepare(structure)
        .is_ok());
}
