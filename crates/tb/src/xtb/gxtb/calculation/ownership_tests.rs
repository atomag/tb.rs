use super::*;
use crate::xtb::gxtb;
use mctc::io::Element;
use mctc::io::{Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

#[test]
fn concrete_session_matches_direct_scf_for_supported_geometries() {
    for periodicity in [
        PeriodicBoundary::None,
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let mut structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 1.432336, 1.107152),
                Point3::new(0.0, -1.432336, 1.107152),
            ],
        )
        .unwrap();
        if periodicity != PeriodicBoundary::None {
            structure = structure.with_lattice(
                Lattice::new(Matrix3::from_diagonal_element(120.0)),
                periodicity,
            );
        }
        if matches!(periodicity, PeriodicBoundary::Chain | PeriodicBoundary::Slab) {
            let error = match crate::xtb::Gxtb::default().prepare(structure) {
                Ok(_) => panic!("partial periodic ACP must remain unsupported"),
                Err(error) => error,
            };
            assert!(error.to_string().contains("bulk"));
            continue;
        }
        let method = if periodicity == PeriodicBoundary::Bulk {
            crate::xtb::Gxtb::default().with_gamma_exchange_truncation(10.0, 20.0).unwrap()
        } else {
            crate::xtb::Gxtb::default()
        };
        let mut calculation = method.prepare(structure).unwrap();
        let mut direct_state =
            ElectronicState::new(calculation.basis(), calculation.structure()).unwrap();
        let direct = crate::xtb::singlepoint::xtb_singlepoint(
            calculation.structure(),
            &calculation.system,
            &mut direct_state,
            ScfOptions::default(),
        )
        .unwrap();
        let session = calculation.energy(&ScfOptions::default()).unwrap();
        eprintln!("{periodicity:?}: direct converged={} cycles={} energy={:.16e}; session converged={} cycles={} energy={:.16e}",
            direct.converged, direct.iterations, direct.energy,
            session.convergence.converged, session.convergence.iterations, session.total);
        assert!(direct.converged, "each supported positive control must converge");
        assert_eq!(session.convergence.converged, direct.converged);
        assert_eq!(session.convergence.iterations, direct.iterations);
        assert!((session.total - direct.energy).abs() <= 1.0e-12);
        let accepted = calculation.state().unwrap().unwrap();
        assert_eq!(accepted.density.len(), direct_state.density.len());
        for (left, right) in accepted.density.iter().zip(&direct_state.density) {
            assert_eq!(left.dim(), right.dim());
            assert!(left
                .iter()
                .zip(right)
                .all(|(a, b)| (a - b).abs() <= 1.0e-12));
        }
    }
}

#[test]
fn session_retains_and_invalidates_preparation() {
    let molecule = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap();
    let mut calculation = Gxtb::default().prepare(molecule.clone()).unwrap();
    let options = ScfOptions::default();
    let reference = calculation.energy(&options).unwrap();
    assert!(reference.convergence.converged);
    let overlap = calculation.overlap().expect("prepared overlap").as_ptr();
    for _ in 0..3 {
        calculation.reset_state();
        let repeated = calculation.energy(&options).unwrap();
        assert_eq!(repeated.total, reference.total);
        assert_eq!(
            repeated.convergence.iterations,
            reference.convergence.iterations
        );
        assert_eq!(calculation.work.preparations(), 1);
        assert_eq!(
            calculation.work.prepared_overlap().unwrap().as_ptr(),
            overlap
        );
    }
    calculation.reset_state();
    let gradient = calculation.gradient(&options).unwrap();
    assert_eq!(calculation.work.preparations(), 2);
    calculation.reset_state();
    let repeated = calculation.gradient(&options).unwrap();
    assert_eq!(gradient.gradient, repeated.gradient);
    assert_eq!(gradient.stress, repeated.stress);
    assert_eq!(calculation.work.preparations(), 2);
    calculation.energy(&options).unwrap();
    assert_eq!(calculation.work.preparations(), 2);
    calculation
        .replace_structure(molecule, StateReuse::Preserve)
        .unwrap();
    calculation.energy(&options).unwrap();
    assert_eq!(calculation.work.preparations(), 3);
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[test]
fn gpu_h0_keeps_the_integral_owner() {
    let molecule = Structure::new(
        vec![Element::H, Element::H],
        vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
    )
    .unwrap();
    let mut calculation = Gxtb::default()
        .with_execution(gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            ..gxtb::scf::ExecutionPolicy::default()
        })
        .prepare(molecule)
        .unwrap();
    let pointer = calculation.overlap().expect("prepared overlap").as_ptr();
    let first = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(first.convergence.converged);
    assert_eq!(
        calculation.work.prepared_overlap().unwrap().as_ptr(),
        pointer
    );
    calculation.reset_state();
    let repeated = calculation.energy(&ScfOptions::default()).unwrap();
    assert_eq!(first.total, repeated.total);
    assert_eq!(
        first.convergence.iterations,
        repeated.convergence.iterations
    );
    assert_eq!(calculation.work.preparations(), 1);
    assert_eq!(
        calculation.work.prepared_overlap().unwrap().as_ptr(),
        pointer
    );
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[test]
fn gpu_telemetry_tracks_one_session_across_state_and_geometry_changes() {
    let molecule = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap();
    let method = Gxtb::default().with_execution(gxtb::scf::ExecutionPolicy {
        one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
        scf: gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired,
    });
    let mut session = method.clone().prepare(molecule.clone()).unwrap();
    assert!(session.gpu_telemetry().is_none());
    let options = ScfOptions::default();
    let first_energy = session.energy(&options).unwrap();
    assert!(first_energy.convergence.converged);
    let first = session.gpu_telemetry().unwrap();
    assert!(
        first.buffer_allocations > 0 && first.initialization_bytes > 0 && first.readback_bytes > 0
    );
    session.reset_state();
    let repeated = session.energy(&options).unwrap();
    assert_eq!(first_energy.total, repeated.total);
    assert_eq!(
        first_energy.convergence.iterations,
        repeated.convergence.iterations
    );
    let second = session.gpu_telemetry().unwrap();
    let delta = second.delta_since(first);
    assert_eq!(delta.device_requests, 0);
    assert_eq!(delta.pipeline_compilations, 0);
    assert_eq!(delta.buffer_allocations, 0);
    assert!(delta.upload_bytes > 0 && delta.readback_bytes > 0);
    let mut independent = method.prepare(molecule.clone()).unwrap();
    assert!(independent.energy(&options).unwrap().convergence.converged);
    assert_eq!(session.gpu_telemetry(), Some(second));
    let mut moved = molecule;
    moved.positions[0].x += 0.002;
    session
        .replace_structure(moved, StateReuse::Preserve)
        .unwrap();
    assert_eq!(session.gpu_telemetry(), Some(second));
    assert!(session.energy(&options).unwrap().convergence.converged);
    let geometry = session.gpu_telemetry().unwrap().delta_since(second);
    assert_eq!(geometry.device_requests, 0);
    assert_eq!(geometry.pipeline_compilations, 0);
    assert_eq!(geometry.buffer_allocations, 0);
    assert_eq!(geometry.buffer_bytes, 0);

    let accepted = session.structure().clone();
    let before_failure = session.gpu_telemetry().unwrap();
    let mut invalid = accepted.clone();
    invalid.positions[0].x = f64::NAN;
    assert!(session
        .replace_structure(invalid, StateReuse::Preserve)
        .is_err());
    assert_eq!(session.structure(), &accepted);
    assert!(session.energy(&options).unwrap().convergence.converged);
    let recovered = session
        .gpu_telemetry()
        .unwrap()
        .delta_since(before_failure);
    assert_eq!(recovered.buffer_allocations, 0);
    assert_eq!(recovered.buffer_bytes, 0);
}

#[test]
fn audit_snapshot_preserves_the_prepared_geometry_cache() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let mut calculation = crate::xtb::Gxtb::default().prepare(structure).unwrap();
    let owner = calculation.overlap().expect("prepared overlap").as_ptr();
    let snapshot = calculation
        .audit_run(&ScfOptions::default(), Some(false))
        .unwrap();
    let matrices = snapshot.matrices.unwrap();
    assert_ne!(
        matrices.overlap.as_ptr(),
        owner,
        "audit snapshot owns its copy"
    );
    assert_eq!(matrices.overlap, *calculation.overlap().expect("prepared overlap"));
    assert_eq!(calculation.work.prepared_overlap().unwrap().as_ptr(), owner);
    calculation.audit_run(&ScfOptions::default(), None).unwrap();
    assert_eq!(calculation.work.prepared_overlap().unwrap().as_ptr(), owner);
}
