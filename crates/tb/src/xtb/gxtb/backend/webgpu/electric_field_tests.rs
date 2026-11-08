//! Finite electric-field acceptance against CPU physics and energy derivatives.
use super::*;
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions};
use mctc::io::{read_structure, CoordinateUnit};

#[test]
fn resident_electric_field_geometry_update_and_polarizability_match_cpu() {
    use crate::properties::{
        PolarizabilityMethod, PolarizabilityRequest, PropertyRequest, PropertyResult,
    };
    use crate::xtb::StateReuse;
    let mut structure = water();
    let options = ScfOptions {
        external_electric_field: Some([0.001, -0.002, 0.0005]),
        ..ScfOptions::default()
    };
    let mut gpu = resident(structure.clone());
    assert!(gpu.energy(&options).unwrap().convergence.converged);
    structure.positions[1].x += 0.05;
    for position in &mut structure.positions {
        position.x += 1.0;
        position.y -= 0.5;
        position.z += 0.25;
    }
    gpu.replace_structure(structure.clone(), StateReuse::Preserve)
        .unwrap();
    let actual = gpu.energy(&options).unwrap();
    let mut cpu = Gxtb::default().prepare(structure).unwrap();
    let expected = cpu.energy(&options).unwrap();
    assert!(actual.convergence.converged && expected.convergence.converged);
    assert!((actual.total - expected.total).abs() < 2.0e-5);
    let request = PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
        method: PolarizabilityMethod::FiniteFieldDipole { field_au: 0.001 },
    });
    let PropertyResult::MolecularPolarizability(actual) = gpu
        .property(request.clone(), &ScfOptions::default())
        .unwrap()
    else {
        panic!("molecular tensor expected")
    };
    let PropertyResult::MolecularPolarizability(expected) =
        cpu.property(request, &ScfOptions::default()).unwrap()
    else {
        panic!("molecular tensor expected")
    };
    let max_error = actual
        .tensor_au
        .iter()
        .flatten()
        .zip(expected.tensor_au.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "FIELD_POLARIZABILITY max_error={max_error:e} isotropic={} reference={}",
        actual.isotropic_au, expected.isotropic_au
    );
    assert!(actual.tensor_au.iter().flatten().all(|x| x.is_finite()));
    assert!(actual.isotropic_au > 1.0 && max_error < 0.005);
}

fn water() -> Structure {
    read_structure(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/water.xyz"),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap()
}

fn resident(structure: Structure) -> GxtbCalculation {
    Gxtb::default()
        .with_execution(gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired,
        })
        .prepare(structure)
        .expect("required resident field backend")
}

fn dipole(calculation: &GxtbCalculation) -> [f64; 3] {
    let state = calculation.state().unwrap().unwrap();
    let positions = &calculation.structure().positions;
    std::array::from_fn(|axis| {
        positions
            .iter()
            .enumerate()
            .map(|(a, r)| r[axis] * state.qat[0][a] + state.dpat[0][[axis, a]])
            .sum()
    })
}

#[test]
fn resident_electric_field_scfs_match_cpu_and_zero_reset() {
    let structure = water();
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let mut gpu = resident(structure);
    let fields = [
        Some([0.001, -0.002, 0.0005]),
        Some([-0.001, 0.002, -0.0005]),
        Some([0.0; 3]),
        None,
    ];
    for field in fields {
        let options = ScfOptions {
            external_electric_field: field,
            ..ScfOptions::default()
        };
        let expected = cpu.energy(&options).unwrap();
        let before = gpu.gpu_telemetry().unwrap();
        let actual = gpu.energy(&options).unwrap();
        let telemetry = gpu.gpu_telemetry().unwrap().delta_since(before);
        assert!(actual.convergence.converged && expected.convergence.converged);
        assert!(
            telemetry.dispatches > 0,
            "resident GPU must execute every field probe"
        );
        assert_eq!(telemetry.device_requests, 0, "retain selected device");
        assert!(
            (actual.total - expected.total).abs() < 2.0e-5,
            "field={field:?} CPU={} GPU={}",
            expected.total,
            actual.total
        );
        let expected_dipole = dipole(&cpu);
        let actual_dipole = dipole(&gpu);
        let error = (0..3)
            .map(|axis| (actual_dipole[axis] - expected_dipole[axis]).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "FIELD_SCF field={field:?} energy_error={:e} dipole_error={error:e}",
            (actual.total - expected.total).abs()
        );
        assert!(error < 5.0e-4);
    }
    gpu.reset_state();
    let actual = gpu.energy(&ScfOptions::default()).unwrap();
    let expected = cpu.energy(&ScfOptions::default()).unwrap();
    assert!((actual.total - expected.total).abs() < 2.0e-5);
}

#[test]
fn resident_electric_field_energy_derivative_matches_dipole() {
    let mut gpu = resident(water());
    let zero = ScfOptions {
        external_electric_field: Some([0.0; 3]),
        ..ScfOptions::default()
    };
    assert!(gpu.energy(&zero).unwrap().convergence.converged);
    let moment = dipole(&gpu);
    let h = 0.002;
    for axis in 0..3 {
        let mut energies = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let mut field = [0.0; 3];
            field[axis] = sign * h;
            let result = gpu
                .energy(&ScfOptions {
                    external_electric_field: Some(field),
                    ..ScfOptions::default()
                })
                .unwrap();
            assert!(result.convergence.converged);
            energies[index] = result.total;
        }
        let fd = -(energies[1] - energies[0]) / (2.0 * h);
        eprintln!(
            "FIELD_DIPOLE axis={axis} finite_difference={fd:e} moment={:e}",
            moment[axis]
        );
        assert!((fd - moment[axis]).abs() < 2.0e-3);
    }
}

#[test]
fn resident_electric_field_force_matches_energy_derivative() {
    let structure = water();
    let options = ScfOptions {
        external_electric_field: Some([0.001, -0.002, 0.0005]),
        ..ScfOptions::default()
    };
    let mut gpu = resident(structure.clone());
    let actual = gpu.gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged);
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let expected = cpu.gradient(&options).unwrap();
    assert!(expected.energy.convergence.converged);
    let error = actual
        .gradient
        .iter()
        .zip(&expected.gradient)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(error < 3.0e-5, "field force CPU/GPU error={error:e}");
    eprintln!("FIELD_FORCE_CPU_PARITY max_error={error:e}");
    // Two steps resolve the f32 total-energy rounding floor. The independent
    // CPU gate also checks every Cartesian derivative at 0.0002 Bohr.
    for h in [0.004, 0.008] {
        let mut energies = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let mut displaced = structure.clone();
            displaced.positions[1].x += sign * h;
            let mut probe = resident(displaced);
            let result = probe.energy(&options).unwrap();
            assert!(result.convergence.converged);
            energies[index] = result.total;
        }
        let fd = (energies[1] - energies[0]) / (2.0 * h);
        eprintln!(
            "FIELD_FORCE step={h:e} finite_difference={fd:e} analytic={:e}",
            actual.gradient[[1, 0]]
        );
        assert!((fd - actual.gradient[[1, 0]]).abs() < 2.0e-4);
    }
    for axis in 0..3 {
        let net: f64 = actual.gradient.column(axis).sum();
        assert!(
            net.abs() < 3.0e-5,
            "neutral molecule field force sum axis={axis}: {net:e}"
        );
    }
}
