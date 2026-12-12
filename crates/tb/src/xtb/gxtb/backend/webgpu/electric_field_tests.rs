//! Finite electric-field acceptance against CPU physics and energy derivatives.
use super::*;
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions};
use mctc::io::{read_structure, CoordinateUnit};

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
        .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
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
fn resident_electric_field_forces_match_the_analytical_cpu_reference() {
    let structure = water();
    let field = [0.001, -3.0 / 2048.0, 0.0005];
    let options = ScfOptions {
        external_electric_field: Some(field),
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
    for axis in 0..3 {
        let net: f64 = actual.gradient.column(axis).sum();
        assert!(
            net.abs() < 3.0e-5,
            "neutral molecule field force sum axis={axis}: {net:e}"
        );
    }

    // X loses one Bohr in the high word. Both Y operands fit in f32,
    // but their product has a half-ulp residual. Keep both in the oracle.
    let dx = 16_777_217.0;
    let dy = 16_777_218.0;
    let y_product = field[1] * dy;
    assert_eq!(y_product - f64::from(y_product as f32), 1.0 / 1024.0);
    let potential = field[0] * dx + y_product;
    let mut translated = structure;
    for r in &mut translated.positions {
        r.x += dx;
        r.y += dy;
    }
    let mut moved = resident(translated);
    let shifted = moved.gradient(&options).unwrap();
    assert!(shifted.energy.convergence.converged);
    assert!((shifted.energy.total - actual.energy.total).abs() < 2.0e-5);
    assert!(shifted.gradient.iter().zip(&actual.gradient).all(|(a, b)| (a - b).abs() < 3.0e-5));
    let reference = gpu.state().unwrap().unwrap().emo[0][0];
    let orbital = moved.state().unwrap().unwrap().emo[0][0];
    assert!((orbital - reference - potential).abs() < 3.0e-5);

    // The atom partition carries the full laboratory term even for a neutral system.
    let partition = moved.atomic_energies(&options).unwrap();
    assert!(partition.energy.convergence.converged);
    assert!((partition.per_atom.sum() - partition.energy.total).abs() < 2.0e-5);
    let charge = moved.state().unwrap().unwrap().qat[0][1];
    let original = gpu.atomic_energies(&options).unwrap();
    assert!((partition.per_atom[1] + charge * potential - original.per_atom[1]).abs() < 2.0e-5);
}
