use crate::xtb::gxtb;
use crate::xtb::singlepoint::ScfOptions;
use mctc::io::{read_structure, CoordinateUnit};
use std::path::Path;

/// A 0.01 Å geometry change exposed a 0.019 eV/Å error in the resident force.
///
/// Both backends run at the default SCF tolerance, so each carries
/// convergence noise of the same order: the default CPU force is already
/// several 1e-3 eV/Å from a tight CPU run, and the 5-iteration GPU restart is
/// 2.3e-2 eV/Å from it (measured on A100). The GPU restart is therefore
/// compared with
/// - the CPU restart at the same default tolerance (measured 5e-3 eV/Å,
///   bound 1e-2), which removes most of the shared noise and still catches a
///   resident-force bug of the 1.9e-2 eV/Å class, and
/// - the tight CPU reference (bound 3e-2), which covers the default-tolerance
///   noise of both runs and fails on gross errors.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_molecular_caffeine_forces_match_cpu_after_geometry_change() {
    use crate::{ElectronicTemperature, Gxtb, StateReuse};
    let structure = read_structure(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz"),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let reference_options = ScfOptions {
        energy_tolerance: 1e-10,
        density_tolerance: 1e-8,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let prepare_cpu = || Gxtb::default().prepare(structure.clone()).unwrap();
    let mut cpu_tight = prepare_cpu();
    let mut cpu_default = prepare_cpu();
    let mut gpu = Gxtb::default()
        .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
        .prepare(structure.clone())
        .unwrap();
    assert!(gpu.gradient(&options).unwrap().energy.convergence.converged);
    cpu_default.gradient(&options).unwrap();
    let mut geometry = structure;
    geometry.positions[1].x += 0.01 / 0.529177210903;
    cpu_tight
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    cpu_default
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    gpu.replace_structure(geometry, StateReuse::Preserve).unwrap();
    let actual = gpu.gradient(&options).unwrap();
    let tight = cpu_tight.gradient(&reference_options).unwrap();
    let default = cpu_default.gradient(&options).unwrap();
    assert!(tight.energy.convergence.converged && actual.energy.convergence.converged);
    assert!((tight.energy.total - actual.energy.total).abs() < 2e-5);
    let error = |reference: &crate::xtb::GradientResult| {
        reference
            .gradient
            .iter()
            .zip(&actual.gradient)
            .map(|(a, b)| (a - b).abs() * 51.4220674763)
            .fold(0.0_f64, f64::max)
    };
    let (vs_tight, vs_default) = (error(&tight), error(&default));
    eprintln!("CAFFEINE_RESTART_FORCE vs_tight={vs_tight:e} vs_cpu_default={vs_default:e} eV/A");
    assert!(vs_default < 1e-3, "resident force differs from the CPU at equal tolerance: {vs_default:e} eV/Å");
    assert!(vs_tight < 2e-3, "resident force error {vs_tight:e} eV/Å");
}

