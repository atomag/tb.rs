//! Physical CPU g-xTB root qualification for explicitly selected periodic Pulay.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, PeriodicBoundary, Structure};
use nalgebra::{DMatrix, Matrix3};
use std::{fs::File, path::PathBuf};
use tb::scf::ScfGxtbPeriodicPulay;
use tb::xtb::{ElectronicTemperature, Gfn2, Gxtb, ScfOptions};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn doubled_lic12() -> Structure {
    let primitive = fixture("lic12");
    let mut cell = primitive.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = primitive.positions.clone();
    positions.extend(primitive.positions.iter().map(|p| p + shift));
    let mut elements = primitive.elements.clone();
    elements.extend_from_slice(&primitive.elements);
    cell.column_mut(0).scale_mut(2.0);
    Structure::new(elements, positions)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}

fn controls() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        initial_magnetic_moments: Some(
            (0..26)
                .map(|i| if i % 2 == 0 { 0.2 } else { -0.2 })
                .collect(),
        ),
        gxtb_periodic_pulay: Some(ScfGxtbPeriodicPulay::default()),
        ..ScfOptions::default()
    }
}

#[test]
fn periodic_pulay_doubled_lic12_root_restart_and_stress() {
    let structure = doubled_lic12();
    let options = controls();
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.gradient(&options).unwrap();
    assert!(result.energy.convergence.converged);
    assert!(result.energy.convergence.iterations <= 250);
    let state = calculation.state().unwrap().unwrap().clone();
    assert_eq!(state.nspin, 2);
    assert_eq!(state.kt, 0.0);
    let ledger = calculation
        .fixed_density_full_ledger(&state, &options)
        .unwrap();
    let n = ledger.matrices.overlap.nrows();
    let overlap = DMatrix::from_fn(n, n, |i, j| ledger.matrices.overlap[[i, j]]);
    let l = overlap.clone().cholesky().unwrap().l();
    let x = l.transpose().try_inverse().unwrap();
    for spin in 0..2 {
        let matrix = &ledger.matrices.hamiltonian.as_ref().unwrap()[spin];
        let fock = DMatrix::from_fn(n, n, |i, j| matrix[[i, j]]);
        let density = DMatrix::from_fn(n, n, |i, j| state.density[spin][[i, j]]);
        let spectrum = nalgebra::linalg::SymmetricEigen::new(x.transpose() * &fock * &x);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| spectrum.eigenvalues[a].total_cmp(&spectrum.eigenvalues[b]));
        let coefficients = &x * spectrum.eigenvectors;
        let occupations = state.logical_occupation(spin).unwrap();
        let mut target = DMatrix::zeros(n, n);
        for rank in 0..n {
            if occupations[rank] != 0.0 {
                let column = coefficients.column(order[rank]);
                target += occupations[rank] * column * column.transpose();
            }
        }
        let commutator = &fock * &density * &overlap - &overlap * &density * &fock;
        let projector = l.transpose() * (target - &density) * &l;
        let comm = commutator.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(comm < 1e-8, "physical Fock stationarity: {comm:e}");
        assert!(
            projector.norm() < 1e-8,
            "Aufbau projector: {:e}",
            projector.norm()
        );
        assert!(((&density * &overlap).trace() - state.nel[spin]).abs() < 1e-10);
        eprintln!(
            "ROOT spin={spin} commutator={comm:e} projector={:e}",
            projector.norm()
        );
    }
    let mut restart = Gxtb::default().prepare(structure.clone()).unwrap();
    restart.replace_state(state.clone()).unwrap();
    let mut restart_options = options.clone();
    restart_options.gxtb_periodic_pulay = None;
    let repeated = restart.energy(&restart_options).unwrap();
    assert!(repeated.convergence.converged);
    assert!((repeated.total - result.energy.total).abs() < 1e-10);
    let sigma = result.deformation_derivative.as_ref().unwrap();
    let analytic = (0..3).map(|i| sigma[[i, i]]).sum::<f64>();
    assert!(analytic.abs() > 1e-3, "nonzero strain response required");
    let mut previous: Option<f64> = None;
    for step in [1.25e-5, 6.25e-6] {
        let mut energies = Vec::new();
        for sign in [-1.0, 1.0] {
            let scale = 1.0 + sign * step;
            let mut moved = structure.clone();
            for position in &mut moved.positions {
                position.coords *= scale;
            }
            moved.lattice = Some(Lattice::new(
                Matrix3::identity() * scale * structure.lattice.as_ref().unwrap().vectors,
            ));
            let mut trial = Gxtb::default().prepare(moved).unwrap();
            trial.replace_state(state.clone()).unwrap();
            let value = trial.energy(&options).unwrap();
            assert!(value.convergence.converged, "unconverged strain sample");
            energies.push(value.total);
        }
        let fd = (energies[1] - energies[0]) / (2.0 * step);
        let error = (fd - analytic).abs();
        eprintln!("STRESS h={step:e} analytic={analytic:.12e} fd={fd:.12e} error={error:e}");
        assert!(error < 2e-5, "strain derivative mismatch {error:e}");
        if let Some(prior) = previous {
            assert!((fd - prior).abs() < 2e-5);
        }
        previous = Some(fd);
    }
    eprintln!(
        "ROOT energy={:.14} cold_cycles={} restart_cycles={}",
        result.energy.total, result.energy.convergence.iterations, repeated.convergence.iterations
    );
}

#[test]
fn periodic_pulay_public_scope_errors_are_explicit() {
    let structure = fixture("liBcc");
    let mut options = ScfOptions {
        gxtb_periodic_pulay: Some(ScfGxtbPeriodicPulay::default()),
        ..ScfOptions::default()
    };
    let mut gfn2 = Gfn2::default().prepare(structure.clone()).unwrap();
    assert!(gfn2
        .energy(&options)
        .unwrap_err()
        .to_string()
        .contains("periodic Pulay"));
    let mut gxtb = Gxtb::default().prepare(structure).unwrap();
    options.electronic_temperature = ElectronicTemperature::Explicit(1e-3);
    assert!(gxtb
        .energy(&options)
        .unwrap_err()
        .to_string()
        .contains("periodic Pulay"));
    options.electronic_temperature = ElectronicTemperature::MethodDefault;
    options.kdiis.enabled = true;
    assert!(gxtb
        .energy(&options)
        .unwrap_err()
        .to_string()
        .contains("periodic Pulay"));
    options.kdiis.enabled = false;
    options.trah.enabled = true;
    assert!(gxtb
        .energy(&options)
        .unwrap_err()
        .to_string()
        .contains("periodic Pulay"));
    options.trah.enabled = false;
    assert!(gxtb.energy(&options).unwrap().convergence.converged);
}
