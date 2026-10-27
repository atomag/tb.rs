//! Complete CPU objective: physical-Fock duality and native spin populations.
use mctc::io::{read_poscar, CoordinateUnit, Structure};
use nalgebra::DMatrix;
use ndarray::Array2;
use std::{fs::File, path::PathBuf};
use tb::xtb::gxtb::{CpuDensityRequest, Model};
use tb::xtb::{Gxtb, ScfOptions};

fn input() -> Structure {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
    read_poscar(File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn method() -> Gxtb {
    Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap()
}
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn cpu_density_complete_objective_is_dual_and_sources_are_fresh() {
    let calc = method().prepare(input()).unwrap();
    let s = calc.overlap().unwrap();
    let n = s.nrows();
    let metric = DMatrix::from_fn(n, n, |i, j| s[[i, j]]);
    let inv = metric.try_inverse().unwrap();
    let inverse = Array2::from_shape_fn((n, n), |(i, j)| inv[(i, j)]);
    let model = Model::from_gxtb_tables(calc.structure()).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(
            calc.structure(),
            calc.structure().total_charge,
        )
        .unwrap();
    let template = model
        .fixed_density_wavefunction_from_density_channels(
            calc.structure(),
            &prepared.acp_basis,
            &prepared.scf_integrals,
            &[inverse.clone()],
        )
        .unwrap();
    let ne: f64 = template.n0at.iter().sum();
    let p = vec![
        &inverse * ((ne + 1.0) / (2.0 * n as f64)),
        &inverse * ((ne - 1.0) / (2.0 * n as f64)),
    ];
    let controls = ScfOptions::default();
    assert!(calc.state().unwrap().is_none());
    let center = calc
        .evaluate_cpu_density(&p, &controls, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    assert!(calc.state().unwrap().is_none());
    assert!((center.energy_terms.values().sum::<f64>() - center.total_energy).abs() < 1e-10);
    let independent = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            calc.structure(),
            &prepared.acp_basis,
            &prepared.scf_integrals,
            &prepared.state,
            &prepared.one_electron,
            &center.state,
        )
        .unwrap();
    let repulsion = model
        .repulsion_energy_from_pre_scf_state_with_charges(
            &prepared.state,
            center.state.qat[0].as_slice().unwrap(),
            &mut model.new_cache(),
        )
        .unwrap();
    let d4 = calc.d4_summary_source(&center.state).unwrap();
    let expected =
        independent.total_energy + repulsion + d4.total_energy + prepared.atomic_increment_energy;
    assert!((expected - center.total_energy).abs() < 1e-9);
    // A trace-neutral symmetric direction in the original nonorthogonal basis.
    let mut direction = Array2::zeros((n, n));
    direction[[0, 0]] = 1.0;
    direction[[n - 1, n - 1]] = -s[[0, 0]] / s[[n - 1, n - 1]];
    for spin in 0..2 {
        for h in [1e-4, 5e-5] {
            let mut plus = p.clone();
            let mut minus = p.clone();
            plus[spin] = &plus[spin] + &(&direction * h);
            minus[spin] = &minus[spin] - &(&direction * h);
            let ep = calc
                .evaluate_cpu_density(&plus, &controls, CpuDensityRequest::Energy)
                .unwrap();
            let em = calc
                .evaluate_cpu_density(&minus, &controls, CpuDensityRequest::Energy)
                .unwrap();
            let fd = (ep.total_energy - em.total_energy) / (2.0 * h);
            let analytic = dot(&center.fock.as_ref().unwrap()[spin], &direction);
            assert!(
                (fd - analytic).abs() < 2e-6,
                "spin={spin} h={h} fd={fd} analytic={analytic}"
            );
            assert!(ep.fock.is_none());
            assert_ne!(ep.state.qat, em.state.qat);
        }
    }
    let again = calc
        .evaluate_cpu_density(&p, &controls, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    assert_eq!(again.total_energy, center.total_energy);
    assert_eq!(again.energy_terms, center.energy_terms);
    assert_eq!(again.state.qat, center.state.qat);
    assert_eq!(again.state.qsh, center.state.qsh);
    assert_eq!(again.state.dpat, center.state.dpat);
    assert_eq!(again.fock, center.fock);
    assert!(calc.state().unwrap().is_none());
}

#[test]
fn cpu_density_geometry_replacement_rebuilds_the_exact_scalar_and_fock_context() {
    let original = input();
    let mut calc = method().prepare(original.clone()).unwrap();
    let n = calc.overlap().unwrap().nrows();
    let p = vec![Array2::eye(n) * 0.4];
    let options = ScfOptions::default();
    let before = calc
        .evaluate_cpu_density(&p, &options, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    let mut displaced = original;
    displaced.positions[1].y += 0.005;
    calc.replace_structure(displaced.clone(), tb::xtb::StateReuse::Reset)
        .unwrap();
    let changed = calc
        .evaluate_cpu_density(&p, &options, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    let fresh = method()
        .prepare(displaced)
        .unwrap()
        .evaluate_cpu_density(&p, &options, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    assert!((changed.total_energy - before.total_energy).abs() > 1e-8);
    assert_eq!(changed.total_energy, fresh.total_energy);
    assert_eq!(changed.energy_terms, fresh.energy_terms);
    assert_eq!(changed.fock, fresh.fock);
    assert_eq!(changed.state.qat, fresh.state.qat);
    assert!(calc.state().unwrap().is_none());
}

#[test]
fn cpu_density_balanced_spin_is_identical_and_invalid_input_is_rejected() {
    let calc = method().prepare(input()).unwrap();
    let n = calc.overlap().unwrap().nrows();
    let p = Array2::eye(n) * 0.4;
    let options = ScfOptions::default();
    let r = calc
        .evaluate_cpu_density(&[p.clone()], &options, CpuDensityRequest::EnergyAndFock)
        .unwrap();
    let u = calc
        .evaluate_cpu_density(
            &[&p * 0.5, &p * 0.5],
            &options,
            CpuDensityRequest::EnergyAndFock,
        )
        .unwrap();
    assert_eq!(r.total_energy, u.total_energy);
    assert_eq!(r.energy_terms, u.energy_terms);
    assert_eq!(r.fock.as_ref().unwrap()[0], u.fock.as_ref().unwrap()[0]);
    assert_eq!(r.fock.as_ref().unwrap()[0], u.fock.as_ref().unwrap()[1]);
    assert!(calc
        .evaluate_cpu_density(&[], &options, CpuDensityRequest::Energy)
        .is_err());
    assert!(calc
        .evaluate_cpu_density(
            &[Array2::zeros((1, 1))],
            &options,
            CpuDensityRequest::Energy
        )
        .is_err());
    let mut bad = p.clone();
    bad[[0, 0]] = f64::NAN;
    assert!(calc
        .evaluate_cpu_density(&[bad], &options, CpuDensityRequest::Energy)
        .is_err());
    let mut bad = p.clone();
    bad[[0, 1]] = 0.1;
    assert!(calc
        .evaluate_cpu_density(&[bad], &options, CpuDensityRequest::Energy)
        .is_err());
    let no_d4 = Gxtb::default()
        .without_dispersion()
        .prepare(input())
        .unwrap();
    assert!(no_d4
        .evaluate_cpu_density(&[p], &options, CpuDensityRequest::Energy)
        .is_err());
}
