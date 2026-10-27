//! Separate released finite parity, periodic isolation limits and physical validation.
//! The native reference data keep their own executable hash and SCF thresholds.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{DMatrix, Matrix3, Point3};
use ndarray::Array2;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::PathBuf};
use tb::xtb::gxtb::{CpuDensityRequest, Model};
use tb::xtb::{Gxtb, ScfOptions};
const BOHR_A: f64 = 0.529177210544;
fn molecule(name: &str) -> Structure {
    let xyz: Vec<(Element, [f64; 3])> = match name {
        "li2" => vec![
            (Element::Lithium, [0., 0., 0.]),
            (Element::Lithium, [0., 0., 2.75]),
        ],
        "lih" => vec![
            (Element::Lithium, [0., 0., 0.]),
            (Element::H, [0., 0., 1.6]),
        ],
        "methane" => {
            let a = 0.62931179475;
            vec![
                (Element::C, [0., 0., 0.]),
                (Element::H, [a, a, a]),
                (Element::H, [a, -a, -a]),
                (Element::H, [-a, a, -a]),
                (Element::H, [-a, -a, a]),
            ]
        }
        _ => panic!("unknown reference molecule"),
    };
    Structure::new(
        xyz.iter().map(|x| x.0).collect(),
        xyz.iter()
            .map(|(_, r)| Point3::new(r[0] / BOHR_A, r[1] / BOHR_A, r[2] / BOHR_A))
            .collect(),
    )
    .unwrap()
}
fn aes_ranks(
    calc: &tb::xtb::gxtb::GxtbCalculation,
    p: &tb::xtb::gxtb::GxtbCpuDensityEvaluation,
) -> BTreeMap<&'static str, f64> {
    let structure = calc.structure();
    let model = Model::from_gxtb_tables(structure).unwrap();
    let pre = model
        .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(structure, &pre.state)
        .unwrap();
    let e = aes
        .energy_terms(
            structure,
            p.state.qat[0].as_slice().unwrap(),
            &p.state.dpat[0],
            &p.state.qpat[0],
        )
        .unwrap();
    BTreeMap::from([
        ("charge_dipole", e.charge_dipole),
        ("dipole_dipole", e.dipole_dipole),
        ("charge_quadrupole", e.charge_quadrupole),
        ("dipole_quadrupole", e.dipole_quadrupole),
        ("quadrupole_quadrupole", e.quadrupole_quadrupole),
    ])
}
fn maxdiff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

#[test]
fn native_li_finite_scf_reference() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/cpu_phase_repair/native_finite_reference.json");
    let references: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut failures = Vec::new();
    for name in ["li2", "lih", "methane"] {
        let reference = &references[name];
        assert_eq!(
            reference["binary_sha256"],
            "874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf"
        );
        assert_eq!(reference["returncode"], 0);
        let target = reference["total_energy_hartree"].as_f64().unwrap();
        let mut calc = Gxtb::default().prepare(molecule(name)).unwrap();
        let result = calc.energy(&options);
        match result {
            Ok(energy) => {
                let state = calc.state().unwrap().unwrap();
                let qref: Vec<f64> = reference["atomic_charges"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|q| q.as_f64().unwrap())
                    .collect();
                assert_eq!(qref.len(), state.qat[0].len());
                let qerror = state.qat[0]
                    .iter()
                    .zip(&qref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f64::max);
                let error = (energy.total - target).abs();
                println!(
                    "MODEL_LIMIT {}",
                    json!({"kind":"native_finite_scf_reference","molecule":name,
                    "converged":energy.convergence.converged,"rust_energy_hartree":energy.total,
                    "reference_energy_hartree":target,"energy_absolute_error":error,
                    "rust_charges":state.qat[0].to_vec(),"reference_charges":qref,"charge_absolute_error":qerror,
                    "reference_is_separate_native_executable":true})
                );
                if !energy.convergence.converged || error > 1e-7 || qerror > 2e-6 {
                    failures.push(format!(
                        "{name}: converged={} energy={error:e} charge={qerror:e}",
                        energy.convergence.converged
                    ));
                }
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "native finite-reference discrepancies: {}",
        failures.join("; ")
    );
}

#[test]
#[ignore = "finite-vs-dilute periodic operator diagnostic; no bulk physical admission"]
fn neutral_periodic_isolation_limit() {
    let options = ScfOptions::default();
    let mut failures = Vec::new();
    for name in ["li2", "lih"] {
        let structure = molecule(name);
        let finite = Gxtb::default().prepare(structure.clone()).unwrap();
        let s = finite.overlap().unwrap();
        let n = s.nrows();
        let metric = DMatrix::from_fn(n, n, |i, j| s[[i, j]]);
        let inv = metric.try_inverse().unwrap();
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.)
            .unwrap();
        let unit = Array2::eye(n);
        let fresh = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &[unit],
            )
            .unwrap();
        let ne: f64 = fresh.n0at.iter().sum();
        let mut p = Array2::from_shape_fn((n, n), |(i, j)| inv[(i, j)] * ne / n as f64);
        // Trace-neutral noncommuting source, retained identically in each box.
        p[[0, 0]] += 0.01;
        p[[n - 1, n - 1]] -= 0.01 * s[[0, 0]] / s[[n - 1, n - 1]];
        let center = finite
            .evaluate_cpu_density(&[p.clone()], &options, CpuDensityRequest::EnergyAndFock)
            .unwrap();
        let finite_aes = aes_ranks(&finite, &center);
        let mut rows = Vec::new();
        for length in [80., 160., 320.] {
            let mut cell = structure.clone();
            cell.periodic = PeriodicBoundary::Bulk;
            cell.lattice = Some(Lattice::new(Matrix3::identity() * length));
            let calc = Gxtb::default().prepare(cell).unwrap();
            let x = calc
                .evaluate_cpu_density(&[p.clone()], &options, CpuDensityRequest::EnergyAndFock)
                .unwrap();
            let delta: BTreeMap<_, _> = x
                .energy_terms
                .iter()
                .map(|(&key, &value)| (key, value - center.energy_terms[key]))
                .collect();
            let row = json!({"length_bohr":length,"energy_delta_hartree":x.total_energy-center.total_energy,
                "component_deltas_hartree":delta,"aes_ranks_hartree":aes_ranks(&calc,&x),"overlap_abs_error":maxdiff(calc.overlap().unwrap(),s),
                "full_fock_abs_error":maxdiff(&x.fock.as_ref().unwrap()[0],&center.fock.as_ref().unwrap()[0]),
                "periodic_charge_sum":x.state.qat[0].sum(),"finite_charge_sum":center.state.qat[0].sum()});
            if length == 320. {
                let err = (x.total_energy - center.total_energy).abs();
                if err > 2e-5 {
                    failures.push(format!("{name}: full isolation-limit energy error {err:e}"));
                }
                if delta["combined_exchange"].abs() > 1e-8 {
                    failures.push(format!(
                        "{name}: exchange isolation limit {}",
                        delta["combined_exchange"]
                    ));
                }
            }
            rows.push(row);
        }
        println!(
            "MODEL_LIMIT {}",
            json!({"kind":"neutral_periodic_isolation_limit","molecule":name,
            "finite_energy_hartree":center.total_energy,"finite_aes_ranks_hartree":finite_aes,"finite_charges":center.state.qat[0].to_vec(),
            "cells":rows,"bulk_physics_validated":false,"scf_performed":false})
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}
