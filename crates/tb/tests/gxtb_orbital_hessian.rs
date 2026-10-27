//! Bounded full real orbital Hessian oracles and an opt-in graphite experiment.
#![cfg(feature = "gxtb-audit")]

use ndarray::{arr1, arr2, Array1, Array2};
use serde_json::{json, Value};
use tb::electronic::ElectronicState;

#[path = "support/gxtb_orbital_hessian.rs"]
mod orbital_hessian;
use orbital_hessian::RealManifold;

fn state(n: usize, occupied: usize, unrestricted: bool) -> ElectronicState {
    let mut result = ElectronicState::default();
    result.kt = 0.0;
    result.nspin = if unrestricted { 2 } else { 1 };
    result.nocc = (2 * occupied) as f64;
    result.nel = vec![occupied as f64; 2];
    result.focc = vec![Array1::from_shape_fn(n, |i| if i < occupied { 1.0 } else { 0.0 }); 2];
    result.coeff = vec![Array2::eye(n); result.nspin];
    result.emo = vec![Array1::zeros(n); result.nspin];
    let cap = if unrestricted { 1.0 } else { 2.0 };
    result.density = vec![
        Array2::from_diag(&Array1::from_shape_fn(n, |i| if i < occupied {
            cap
        } else {
            0.0
        }));
        result.nspin
    ];
    result
}

fn close(actual: &Value, expected: f64, tolerance: f64) {
    let actual = actual.as_f64().unwrap();
    assert!(
        (actual - expected).abs() < tolerance,
        "actual {actual:.16e}, expected {expected:.16e}, tolerance {tolerance:.16e}"
    );
}

fn symmetric_matrix(report: &Value) -> &Value {
    &report["hessian"]["richardson_symmetric_matrix"]
}

#[test]
fn gxtb_full_hessian_finds_coupled_negative_mode_with_positive_coordinate_curvatures() {
    let original = state(2, 1, true);
    let original_density = original.density.clone();
    let original_coeff = original.coeff.clone();
    let mut calls = 0;
    let report = orbital_hessian::probe(
        &original,
        &Array2::eye(2),
        RealManifold::ExistingSpin,
        |density| {
            calls += 1;
            let q: Vec<f64> = density
                .iter()
                .map(|p| 0.5 * (p[[0, 1]] + p[[1, 0]]))
                .collect();
            // E=.5(q_alpha^2+q_beta^2)+2 q_alpha q_beta.
            // Since dE=Tr(F dP), each symmetric F off-diagonal is half dE/dq.
            Ok((0..2)
                .map(|spin| {
                    let f = 0.5 * (q[spin] + 2.0 * q[1 - spin]);
                    arr2(&[[0.0, f], [f, 0.0]])
                })
                .collect())
        },
    );
    assert_eq!(
        report["status"], "resolved_negative_curvature",
        "{report:#}"
    );
    assert_eq!(report["dimension"], 2);
    assert_eq!(report["fock_calls"], 9);
    assert_eq!(calls, 9);
    assert_eq!(
        report["resolution"]["resolved_negative_eigenvalue_count"],
        1
    );
    assert_eq!(original.density, original_density);
    assert_eq!(original.coeff, original_coeff);
    let hessian = symmetric_matrix(&report);
    for i in 0..2 {
        for j in 0..2 {
            close(&hessian[i][j], if i == j { 1.0 } else { 2.0 }, 2e-11);
        }
    }
    close(
        &report["spectrum"]["lowest_eigenvalue_hartree_per_rad2"],
        -1.0,
        2e-11,
    );
    assert!(
        report["spectrum"]["eigensystem_relative_residual"]
            .as_f64()
            .unwrap()
            < 1e-12
    );
    assert!(
        report["spectrum"]["computed_matrix_eigenvalue_error_bound"]
            .as_f64()
            .unwrap()
            < 1e-12
    );
    // Independent SCALAR energy along the normalized negative mode, including
    // both physical spin densities. Positive one-coordinate diagonals miss it.
    let v = &report["spectrum"]["lowest_mode_coefficients"];
    for step in [1e-3, 5e-4] {
        let energy = |angle: f64| {
            let qa = 0.5 * (2.0 * angle * v[0].as_f64().unwrap()).sin();
            let qb = 0.5 * (2.0 * angle * v[1].as_f64().unwrap()).sin();
            0.5 * (qa * qa + qb * qb) + 2.0 * qa * qb
        };
        let scalar_curvature = (energy(step) + energy(-step)) / step.powi(2);
        assert!((scalar_curvature + 1.0).abs() < 1e-6);
    }
}

#[test]
fn gxtb_full_hessian_moving_frame_retains_gap_and_rhf_uhf_normalization() {
    let original = state(2, 1, false);
    let fock = arr2(&[[-0.3, 0.0], [0.0, 0.7]]);
    let evaluate = |manifold| {
        orbital_hessian::probe(&original, &Array2::eye(2), manifold, |density| {
            Ok(vec![fock.clone(); density.len()])
        })
    };
    let rhf = evaluate(RealManifold::ExistingSpin);
    let uhf = evaluate(RealManifold::UnrestrictedFromClosedShell);
    for result in [&rhf, &uhf] {
        assert_eq!(
            result["status"], "no_negative_eigenvalue_resolved_in_fixed_real_manifold",
            "{result:#}"
        );
        assert_eq!(result["budget_satisfied"], true);
        close(
            &result["center"]["signed_physical_orbital_gaps_hartree"][0],
            1.0,
            1e-14,
        );
    }
    close(&symmetric_matrix(&rhf)[0][0], 4.0, 2e-12);
    close(&symmetric_matrix(&uhf)[0][0], 2.0, 2e-12);
    close(&symmetric_matrix(&uhf)[1][1], 2.0, 2e-12);
    close(&symmetric_matrix(&uhf)[0][1], 0.0, 1e-14);
    let h = symmetric_matrix(&uhf);
    let normalized_charge_curvature = 0.5
        * (h[0][0].as_f64().unwrap()
            + h[0][1].as_f64().unwrap()
            + h[1][0].as_f64().unwrap()
            + h[1][1].as_f64().unwrap());
    close(
        &symmetric_matrix(&rhf)[0][0],
        2.0 * normalized_charge_curvature,
        1e-12,
    );
    // The scalar RHF energy is 2[-.3 cos^2(theta)+.7 sin^2(theta)].
    for step in [1e-3_f64, 5e-4] {
        let delta = 2.0 * step.sin().powi(2);
        let scalar_curvature = 2.0 * delta / step.powi(2);
        assert!((scalar_curvature - 4.0).abs() < 2e-6);
    }
    assert_eq!(rhf["fock_calls"], 5);
    assert_eq!(uhf["fock_calls"], 9);
    close(&uhf["center"]["expanded_alpha_beta_fock_error"], 0.0, 1e-15);
}

#[test]
fn gxtb_full_hessian_nonorthogonal_frame_preserves_density_metric() {
    // Full overlap S=[[1,.8],[.8,1]], C=S^(-1/2), independently known.
    let overlap = arr2(&[[1.0, 0.8], [0.8, 1.0]]);
    let c = arr2(&[[2.0, -1.0], [-1.0, 2.0]]) * (5.0_f64.sqrt() / 3.0);
    let mut original = state(2, 1, false);
    original.coeff[0] = c.clone();
    original.density[0] = arr2(&[[40.0 / 9.0, -20.0 / 9.0], [-20.0 / 9.0, 10.0 / 9.0]]);
    let sc = overlap.dot(&c);
    let fock = sc.dot(&Array2::from_diag(&arr1(&[-0.3, 0.7]))).dot(&sc.t());
    let report =
        orbital_hessian::probe(&original, &overlap, RealManifold::ExistingSpin, |density| {
            let p = &density[0];
            let trace: f64 = p
                .indexed_iter()
                .map(|((i, j), x)| x * overlap[[j, i]])
                .sum();
            assert!((trace - 2.0).abs() < 1e-12);
            assert!((p.dot(&overlap).dot(p) - p * 2.0)
                .iter()
                .all(|x| x.abs() < 2e-12));
            Ok(vec![fock.clone()])
        });
    assert_ne!(report["status"], "unavailable", "{report:#}");
    close(&symmetric_matrix(&report)[0][0], 4.0, 2e-11);
}

#[test]
fn gxtb_full_hessian_rejects_oversized_manifold_before_physical_fock_work() {
    let original = state(32, 16, false);
    let report = orbital_hessian::probe(
        &original,
        &Array2::eye(32),
        RealManifold::ExistingSpin,
        |_| panic!("an oversized manifold must be rejected before physical Fock evaluation"),
    );
    assert_eq!(report["status"], "unavailable");
    assert_eq!(report["dimension"], 256);
    assert_eq!(report["required_fock_calls"], 1025);
    assert_eq!(report["fock_calls"], 0);
    assert!(report["reason"].as_str().unwrap().contains("cap 600"));
    assert_eq!(report["directions"].as_array().unwrap().len(), 256);
    assert_eq!(report["input_native_state"]["nocc"], 32.0);
}

#[test]
fn gxtb_full_hessian_preserves_native_near_integer_spectrum_and_all_tangents() {
    let mut original = state(16, 8, false);
    let deficit = 1e-10;
    for spin in 0..2 {
        original.focc[spin][7] = 1.0 - deficit;
        original.nel[spin] = 8.0 - deficit;
    }
    original.nocc = original.nel.iter().sum();
    original.density[0][[7, 7]] = 2.0 * (1.0 - deficit);
    let before_f = original.focc.clone();
    let before_p = original.density.clone();
    let fock = Array2::from_diag(&Array1::from_shape_fn(16, |i| i as f64 / 32.0));
    for (manifold, expected_dimension, expected_calls) in [
        (RealManifold::ExistingSpin, 71, 285),
        (RealManifold::UnrestrictedFromClosedShell, 142, 569),
    ] {
        let report = orbital_hessian::probe(&original, &Array2::eye(16), manifold, |density| {
            Ok(vec![fock.clone(); density.len()])
        });
        assert_ne!(report["status"], "unavailable", "{report:#}");
        assert_eq!(report["dimension"], expected_dimension);
        assert_eq!(report["fock_calls"], expected_calls);
        assert_eq!(report["max_fock_calls"], 600);
        assert_eq!(report["budget_satisfied"], true);
        assert_eq!(report["input_native_state"]["nocc"], original.nocc);
        assert_eq!(report["input_native_state"]["nel"], json!(original.nel));
        assert_eq!(
            report["input_native_state"]["raw_focc"][0][7],
            1.0 - deficit
        );
        assert_eq!(report["frame"]["occupations_changed_by_probe"], false);
        let tiny: Vec<_> = report["directions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["delta_occupation"].as_f64().unwrap().abs() < 1e-8)
            .collect();
        assert_eq!(tiny.len(), if expected_dimension == 71 { 7 } else { 14 });
        for direction in tiny {
            assert!(direction["delta_occupation"].as_f64().unwrap() > 0.0);
            assert_eq!(direction["orbital_j"], 7);
        }
        assert!(
            report["resolution"]["near_zero_unresolved_eigenvalue_count"]
                .as_u64()
                .unwrap()
                >= if expected_dimension == 71 { 7 } else { 14 }
        );
        assert_eq!(report["global_stability_certified"], false);
        assert_eq!(original.focc, before_f);
        assert_eq!(original.density, before_p);
    }
}

#[test]
fn gxtb_full_hessian_rejects_nonstationary_or_invalid_spin_centers() {
    let original = state(2, 1, false);
    let stationary_failure = orbital_hessian::probe(
        &original,
        &Array2::eye(2),
        RealManifold::ExistingSpin,
        |_| Ok(vec![arr2(&[[0.0, 0.1], [0.1, 1.0]])]),
    );
    assert_eq!(stationary_failure["status"], "unavailable");
    assert_eq!(stationary_failure["fock_calls"], 1);
    assert!(stationary_failure["reason"]
        .as_str()
        .unwrap()
        .contains("not stationary"));
    let spin_failure = orbital_hessian::probe(
        &original,
        &Array2::eye(2),
        RealManifold::UnrestrictedFromClosedShell,
        |_| {
            Ok(vec![
                arr2(&[[0.0, 0.0], [0.0, 1.0]]),
                arr2(&[[0.0, 0.0], [0.0, 1.1]]),
            ])
        },
    );
    assert_eq!(spin_failure["status"], "unavailable");
    assert_eq!(spin_failure["fock_calls"], 1);
    assert!(spin_failure["reason"]
        .as_str()
        .unwrap()
        .contains("inequivalent spin Focks"));
    let callback_failure = orbital_hessian::probe(
        &original,
        &Array2::eye(2),
        RealManifold::ExistingSpin,
        |_| Err("injected complete-Fock failure".into()),
    );
    assert_eq!(callback_failure["status"], "unavailable");
    assert_eq!(callback_failure["fock_calls"], 1);
    assert_eq!(callback_failure["reason"], "injected complete-Fock failure");
    // This imbalance is BELOW the previous1e-12 comparison tolerance.
    // An exact balanced expansion cannot retain two different native spectra.
    let mut imbalance = original.clone();
    let tiny = 2e-13;
    imbalance.focc[0][0] -= tiny;
    imbalance.focc[0][1] += tiny;
    imbalance.density[0][[0, 0]] -= tiny;
    imbalance.density[0][[1, 1]] += tiny;
    let mut unequal_targets = original.clone();
    unequal_targets.nel[0] += tiny;
    unequal_targets.nel[1] -= tiny;
    for input in [&imbalance, &unequal_targets] {
        let result = orbital_hessian::probe(
            input,
            &Array2::eye(2),
            RealManifold::UnrestrictedFromClosedShell,
            |_| panic!("an inexact balanced expansion must fail before Fock work"),
        );
        assert_eq!(result["status"], "unavailable");
        assert_eq!(result["fock_calls"], 0);
        assert!(result["reason"]
            .as_str()
            .unwrap()
            .contains("identical native"));
    }
}

#[test]
#[ignore = "complete real fixed-spectrum graphite Hessian; explicit RHF/UHF mode; <=600 complete Focks and240s; no voltage acceptance"]
fn gxtb_graphite_original_full_real_orbital_hessian_diagnostic() {
    use mctc::io::{read_poscar, CoordinateUnit};
    use std::{fs::File, path::PathBuf};
    use tb::xtb::gxtb::{GxtbPeriodicSampling, Model};
    use tb::xtb::{Gxtb, ScfOptions};
    let mode = std::env::var("GXTB_ORBITAL_HESSIAN_MODE").unwrap_or_else(|_| "rhf".into());
    let manifold = match mode.as_str() {
        "rhf" => RealManifold::ExistingSpin,
        "uhf" => RealManifold::UnrestrictedFromClosedShell,
        _ => panic!("GXTB_ORBITAL_HESSIAN_MODE must be rhf or uhf"),
    };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/graphite.poscar");
    let structure = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let grid = GxtbPeriodicSampling::new(&structure, [1, 1, 1], 0, 64).unwrap();
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut search = grid.prepare(method, options.clone()).unwrap();
    if let Err(error) = search.qualify_with_polish(250) {
        println!(
            "ORBITAL_FULL_HESSIAN_RESULT {}",
            json!({
                "status":"original_qualification_failed","error":error.to_string(),
                "work":format!("{:?}",search.work()),
                "primary_failure":search.primary_failure_reason(),
                "qualification_error":search.qualification_error(),"voltage_accepted":false,
            })
        );
        panic!("the named graphite Hessian requires a strictly qualified origin: {error}");
    }
    let calc = search.calculation();
    let original = calc.state().unwrap().unwrap();
    let model = Model::from_gxtb_tables(calc.structure()).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(
            calc.structure(),
            calc.structure().total_charge,
        )
        .unwrap();
    let report = orbital_hessian::probe(original, calc.overlap().unwrap(), manifold, |density| {
        let refreshed = model
            .fixed_density_wavefunction_from_density_channels(
                calc.structure(),
                &prepared.acp_basis,
                &prepared.scf_integrals,
                density,
            )
            .map_err(|e| e.to_string())?;
        calc.fixed_density_full_ledger(&refreshed, &options)
            .map_err(|e| e.to_string())?
            .matrices
            .hamiltonian
            .ok_or_else(|| "missing complete physical Fock".into())
    });
    println!(
        "ORBITAL_FULL_HESSIAN_RESULT {}",
        json!({
            "selected_energy_hartree":search.result().unwrap().total,
            "certificate":search.certificate().map(|c|format!("{c:?}")),
            "mode":mode,"report":report,
        })
    );
    assert_ne!(report["status"], "unavailable", "{report:#}");
    let occupations = if mode == "rhf" {
        vec![original.logical_occupation(0).unwrap()]
    } else {
        original.focc.clone()
    };
    let dimension: usize = occupations
        .iter()
        .map(|f| {
            (0..f.len())
                .map(|i| (i + 1..f.len()).filter(|&j| f[i] != f[j]).count())
                .sum::<usize>()
        })
        .sum();
    assert_eq!(report["dimension"], dimension);
    assert_eq!(report["fock_calls"], 1 + 4 * dimension);
    assert!(report["fock_calls"].as_u64().unwrap() <= 600);
    assert_eq!(report["budget_satisfied"], true);
    assert_eq!(report["global_stability_certified"], false);
}
