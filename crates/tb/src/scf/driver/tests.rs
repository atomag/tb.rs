#![allow(dead_code)]

#[test]
fn orbital_descent_prefilter_is_invariant_to_independent_scales() {
    let template = OrbitalRotationProblem::build(
        &[ndarray::array![
            [0.0, 0.1, 0.2],
            [0.1, 1.0, 0.0],
            [0.2, 0.0, 2.0]
        ]],
        &[Array2::eye(3)],
        &[ndarray::array![0.0, 1.0, 2.0]],
        &[ndarray::array![2.0, 0.0, 0.0]],
        1,
        1e-6,
    )
    .unwrap();
    assert_eq!(template.layout.len(), 2);
    for gradient_scale in [1.0, 1e-7, 1e-200, 1e200] {
        for step_scale in [0.1, 1e-6, 1e-200, 1e200] {
            let mut problem = template.clone();
            problem.gradient = ndarray::array![gradient_scale, 2.0 * gradient_scale];
            let step = ndarray::array![-0.5 * step_scale, -step_scale];
            assert!(
                orbital_step_is_acceptable(&problem, step.view(), f64::INFINITY),
                "descent must be scale invariant: gradient={gradient_scale:e}, step={step_scale:e}"
            );
            assert!(orbital_step_is_acceptable(
                &problem,
                step.view(),
                2.0 * step_scale
            ));
            assert!(!orbital_step_is_acceptable(
                &problem,
                step.view(),
                0.5 * step_scale
            ));
            assert!(!orbital_step_is_acceptable(
                &problem,
                (-&step).view(),
                f64::INFINITY
            ));
            let orthogonal = ndarray::array![2.0 * step_scale, -step_scale];
            assert!(!orbital_step_is_acceptable(
                &problem,
                orthogonal.view(),
                f64::INFINITY
            ));
        }
    }
}

#[test]
fn orbital_descent_prefilter_rejects_invalid_or_ambiguous_directions() {
    let mut problem = OrbitalRotationProblem::build(
        &[ndarray::array![
            [0.0, 0.1, 0.2],
            [0.1, 1.0, 0.0],
            [0.2, 0.0, 2.0]
        ]],
        &[Array2::eye(3)],
        &[ndarray::array![0.0, 1.0, 2.0]],
        &[ndarray::array![2.0, 0.0, 0.0]],
        1,
        1e-6,
    )
    .unwrap();
    problem.gradient = ndarray::array![1.0, 0.0];
    for step in [
        ndarray::array![0.0, 0.0],
        ndarray::array![f64::NAN, 0.0],
        ndarray::array![-f64::INFINITY, 0.0],
        ndarray::array![-1e-14, 1.0],
    ] {
        assert!(!orbital_step_is_acceptable(
            &problem,
            step.view(),
            f64::INFINITY
        ));
    }
    let step = ndarray::array![-1.0, 0.0];
    for radius in [0.0, -1.0, f64::NAN] {
        assert!(!orbital_step_is_acceptable(&problem, step.view(), radius));
    }
    for gradient in [ndarray::array![0.0, 0.0], ndarray::array![f64::NAN, 0.0]] {
        problem.gradient = gradient;
        assert!(!orbital_step_is_acceptable(&problem, step.view(), 2.0));
    }
}

#[test]
fn gxtb_optimizers_virtual_frame() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic12.poscar");
    let primitive = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let mut cell = primitive.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = primitive.positions.clone();
    positions.extend(primitive.positions.iter().map(|p| p + shift));
    let mut elements = primitive.elements.clone();
    elements.extend_from_slice(&primitive.elements);
    cell.column_mut(0).scale_mut(2.0);
    let structure = Structure::new(elements, positions)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
    let calc = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 3.0)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    for trah in [false, true] {
        let mut model = Model::from_gxtb_tables(&structure).unwrap();
        model.set_gamma_exchange_truncation(Some(
            crate::xtb::gxtb::GammaExchangeTruncation::new(2.0, 3.0).unwrap(),
        ));
        let (basis, h0, mut prepared) = prepare_model_trace_state(&structure, model);
        assert_eq!(basis.nao(), 104, "exercise profitable occupied-only range");
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 3;
        settings.convergence.energy = 1e-10;
        settings.convergence.density = 1e-8;
        settings.temperature = 0.0;
        settings.execution.range_i_enabled = true;
        settings.trah.enabled = trah;
        settings.trah.max_reduced_dimension = 6;
        settings.trah.randomize = false;
        settings.kdiis.enabled = !trah;
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let overlap = &prepared.geometry().unwrap().integrals.overlap;
        assert!(
            initial_orbital_reference_is_coherent(&result.wavefunction, overlap).unwrap(),
            "TRAH={trah}: occupied-only zeros must never enter the virtual rotation frame"
        );
        let ledger = calc
            .fixed_density_full_ledger(&result.wavefunction, &crate::xtb::ScfOptions::default())
            .unwrap();
        let f = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
        let p = &result.wavefunction.density[0];
        let commutator = f.dot(p).dot(overlap) - overlap.dot(p).dot(f);
        let physical_residual = commutator.iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(
            !result.status.is_fully_converged() || physical_residual < 1e-8,
            "TRAH={trah}: incomplete projected gradient must not imply physical convergence"
        );
        let electrons: f64 = p.iter().zip(overlap.iter()).map(|(p, s)| p * s).sum();
        assert!((electrons - result.wavefunction.nel.iter().sum::<f64>()).abs() < 1e-8);
    }
}

#[test]
fn orbital_startup_coherence_preserves_valid_restart_and_rejects_charge_seed() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let overlap = Array2::eye(basis.nao());
    for nspin in [1, 2] {
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(3, nspin);
        wfn.focc[0][0] = 1.0;
        wfn.focc[1][0] = 0.5;
        wfn.update_density();
        assert!(initial_orbital_reference_is_coherent(&wfn, &overlap).unwrap());
        wfn.density[0].fill(0.0);
        assert!(!initial_orbital_reference_is_coherent(&wfn, &overlap).unwrap());
        wfn.update_density();
        wfn.coeff[0][[0, 0]] = 2.0;
        wfn.update_density();
        assert!(!initial_orbital_reference_is_coherent(&wfn, &overlap).unwrap());
        wfn.coeff[0][[0, 0]] = f64::NAN;
        assert!(initial_orbital_reference_is_coherent(&wfn, &overlap).is_err());
    }
}

#[test]
fn gxtb_cold_trah_bootstraps_density_before_orbital_rotation() {
    let structure = water_structure_for_gxtb_trace();
    let run = |trah: bool, restart: Option<ElectronicState>| {
        let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.temperature = 0.0;
        settings.trah.enabled = trah;
        settings.restart_wfn = restart;
        settings.trah.max_reduced_dimension = 6;
        settings.trah.randomize = false;
        run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let normal = run(false, None);
    let trah = run(true, None);
    assert!(
        (normal.energy - trah.energy).abs() < 1e-10,
        "cold charge seed needs first eigensolve: normal={}, directTRAH={}",
        normal.energy,
        trah.energy
    );
    assert!(
        max_abs_matrix_diff(
            &normal.wavefunction.density[0],
            &trah.wavefunction.density[0]
        ) < 1e-10
    );
    // The default density-only route may omit virtual columns. The cold TRAH
    // seed above owns the complete frame required for a direct restart.
    let restarted = run(true, Some(trah.wavefunction.clone()));
    assert!(
        !restarted.info.trah_step_history.is_empty(),
        "coherent saved restart must enter TRAH on its first cycle"
    );
    assert_eq!(restarted.wavefunction.focc, trah.wavefunction.focc);
    let normal_again = run(false, Some(restarted.wavefunction));
    assert_eq!(
        normal_again.delta_p, 0.0,
        "TRAH-to-unshifted restart must use a fresh full-Fock residual baseline"
    );
    assert!(normal_again.info.trah_step_history.is_empty());
    assert!(normal_again.energy.is_finite());
}

#[test]
fn orbital_update_raw_snapshot_restore_rejects_partial_or_nonfinite_input() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    for nspin in [1, 2] {
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(3, nspin);
        wfn.focc[0][0] = 1.0;
        wfn.focc[1][0] = 0.5;
        let reference = capture_orbital_update_reference(&wfn).unwrap();
        // KDIIS uses this same raw restoration after assigning rotated orbitals.
        wfn.focc[0].fill(0.0);
        wfn.focc[1].fill(0.0);
        assign_orbital_update_occupations(&mut wfn, &reference.raw_occupations).unwrap();
        assert_eq!(wfn.focc, reference.raw_occupations);
        let before = wfn.focc.clone();
        for malformed in 0..3 {
            let mut raw = before.clone();
            raw[0].fill(0.125);
            match malformed {
                0 => {
                    raw.pop();
                }
                1 => {
                    raw[1] = Array1::zeros(0);
                }
                _ => {
                    raw[1][0] = f64::NAN;
                }
            }
            assert!(assign_orbital_update_occupations(&mut wfn, &raw).is_err());
            assert_eq!(
                wfn.focc, before,
                "invalid snapshot must not partially restore"
            );
        }
    }
}

#[test]
fn orbital_update_zero_step_preserves_raw_occupations_and_density() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    for nspin in [1, 2] {
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(3, nspin);
        wfn.focc[0].fill(0.0);
        wfn.focc[1].fill(0.0);
        wfn.focc[0][0] = 1.0;
        wfn.focc[1][0] = 1.0;
        wfn.focc[0][1] = 0.5;
        wfn.focc[1][1] = 0.25;
        wfn.update_density();
        let reference = capture_orbital_update_reference(&wfn).unwrap();
        let focks = (0..nspin)
            .map(|_| Array2::from_diag(&Array1::from_shape_fn(basis.nao(), |i| 0.1 * i as f64)))
            .collect::<Vec<_>>();
        let problem = OrbitalRotationProblem::build(
            &focks,
            &wfn.coeff,
            &wfn.emo,
            &reference.occupations,
            nspin,
            1e-6,
        )
        .unwrap();
        let zero = Array1::zeros(problem.layout.len());
        for inactive_mos in [ScfTrahInactiveMOs::NotSet, ScfTrahInactiveMOs::Canonical] {
            let settings = ScfTrahSettings {
                inactive_mos,
                ..ScfTrahSettings::default()
            };
            let trial = trah_trial_wavefunction_from_step(
                &wfn,
                &reference,
                &focks,
                &problem,
                zero.view(),
                nspin,
                settings,
            )
            .unwrap();
            for spin in 0..wfn.raw_spin_channels() {
                assert_eq!(
                    trial.focc[spin], wfn.focc[spin],
                    "zero-step raw occupation channel {spin}, nspin={nspin}"
                );
            }
            for spin in 0..nspin {
                assert!(
                    max_abs_matrix_diff(&trial.density[spin], &wfn.density[spin]) < 1e-12,
                    "zero-step density nspin={nspin}"
                );
            }
        }
    }
}


#[test]
fn inactive_gauge_successive_trials_preserve_raw_state_and_metric_density() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let n = basis.nao();
    let scale = Array1::from_shape_fn(n, |i| 1.0 + 0.07 * i as f64);
    let y = Array2::from_diag(&scale);
    let overlap = y.dot(&y);
    for nspin in [1, 2] {
        let mut state = ElectronicState::new(&basis, &structure).unwrap();
        state.initialize_occupation(2, nspin);
        state.focc[0].fill(0.0);
        state.focc[1].fill(0.0);
        state.focc[0][0] = 0.5;
        state.focc[0][1] = if nspin == 1 { 0.25 } else { 0.5 };
        state.focc[1][0] = 0.25;
        state.focc[1][1] = if nspin == 1 { 0.5 } else { 0.25 };
        // Restricted C/P represent the logical sum; unequal raw alpha/beta
        // arrays are preserved, not interpreted as separately stored densities.
        for c in &mut state.coeff {
            *c = Array2::from_diag(&scale.mapv(|v| 1.0 / v));
        }
        state.update_density();
        let raw = state.focc.clone();
        let mut h = Array2::from_diag(&Array1::from_shape_fn(n, |i| 0.2 * i as f64));
        h[[0, 1]] = 0.15;
        h[[1, 0]] = 0.15;
        let focks = (0..nspin).map(|_| y.dot(&h).dot(&y)).collect::<Vec<_>>();
        let settings = ScfTrahSettings::default();
        for magnitude in [0.0, 0.0, 1e-8] {
            let reference = capture_orbital_update_reference(&state).unwrap();
            let problem = OrbitalRotationProblem::build(
                &focks,
                &state.coeff,
                &state.emo,
                &reference.occupations,
                nspin,
                1e-6,
            )
            .unwrap();
            let mut step = Array1::zeros(problem.layout.len());
            assert!(!step.is_empty());
            step[0] = magnitude;
            let trial = trah_trial_wavefunction_from_step(
                &state,
                &reference,
                &focks,
                &problem,
                step.view(),
                nspin,
                settings,
            )
            .unwrap();
            let mut materialized = trial.clone();
            materialized.update_density();
            assert_eq!(materialized.density, trial.density);
            assert_eq!(trial.focc, raw);
            for spin in 0..nspin {
                let occ = trial.logical_occupation(spin).unwrap();
                let reconstructed = trial.coeff[spin]
                    .dot(&Array2::from_diag(&occ))
                    .dot(&trial.coeff[spin].t());
                let mismatch = &trial.density[spin] - &reconstructed;
                let energy_mismatch = focks[spin]
                    .iter()
                    .zip(mismatch.iter())
                    .map(|(f, p)| f * p)
                    .sum::<f64>();
                assert!(energy_mismatch.abs() < 1e-13);
                assert!(mismatch.iter().all(|v| v.abs() < 1e-13));
                let metric = trial.coeff[spin].t().dot(&overlap).dot(&trial.coeff[spin]);
                assert!((&metric - &Array2::<f64>::eye(n))
                    .iter()
                    .all(|v| v.abs() < 1e-13));
                let count = overlap
                    .iter()
                    .zip(trial.density[spin].iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                assert!((count - occ.sum()).abs() < 1e-13);
                if magnitude == 0.0 {
                    assert!(
                        max_abs_matrix_diff(&trial.density[spin], &state.density[spin]) < 1e-13
                    );
                }
            }
            state = trial;
        }
        let path = std::env::temp_dir().join(format!(
            "tb-gauge-restart-{}-{nspin}.npz",
            std::process::id()
        ));
        crate::electronic::save_wavefunction(&path, &state, &structure, &basis).unwrap();
        let mut loaded = crate::electronic::load_wavefunction(&path, &basis, &structure).unwrap();
        assert_eq!(loaded.focc, state.focc);
        assert_eq!(loaded.coeff, state.coeff);
        assert_eq!(loaded.density, state.density);
        loaded.update_density();
        assert_eq!(loaded.density, state.density);
    }
}

#[test]
fn returned_state_fock_capability_excludes_gpu_and_unknown_hooks() {
    assert!(!NoScfMethodHooks.supports_returned_state_fock_check());
    let s = water_structure_for_gfn2_trace();
    let (_, _, mut prepared) = prepare_gxtb_trace_state(&s);
    let runtime = prepared.runtime_view_mut().unwrap();
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = runtime.method else {
        panic!("gxtb")
    };
    for (policy, expected) in [
        (crate::xtb::gxtb::scf::IterationPolicy::CpuF64, true),
        (
            crate::xtb::gxtb::scf::IterationPolicy::WebGpuF32Required,
            false,
        ),
        (
            crate::xtb::gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired,
            false,
        ),
    ] {
        let hooks = GxtbScfHooks::new(
            &gxtb.aes,
            &mut gxtb.shell_tb_runtime,
            &gxtb.spin_polarization,
            gxtb.pre_scf_components.as_deref(),
            &gxtb.model,
            &mut gxtb.model_cache,
            policy,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            None,
        );
        assert_eq!(hooks.supports_returned_state_fock_check(), expected);
    }
}

#[cfg(feature = "diagnostic-tests")]
include!("lic12_robustness_probe.rs");
#[cfg(feature = "diagnostic-tests")]
include!("robust_fock_probe.rs");
#[cfg(all(feature = "diagnostic-tests", feature = "webgpu", not(target_arch = "wasm32")))]
include!("public_li_precision_probe.rs");
use super::*;
use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::disp::d4::D4Dispersion;

use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::scf::energy::compute_scf_energy_fortran;
use crate::scf::fock::prepare_shell_potential_for_fock;
use crate::scf::geometry::build_scf_geometry_cache;
use crate::scf::runtime::PreparedSinglepointScfState;
use crate::scf::scc_potential::build_scc_potential_with_coulomb;
use crate::xtb::gfn2::scf::prepare_runtime;
use crate::xtb::gxtb::charge::Expansion;
use crate::xtb::gxtb::exchange::Fock as ExchangeFock;
use crate::xtb::gxtb::repulsion::Input as RepulsionInput;
use crate::xtb::gxtb::Model;
use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array1, Array2};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.16e}, expected {expected:.16e}, diff {diff:.3e}, tol {tol:.3e}"
    );
}

fn max_abs_matrix_diff(lhs: &Array2<f64>, rhs: &Array2<f64>) -> f64 {
    assert_eq!(lhs.dim(), rhs.dim());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn fixture_column_major_matrix(value: &serde_json::Value) -> Array2<f64> {
    let nrows = value["nrows"].as_u64().expect("fixture matrix nrows") as usize;
    let ncols = value["ncols"].as_u64().expect("fixture matrix ncols") as usize;
    let values = value["values_colmajor"]
        .as_array()
        .expect("fixture column-major values");
    assert_eq!(values.len(), nrows * ncols);
    Array2::from_shape_fn((nrows, ncols), |(row, col)| {
        values[col * nrows + row]
            .as_f64()
            .expect("numeric fixture matrix value")
    })
}

fn x86_descriptor_matrix_channel(value: &serde_json::Value, channel: usize) -> Array2<f64> {
    let shape = value["shape"]
        .as_array()
        .expect("x86 descriptor shape")
        .iter()
        .map(|extent| extent.as_u64().expect("x86 descriptor extent") as usize)
        .collect::<Vec<_>>();
    assert!(
        shape.len() == 2 || shape.len() == 3,
        "x86 matrix descriptor shape {shape:?}"
    );
    let nrows = shape[0];
    let ncols = shape[1];
    let channels = shape.get(2).copied().unwrap_or(1);
    assert!(
        channel < channels,
        "x86 matrix descriptor channel {channel} outside {channels}"
    );
    let values = value["values"].as_array().expect("x86 descriptor values");
    assert_eq!(values.len(), nrows * ncols * channels);
    let offset = channel * nrows * ncols;
    Array2::from_shape_fn((nrows, ncols), |(row, col)| {
        values[offset + col * nrows + row]
            .as_f64()
            .expect("numeric x86 descriptor value")
    })
}

fn x86_descriptor_matrix(value: &serde_json::Value) -> Array2<f64> {
    x86_descriptor_matrix_channel(value, 0)
}

fn x86_cycle_records(path: &std::path::Path) -> BTreeMap<(usize, String), serde_json::Value> {
    let contents =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut records = BTreeMap::new();
    for (line_index, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|error| {
            panic!("parse {} line {}: {error}", path.display(), line_index + 1)
        });
        assert_eq!(record["tag"], "O9_CYCLE_CAPTURE");
        let cycle = record["cycle"].as_u64().expect("x86 cycle") as usize;
        let label = record["label"].as_str().expect("x86 label").to_string();
        assert!(records.insert((cycle, label), record).is_none());
    }
    records
}

fn assert_symmetric_matrix(label: &str, matrix: &Array2<f64>, tol: f64) {
    assert_eq!(matrix.nrows(), matrix.ncols(), "{label} is not square");
    let n = matrix.nrows();
    let mut max_diff = 0.0;
    for row in 0..n {
        for col in 0..n {
            let diff = (matrix[[row, col]] - matrix[[col, row]]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: symmetry residual {max_diff:.3e} exceeds {tol:.3e}"
    );
}

fn assert_trah_step_records_are_well_formed(result: &ScfResult) {
    assert!(
        !result.info.trah_step_history.is_empty(),
        "forced TRAH run should record at least one trust-region trial"
    );
    for record in &result.info.trah_step_history {
        assert!(record.iteration <= result.iterations);
        assert!(record.predicted_reduction.is_finite());
        assert!(record.actual_reduction.is_finite() || !record.accepted);
        assert!(record.ratio.is_finite() || !record.accepted);
        assert!(record.trust_radius.is_finite() && record.trust_radius > 0.0);
        assert!(record.next_trust_radius.is_finite() && record.next_trust_radius > 0.0);
        assert!(record.previous_gradient_norm.is_finite());
        assert!(record.trial_gradient_norm.is_finite() || !record.accepted);
        assert!(record.step_norm.is_finite());
    }
}

#[test]
fn orbital_step_acceptance_rejects_uphill_and_oversized_steps() {
    let focks = vec![array![[0.0, 0.05], [0.05, 1.0]]];
    let coefficients = vec![array![[1.0, 0.0], [0.0, 1.0]]];
    let energies = vec![array![0.0, 1.0]];
    let occupations = vec![array![2.0, 0.0]];
    let problem =
        OrbitalRotationProblem::build(&focks, &coefficients, &energies, &occupations, 1, 1e-6)
            .expect("build two-level orbital-rotation problem");

    assert!(problem.gradient[0] > 0.0);
    let downhill = array![-0.01];
    let uphill = array![0.01];
    let oversized = array![-0.03];

    assert!(orbital_step_is_acceptable(&problem, downhill.view(), 0.02));
    assert!(!orbital_step_is_acceptable(&problem, uphill.view(), 0.02));
    assert!(!orbital_step_is_acceptable(
        &problem,
        oversized.view(),
        0.02
    ));
}

#[test]
fn trah_orbital_convergence_replaces_density_only_after_scc_guard() {
    assert_eq!(
        scf_convergence_status(true, false, true, true),
        ConvergenceStatus::FullyConverged
    );
    assert_eq!(
        scf_convergence_status(false, false, true, true),
        ConvergenceStatus::DensityConverged
    );
    assert_eq!(
        scf_convergence_status(true, true, true, false),
        ConvergenceStatus::EnergyConverged
    );
    assert_eq!(
        scf_convergence_status(true, true, true, true),
        ConvergenceStatus::FullyConverged
    );
    assert_eq!(
        scf_convergence_status(true, true, false, false),
        ConvergenceStatus::FullyConverged
    );
}

#[test]
fn trah_scc_guard_requires_converged_charge_state() {
    assert!(trah_scc_guard_allows_convergence(
        true, 1.0e-3, None, 1.0e-6
    ));
    assert!(!trah_scc_guard_allows_convergence(
        false, 5.0e-6, None, 1.0e-6
    ));
    assert!(!trah_scc_guard_allows_convergence(
        false,
        9.5e-4,
        Some(1.0e-3),
        1.0e-6
    ));
    assert!(!trah_scc_guard_allows_convergence(
        false,
        1.2e-3,
        Some(1.0e-3),
        1.0e-6
    ));
    assert!(!trah_scc_guard_allows_convergence(
        false,
        f64::INFINITY,
        Some(1.0e-3),
        1.0e-6
    ));
}

#[test]
fn autotrah_activation_runs_trah_in_triggering_macrocycle() {
    assert!(trah_can_replace_diagonalization(true, true, 20, false));
    assert!(trah_can_replace_diagonalization(true, false, 21, false));
    assert!(trah_can_replace_diagonalization(true, false, 0, true));
}

#[test]
fn autotrah_triggering_macrocycle_suppresses_level_shift() {
    let settings = ScfTrahSettings {
        enabled: false,
        trust_radius: 0.05,
        ..ScfTrahSettings::default()
    };
    let mut phase = TrahPhaseState::new(settings);
    let mut trah_active = false;
    let mut activated_this_macrocycle = false;
    let mut effective_level_shift = Some(0.25);
    let recommendation = AutoTrahRecommendation {
        iteration: 7,
        slope_per_iteration: -1.0e-3,
        decades_decrease: 0.01,
    };

    assert!(apply_autotrah_recommendation(
        Some(recommendation),
        settings,
        &mut phase,
        &mut trah_active,
        &mut activated_this_macrocycle,
        &mut effective_level_shift,
    ));
    assert!(phase.active());
    assert!(trah_active);
    assert!(activated_this_macrocycle);
    assert!(effective_level_shift.is_none());
    assert!(!phase.allow_fock_diis());
}

#[test]
fn active_trah_never_falls_back_to_diagonalization_gate() {
    assert!(trah_can_replace_diagonalization(true, false, 0, false));
}

#[test]
fn trah_phase_suspends_standard_scf_accelerators() {
    let settings = ScfTrahSettings::default();
    let mut phase = TrahPhaseState::new(settings);

    assert!(!phase.active());
    assert!(!phase.suspend_mixer_extrapolation());
    assert!(phase.allow_fock_diis());
    assert!(phase.allow_kdiis());

    phase.activate(settings);

    assert!(phase.active());
    assert!(phase.suspend_mixer_extrapolation());
    assert!(!phase.allow_fock_diis());
    assert!(!phase.allow_kdiis());
    assert_close(
        "TRAH phase initial trust radius",
        phase.trust_radius(),
        settings.trust_radius,
        1.0e-15,
    );
}

#[test]
fn trah_acceptance_uses_model_ratio_to_reject_and_shrink() {
    let decision = trah_step_acceptance(TrahStepAcceptanceInput {
        previous_energy: -10.0,
        trial_energy: -9.99,
        previous_gradient: 0.1,
        trial_gradient: 0.12,
        predicted_reduction: 1.0e-2,
        step_norm: 0.4,
        trust_radius: 0.4,
        trust_radius_hit: true,
    });

    assert!(!decision.accept);
    assert!(decision.ratio < 0.0);
    assert!(decision.next_trust_radius < 0.4);
}

#[test]
fn trah_acceptance_grows_boundary_step_with_good_model_ratio() {
    let decision = trah_step_acceptance(TrahStepAcceptanceInput {
        previous_energy: -10.0,
        trial_energy: -10.009,
        previous_gradient: 0.1,
        trial_gradient: 0.04,
        predicted_reduction: 1.0e-2,
        step_norm: 0.4,
        trust_radius: 0.4,
        trust_radius_hit: true,
    });

    assert!(decision.accept);
    assert!(decision.ratio > 0.75);
    assert!(decision.next_trust_radius > 0.4);
}

#[test]
fn trah_trial_refreshes_fermi_occupations_from_post_step_fock() {
    let mut trial = ElectronicState::default();
    trial.nspin = 2;
    trial.nocc = 2.0;
    trial.nel = vec![1.0, 1.0];
    trial.coeff = vec![Array2::eye(2), Array2::eye(2)];
    trial.emo = vec![array![-0.01, 0.01], array![-0.01, 0.01]];
    trial.focc = vec![array![0.55, 0.45], array![0.55, 0.45]];
    trial.density = vec![Array2::zeros((2, 2)), Array2::zeros((2, 2))];
    trial.qat = vec![Array1::zeros(1), Array1::zeros(1)];
    trial.qsh = vec![Array1::zeros(1), Array1::zeros(1)];
    trial.dpat = vec![Array2::zeros((3, 1)), Array2::zeros((3, 1))];
    trial.qpat = vec![Array2::zeros((6, 1)), Array2::zeros((6, 1))];
    let frozen_alpha = trial.focc[0].clone();
    let frozen_beta = trial.focc[1].clone();
    let post_focks = vec![
        array![[-0.05, 0.0], [0.0, 0.05]],
        array![[-0.05, 0.0], [0.0, 0.05]],
    ];

    let changed =
        refresh_trah_trial_occupations_from_focks(&mut trial, &post_focks, 2, 0.05).unwrap();

    assert!(changed);
    assert_ne!(trial.focc[0], frozen_alpha);
    assert_ne!(trial.focc[1], frozen_beta);
    assert!((trial.focc[0].sum() - 1.0).abs() < 1.0e-12);
    assert!((trial.focc[1].sum() - 1.0).abs() < 1.0e-12);
}

fn assert_macrocycle_traces_close(
    lhs: &ScfMacrocycleTrace,
    rhs: &ScfMacrocycleTrace,
    tol: f64,
    label: &str,
) {
    assert_eq!(lhs.iteration, rhs.iteration, "{label} iteration");
    assert_eq!(lhs.diis_applied, rhs.diis_applied, "{label} DIIS flag");
    assert_eq!(
        lhs.diis_coefficients_accepted, rhs.diis_coefficients_accepted,
        "{label} DIIS coefficient acceptance flag"
    );
    assert_eq!(lhs.level_shift, rhs.level_shift, "{label} level shift");
    assert_close(label, lhs.energy, rhs.energy, tol);
    assert_close(label, lhs.delta_energy, rhs.delta_energy, tol);
    assert_close(label, lhs.density_rmsd, rhs.density_rmsd, tol);
    match (lhs.homo_lumo_gap, rhs.homo_lumo_gap) {
        (Some(a), Some(b)) => assert_close(label, a, b, tol),
        (None, None) => {}
        other => panic!("{label} HOMO-LUMO gap mismatch: {other:?}"),
    }

    match (lhs.diis_coeff_abs_sum, rhs.diis_coeff_abs_sum) {
        (Some(a), Some(b)) => assert_close(label, a, b, tol),
        (None, None) => {}
        other => panic!("{label} DIIS coefficient abs-sum mismatch: {other:?}"),
    }
    match (&lhs.diis_coefficients, &rhs.diis_coefficients) {
        (Some(a), Some(b)) => {
            assert_eq!(a.len(), b.len(), "{label} DIIS coefficient length");
            let diff = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(
                diff <= tol,
                "{label} DIIS coefficient max diff {diff:.3e} exceeds {tol:.3e}"
            );
        }
        (None, None) => {}
        other => panic!("{label} DIIS coefficient mismatch: {other:?}"),
    }

    for (left, right, name) in [
        (
            &lhs.mixer_source_vector,
            &rhs.mixer_source_vector,
            "mixer_source_vector",
        ),
        (
            &lhs.mixer_output_vector,
            &rhs.mixer_output_vector,
            "mixer_output_vector",
        ),
        (
            &lhs.mixer_residual_vector,
            &rhs.mixer_residual_vector,
            "mixer_residual_vector",
        ),
    ] {
        assert_eq!(left.len(), right.len(), "{label} {name} length");
        let diff = left
            .iter()
            .zip(right.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(
            diff <= tol,
            "{label} {name} max diff {diff:.3e} exceeds {tol:.3e}"
        );
    }

    let matrix_groups = [
        (&lhs.source_density, &rhs.source_density, "source_density"),
        (&lhs.source_dipoles, &rhs.source_dipoles, "source_dipoles"),
        (
            &lhs.source_quadrupoles_fortran,
            &rhs.source_quadrupoles_fortran,
            "source_quadrupoles_fortran",
        ),
        (&lhs.raw_fock, &rhs.raw_fock, "raw_fock"),
        (
            &lhs.raw_h1_delta_fock,
            &rhs.raw_h1_delta_fock,
            "raw_h1_delta_fock",
        ),
        (&lhs.diis_fock, &rhs.diis_fock, "diis_fock"),
        (&lhs.solved_fock, &rhs.solved_fock, "solved_fock"),
        (&lhs.density, &rhs.density, "density"),
    ];
    for (left, right, group) in matrix_groups {
        assert_eq!(left.len(), right.len(), "{label} {group} channel count");
        for (ispin, (left_matrix, right_matrix)) in left.iter().zip(right.iter()).enumerate() {
            let diff = max_abs_matrix_diff(left_matrix, right_matrix);
            assert!(
                diff <= tol,
                "{label} {group} spin {ispin} max diff {diff:.3e} exceeds {tol:.3e}"
            );
        }
    }

    let vector_groups = [
        (
            &lhs.source_atomic_charges,
            &rhs.source_atomic_charges,
            "source_atomic_charges",
        ),
        (
            &lhs.source_shell_charges,
            &rhs.source_shell_charges,
            "source_shell_charges",
        ),
        (&lhs.atomic_charges, &rhs.atomic_charges, "atomic_charges"),
        (&lhs.shell_charges, &rhs.shell_charges, "shell_charges"),
        (
            &lhs.orbital_energies,
            &rhs.orbital_energies,
            "orbital_energies",
        ),
        (&lhs.occupations, &rhs.occupations, "occupations"),
    ];
    for (left, right, group) in vector_groups {
        assert_eq!(left.len(), right.len(), "{label} {group} channel count");
        for (ispin, (left_vector, right_vector)) in left.iter().zip(right.iter()).enumerate() {
            assert_eq!(
                left_vector.len(),
                right_vector.len(),
                "{label} {group} spin {ispin} length"
            );
            let diff = left_vector
                .iter()
                .zip(right_vector.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                diff <= tol,
                "{label} {group} spin {ispin} max diff {diff:.3e} exceeds {tol:.3e}"
            );
        }
    }
}

fn water_structure_for_gxtb_trace() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

fn water_structure_for_gfn2_trace() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap()
}

fn water_cation_structure_for_gxtb_trace() -> Structure {
    let mut structure = water_structure_for_gxtb_trace();
    structure.total_charge = 1.0;
    structure.num_unpaired = 1;
    structure
}

fn stretched_hf_structure_for_gxtb_trace() -> Structure {
    const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;
    Structure::new(
        vec![Element::Hydrogen, Element::Fluorine],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 2.5 * BOHR_PER_ANGSTROM),
        ],
    )
    .unwrap()
}

fn fe3o4_pbc_structure_for_gxtb_trace() -> Structure {
    let lattice = Lattice::new(Matrix3::new(
        8.360999932267,
        0.0,
        0.0,
        0.0,
        8.360999932267,
        0.0,
        0.0,
        0.0,
        8.360999932267,
    ));
    let mut structure = Structure::new(
        vec![
            Element::Iron,
            Element::Iron,
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(4.1804999661335, 4.1804999661335, 4.1804999661335),
            Point3::new(2.09024998306675, 2.09024998306675, 2.09024998306675),
            Point3::new(1.045124991533375, 1.045124991533375, 3.135374974600125),
            Point3::new(3.135374974600125, 7.315874940733625, 1.045124991533375),
            Point3::new(7.315874940733625, 3.135374974600125, 7.315874940733625),
            Point3::new(5.225624957666875, 5.225624957666875, 5.225624957666875),
        ],
    )
    .unwrap();
    structure.lattice = Some(lattice);
    structure.periodic = PeriodicBoundary::Bulk;
    structure.num_unpaired = 4;
    structure
}

fn prepare_gxtb_trace_state(
    structure: &Structure,
) -> (BasisSet, CoreHamiltonian, PreparedSinglepointScfState) {
    let model = Model::from_gxtb_tables(structure).expect("build g-xTB model");
    prepare_model_trace_state(structure, model)
}

fn prepare_model_trace_state(
    structure: &Structure,
    model: Model,
) -> (BasisSet, CoreHamiltonian, PreparedSinglepointScfState) {
    let components = model
        .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
        .expect("prepare g-xTB pre-SCF components");
    let basis = components.acp_basis.clone();
    let h0 = CoreHamiltonian::new_gxtb(structure, &basis).expect("build g-xTB H0");
    let cn = components.state.coordination_numbers().internal().to_vec();

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(cn));
    prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
    prepared
        .prepare(structure, &basis, &h0, None)
        .expect("prepare g-xTB SCF runtime");
    prepared
        .set_gxtb_self_consistent_dispersion(
            Some(D4Dispersion::from_gxtb(structure)),
            structure,
        )
        .expect("prepare trace-only g-xTB D4 cache");
    (basis, h0, prepared)
}

fn read_periodic_parity_structure_for_scf_driver(filename: &str) -> Structure {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems");
    path.push(filename);
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom)
        .unwrap_or_else(|err| panic!("read {filename}: {err}"));
    assert_ne!(
        structure.periodic,
        PeriodicBoundary::None,
        "{filename} must be parsed as a periodic fixture"
    );
    structure
}

fn prepare_gfn2_trace_state(
    structure: &Structure,
) -> (
    BasisSet,
    CoreHamiltonian,
    EffectiveCoulomb,
    PreparedSinglepointScfState,
) {
    let basis = BasisSet::new_gfn2(structure).expect("build GFN2 basis");
    let h0 = CoreHamiltonian::new_gfn2(structure, &basis).expect("build GFN2 H0");
    let mut coulomb_model = EffectiveCoulomb::from_gfn2(structure);
    if structure.periodic != PeriodicBoundary::None {
        coulomb_model
            .enable_periodic(structure, 1.0e-6)
            .expect("enable GFN2 PBC Coulomb model");
    }
    let mut prepared = PreparedSinglepointScfState::default();
    prepared
        .prepare(structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF runtime");
    (basis, h0, coulomb_model, prepared)
}

fn deterministic_sigma_probe_step(problem: &OrbitalRotationProblem) -> Array1<f64> {
    let mut step = Array1::<f64>::zeros(problem.layout.len());
    if step.len() == 1 {
        step[0] = 1.0;
        return step;
    }
    for (idx, value) in step.iter_mut().enumerate() {
        let bucket = ((idx.wrapping_mul(37).wrapping_add(11)) % 23) as f64;
        *value = (bucket - 11.0) / 11.0;
    }
    let norm = vector_norm(step.view());
    assert!(
        norm.is_finite() && norm > 0.0,
        "sigma probe step must be finite and nonzero"
    );
    step.mapv_inplace(|value| value / norm);
    step
}

#[allow(clippy::too_many_arguments)]
fn gfn2_trial_orbital_gradient_vector(
    base_wfn: &ElectronicState,
    reference: &OrbitalUpdateReference,
    focks: &[Array2<f64>],
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb_model: &EffectiveCoulomb,
    spin_polarization: Option<&SpinPolarization>,
    geometry: ScfProblem<'_>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    trah_settings: ScfTrahSettings,
) -> Result<Array1<f64>> {
    let nspin = base_wfn.nspin.max(1);
    assert_eq!(focks.len(), nspin);
    let mut trial_wfn = trah_trial_wavefunction_from_step(
        base_wfn,
        reference,
        focks,
        problem,
        step,
        nspin,
        trah_settings,
    )?;
    trial_wfn.refresh_mulliken_channels_from_integrals_precomputed(
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
    );
    let mut local_shell_cache = ShellCoulombCache::new(coulomb_model, structure, basis)?;
    let post_build = build_raw_focks_for_wavefunction(
        &trial_wfn,
        hamiltonian,
        true,
        false,
        structure,
        basis,
        &geometry.h0_matrix,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        Some(coulomb_model),
        Some(&mut local_shell_cache),
        spin_polarization,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        third_order,
        multipole,
        None,
        false,
        None,
        None,
        None,
        None,
    )?;
    let trial_reference = capture_orbital_update_reference(&trial_wfn)
        .expect("trial wavefunction should carry orbital occupations");
    let trial_nspin = trial_wfn.nspin.max(1);
    assert_eq!(post_build.focks.len(), trial_nspin);
    Ok(OrbitalRotationProblem::build(
        &post_build.focks,
        &trial_reference.coefficients,
        &trial_reference.energies,
        &trial_reference.occupations,
        trial_nspin,
        trah_settings.min_gap,
    )?
    .gradient)
}

fn fixed_fock_trial_orbital_gradient_vector(
    base_wfn: &ElectronicState,
    reference: &OrbitalUpdateReference,
    focks: &[Array2<f64>],
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    trah_settings: ScfTrahSettings,
) -> Result<Array1<f64>> {
    let nspin = base_wfn.nspin.max(1);
    assert_eq!(focks.len(), nspin);
    let trial_wfn = trah_trial_wavefunction_from_step(
        base_wfn,
        reference,
        focks,
        problem,
        step,
        nspin,
        trah_settings,
    )?;
    let trial_reference = capture_orbital_update_reference(&trial_wfn)
        .expect("trial wavefunction should carry orbital occupations");
    Ok(OrbitalRotationProblem::build(
        focks,
        &trial_reference.coefficients,
        &trial_reference.energies,
        &trial_reference.occupations,
        nspin,
        trah_settings.min_gap,
    )?
    .gradient)
}

fn assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
    label: &str,
    filename: &str,
    num_unpaired: usize,
) {
    let mut structure = read_periodic_parity_structure_for_scf_driver(filename);
    structure.num_unpaired = num_unpaired;
    let (basis, h0, coulomb_model, mut prepared) = prepare_gfn2_trace_state(&structure);
    let spin_polarization = SpinPolarization::new(&structure, &basis);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        Some(&spin_polarization),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .unwrap_or_else(|err| panic!("run one-cycle {label} GFN2 baseline: {err}"));
    let cn = prepared.cn();
    let geometry = prepared
        .geometry()
        .expect("prepared GFN2 geometry cache should be present");
    let gfn2 = prepared
        .gfn2_runtime()
        .expect("prepared GFN2 runtime should be present");
    let multipole = Some(&gfn2.multipole);
    let third_order = Some(&gfn2.third_order);
    let mut base_shell_cache = ShellCoulombCache::new(&coulomb_model, &structure, &basis)
        .expect("build base GFN2 shell Coulomb cache");
    let base_build = build_raw_focks_for_wavefunction(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.h0_matrix,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        Some(&coulomb_model),
        Some(&mut base_shell_cache),
        Some(&spin_polarization),
        None,
        None,
        None,
        None,
        None,
        None,
        cn,
        third_order,
        multipole,
        None,
        false,
        None,
        None,
        None,
        None,
    )
    .unwrap_or_else(|err| panic!("build consistent {label} base Fock: {err}"));
    let reference = capture_orbital_update_reference(&result.wavefunction)
        .expect("baseline wavefunction should carry orbital occupations");
    let nspin = result.wavefunction.nspin.max(1);
    assert_eq!(base_build.focks.len(), nspin);
    let problem = OrbitalRotationProblem::build(
        &base_build.focks,
        &reference.coefficients,
        &reference.energies,
        &reference.occupations,
        nspin,
        1.0e-6,
    )
    .unwrap_or_else(|err| panic!("build {label} orbital response problem: {err}"));
    assert!(
        !problem.layout.is_empty(),
        "{label} should expose occupied-virtual TRAH pairs"
    );
    let step = deterministic_sigma_probe_step(&problem);
    reset_trah_ao_sigma_fd_fock_builds();
    let mut ao_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        Some(&coulomb_model),
        Some(&spin_polarization),
        None,
        None,
        None,
        None,
        cn,
        third_order,
        multipole,
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .unwrap_or_else(|err| panic!("construct {label} AO sigma response: {err}"));
    let density_response = problem
        .density_response(step.view())
        .unwrap_or_else(|err| panic!("build {label} density response: {err}"));
    assert!(
        ao_response
            .analytic_gfn2_response_focks(&problem, &density_response)
            .unwrap_or_else(|err| panic!("build {label} analytic response Focks: {err}"))
            .is_some(),
        "{label} GFN2 PBC TRAH AO sigma should have an analytic response path"
    );
    let response_focks = ao_response
        .response_focks(&problem, step.view())
        .unwrap_or_else(|err| panic!("build {label} AO response Focks: {err}"));
    assert_eq!(
        trah_ao_sigma_fd_fock_builds(),
        0,
        "{label} GFN2 PBC TRAH AO sigma should use the analytic response path"
    );
    let response_fock_norm = response_focks
        .iter()
        .flat_map(|fock| fock.iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let sigma = problem
        .sigma_from_response_focks(step.view(), &response_focks)
        .unwrap_or_else(|err| panic!("project {label} AO sigma vector: {err}"));
    let diagonal_sigma = &problem.hessian_diagonal * &step;
    let response_sigma = &sigma - &diagonal_sigma;
    let trah_settings = ScfTrahSettings {
        orbital_update: ScfTrahOrbitalUpdate::Cayley,
        inactive_mos: ScfTrahInactiveMOs::NotSet,
        ..ScfTrahSettings::default()
    };
    let epsilon = 1.0e-4;
    let plus_step = step.mapv(|value| epsilon * value);
    let minus_step = step.mapv(|value| -epsilon * value);
    let plus_gradient = gfn2_trial_orbital_gradient_vector(
        &result.wavefunction,
        &reference,
        &base_build.focks,
        &problem,
        plus_step.view(),
        &structure,
        &basis,
        &h0,
        &coulomb_model,
        Some(&spin_polarization),
        geometry,
        third_order,
        multipole,
        trah_settings,
    )
    .unwrap_or_else(|err| panic!("finite-difference plus gradient for {label}: {err}"));
    let minus_gradient = gfn2_trial_orbital_gradient_vector(
        &result.wavefunction,
        &reference,
        &base_build.focks,
        &problem,
        minus_step.view(),
        &structure,
        &basis,
        &h0,
        &coulomb_model,
        Some(&spin_polarization),
        geometry,
        third_order,
        multipole,
        trah_settings,
    )
    .unwrap_or_else(|err| panic!("finite-difference minus gradient for {label}: {err}"));
    let finite_difference =
        (&plus_gradient - &minus_gradient).mapv(|value| value / (2.0 * epsilon));
    let fixed_plus_gradient = fixed_fock_trial_orbital_gradient_vector(
        &result.wavefunction,
        &reference,
        &base_build.focks,
        &problem,
        plus_step.view(),
        trah_settings,
    )
    .unwrap_or_else(|err| panic!("fixed-Fock plus gradient for {label}: {err}"));
    let fixed_minus_gradient = fixed_fock_trial_orbital_gradient_vector(
        &result.wavefunction,
        &reference,
        &base_build.focks,
        &problem,
        minus_step.view(),
        trah_settings,
    )
    .unwrap_or_else(|err| panic!("fixed-Fock minus gradient for {label}: {err}"));
    let fixed_fock_finite_difference =
        (&fixed_plus_gradient - &fixed_minus_gradient).mapv(|value| value / (2.0 * epsilon));
    let diagonal_diff_norm = vector_norm((&diagonal_sigma - &fixed_fock_finite_difference).view());
    let max_abs = sigma
        .iter()
        .zip(finite_difference.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    let sigma_norm_raw = vector_norm(sigma.view());
    let fd_norm_raw = vector_norm(finite_difference.view());
    let sigma_norm = sigma_norm_raw.max(1.0);
    let fd_norm = fd_norm_raw.max(1.0);
    let diff_norm = vector_norm((&sigma - &finite_difference).view());
    let dot = sigma.dot(&finite_difference);
    let cosine = dot / (sigma_norm * fd_norm);
    let relative = max_abs / sigma_norm;
    let relative_l2 = diff_norm / sigma_norm.max(fd_norm);
    assert!(
        max_abs <= 5.0e-4 || (relative <= 5.0e-3 && relative_l2 <= 5.0e-2),
        "{label} TRAH AO sigma mismatch vs finite-difference gradient: max_abs={max_abs:.3e}, relative={relative:.3e}, relative_l2={relative_l2:.3e}, sigma_norm={sigma_norm_raw:.3e}, fd_norm={fd_norm_raw:.3e}, diag_norm={:.3e}, fixed_fd_norm={:.3e}, diag_diff_norm={diagonal_diff_norm:.3e}, response_norm={:.3e}, response_fock_norm={response_fock_norm:.3e}, diff_norm={diff_norm:.3e}, cosine={cosine:.6e}",
        vector_norm(diagonal_sigma.view()),
        vector_norm(fixed_fock_finite_difference.view()),
        vector_norm(response_sigma.view())
    );
}

#[test]
fn zero_temperature_range_i_requests_only_occupied_sygvd_prefix() {
    assert_eq!(range_i_initial_iu(5.0, 0.0, 16, ScfEigensolver::Sygvd), 5);
    assert_eq!(range_i_initial_iu(5.2, 0.0, 16, ScfEigensolver::Sygvd), 6);
    assert_eq!(range_i_initial_iu(5.0, 0.0, 16, ScfEigensolver::Sygvr), 7);
    assert_eq!(
        range_i_initial_iu(5.0, 300.0, 16, ScfEigensolver::Sygvd),
        13
    );
}

#[test]
fn test_unrestricted_eigenvalue_scaling_matches_doubled_matrix_solve() {
    let overlap = Array2::from_shape_vec(
        (3, 3),
        vec![1.0, 0.08, 0.02, 0.08, 1.0, -0.04, 0.02, -0.04, 1.0],
    )
    .unwrap();
    let hamiltonian = Array2::from_shape_vec(
        (3, 3),
        vec![-0.7, 0.04, -0.02, 0.04, -0.2, 0.03, -0.02, 0.03, 0.4],
    )
    .unwrap();

    let mut doubled_solver =
        GeneralizedEigenSolver::with_algorithm(3, ScfEigensolver::Sygvd).unwrap();
    doubled_solver.prepare_overlap(&overlap).unwrap();
    let mut doubled_hamiltonian = hamiltonian.mapv(|value| 2.0 * value);
    let mut doubled_eigenvalues = Array1::zeros(3);
    let mut doubled_vectors = Array2::zeros((3, 3));
    doubled_solver
        .solve_into_prepared_in_place(
            &mut doubled_hamiltonian,
            &overlap,
            &mut doubled_eigenvalues,
            &mut doubled_vectors,
        )
        .unwrap();

    let mut scaled_solver =
        GeneralizedEigenSolver::with_algorithm(3, ScfEigensolver::Sygvd).unwrap();
    scaled_solver.prepare_overlap(&overlap).unwrap();
    let mut scaled_hamiltonian = hamiltonian.clone();
    let mut scaled_eigenvalues = Array1::zeros(3);
    let mut scaled_vectors = Array2::zeros((3, 3));
    scaled_solver
        .solve_into_prepared_in_place(
            &mut scaled_hamiltonian,
            &overlap,
            &mut scaled_eigenvalues,
            &mut scaled_vectors,
        )
        .unwrap();
    scale_half_exposed_unrestricted_solver_eigenvalues(&mut scaled_eigenvalues, true);

    for i in 0..3 {
        assert_close(
            "scaled unrestricted eigenvalue",
            scaled_eigenvalues[i],
            doubled_eigenvalues[i],
            1.0e-11,
        );
    }
    let scaled_projector = scaled_vectors.dot(&scaled_vectors.t());
    let doubled_projector = doubled_vectors.dot(&doubled_vectors.t());
    for (actual, expected) in scaled_projector.iter().zip(doubled_projector.iter()) {
        assert!((actual - expected).abs() < 1.0e-11);
    }
}

#[test]
fn test_scf_iteration() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let settings = ScfSettings::default();

    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
    assert_eq!(result.status, ConvergenceStatus::FullyConverged);
    assert!(result.iterations <= settings.convergence.max_iter);
}

#[test]
fn initial_moment_seed_never_overwrites_in_memory_or_file_restart() {
    assert!(!should_apply_initial_magnetic_moment_seed(
        true,
        &InitialGuess::Sad
    ));
    assert!(!should_apply_initial_magnetic_moment_seed(
        false,
        &InitialGuess::Restart {
            path: "state.npz".to_string(),
        }
    ));
    assert!(should_apply_initial_magnetic_moment_seed(
        false,
        &InitialGuess::Sad
    ));
}

#[test]
fn gxtb_shell_tb_runtime_participates_in_driver_potential_mixing_and_energy() {
    let _env_lock = crate::scf::test_env::gxtb_env_guard();

    let structure = water_structure_for_gfn2_trace();
    let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
    let components = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare finite g-xTB components");
    let basis = components.acp_basis.clone();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let coordination_numbers = components.state.coordination_numbers().internal().to_vec();
    let mut restart = ElectronicState::new(&basis, &structure).unwrap();
    let atom_charges = array![0.15, -0.05, -0.10];
    let mut shell_charges = Array1::<f64>::zeros(basis.nsh);
    for (shell, atom) in basis.sh2at.iter().copied().enumerate() {
        shell_charges[shell] = atom_charges[atom] / basis.nsh_at[atom] as f64;
    }
    restart.qat[0] = atom_charges;
    restart.qsh[0] = shell_charges;

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.mixer = MixerSettings::None;
    settings.initial_guess = InitialGuess::Restart {
        path: "in-memory".to_string(),
    };
    settings.restart_wfn = Some(restart.clone());

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(coordination_numbers.to_vec()));
    prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
    prepared
        .prepare(&structure, &basis, &h0, None)
        .expect("prepare g-xTB SCF geometry");
    let prepared_h0_matrix;
    {
        let geometry = prepared.geometry().expect("prepared g-xTB geometry");
        let gxtb = prepared
            .gxtb_runtime()
            .expect("prepared g-xTB runtime should be present");
        let gxtb_aes = Some(&gxtb.aes);
        let gxtb_spin = Some(&gxtb.spin_polarization);
        let gxtb_model = Some(&gxtb.model);
        let gxtb_model_cache = Some(&gxtb.model_cache);
        let dense_exchange = gxtb.dense_fock.as_deref();
        let gxtb_dispersion = gxtb.dispersion.as_ref();
        prepared_h0_matrix = geometry.h0_matrix.clone();
        assert!(
            gxtb_aes.is_some(),
            "prepared g-xTB SCF state should install AES"
        );
        assert!(
            gxtb_spin.is_some(),
            "prepared g-xTB SCF state should install spin-polarization"
        );
        assert!(
            dense_exchange.is_some(),
            "prepared g-xTB SCF state should install default MFX/OFX dense exchange"
        );
        assert!(
            gxtb_model.is_some(),
            "prepared g-xTB SCF state should install repulsion model"
        );
        assert!(
            gxtb_model_cache.is_some(),
            "prepared g-xTB SCF state should install repulsion cache"
        );
        assert!(
            gxtb_dispersion.is_some(),
            "recovered binary D4 dispersion should be installed in the default g-xTB SCF hook"
        );
    }
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for shell-TB isolation test");

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one g-xTB shell-TB SCF iteration");

    let mut expected_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let gxtb_aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
        &structure,
        &coordination_numbers,
    )
    .unwrap();
    let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);
    let mut expected_multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_coulomb(
        &h0,
        &restart,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        Some(&gxtb_aes),
        Some(&coordination_numbers),
        None,
        None,
        &mut expected_scratch.scc_potential,
        &mut expected_multipole_input,
    )
    .unwrap();
    expected_runtime
        .add_potential_into(
            &structure,
            &basis,
            &restart,
            &mut expected_scratch.scc_potential,
        )
        .unwrap();
    let mut expected_repulsion_cache = model.new_cache();
    let mut expected_repulsion_vat = vec![0.0; structure.natoms];
    model
        .repulsion_charge_potential_from_pre_scf_state_with_charges(
            &components.state,
            restart.qat[0].as_slice().unwrap(),
            &mut expected_repulsion_cache,
            &mut expected_repulsion_vat,
        )
        .unwrap();
    for (iat, value) in expected_repulsion_vat.iter().copied().enumerate() {
        expected_scratch.scc_potential.vat[[iat, 0]] += value;
    }
    prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

    for ish in 0..basis.nsh {
        assert_close(
            "driver g-xTB shell-TB final shell potential",
            result.final_potential.vsh[[ish, 0]],
            expected_scratch.scc_potential.vsh[[ish, 0]],
            1.0e-12,
        );
    }

    let geometry = build_scf_geometry_cache(
        &h0,
        &basis,
        &structure,
        Some(&coordination_numbers),
        None,
        None,
    )
    .unwrap();
    let geometry = geometry.as_problem();
    let mut base_multipole_input = MultipoleInputScratch::default();
    let base_energy = compute_scf_energy_fortran(
        1,
        &prepared_h0_matrix,
        &result.wavefunction,
        &h0,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        None,
        Some(&gxtb_aes),
        None,
        None,
        None,
        Some(&coordination_numbers),
        None,
        None,
        true,
        result.wavefunction.kt,
        None,
        None,
        None,
        &mut base_multipole_input,
        None,
        None,
        0.0,
    )
    .unwrap();
    let mut energy_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let shell_tb_energy = energy_runtime.energy(&basis, &result.wavefunction).unwrap();
    let mut dense_exchange =
        ExchangeFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
    let dense_exchange_energy = dense_exchange
        .energy(DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &geometry.integrals.overlap,
            density: &result.wavefunction.density,
            nspin: result.wavefunction.nspin,
            charge_shell_charges: result
                .wavefunction
                .qsh
                .first()
                .map(|charges| charges.view()),
        })
        .unwrap();
    let mut repulsion_energy_cache = model.new_cache();
    let repulsion_energy = model
        .repulsion_energy(
            RepulsionInput {
                positions: components.state.positions(),
                translations: components.state.translations(),
                coordination_numbers: components.state.coordination_numbers().internal(),
                charges: result.wavefunction.qat[0].as_slice().unwrap(),
            },
            &mut repulsion_energy_cache,
        )
        .unwrap();
    assert_close(
        "driver g-xTB shell-TB + dense exchange + repulsion SCF energy",
        result.energy,
        base_energy + shell_tb_energy.total + dense_exchange_energy + repulsion_energy,
        1.0e-12,
    );
}

#[test]
fn gxtb_released_repulsion_owner_writes_current_charge_potential() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
    let components = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare finite g-xTB components");
    let basis = components.acp_basis.clone();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let coordination_numbers = components.state.coordination_numbers().internal().to_vec();

    let mut restart = ElectronicState::new(&basis, &structure).unwrap();
    restart.initialize_occupation(reference_electron_count(&h0, &basis, &structure), 1);
    restart.qat[0] = array![
        -0.46107681143380896,
        0.23053840571690604,
        0.23053840571690604
    ];

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.mixer = MixerSettings::None;
    settings.initial_guess = InitialGuess::Restart {
        path: "in-memory".to_string(),
    };
    settings.restart_wfn = Some(restart.clone());

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(coordination_numbers.clone()));
    prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
    prepared
        .prepare(&structure, &basis, &h0, None)
        .expect("prepare g-xTB SCF geometry");
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for repulsion isolation test");

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one g-xTB repulsion SCF iteration");

    let mut expected_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);
    let mut expected_multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_coulomb(
        &h0,
        &restart,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        None,
        Some(&coordination_numbers),
        None,
        None,
        &mut expected_scratch.scc_potential,
        &mut expected_multipole_input,
    )
    .unwrap();
    expected_runtime
        .add_potential_into(
            &structure,
            &basis,
            &restart,
            &mut expected_scratch.scc_potential,
        )
        .unwrap();
    let mut repulsion_cache = model.new_cache();
    let mut repulsion_vat = vec![0.0; structure.natoms];
    model
        .repulsion_charge_potential_from_pre_scf_state_with_charges(
            &components.state,
            restart.qat[0].as_slice().unwrap(),
            &mut repulsion_cache,
            &mut repulsion_vat,
        )
        .expect("evaluate current-charge g-xTB repulsion potential");
    for (iat, value) in repulsion_vat.iter().copied().enumerate() {
        expected_scratch.scc_potential.vat[[iat, 0]] += value;
    }
    prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

    for iat in 0..structure.natoms {
        assert_close(
            "driver g-xTB repulsion atom potential",
            result.final_potential.vat[[iat, 0]],
            expected_scratch.scc_potential.vat[[iat, 0]],
            1.0e-12,
        );
    }
    for ish in 0..basis.nsh {
        assert_close(
            "driver g-xTB repulsion shell potential",
            result.final_potential.vsh[[ish, 0]],
            expected_scratch.scc_potential.vsh[[ish, 0]],
            1.0e-12,
        );
    }

    let mut energy_cache = model.new_cache();
    let repulsion_energy = model
        .repulsion_energy(
            RepulsionInput {
                positions: components.state.positions(),
                translations: components.state.translations(),
                coordination_numbers: components.state.coordination_numbers().internal(),
                charges: result.wavefunction.qat[0].as_slice().unwrap(),
            },
            &mut energy_cache,
        )
        .unwrap();
    assert!(
        repulsion_energy.is_finite() && repulsion_energy.abs() > 1.0e-8,
        "driver g-xTB live repulsion scalar must be finite and nonzero"
    );
}

#[test]
fn gxtb_spin_polarization_participates_in_driver_potential_and_energy() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let coordination_numbers = [0.4, 0.7];
    let mut restart = ElectronicState::new(&basis, &structure).unwrap();
    restart.initialize_occupation(structure.nelectrons(), 2);
    restart.qat[0] = array![0.10, -0.10];
    restart.qsh[0] = array![0.10, -0.10];
    restart.qsh[1] = array![0.20, -0.05];

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.mixer = MixerSettings::None;
    settings.initial_guess = InitialGuess::Restart {
        path: "in-memory".to_string(),
    };
    settings.restart_wfn = Some(restart.clone());

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(coordination_numbers.to_vec()));
    prepared
        .prepare(&structure, &basis, &h0, None)
        .expect("prepare g-xTB SCF geometry");
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for spin-polarization isolation test");
    let generic_spin_request = SpinPolarization::new(&structure, &basis);

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&generic_spin_request),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one spin-polarized g-xTB SCF iteration");

    let gxtb_spin =
        spin::Polarization::from_gxtb_tables(&structure, &basis).expect("build g-xTB spin");
    let mut expected_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let gxtb_aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
        &structure,
        &coordination_numbers,
    )
    .unwrap();
    let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 2);
    let mut expected_multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_coulomb(
        &h0,
        &restart,
        &structure,
        &basis,
        None,
        None,
        None,
        Some(&gxtb_spin),
        Some(&gxtb_aes),
        Some(&coordination_numbers),
        None,
        None,
        &mut expected_scratch.scc_potential,
        &mut expected_multipole_input,
    )
    .unwrap();
    expected_runtime
        .add_potential_into(
            &structure,
            &basis,
            &restart,
            &mut expected_scratch.scc_potential,
        )
        .unwrap();
    {
        if let Some(gxtb) = prepared.gxtb_runtime_mut() {
            if let Some(components) = gxtb.pre_scf_components.as_deref() {
                let model = &gxtb.model;
                let cache = &mut gxtb.model_cache;
                let mut vat = expected_scratch.scc_potential.vat.column_mut(0);
                model
                    .repulsion_charge_potential_from_pre_scf_state_with_charges(
                        &components.state,
                        restart.qat[0].as_slice().unwrap(),
                        cache,
                        vat.as_slice_mut().unwrap(),
                    )
                    .unwrap();
            }
        }
    }
    prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

    for ish in 0..basis.nsh {
        assert_close(
            "driver g-xTB spin final shell potential",
            result.final_potential.vsh[[ish, 1]],
            expected_scratch.scc_potential.vsh[[ish, 1]],
            1.0e-12,
        );
    }

    let geometry = build_scf_geometry_cache(
        &h0,
        &basis,
        &structure,
        Some(&coordination_numbers),
        None,
        None,
    )
    .unwrap();
    let geometry = geometry.as_problem();
    let mut base_multipole_input = MultipoleInputScratch::default();
    let base_energy = compute_scf_energy_fortran(
        1,
        &geometry.h0_matrix,
        &result.wavefunction,
        &h0,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        None,
        Some(&gxtb_aes),
        None,
        None,
        None,
        Some(&coordination_numbers),
        None,
        None,
        true,
        result.wavefunction.kt,
        None,
        None,
        None,
        &mut base_multipole_input,
        None,
        None,
        0.0,
    )
    .unwrap();
    let mut shell_tb_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let shell_tb_energy = shell_tb_runtime
        .energy(&basis, &result.wavefunction)
        .unwrap();
    let mut dense_exchange =
        ExchangeFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
    let dense_exchange_energy = dense_exchange
        .energy(DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &geometry.integrals.overlap,
            density: &result.wavefunction.density,
            nspin: result.wavefunction.nspin,
            charge_shell_charges: result
                .wavefunction
                .qsh
                .first()
                .map(|charges| charges.view()),
        })
        .unwrap();
    let spin_energy = gxtb_spin.energy(&result.wavefunction).unwrap();
    assert_close(
        "driver g-xTB shell-TB + dense exchange + spin SCF energy",
        result.energy,
        base_energy + shell_tb_energy.total + dense_exchange_energy + spin_energy,
        1.0e-12,
    );
}

#[test]
fn prepared_gxtb_d4srev_dispersion_participates_in_driver_energy_when_nonzero() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let coordination_numbers = [0.4, 0.7];
    let mut restart = ElectronicState::new(&basis, &structure).unwrap();
    restart.qat[0] = array![0.15, -0.15];
    restart.qsh[0] = array![0.15, -0.15];

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.mixer = MixerSettings::None;
    settings.initial_guess = InitialGuess::Restart {
        path: "in-memory".to_string(),
    };
    settings.restart_wfn = Some(restart);

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(coordination_numbers.to_vec()));
    prepared
        .prepare(&structure, &basis, &h0, None)
        .expect("prepare g-xTB SCF geometry");
    prepared
        .set_gxtb_self_consistent_dispersion(Some(D4Dispersion::from_gxtb(&structure)), &structure)
        .expect("install nonzero D4S-rev probe");

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one g-xTB D4S-rev SCF iteration");

    let geometry = build_scf_geometry_cache(
        &h0,
        &basis,
        &structure,
        Some(&coordination_numbers),
        None,
        None,
    )
    .unwrap();
    let geometry = geometry.as_problem();
    let gxtb_aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
        &structure,
        &coordination_numbers,
    )
    .unwrap();
    let mut base_multipole_input = MultipoleInputScratch::default();
    let base_energy = compute_scf_energy_fortran(
        1,
        &geometry.h0_matrix,
        &result.wavefunction,
        &h0,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        None,
        Some(&gxtb_aes),
        None,
        None,
        None,
        Some(&coordination_numbers),
        None,
        None,
        true,
        result.wavefunction.kt,
        None,
        None,
        None,
        &mut base_multipole_input,
        None,
        None,
        0.0,
    )
    .unwrap();
    let mut shell_tb_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let shell_tb_energy = shell_tb_runtime
        .energy(&basis, &result.wavefunction)
        .unwrap();
    let mut dense_exchange =
        ExchangeFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
    let dense_exchange_energy = dense_exchange
        .energy(DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &geometry.integrals.overlap,
            density: &result.wavefunction.density,
            nspin: result.wavefunction.nspin,
            charge_shell_charges: result
                .wavefunction
                .qsh
                .first()
                .map(|charges| charges.view()),
        })
        .unwrap();
    let d4 = D4Dispersion::from_gxtb(&structure);
    let mut d4_cache = ContainerCache::new();
    d4.update(&structure, &mut d4_cache)
        .expect("update expected full D4S-rev cache");
    let dispersion_energy = d4
        .scf_energy(&structure, &mut d4_cache, &result.wavefunction)
        .expect("evaluate expected full D4S-rev energy");
    assert!(
        dispersion_energy.abs() > 1.0e-12,
        "full D4S-rev probe should be observable in the driver energy"
    );
    assert_close(
        "prepared g-xTB D4S-rev SCF energy",
        result.energy,
        base_energy + shell_tb_energy.total + dense_exchange_energy + dispersion_energy,
        1.0e-12,
    );
}

#[derive(Default)]
struct DenseProbeState {
    fock_calls: usize,
    energy_calls: usize,
    before_01: f64,
    after_01: f64,
    add_fock_shell_charges: Vec<f64>,
    energy_shell_charges: Vec<f64>,
}

struct ProbeDenseFock {
    matrix: Array2<f64>,
    energy: f64,
    state: Rc<RefCell<DenseProbeState>>,
}

impl DenseFockContribution for ProbeDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<f64>]) -> Result<()> {
        let channel = fock
            .first_mut()
            .ok_or_else(|| Error::InvalidInput("probe needs one Fock channel".to_string()))?;
        let mut state = self.state.borrow_mut();
        state.fock_calls += 1;
        state.add_fock_shell_charges = input
            .charge_shell_charges
            .ok_or_else(|| Error::InvalidInput("probe needs live shell charges".to_string()))?
            .to_vec();
        state.before_01 = channel[[0, 1]];
        *channel += &self.matrix;
        state.after_01 = channel[[0, 1]];
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<f64> {
        let mut state = self.state.borrow_mut();
        state.energy_calls += 1;
        state.energy_shell_charges = input
            .charge_shell_charges
            .ok_or_else(|| Error::InvalidInput("probe needs live shell charges".to_string()))?
            .to_vec();
        Ok(self.energy)
    }
}

struct LinearDensityDenseFock {
    scale: f64,
    calls: Rc<RefCell<usize>>,
}

impl DenseFockContribution for LinearDensityDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<f64>]) -> Result<()> {
        *self.calls.borrow_mut() += 1;
        let nspin = input.nspin.max(1).min(fock.len()).min(input.density.len());
        for (channel, density) in fock.iter_mut().zip(input.density.iter()).take(nspin) {
            channel.scaled_add(self.scale, density);
        }
        Ok(())
    }

    fn energy(&mut self, _input: DenseFockInput<'_>) -> Result<f64> {
        Ok(0.0)
    }
}

#[test]
fn dense_fock_contribution_participates_in_driver_fock_and_energy() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let coordination_numbers = [0.4, 0.7];
    let mut restart = ElectronicState::new(&basis, &structure).unwrap();
    restart.qat[0] = array![0.10, -0.10];
    restart.qsh[0] = array![0.10, -0.10];

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.mixer = MixerSettings::None;
    settings.initial_guess = InitialGuess::Restart {
        path: "in-memory".to_string(),
    };
    settings.restart_wfn = Some(restart);

    let dense_matrix = array![[0.0, 0.037], [0.037, -0.011]];
    let dense_energy = -0.0042;
    let dense_state = Rc::new(RefCell::new(DenseProbeState::default()));
    let dense = ProbeDenseFock {
        matrix: dense_matrix.clone(),
        energy: dense_energy,
        state: Rc::clone(&dense_state),
    };

    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(coordination_numbers.to_vec()));
    prepared.set_dense_fock_contribution(Some(Box::new(dense)));
    prepared
        .prepare(&structure, &basis, &h0, None)
        .expect("prepare dense-Fock SCF geometry");
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for dense-Fock isolation test");

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one dense-Fock SCF iteration");

    let state = dense_state.borrow();
    assert_eq!(state.fock_calls, 1, "dense Fock add_fock call count");
    assert_eq!(state.energy_calls, 1, "dense Fock energy call count");
    assert_eq!(
        state.add_fock_shell_charges,
        vec![0.10, -0.10],
        "dense Fock add_fock should see the live charge-channel shell charges"
    );
    assert_eq!(
        state.energy_shell_charges.len(),
        basis.nsh,
        "dense Fock energy should receive a shell-charge vector"
    );
    for ish in 0..basis.nsh {
        assert_close(
            "dense Fock energy live shell charge",
            state.energy_shell_charges[ish],
            result.wavefunction.qsh[0][ish],
            1.0e-12,
        );
    }
    assert_close(
        "dense Fock off-diagonal matrix increment",
        state.after_01 - state.before_01,
        dense_matrix[[0, 1]],
        1.0e-12,
    );

    let geometry = build_scf_geometry_cache(
        &h0,
        &basis,
        &structure,
        Some(&coordination_numbers),
        None,
        None,
    )
    .unwrap();
    let geometry = geometry.as_problem();
    let mut base_multipole_input = MultipoleInputScratch::default();
    let gxtb_aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
        &structure,
        &coordination_numbers,
    )
    .unwrap();
    let base_energy = compute_scf_energy_fortran(
        1,
        &geometry.h0_matrix,
        &result.wavefunction,
        &h0,
        &structure,
        &basis,
        None,
        None,
        None,
        None,
        None,
        Some(&gxtb_aes),
        None,
        None,
        None,
        Some(&coordination_numbers),
        None,
        None,
        true,
        result.wavefunction.kt,
        None,
        None,
        None,
        &mut base_multipole_input,
        None,
        None,
        0.0,
    )
    .unwrap();
    let mut shell_tb_runtime =
        Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers).unwrap();
    let shell_tb_energy = shell_tb_runtime
        .energy(&basis, &result.wavefunction)
        .unwrap();
    assert_close(
        "driver dense-Fock + shell-TB SCF energy",
        result.energy,
        base_energy + dense_energy + shell_tb_energy.total,
        1.0e-12,
    );
}

#[test]
fn test_scf_fails_on_missing_cgto_mapping() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let mut broken_basis = basis.clone();
    let ish = broken_basis.ish_at[0];
    let ityp = broken_basis.sh2type[ish];
    broken_basis.cgtos[ityp].clear();

    let err = scf_iterate(&structure, &broken_basis, &h0, &ScfSettings::default())
        .expect_err("missing shell/type mapping must fail explicitly");
    match err {
        Error::Basis(msg) => assert!(msg.contains("missing CGTO mapping")),
        other => panic!("expected Basis error, got {:?}", other),
    }
}

#[test]
fn test_auto_mixer_preserves_native_broyden_for_open_shell_systems() {
    let mut structure =
        Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    structure.num_unpaired = 1;
    let resolved = resolve_auto_mixer(
        &MixerSettings::Auto {
            memory: 250,
            damping: 0.4,
        },
        4,
        true,
    );

    match resolved {
        MixerSettings::Broyden { memory, damping } => {
            assert_eq!(memory, 250);
            assert_eq!(damping, 0.4);
        }
        other => panic!("expected native Broyden settings, got {other:?}"),
    }
}

#[test]
fn test_auto_mixer_preserves_native_broyden_for_neutral_closed_shell_systems() {
    let resolved = resolve_auto_mixer(
        &MixerSettings::Auto {
            memory: 250,
            damping: 0.4,
        },
        4,
        true,
    );

    match resolved {
        MixerSettings::Broyden { memory, damping } => {
            assert_eq!(memory, 250);
            assert_eq!(damping, 0.4);
        }
        other => panic!("expected native Broyden settings, got {other:?}"),
    }
}

#[test]
fn test_scf_collect_info_false_skips_dipole_history() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let settings = ScfSettings {
        collect_info: false,
        ..ScfSettings::default()
    };

    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
    assert!(result.info.dipole_history.is_empty());
    assert!(result.info.dipole_magnitude_history.is_empty());
    assert!(result.info.final_dipole.is_none());
    assert!(result.info.energy_history.is_empty());
}

#[test]
fn test_scf_info_includes_dipole_history_and_final_dipole() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let settings = ScfSettings::default();

    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
    assert!(!result.info.dipole_history.is_empty());
    assert_eq!(
        result.info.dipole_history.len(),
        result.info.energy_history.len()
    );
    assert!(result.info.final_dipole.is_some());
    assert!(result.info.summary().contains("Dipole moment:"));
}

#[test]
fn scf_info_orbital_gradient_uses_commutator_error() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
    let geometry = geometry.as_problem();
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.collect_macrocycle_traces = true;

    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
    let trace = result
        .info
        .macrocycle_traces
        .get(1)
        .expect("second-cycle SCF trace");
    let record = result
        .info
        .convergence_history
        .get(1)
        .expect("second-cycle convergence record");
    let expected = crate::scf::orbital_gradient::spin_orbital_gradient_stats(
        &trace.solved_fock,
        &trace.source_density,
        geometry.integrals.overlap.view(),
        trace.nspin(),
    )
    .unwrap();

    assert_close(
        "second-cycle commutator orbital gradient",
        record.orbital_gradient,
        expected.rms,
        1.0e-12,
    );
    assert!(
        (record.orbital_gradient - record.density_rmsd).abs() > 1.0e-8,
        "orbital gradient should be a commutator norm, not the density RMSD"
    );
}

#[test]
fn test_scf_water_regression_energy_charges_and_dipole() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default()).unwrap();
    let dipole = result.info.final_dipole.expect("expected final dipole");
    let expected_qsh = [
        0.6422236067561691,
        -1.3509089811807415,
        0.3543426872122850,
        0.3543426872122852,
    ];
    let expected_qat = [-0.7086853744245725, 0.3543426872122850, 0.3543426872122852];

    assert_close(
        "water SCF energy",
        result.energy,
        -5.1706036855545321,
        1.0e-10,
    );
    for (actual, expected) in result.wavefunction.qsh[0].iter().zip(expected_qsh) {
        assert_close("water shell charge", *actual, expected, 1.0e-10);
    }
    for (actual, expected) in result.wavefunction.qat[0].iter().zip(expected_qat) {
        assert_close("water atomic charge", *actual, expected, 1.0e-10);
    }
    assert!(dipole.x.abs() < 1.0e-10);
    assert!(dipole.y.abs() < 1.0e-10);
    assert_close("water dipole z", dipole.z, -0.6485570529982065, 1.0e-10);
}
fn run_water_macrocycle_trace(max_iter: usize) -> ScfResult {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for recovered source-handoff Fock replay test");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = max_iter;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced g-xTB water SCF")
}

#[test]
fn gxtb_first_macrocycle_source_state_is_eeqbc_seed_before_update() {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for recovered source-handoff Fock replay test");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced g-xTB water SCF");

    let first = result
        .info
        .macrocycle_traces
        .first()
        .expect("expected first macrocycle trace");
    assert!(
        first.source_density[0]
            .iter()
            .all(|value| value.abs() < 1.0e-14),
        "first g-xTB macrocycle must start from the EEQBC charge seed before any accepted density"
    );

    let components = prepared
        .gxtb_runtime()
        .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
        .expect("prepared g-xTB trace state keeps pre-SCF components");
    for (iat, (actual, expected)) in first.source_atomic_charges[0]
        .iter()
        .zip(components.state.eeqbc_charges().iter())
        .enumerate()
    {
        assert_close(
            &format!("first macrocycle EEQBC seed atom {iat}"),
            *actual,
            *expected,
            1.0e-14,
        );
    }

    let mut shell_charge_sums = vec![0.0; structure.natoms];
    for (ish, &charge) in first.source_shell_charges[0].iter().enumerate() {
        shell_charge_sums[basis.sh2at[ish]] += charge;
    }
    for (iat, (&shell_sum, &atomic_charge)) in shell_charge_sums
        .iter()
        .zip(first.source_atomic_charges[0].iter())
        .enumerate()
    {
        assert_close(
            &format!("first macrocycle shell seed sums to atom charge {iat}"),
            shell_sum,
            atomic_charge,
            1.0e-14,
        );
    }
}

#[test]
fn gxtb_live_driver_hands_each_solved_state_directly_to_the_next_raw_fock_cycle() {
    let result = run_water_macrocycle_trace(12);
    assert!(
        result.info.macrocycle_traces.len() >= 2,
        "g-xTB state-handoff test requires at least two macrocycles"
    );

    for pair in result.info.macrocycle_traces.windows(2) {
        let previous = &pair[0];
        let next = &pair[1];
        for ispin in 0..previous.nspin() {
            assert!(
                max_abs_matrix_diff(&previous.density[ispin], &next.source_density[ispin])
                    <= 1.0e-14,
                "cycle {} solved density must be the unmodified source density for cycle {}",
                previous.iteration,
                next.iteration
            );
            for (actual, expected) in next.source_atomic_charges[ispin]
                .iter()
                .zip(previous.atomic_charges[ispin].iter())
            {
                assert_close(
                    "next-cycle atomic-charge handoff",
                    *actual,
                    *expected,
                    1.0e-14,
                );
            }
            for (actual, expected) in next.source_shell_charges[ispin]
                .iter()
                .zip(previous.shell_charges[ispin].iter())
            {
                assert_close(
                    "next-cycle shell-charge handoff",
                    *actual,
                    *expected,
                    1.0e-14,
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: released-cycle Fock recovery replay; run with --features binary-audit-tests
fn gxtb_restricted_cycle2_fock_does_not_reuse_stale_mo_triangle() {
    let structure = stretched_hf_structure_for_gxtb_trace();
    let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../var/gxtb_recovery/convergence_hf_r2p50_released_A_cycles1_4.jsonl");
    let released = x86_cycle_records(&capture_path);
    let expected_raw = x86_descriptor_matrix_channel(
        &released[&(2, "raw_pre_fock_mixer".to_string())]["payload"]["fock"],
        0,
    );

    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run two-cycle stretched-HF g-xTB trace");
    let actual_raw = &result.info.macrocycle_traces[1].raw_fock[0];
    let raw_error = max_abs_matrix_diff(actual_raw, &expected_raw);

    assert_close(
        "released stretched-HF zero Fock entry",
        expected_raw[[4, 2]],
        0.0,
        0.0,
    );
    assert!(
        raw_error <= 1.0e-12,
        "stretched-HF cycle-2 raw Fock retained stale MO storage; max diff {raw_error:.3e}, entry (4,2) actual={:.16e} expected={:.16e}",
        actual_raw[[4, 2]],
        expected_raw[[4, 2]],
    );
}

#[test]
fn live_six_case_driver_matches_raw_diis_state_and_handoff_trajectories() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    let mut worst_raw = 0.0_f64;
    let mut worst_solve = 0.0_f64;
    let mut worst_density = 0.0_f64;
    for owner in [
        "water_normal",
        "co2_linear",
        "nacl_236",
        "h2s_bent",
        "so2_bent",
        "sf6_octa",
    ] {
        let owner_root = fixture_root.join(owner);
        let structure = read_structure(
            &owner_root.join(format!("{owner}.xyz")),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("read released {owner} geometry: {error}"));
        let fixture: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(owner_root.join("scf_cycles.json"))
                .unwrap_or_else(|error| panic!("read released {owner} trajectory: {error}")),
        )
        .unwrap_or_else(|error| panic!("parse released {owner} trajectory: {error}"));
        let released_cycles = fixture["released_fock_mixer_trajectory"]["cycles"]
            .as_array()
            .unwrap_or_else(|| panic!("released {owner} cycles"));

        let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = released_cycles.len();
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .unwrap_or_else(|error| {
            panic!("run live {owner} trajectory through released terminal cycle: {error}")
        });
        assert!(
            result.status.is_fully_converged(),
            "live {owner} driver must reach the released convergence reason"
        );
        assert_eq!(
            result.iterations,
            released_cycles.len(),
            "{owner} iterations"
        );
        assert_eq!(
            result.info.macrocycle_traces.len(),
            released_cycles.len(),
            "{owner} trace extent"
        );

        for (actual, expected) in result.info.macrocycle_traces.iter().zip(released_cycles) {
            let expected_raw = fixture_column_major_matrix(&expected["raw_pre_mixer_fock"][0]);
            let expected_solve = fixture_column_major_matrix(&expected["mixed_solve_fock"][0]);
            let expected_density = fixture_column_major_matrix(&expected["output_density"][0]);
            let raw_error = max_abs_matrix_diff(&actual.raw_fock[0], &expected_raw);
            let solve_error = max_abs_matrix_diff(&actual.diis_fock[0], &expected_solve);
            let density_error = max_abs_matrix_diff(&actual.density[0], &expected_density);
            worst_raw = worst_raw.max(raw_error);
            worst_solve = worst_solve.max(solve_error);
            worst_density = worst_density.max(density_error);
            assert!(
                raw_error <= 1.0e-10,
                "{owner} cycle {} live raw Fock differs from released trajectory by {raw_error:.3e}",
                actual.iteration
            );
            assert!(
                solve_error <= 1.0e-10,
                "{owner} cycle {} live DIIS Fock differs from released trajectory by {solve_error:.3e}",
                actual.iteration
            );
            assert!(
                density_error <= 1.0e-10,
                "{owner} cycle {} live density differs from released trajectory by {density_error:.3e}",
                actual.iteration
            );
        }

        for pair in result.info.macrocycle_traces.windows(2) {
            let previous = &pair[0];
            let next = &pair[1];
            assert!(
                max_abs_matrix_diff(&previous.density[0], &next.source_density[0]) <= 1.0e-14,
                "{owner} cycle {} solved density must be the unmodified source for cycle {}",
                previous.iteration,
                next.iteration
            );
        }
    }
    eprintln!(
        "O10.6 live six-case trajectory maxima: raw={worst_raw:.3e} DIIS={worst_solve:.3e} density={worst_density:.3e}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: focused O12 discovery gate: runs the complete asymmetric periodic SCF trace
fn nacoo2_live_trace_reports_first_x86_boundary_divergence() {
    let structure = read_periodic_parity_structure_for_scf_driver("NaCoO2_layered.poscar");
    let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../var/gxtb_recovery/o12_periodic/nacoo2_scf_cycles_x86_v.jsonl");
    let released = x86_cycle_records(&capture_path);
    let released_cycles = released
        .keys()
        .map(|(cycle, _)| *cycle)
        .max()
        .expect("released NaCoO2 cycles");
    assert_eq!(released_cycles, 90);

    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 110;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;
    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run live NaCoO2 g-xTB trace");
    assert!(
        result.status.is_fully_converged(),
        "Rust NaCoO2 convergence"
    );
    assert!(result.info.macrocycle_traces.len() >= released_cycles);

    let threshold = 1.0e-10;
    let mut first_source = None;
    let mut first_raw = None;
    let mut first_solve = None;
    let mut first_density = None;
    for trace in result.info.macrocycle_traces.iter().take(released_cycles) {
        let cycle = trace.iteration;
        let payload = |label: &str| {
            &released
                .get(&(cycle, label.to_string()))
                .unwrap_or_else(|| panic!("released cycle {cycle} {label}"))["payload"]
        };
        let expected_source = x86_descriptor_matrix(&payload("post_mixer_source_state")["density"]);
        let expected_raw = x86_descriptor_matrix(&payload("raw_pre_fock_mixer")["fock"]);
        let expected_solve = x86_descriptor_matrix(&payload("solve_input")["fock"]);
        let expected_density = x86_descriptor_matrix(&payload("output_state")["density"]);
        let source_error = max_abs_matrix_diff(&trace.source_density[0], &expected_source);
        let raw_error = max_abs_matrix_diff(&trace.raw_fock[0], &expected_raw);
        let solve_error = max_abs_matrix_diff(&trace.diis_fock[0], &expected_solve);
        let density_error = max_abs_matrix_diff(&trace.density[0], &expected_density);

        if source_error > threshold && first_source.is_none() {
            first_source = Some((cycle, source_error));
        }
        if raw_error > threshold && first_raw.is_none() {
            first_raw = Some((cycle, raw_error));
        }
        if solve_error > threshold && first_solve.is_none() {
            first_solve = Some((cycle, solve_error));
        }
        if density_error > threshold && first_density.is_none() {
            first_density = Some((cycle, density_error));
        }
        if cycle <= 4
            || first_source.is_some_and(|(first, _)| first == cycle)
            || first_raw.is_some_and(|(first, _)| first == cycle)
            || first_solve.is_some_and(|(first, _)| first == cycle)
            || first_density.is_some_and(|(first, _)| first == cycle)
        {
            eprintln!(
                "O12.6b NaCoO2 live cycle {cycle}: source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
            );
        }
    }
    eprintln!(
        "O12.6b NaCoO2 first >1e-10 boundary: source={first_source:?} raw={first_raw:?} solve={first_solve:?} density={first_density:?}; Rust cycles={} x86 cycles={released_cycles}",
        result.iterations
    );

    assert!(
        first_source.is_none_or(|(cycle, _)| cycle > 1),
        "cycle-1 source state must remain exact"
    );
    assert!(
        first_raw.is_none_or(|(cycle, _)| cycle > 1),
        "cycle-1 raw Fock must remain exact"
    );
    assert!(
        first_solve.is_none_or(|(cycle, _)| cycle > 1),
        "cycle-1 solve Fock must remain exact"
    );
    assert!(
        first_density.is_none_or(|(cycle, _)| cycle > 1),
        "cycle-1 solved density must remain exact"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: focused O12 unrestricted ownership gate: runs one Fe3O4 periodic SCF cycle
fn fe3o4_cycle1_full_unrestricted_fock_matches_x86() {
    let mut input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    input_path.push("../../app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar");
    let mut structure = read_structure(&input_path, None, CoordinateUnit::Angstrom)
        .expect("read seven-atom Fe3O4 x86 fixture");
    structure.num_unpaired = 4;

    let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../var/gxtb_recovery/o12_periodic/fe3o4_cycle1_x86.jsonl");
    let released = x86_cycle_records(&capture_path);
    let payload = |label: &str| {
        &released
            .get(&(1, label.to_string()))
            .unwrap_or_else(|| panic!("released Fe3O4 cycle 1 {label}"))["payload"]
    };

    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let spin_polarization = SpinPolarization::new(&structure, &basis);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;
    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&spin_polarization),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one live Fe3O4 g-xTB cycle");
    assert_eq!(result.info.macrocycle_traces.len(), 1);
    let trace = &result.info.macrocycle_traces[0];

    let mut source_error = 0.0_f64;
    let mut raw_error = 0.0_f64;
    let mut solve_error = 0.0_f64;
    let mut density_error = 0.0_f64;
    for spin in 0..2 {
        source_error = source_error.max(max_abs_matrix_diff(
            &trace.source_density[spin],
            &x86_descriptor_matrix_channel(&payload("post_mixer_source_state")["density"], spin),
        ));
        raw_error = raw_error.max(max_abs_matrix_diff(
            &trace.raw_fock[spin],
            &x86_descriptor_matrix_channel(&payload("raw_pre_fock_mixer")["fock"], spin),
        ));
        solve_error = solve_error.max(max_abs_matrix_diff(
            &trace.diis_fock[spin],
            &x86_descriptor_matrix_channel(&payload("solve_input")["fock"], spin),
        ));
        density_error = density_error.max(max_abs_matrix_diff(
            &trace.density[spin],
            &x86_descriptor_matrix_channel(&payload("output_state")["density"], spin),
        ));
    }
    eprintln!(
        "O12.6c Fe3O4 cycle 1 source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
    );
    assert!(
        source_error <= 1.0e-14,
        "Fe3O4 cycle-1 source density mismatch"
    );
    assert!(
        raw_error <= 1.0e-12,
        "Fe3O4 cycle-1 raw unrestricted Fock mismatch"
    );
    assert!(
        solve_error <= 1.0e-12,
        "Fe3O4 cycle-1 solve unrestricted Fock mismatch"
    );
    assert!(
        density_error <= 1.0e-12,
        "Fe3O4 cycle-1 solved density mismatch"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: focused O12 exact gate: runs one Ce2O3 periodic SCF cycle
fn ce2o3_cycle1_unrestricted_fock_matches_released_x86() {
    let input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/Ce2O3_a_type.poscar");
    let mut structure = read_structure(&input_path, None, CoordinateUnit::Angstrom)
        .expect("read five-atom Ce2O3 x86 fixture");
    structure.num_unpaired = 2;

    let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../var/gxtb_recovery/o12_periodic/ce2o3_cycle1_x86.jsonl");
    let released = x86_cycle_records(&capture_path);
    let payload = |label: &str| {
        &released
            .get(&(1, label.to_string()))
            .unwrap_or_else(|| panic!("released Ce2O3 cycle 1 {label}"))["payload"]
    };

    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let read_x86_matrix = |path: &PathBuf, label: &str| {
        let capture = fs::read(path).unwrap_or_else(|err| panic!("read {label}: {err}"));
        assert_eq!(
            capture.len(),
            basis.nao * basis.nao * std::mem::size_of::<f64>(),
            "{label} must contain one 44x44 f64 matrix"
        );
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            let linear = row + basis.nao * col;
            let start = linear * std::mem::size_of::<f64>();
            f64::from_le_bytes(
                capture[start..start + std::mem::size_of::<f64>()]
                    .try_into()
                    .expect("eight-byte x86 matrix entry"),
            )
        })
    };
    let overlap_capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../var/gxtb_recovery/o12_periodic/ce2o3_h0_overlap_x86_f64.bin");
    let expected_overlap =
        read_x86_matrix(&overlap_capture_path, "released Ce2O3 H0 overlap matrix");
    let components = prepared
        .gxtb_pre_scf_components()
        .expect("prepared Ce2O3 g-xTB components");
    let overlap_error = max_abs_matrix_diff(&components.scf_integrals.overlap, &expected_overlap);
    let spin_polarization = SpinPolarization::new(&structure, &basis);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;
    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&spin_polarization),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one live Ce2O3 g-xTB cycle");
    assert_eq!(result.info.macrocycle_traces.len(), 1);
    let trace = &result.info.macrocycle_traces[0];

    let mut source_error = 0.0_f64;
    let mut raw_error = 0.0_f64;
    let mut solve_error = 0.0_f64;
    let mut density_error = 0.0_f64;
    for spin in 0..2 {
        let expected_raw =
            x86_descriptor_matrix_channel(&payload("raw_pre_fock_mixer")["fock"], spin);
        source_error = source_error.max(max_abs_matrix_diff(
            &trace.source_density[spin],
            &x86_descriptor_matrix_channel(&payload("post_mixer_source_state")["density"], spin),
        ));
        raw_error = raw_error.max(max_abs_matrix_diff(&trace.raw_fock[spin], &expected_raw));
        solve_error = solve_error.max(max_abs_matrix_diff(
            &trace.diis_fock[spin],
            &x86_descriptor_matrix_channel(&payload("solve_input")["fock"], spin),
        ));
        density_error = density_error.max(max_abs_matrix_diff(
            &trace.density[spin],
            &x86_descriptor_matrix_channel(&payload("output_state")["density"], spin),
        ));
    }
    eprintln!(
        "O12.6d Ce2O3 cycle 1 overlap={overlap_error:.3e} source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
    );
    assert!(overlap_error <= 1.0e-12, "Ce2O3 SCF overlap mismatch");
    assert!(
        source_error <= 1.0e-14,
        "Ce2O3 cycle-1 source density mismatch"
    );
    assert!(
        raw_error <= 1.0e-12,
        "Ce2O3 cycle-1 raw unrestricted Fock mismatch"
    );
    assert!(
        solve_error <= 1.0e-12,
        "Ce2O3 cycle-1 solve unrestricted Fock mismatch"
    );
    assert!(
        density_error <= 1.0e-12,
        "Ce2O3 cycle-1 solved density mismatch"
    );
}

#[test]
fn gxtb_exhausted_scf_retains_terminal_residuals_with_and_without_info() {
    use std::sync::{Arc, Mutex};
    for collect_info in [true, false] {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
        let terminal = Arc::new(Mutex::new(None));
        let collected = terminal.clone();
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = 1e-30;
        settings.convergence.density = 1e-30;
        settings.collect_info = collect_info;
        settings.progress_callback = Some(crate::scf::ScfProgressCallback::new(move |row| {
            *collected.lock().unwrap() = Some(row);
        }));
        let result = run_prepared_coulomb_scf(
            &structure, &basis, &h0, None, None, &mut settings, &mut prepared,
            None, None, None, None,
        ).unwrap();
        let last = terminal.lock().unwrap().unwrap();
        assert_eq!(result.status, ConvergenceStatus::MaxIterationsReached);
        assert!(!result.info.converged);
        assert_eq!(result.iterations, 2);
        assert!(last.delta_e > 1e-8 && last.density_rmsd > 1e-8);
        assert_eq!(result.delta_e, last.delta_e);
        assert_eq!(result.delta_p, last.density_rmsd);
        if collect_info {
            let record = result.info.convergence_history.last().unwrap();
            assert_eq!(result.delta_e, record.delta_energy);
            assert_eq!(result.delta_p, record.density_rmsd);
            assert_eq!(result.info.final_energy, Some(result.energy));
        } else {
            assert!(result.info.convergence_history.is_empty());
        }
    }
}

#[test]
fn gxtb_explicit_level_shift_is_after_diis_and_before_eigensolve() {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for recovered source-handoff Fock replay test");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 4;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;
    settings.level_shift = Some(0.20);

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced g-xTB water SCF with explicit level shift");

    assert_eq!(result.info.macrocycle_traces.len(), 4);
    let first = &result.info.macrocycle_traces[0];
    assert!(first.level_shift.is_none());
    assert!(!first.diis_applied);
    assert!(
        max_abs_matrix_diff(&first.diis_fock[0], &first.solved_fock[0]) < 1.0e-14,
        "first macrocycle has no level shift and must solve the DIIS-stage Fock unchanged"
    );

    let second = &result.info.macrocycle_traces[1];
    assert_eq!(second.level_shift, Some(0.20));
    assert!(
        second.diis_applied && !second.diis_coefficients_accepted,
        "second macrocycle must use the released 0.2 full-Fock damping stage"
    );
    assert!(
        max_abs_matrix_diff(&second.raw_fock[0], &second.diis_fock[0]) > 1.0e-10,
        "cycle-2 full-Fock damping must act before the level-shift stage"
    );
    assert!(
        max_abs_matrix_diff(&second.diis_fock[0], &second.solved_fock[0]) > 1.0e-10,
        "explicit level shift must modify the Fock passed to the eigensolver"
    );

    let third = &result.info.macrocycle_traces[2];
    assert_eq!(third.level_shift, Some(0.20));
    assert!(
        third.diis_applied && !third.diis_coefficients_accepted,
        "third macrocycle must remain in the released 0.2 full-Fock damping stage"
    );
    assert!(
        max_abs_matrix_diff(&third.raw_fock[0], &third.diis_fock[0]) > 1.0e-10,
        "cycle-3 full-Fock damping must act before the level-shift stage"
    );
    assert!(
        max_abs_matrix_diff(&third.diis_fock[0], &third.solved_fock[0]) > 1.0e-10,
        "level shift must act after Fock-DIIS and before diagonalization"
    );

    let fourth = &result.info.macrocycle_traces[3];
    assert_eq!(fourth.level_shift, Some(0.20));
    assert!(
        fourth.diis_applied && fourth.diis_coefficients_accepted,
        "fourth macrocycle must be the first released constrained-Pulay DIIS stage"
    );
    assert!(
        max_abs_matrix_diff(&fourth.raw_fock[0], &fourth.diis_fock[0]) > 1.0e-10,
        "cycle-4 constrained-Pulay DIIS must act before level shifting"
    );
    assert!(
        max_abs_matrix_diff(&fourth.diis_fock[0], &fourth.solved_fock[0]) > 1.0e-10,
        "level shift must remain after constrained-Pulay DIIS"
    );
}

#[test]
fn gxtb_water_cation_macrocycle_trace_pins_driver_parity_surface() {
    let structure = water_cation_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 5;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;
    settings.level_shift = Some(0.15);

    let spin_probe = SpinPolarization::new(&structure, &basis);
    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&spin_probe),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced open-shell g-xTB water cation SCF");

    assert!(
        result.info.macrocycle_traces.len() >= 3,
        "water-cation driver parity target must expose at least three macrocycles"
    );
    assert_eq!(
        result.wavefunction.nspin, 2,
        "water cation is an unrestricted target"
    );

    let geometry = prepared
        .geometry()
        .expect("prepared g-xTB water-cation trace keeps geometry cache");

    let first = &result.info.macrocycle_traces[0];
    assert!(
        first.level_shift.is_none(),
        "first macrocycle cannot use previous-gap level shift"
    );
    assert!(
        first
            .source_density
            .iter()
            .all(|density| density.iter().all(|value| value.abs() < 1.0e-14)),
        "first water-cation macrocycle must begin from the hidden EEQBC charge seed with zero density"
    );
    assert_eq!(
        first.mixer_source_vector.len(),
        first.mixer_output_vector.len()
    );
    assert_eq!(
        first.mixer_source_vector.len(),
        first.mixer_residual_vector.len()
    );
    assert!(
        first
            .mixer_source_vector
            .iter()
            .any(|value| value.abs() > 1.0e-12),
        "the first packed mixer source vector must contain the nonzero EEQBC charge seed"
    );

    for trace in &result.info.macrocycle_traces {
        assert_eq!(trace.raw_fock.len(), 2);
        assert_eq!(trace.raw_h1_delta_fock.len(), 2);
        assert_eq!(trace.diis_fock.len(), 2);
        assert_eq!(trace.solved_fock.len(), 2);
        for ispin in 0..2 {
            let reconstructed_h0 = &trace.raw_fock[ispin] - &trace.raw_h1_delta_fock[ispin];
            let diff = max_abs_matrix_diff(&reconstructed_h0, &geometry.h0_matrix);
            assert!(
                diff <= 1.0e-10,
                "cycle {} spin {ispin} raw_fock - raw_h1_delta_fock must recover hidden H0; max diff {diff:.3e}",
                trace.iteration
            );
        }

        assert_eq!(
            trace.mixer_source_vector.len(),
            trace.mixer_output_vector.len()
        );
        assert_eq!(
            trace.mixer_source_vector.len(),
            trace.mixer_residual_vector.len()
        );
        for ((source, output), residual) in trace
            .mixer_source_vector
            .iter()
            .zip(trace.mixer_output_vector.iter())
            .zip(trace.mixer_residual_vector.iter())
        {
            assert!((*output - *source - *residual).abs() < 1.0e-12);
        }
    }

    let second = &result.info.macrocycle_traces[1];
    assert_eq!(
        second.level_shift,
        Some(0.15),
        "explicit level shift must activate after the first cycle"
    );
    assert!(
        max_abs_matrix_diff(&second.diis_fock[0], &second.solved_fock[0]) > 1.0e-10
            || max_abs_matrix_diff(&second.diis_fock[1], &second.solved_fock[1]) > 1.0e-10,
        "level shift must change the eigensolver Fock for the open-shell water cation"
    );

    let accepted = result
        .info
        .macrocycle_traces
        .iter()
        .filter(|trace| trace.diis_coefficients_accepted)
        .collect::<Vec<_>>();
    assert!(
        !accepted.is_empty(),
        "water-cation trace should expose at least one accepted Fock-DIIS coefficient set"
    );
    for trace in accepted {
        let coeffs = trace
            .diis_coefficients
            .as_ref()
            .expect("accepted DIIS trace should store coefficients");
        let sum: f64 = coeffs.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-10);
        let abs_sum: f64 = coeffs.iter().map(|value| value.abs()).sum();
        assert!(
            abs_sum.is_finite() && abs_sum <= 64.0,
            "accepted Fock-DIIS coefficients must satisfy the recovered guard"
        );
        assert_close(
            "stored DIIS coefficient abs sum",
            trace.diis_coeff_abs_sum.unwrap(),
            abs_sum,
            1.0e-12,
        );
    }
}

#[test]
fn gxtb_macrocycle_trace_captures_water_fock_density_charge_spectrum_and_energy() {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for recovered source-handoff Fock replay test");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 5;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced g-xTB water SCF");

    assert_eq!(result.info.macrocycle_traces.len(), result.iterations);
    assert!(!result.info.macrocycle_traces.is_empty());
    assert!(
        result
            .info
            .macrocycle_traces
            .iter()
            .any(|trace| trace.diis_applied),
        "at least one water macrocycle should use recovered Fock-DIIS"
    );

    for trace in &result.info.macrocycle_traces {
        assert_eq!(trace.nspin(), 1, "water is closed-shell restricted");
        assert_eq!(trace.nao(), basis.nao());
        assert_eq!(trace.source_density.len(), 1);
        assert_eq!(trace.source_atomic_charges.len(), 1);
        assert_eq!(trace.source_shell_charges.len(), 1);
        assert_eq!(trace.source_dipoles.len(), 1);
        assert_eq!(trace.source_quadrupoles_fortran.len(), 1);
        assert_eq!(trace.raw_fock.len(), 1);
        assert_eq!(trace.diis_fock.len(), 1);
        assert_eq!(trace.solved_fock.len(), 1);
        assert_eq!(trace.density.len(), 1);
        assert_eq!(trace.source_atomic_charges[0].len(), structure.natoms);
        assert_eq!(trace.source_shell_charges[0].len(), basis.nsh);
        assert_eq!(trace.source_dipoles[0].dim(), (3, structure.natoms));
        assert_eq!(
            trace.source_quadrupoles_fortran[0].dim(),
            (6, structure.natoms)
        );
        assert_eq!(trace.atomic_charges[0].len(), structure.natoms);
        assert_eq!(trace.shell_charges[0].len(), basis.nsh);
        assert_eq!(trace.orbital_energies[0].len(), basis.nao());
        assert_eq!(trace.occupations[0].len(), basis.nao());

        assert_symmetric_matrix(
            "water source-density trace",
            &trace.source_density[0],
            1.0e-10,
        );
        assert_symmetric_matrix("water raw Fock trace", &trace.raw_fock[0], 1.0e-10);
        assert_symmetric_matrix("water DIIS Fock trace", &trace.diis_fock[0], 1.0e-10);
        assert_symmetric_matrix("water solved Fock trace", &trace.solved_fock[0], 1.0e-10);
        assert_symmetric_matrix("water density trace", &trace.density[0], 1.0e-10);
        for window in trace.orbital_energies[0].windows(2) {
            assert!(
                window[0] <= window[1] + 1.0e-10,
                "water orbital energies must be sorted"
            );
        }
    }

    let last = result.info.macrocycle_traces.last().unwrap();
    assert_close(
        "final traced water energy",
        last.energy,
        result.energy,
        1.0e-12,
    );
    assert!(
        max_abs_matrix_diff(&last.density[0], &result.wavefunction.density[0]) < 1.0e-12,
        "final traced density must match the returned wavefunction"
    );
    assert!(
        last.atomic_charges[0]
            .iter()
            .zip(result.wavefunction.qat[0].iter())
            .all(|(a, b)| (a - b).abs() < 1.0e-12),
        "final traced atomic charges must match the returned wavefunction"
    );
    assert!(
        last.orbital_energies[0]
            .iter()
            .zip(result.wavefunction.emo[0].iter())
            .all(|(a, b)| (a - b).abs() < 1.0e-12),
        "final traced orbital energies must match the returned wavefunction"
    );
    assert!(
        last.occupations[0]
            .iter()
            .zip(result.wavefunction.focc[0].iter())
            .all(|(a, b)| (a - b).abs() < 1.0e-12),
        "final traced occupations must match the returned wavefunction"
    );
}

#[cfg(feature = "gxtb-audit")]
#[test]
fn gxtb_later_cycle_source_handoff_replays_mixed_source_state_and_exposes_fock_residual() {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    prepared
        .set_gxtb_self_consistent_dispersion(None, &structure)
        .expect("disable binary D4 for recovered source-handoff Fock replay test");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 6;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced g-xTB water SCF");

    let geometry = prepared
        .geometry()
        .expect("prepared g-xTB trace state keeps geometry cache");
    let gxtb = prepared
        .gxtb_runtime()
        .expect("prepared g-xTB trace state keeps method runtime");
    let components = gxtb
        .pre_scf_components
        .as_deref()
        .expect("prepared g-xTB trace state keeps pre-SCF components");
    let model = &gxtb.model;

    let later_cycles = result
        .info
        .macrocycle_traces
        .iter()
        .filter(|trace| trace.iteration >= 2)
        .take(3)
        .collect::<Vec<_>>();
    assert!(
        !later_cycles.is_empty(),
        "water SCF trace should include later macrocycles"
    );

    for trace in later_cycles {
        assert_eq!(trace.source_density.len(), 1);
        assert_eq!(trace.source_atomic_charges.len(), 1);
        assert_eq!(trace.source_shell_charges.len(), 1);
        let replay = model
            .fixed_density_fock_from_mixed_source_state(
                &structure,
                &basis,
                &geometry.integrals,
                &components.state,
                geometry.h0_matrix.view(),
                trace.source_density[0].view(),
                trace.source_atomic_charges[0].view(),
                trace.source_shell_charges[0].view(),
                trace.source_dipoles[0].view(),
                trace.source_quadrupoles_fortran[0].view(),
            )
            .expect("replay later-cycle g-xTB source handoff from mixed source state");

        for (idx, (actual, expected)) in replay
            .sources
            .atomic_charges
            .iter()
            .zip(trace.source_atomic_charges[0].iter())
            .enumerate()
        {
            assert_close(
                &format!("cycle {} source atom charge {idx}", trace.iteration),
                *actual,
                *expected,
                1.0e-11,
            );
        }
        for (idx, (actual, expected)) in replay
            .sources
            .shell_charges
            .iter()
            .zip(trace.source_shell_charges[0].iter())
            .enumerate()
        {
            assert_close(
                &format!("cycle {} source shell charge {idx}", trace.iteration),
                *actual,
                *expected,
                1.0e-11,
            );
        }

        let dipole_diff = max_abs_matrix_diff(&replay.sources.dipoles, &trace.source_dipoles[0]);
        assert!(
            dipole_diff <= 1.0e-11,
            "cycle {} source dipole max diff {dipole_diff:.3e}",
            trace.iteration
        );
        let quadrupole_diff = max_abs_matrix_diff(
            &replay.sources.quadrupoles_fortran,
            &trace.source_quadrupoles_fortran[0],
        );
        assert!(
            quadrupole_diff <= 1.0e-11,
            "cycle {} source quadrupole max diff {quadrupole_diff:.3e}",
            trace.iteration
        );

        let fock_diff = max_abs_matrix_diff(&replay.assembly.total, &trace.raw_fock[0]);
        assert!(
            fock_diff.is_finite() && fock_diff <= 2.0,
            "cycle {} recovered source handoff should expose a bounded residual while source arrays are replayed exactly; raw Fock max diff {fock_diff:.3e}",
            trace.iteration
        );
    }
}

#[test]
fn gxtb_macrocycle_trace_comparator_accepts_stable_snapshot_clone() {
    let result = run_water_macrocycle_trace(5);
    let cloned_traces = result.info.macrocycle_traces.clone();
    assert_eq!(result.info.macrocycle_traces.len(), cloned_traces.len());
    for (idx, (lhs, rhs)) in result
        .info
        .macrocycle_traces
        .iter()
        .zip(cloned_traces.iter())
        .enumerate()
    {
        assert_macrocycle_traces_close(lhs, rhs, 1.0e-12, &format!("water macrocycle {}", idx + 1));
    }
}

#[test]
fn gxtb_macrocycle_trace_captures_fe3o4_pbc_spin_channels_and_level_order() {
    let structure = fe3o4_pbc_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let spin_polarization = SpinPolarization::new(&structure, &basis);

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 3;
    settings.collect_info = false;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&spin_polarization),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run traced Fe3O4 PBC spin g-xTB SCF probe");

    assert_eq!(result.wavefunction.nspin, 2);
    assert_eq!(result.info.macrocycle_traces.len(), result.iterations);
    assert_eq!(result.info.macrocycle_traces.len(), 3);

    for trace in &result.info.macrocycle_traces {
        assert_eq!(trace.nspin(), 2);
        assert_eq!(trace.source_density.len(), 2);
        assert_eq!(trace.source_atomic_charges.len(), 2);
        assert_eq!(trace.source_shell_charges.len(), 2);
        assert_eq!(trace.source_dipoles.len(), 2);
        assert_eq!(trace.source_quadrupoles_fortran.len(), 2);
        assert_eq!(trace.raw_fock.len(), 2);
        assert_eq!(trace.diis_fock.len(), 2);
        assert_eq!(trace.solved_fock.len(), 2);
        assert_eq!(trace.density.len(), 2);
        assert_eq!(trace.atomic_charges.len(), 2);
        assert_eq!(trace.shell_charges.len(), 2);
        assert_eq!(trace.orbital_energies.len(), 2);
        assert_eq!(trace.occupations.len(), 2);

        for ispin in 0..2 {
            assert_eq!(
                trace.source_density[ispin].dim(),
                (basis.nao(), basis.nao())
            );
            assert_eq!(trace.solved_fock[ispin].dim(), (basis.nao(), basis.nao()));
            assert_eq!(trace.density[ispin].dim(), (basis.nao(), basis.nao()));
            assert_eq!(trace.source_atomic_charges[ispin].len(), structure.natoms);
            assert_eq!(trace.source_shell_charges[ispin].len(), basis.nsh);
            assert_eq!(trace.source_dipoles[ispin].dim(), (3, structure.natoms));
            assert_eq!(
                trace.source_quadrupoles_fortran[ispin].dim(),
                (6, structure.natoms)
            );
            assert_eq!(trace.atomic_charges[ispin].len(), structure.natoms);
            assert_eq!(trace.shell_charges[ispin].len(), basis.nsh);
            assert_eq!(trace.orbital_energies[ispin].len(), basis.nao());
            assert_eq!(trace.occupations[ispin].len(), basis.nao());
            assert_symmetric_matrix("Fe3O4 solved Fock trace", &trace.solved_fock[ispin], 1.0e-8);
            assert_symmetric_matrix("Fe3O4 density trace", &trace.density[ispin], 1.0e-8);
        }
    }

    let first = &result.info.macrocycle_traces[0];
    assert!(
        !first.diis_applied,
        "DIIS must not alter the first macrocycle"
    );
    assert!(
        first.level_shift.is_none(),
        "level shift is never applied on the first macrocycle"
    );
    let third = &result.info.macrocycle_traces[2];
    assert!(
        third.diis_applied,
        "the third macrocycle is the first recovered Fock-DIIS cycle"
    );

    let alpha_electrons: f64 = third.occupations[0].sum();
    let beta_electrons: f64 = third.occupations[1].sum();
    assert_close(
        "Fe3O4 traced spin occupation difference",
        alpha_electrons - beta_electrons,
        structure.num_unpaired as f64,
        1.0e-12,
    );
    assert!(
        max_abs_matrix_diff(&third.density[0], &third.density[1]) > 1.0e-8,
        "Fe3O4 PBC spin trace should expose distinct alpha/beta densities"
    );
}

#[test]
fn gfn2_water_trah_builds_ao_basis_sigma_response() {
    reset_trah_ao_sigma_response_calls();
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
    let mut prepared = PreparedSinglepointScfState::default();
    prepared
        .prepare(&structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF state");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.trah.enabled = true;
    settings.trah.trust_radius = 0.05;
    settings.trah.max_reduced_dimension = 4;
    settings.trah.min_tol_micro = 1.0e-8;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run forced TRAH GFN2 water AO sigma probe");

    assert_eq!(result.wavefunction.nspin, 1);
    assert_trah_step_records_are_well_formed(&result);
    assert!(
        trah_ao_sigma_response_calls() > 0,
        "GFN2 TRAH should build AO-basis sigma response vectors"
    );
    assert!(result.energy.is_finite());
}

#[test]
fn gfn2_water_trah_uses_analytic_sigma_without_finite_difference_fock_builds() {
    reset_trah_ao_sigma_response_calls();
    reset_trah_ao_sigma_fd_fock_builds();
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
    let mut prepared = PreparedSinglepointScfState::default();
    prepared
        .prepare(&structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF state");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.trah.enabled = true;
    settings.trah.trust_radius = 0.05;
    settings.trah.max_reduced_dimension = 4;
    settings.trah.min_tol_micro = 1.0e-8;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run forced TRAH GFN2 water analytic AO sigma probe");

    assert_eq!(result.wavefunction.nspin, 1);
    assert_trah_step_records_are_well_formed(&result);
    assert!(
        trah_ao_sigma_response_calls() > 0,
        "GFN2 TRAH should build AO-basis sigma response vectors"
    );
    assert_eq!(
        trah_ao_sigma_fd_fock_builds(),
        0,
        "GFN2 TRAH AO sigma should use the analytic response path, not finite-difference Fock rebuilds"
    );
    assert!(result.energy.is_finite());
}

#[test]
fn gfn2_water_trah_uses_analytic_sigma_with_empty_interactions_and_d4_dispersion() {
    reset_trah_ao_sigma_response_calls();
    reset_trah_ao_sigma_fd_fock_builds();
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
    let interactions = InteractionList::new();
    let mut interaction_cache = ContainerCache::new();
    let dispersion = D4Dispersion::from_gfn2(&structure);
    let mut dispersion_cache = ContainerCache::new();
    dispersion
        .update(&structure, &mut dispersion_cache)
        .expect("prepare D4 cache");
    let mut prepared = PreparedSinglepointScfState::default();
    prepared
        .prepare(&structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF state");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.trah.enabled = true;
    settings.trah.trust_radius = 0.05;
    settings.trah.max_reduced_dimension = 4;
    settings.trah.min_tol_micro = 1.0e-8;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        None,
        &mut settings,
        &mut prepared,
        Some(&interactions),
        Some(&dispersion),
        Some(&mut dispersion_cache),
        Some(&mut interaction_cache),
    )
    .expect("run forced TRAH GFN2 water analytic AO sigma probe with D4");

    assert_eq!(result.wavefunction.nspin, 1);
    assert_trah_step_records_are_well_formed(&result);
    assert!(
        trah_ao_sigma_response_calls() > 0,
        "GFN2 TRAH should build AO-basis sigma response vectors"
    );
    assert_eq!(
        trah_ao_sigma_fd_fock_builds(),
        0,
        "empty interactions plus GFN2 D4 must stay on the analytic AO sigma path"
    );
    assert!(result.energy.is_finite());
}

#[test]
fn gfn2_water_analytic_sigma_matches_finite_difference_reference() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
    let mut prepared_state = PreparedSinglepointScfState::default();
    prepared_state
        .prepare(&structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF state");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        None,
        &mut settings,
        &mut prepared_state,
        None,
        None,
        None,
        None,
    )
    .expect("run one-cycle prepared GFN2 water response baseline");
    let trace = result
        .info
        .macrocycle_traces
        .last()
        .expect("one-cycle trace should be recorded");
    let nspin = result.wavefunction.nspin.max(1);
    let occupations: Vec<Array1<f64>> = (0..nspin)
        .map(|spin| {
            result
                .wavefunction
                .logical_occupation(spin)
                .expect("logical occupations should be available")
        })
        .collect();
    let problem = OrbitalRotationProblem::build(
        &trace.solved_fock,
        &result.wavefunction.coeff,
        &result.wavefunction.emo,
        &occupations,
        nspin,
        1.0e-6,
    )
    .expect("build orbital response problem");
    let nao = result.wavefunction.density[0].nrows();
    let mut ao_density_response = Array2::<f64>::zeros((nao, nao));
    ao_density_response[[0, 0]] = 1.0e-3;
    if nao > 1 {
        ao_density_response[[0, 1]] = -2.0e-4;
        ao_density_response[[1, 0]] = -2.0e-4;
    }
    let density_response = vec![ao_density_response];
    let prepared_runtime =
        prepare_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
    let geometry = prepared_runtime.geometry();

    let mut analytic_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        Some(&coulomb_model),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared_runtime.third_order()),
        Some(prepared_runtime.multipole()),
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .expect("construct analytic GFN2 TRAH AO sigma response");
    let mut finite_difference_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        Some(&coulomb_model),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared_runtime.third_order()),
        Some(prepared_runtime.multipole()),
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .expect("construct finite-difference GFN2 TRAH AO sigma response");

    let analytic_focks = analytic_response
        .analytic_gfn2_response_focks(&problem, &density_response)
        .expect("build analytic GFN2 response focks")
        .expect("analytic GFN2 response should be available");
    let scale = finite_difference_response
        .finite_difference_scale(&density_response)
        .expect("validate finite-difference scale")
        .expect("nonzero density response should have finite-difference scale");
    let finite_difference_focks = finite_difference_response
        .finite_difference_response_focks(&problem, &density_response, scale)
        .expect("build finite-difference GFN2 response focks");

    for (analytic, finite_difference) in analytic_focks.iter().zip(finite_difference_focks.iter()) {
        assert!(
            max_abs_matrix_diff(analytic, finite_difference) < 1.0e-8,
            "analytic GFN2 TRAH AO sigma should match finite-difference reference"
        );
    }
}

#[test]
fn gfn2_water_analytic_sigma_with_d4_matches_finite_difference_reference() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
    let interactions = InteractionList::new();
    let dispersion = D4Dispersion::from_gfn2(&structure);
    let mut dispersion_cache = ContainerCache::new();
    dispersion
        .update(&structure, &mut dispersion_cache)
        .expect("prepare D4 cache");
    let mut interaction_cache = ContainerCache::new();
    let mut prepared_state = PreparedSinglepointScfState::default();
    prepared_state
        .prepare(&structure, &basis, &h0, Some(&coulomb_model))
        .expect("prepare GFN2 SCF state");

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        Some(&coulomb_model),
        None,
        &mut settings,
        &mut prepared_state,
        Some(&interactions),
        Some(&dispersion),
        Some(&mut dispersion_cache),
        Some(&mut interaction_cache),
    )
    .expect("run one-cycle prepared GFN2 water D4 response baseline");
    let trace = result
        .info
        .macrocycle_traces
        .last()
        .expect("one-cycle trace should be recorded");
    let nspin = result.wavefunction.nspin.max(1);
    let occupations: Vec<Array1<f64>> = (0..nspin)
        .map(|spin| {
            result
                .wavefunction
                .logical_occupation(spin)
                .expect("logical occupations should be available")
        })
        .collect();
    let problem = OrbitalRotationProblem::build(
        &trace.solved_fock,
        &result.wavefunction.coeff,
        &result.wavefunction.emo,
        &occupations,
        nspin,
        1.0e-6,
    )
    .expect("build orbital response problem");
    let nao = result.wavefunction.density[0].nrows();
    let mut ao_density_response = Array2::<f64>::zeros((nao, nao));
    ao_density_response[[0, 0]] = 1.0e-3;
    if nao > 1 {
        ao_density_response[[0, 1]] = -2.0e-4;
        ao_density_response[[1, 0]] = -2.0e-4;
    }
    let density_response = vec![ao_density_response];
    let prepared_runtime =
        prepare_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
    let geometry = prepared_runtime.geometry();

    let mut analytic_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        Some(&coulomb_model),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared_runtime.third_order()),
        Some(prepared_runtime.multipole()),
        Some(&interactions),
        false,
        Some(&dispersion),
        None,
        None,
        0.0,
        None,
    )
    .expect("construct analytic GFN2 D4 TRAH AO sigma response");
    let mut finite_difference_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        Some(&coulomb_model),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared_runtime.third_order()),
        Some(prepared_runtime.multipole()),
        Some(&interactions),
        false,
        Some(&dispersion),
        None,
        None,
        0.0,
        None,
    )
    .expect("construct finite-difference GFN2 D4 TRAH AO sigma response");

    let analytic_focks = analytic_response
        .analytic_gfn2_response_focks(&problem, &density_response)
        .expect("build analytic GFN2 D4 response focks")
        .expect("analytic GFN2 D4 response should be available");
    let scale = finite_difference_response
        .finite_difference_scale(&density_response)
        .expect("validate finite-difference scale")
        .expect("nonzero density response should have finite-difference scale");
    let finite_difference_focks = finite_difference_response
        .finite_difference_response_focks(&problem, &density_response, scale)
        .expect("build finite-difference GFN2 D4 response focks");

    for (analytic, finite_difference) in analytic_focks.iter().zip(finite_difference_focks.iter()) {
        assert!(
            max_abs_matrix_diff(analytic, finite_difference) < 1.0e-8,
            "analytic GFN2 D4 TRAH AO sigma should match finite-difference reference"
        );
    }
}

#[test]
fn gfn2_trah_ao_sigma_zero_step_cancels_constant_potential_terms() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_macrocycle_traces = true;

    let result = scf_iterate(&structure, &basis, &h0, &settings)
        .expect("run one-cycle GFN2 water response baseline");
    let trace = result
        .info
        .macrocycle_traces
        .last()
        .expect("one-cycle trace should be recorded");
    let nspin = result.wavefunction.nspin.max(1);
    let occupations: Vec<Array1<f64>> = (0..nspin)
        .map(|spin| {
            result
                .wavefunction
                .logical_occupation(spin)
                .expect("logical occupations should be available")
        })
        .collect();
    let problem = OrbitalRotationProblem::build(
        &trace.solved_fock,
        &result.wavefunction.coeff,
        &result.wavefunction.emo,
        &occupations,
        nspin,
        1.0e-6,
    )
    .expect("build orbital response problem");
    let prepared = prepare_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
    let geometry = prepared.geometry();
    let mut ao_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared.third_order()),
        Some(prepared.multipole()),
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .expect("construct reusable GFN2 TRAH AO sigma response");

    let zero_step = Array1::<f64>::zeros(problem.layout.len());
    let response_focks = ao_response
        .response_focks(&problem, zero_step.view())
        .expect("build zero-step GFN2 AO sigma response");
    for fock in response_focks {
        let zero = Array2::<f64>::zeros(fock.dim());
        assert!(
            max_abs_matrix_diff(&fock, &zero) < 1.0e-12,
            "zero GFN2 TRAH vector must not include constant density-independent Fock terms"
        );
    }
}

#[test]
fn trah_ao_sigma_includes_active_dense_fock_response() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let prepared = prepare_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
    let geometry = prepared.geometry();
    let nao = basis.nao();
    assert!(
        nao > 1,
        "dense Fock sigma regression needs at least two AOs"
    );
    let nspin = 1;
    let mut base_wfn = ElectronicState::new(&basis, &structure).unwrap();
    base_wfn.initialize_occupation(2, nspin);
    base_wfn.nocc = 2.0;
    base_wfn.nel = vec![1.0, 1.0];
    for occupation in base_wfn.focc.iter_mut().take(2) {
        occupation.fill(0.0);
        occupation[0] = 1.0;
    }
    base_wfn.update_density();
    base_wfn.refresh_mulliken_channels_from_integrals_precomputed(
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
    );

    let mut fock = Array2::<f64>::zeros((nao, nao));
    if nao > 1 {
        fock[[1, 1]] = 1.0;
    }
    let coeff = Array2::<f64>::eye(nao);
    let energies = vec![fock.diag().to_owned()];
    let mut occupation = Array1::<f64>::zeros(nao);
    occupation[0] = 2.0;
    let occupations = vec![occupation];
    let problem =
        OrbitalRotationProblem::build(&[fock], &[coeff], &energies, &occupations, nspin, 1.0e-6)
            .expect("build orbital response problem");
    let step = deterministic_sigma_probe_step(&problem);
    let density_response = problem
        .density_response(step.view())
        .expect("build density response");
    let density_response_norm = density_response
        .iter()
        .flat_map(|density| density.iter())
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    assert!(
        density_response_norm > 0.0,
        "dense Fock sigma regression needs a nonzero density response"
    );
    let mut baseline_response = ScfAoSigmaResponse::new(
        &base_wfn,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared.third_order()),
        Some(prepared.multipole()),
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .expect("construct baseline AO sigma response");
    let calls = Rc::new(RefCell::new(0usize));
    let mut dense = LinearDensityDenseFock {
        scale: 0.25,
        calls: Rc::clone(&calls),
    };
    let mut dense_response = ScfAoSigmaResponse::new(
        &base_wfn,
        &h0,
        true,
        false,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared.third_order()),
        Some(prepared.multipole()),
        None,
        false,
        None,
        None,
        Some(&mut dense),
        0.0,
        None,
    )
    .expect("construct dense AO sigma response");
    assert!(
        dense_response.has_uncovered_analytic_response_terms(),
        "active dense Fock must disable the base analytic shortcut"
    );

    let baseline_focks = baseline_response
        .response_focks(&problem, step.view())
        .expect("build baseline response Focks");
    let dense_focks = dense_response
        .response_focks(&problem, step.view())
        .expect("build dense response Focks");

    assert!(
        *calls.borrow() > 0,
        "AO sigma response must call the active dense Fock contribution"
    );
    for ((dense_fock, baseline_fock), density) in dense_focks
        .iter()
        .zip(baseline_focks.iter())
        .zip(density_response.iter())
    {
        let expected = density.mapv(|value| 0.25 * value);
        let actual = dense_fock - baseline_fock;
        assert!(
            max_abs_matrix_diff(&actual, &expected) < 1.0e-7,
            "dense Fock derivative must participate in AO sigma"
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: WIP g-xTB TRAH convergence probe; run with --features diagnostic-tests
fn gxtb_water_trah_builds_ao_basis_sigma_response() {
    reset_trah_ao_sigma_response_calls();
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.trah.enabled = true;
    settings.trah.trust_radius = 0.05;
    settings.trah.max_reduced_dimension = 4;
    settings.trah.min_tol_micro = 1.0e-8;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run forced TRAH g-xTB water AO sigma probe");

    assert_eq!(result.wavefunction.nspin, 1);
    assert!(
        trah_ao_sigma_response_calls() > 0,
        "TRAH should build AO-basis sigma response vectors"
    );
    assert!(result.energy.is_finite());
}

#[test]
fn gxtb_trah_ao_sigma_zero_step_cancels_constant_potential_terms() {
    let structure = water_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_macrocycle_traces = true;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        None,
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run one-cycle g-xTB water response baseline");
    let trace = result
        .info
        .macrocycle_traces
        .last()
        .expect("one-cycle trace should be recorded");
    let nspin = result.wavefunction.nspin.max(1);
    let occupations: Vec<Array1<f64>> = (0..nspin)
        .map(|spin| {
            result
                .wavefunction
                .logical_occupation(spin)
                .expect("logical occupations should be available")
        })
        .collect();
    let problem = OrbitalRotationProblem::build(
        &trace.solved_fock,
        &result.wavefunction.coeff,
        &result.wavefunction.emo,
        &occupations,
        nspin,
        1.0e-6,
    )
    .expect("build orbital response problem");

    let cn = prepared.cn();
    let geometry = prepared
        .geometry()
        .expect("prepared geometry cache should be present");
    let gxtb = prepared
        .gxtb_runtime()
        .expect("prepared g-xTB runtime should be present");
    let multipole = None;
    let third_order = None;
    let gxtb_aes = Some(&gxtb.aes);
    let gxtb_spin_polarization = Some(&gxtb.spin_polarization);
    let gxtb_pre_scf_components = gxtb.pre_scf_components.as_deref();
    let gxtb_model = Some(&gxtb.model);
    let mut ao_response = ScfAoSigmaResponse::new(
        &result.wavefunction,
        &h0,
        false,
        true,
        &structure,
        &basis,
        &geometry.integrals.overlap,
        &geometry.integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
        None,
        None,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        cn,
        third_order,
        multipole,
        None,
        false,
        None,
        None,
        None,
        0.0,
        None,
    )
    .expect("construct reusable TRAH AO sigma response");

    let zero_step = Array1::<f64>::zeros(problem.layout.len());
    let response_focks = ao_response
        .response_focks(&problem, zero_step.view())
        .expect("build zero-step AO sigma response");
    for fock in response_focks {
        let zero = Array2::<f64>::zeros(fock.dim());
        assert!(
            max_abs_matrix_diff(&fock, &zero) < 1.0e-12,
            "zero TRAH vector must not include constant density-independent Fock terms"
        );
    }
}

#[test]
fn gfn2_fe3o4_pbc_trah_sigma_matches_finite_difference_gradient() {
    assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
        "Fe3O4 magnetite",
        "Fe3O4_magnetite_primitive.poscar",
        4,
    );
}

#[test]
fn gfn2_ce2o3_pbc_trah_sigma_matches_finite_difference_gradient() {
    assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
        "Ce2O3 A-type",
        "Ce2O3_a_type.poscar",
        2,
    );
}

#[test]
fn gfn2_mno2_pbc_trah_sigma_matches_finite_difference_gradient() {
    assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
        "MnO2 pyrolusite",
        "MnO2_pyrolusite.poscar",
        6,
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: long WIP Fe3O4 AutoTRAH convergence probe; run with --features diagnostic-tests --release
fn gxtb_fe3o4_pbc_autotrah_orbital_update_smoke() {
    let structure = fe3o4_pbc_structure_for_gxtb_trace();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
    let spin_polarization = SpinPolarization::new(&structure, &basis);

    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 3;
    settings.convergence.energy = -1.0;
    settings.convergence.density = -1.0;
    settings.collect_info = true;
    settings.kdiis.enabled = true;
    settings.kdiis.start_iteration = 2;
    settings.kdiis.max_rotation_norm = 0.05;
    settings.auto_trah.enabled = true;
    settings.auto_trah.min_iterations = 2;
    settings.auto_trah.interpolation_points = 2;
    settings.auto_trah.trigger_decades = 100.0;
    settings.trah.trust_radius = 0.05;
    settings.trah.max_reduced_dimension = 6;
    settings.trah.min_tol_micro = 1.0e-8;

    let result = run_prepared_coulomb_scf(
        &structure,
        &basis,
        &h0,
        None,
        Some(&spin_polarization),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .expect("run AutoTRAH/KDIIS Fe3O4 PBC spin g-xTB SCF smoke probe");

    assert_eq!(result.wavefunction.nspin, 2);
    assert_eq!(result.iterations, 3);
    assert_eq!(result.info.convergence_history.len(), 3);
    assert!(result.energy.is_finite());
    for record in &result.info.convergence_history {
        assert!(
            record.orbital_gradient.is_finite(),
            "Fe3O4 AutoTRAH orbital gradient should be finite"
        );
    }
    for ispin in 0..2 {
        assert_symmetric_matrix(
            "Fe3O4 AutoTRAH density",
            &result.wavefunction.density[ispin],
            1.0e-8,
        );
    }
}
