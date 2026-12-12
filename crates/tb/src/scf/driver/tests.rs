#![allow(dead_code)]

#[test]
fn checked_fock_preserves_diis_fallback_when_exchange_cancels_upper_entry() {
    let mut checked = [ndarray::array![[3.0, 2.0], [0.0, 1.0]]];
    BaseFockLayout::BeforeExchange.prepare(&mut checked);
    checked[0] += &ndarray::array![[0.0, -2.0], [-2.0, 0.0]];
    symmetrize_fock_storage_tiled(&mut checked[0]);
    assert_eq!(checked[0], ndarray::array![[3.0, -2.0], [-2.0, 1.0]]);
}

#[test]
fn orbital_descent_prefilter_is_scale_invariant_and_rejects_invalid_steps() {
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
    let mut problem = template;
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
        settings.convergence.energy_tolerance = 1e-10;
        settings.convergence.density_tolerance = 1e-8;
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
fn inactive_gauge_trials_preserve_raw_state_and_metric_density_for_both_mo_conventions() {
    let structure = water_structure_for_gfn2_trace();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let n = basis.nao();
    let scale = Array1::from_shape_fn(n, |i| 1.0 + 0.07 * i as f64);
    let y = Array2::from_diag(&scale);
    let overlap = y.dot(&y);
    for (nspin, inactive_mos) in [
        (1, ScfTrahInactiveMOs::NotSet),
        (2, ScfTrahInactiveMOs::NotSet),
        (1, ScfTrahInactiveMOs::Canonical),
        (2, ScfTrahInactiveMOs::Canonical),
    ] {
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
        let settings = ScfTrahSettings {
            inactive_mos,
            ..ScfTrahSettings::default()
        };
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
            "tb-gauge-restart-{}-{nspin}-{}.npz",
            std::process::id(),
            matches!(inactive_mos, ScfTrahInactiveMOs::Canonical) as u8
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
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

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
fn trah_control_policy_gates_convergence_activation_and_trust_radius() {
    // Orbital convergence replaces density convergence only after the SCC guard.
    for (args, expected) in [
        ((true, false, true, true), ConvergenceStatus::FullyConverged),
        ((false, false, true, true), ConvergenceStatus::DensityConverged),
        ((true, true, true, false), ConvergenceStatus::EnergyConverged),
        ((true, true, true, true), ConvergenceStatus::FullyConverged),
        ((true, true, false, false), ConvergenceStatus::FullyConverged),
    ] {
        assert_eq!(
            scf_convergence_status(args.0, args.1, args.2, args.3),
            expected,
            "{args:?}"
        );
    }

    // The SCC guard requires a converged charge state.
    assert!(trah_scc_guard_allows_convergence(
        true, 1.0e-3, None, 1.0e-6
    ));
    for (residual, reference) in [
        (5.0e-6, None),
        (9.5e-4, Some(1.0e-3)),
        (1.2e-3, Some(1.0e-3)),
        (f64::INFINITY, Some(1.0e-3)),
    ] {
        assert!(!trah_scc_guard_allows_convergence(
            false, residual, reference, 1.0e-6
        ));
    }

    // AutoTRAH runs TRAH in the triggering macrocycle, and active TRAH never
    // falls back to diagonalization.
    for (a, b, c, d) in [
        (true, true, 20, false),
        (true, false, 21, false),
        (true, false, 0, true),
        (true, false, 0, false),
    ] {
        assert!(trah_can_replace_diagonalization(a, b, c, d));
    }

    // The triggering macrocycle suppresses the level shift and Fock-DIIS.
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

    // An explicitly activated phase suspends the standard accelerators.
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

    // The model ratio rejects and shrinks a bad boundary step and grows a good one.
    for (trial_energy, trial_gradient, accept) in [(-9.99, 0.12, false), (-10.009, 0.04, true)] {
        let decision = trah_step_acceptance(TrahStepAcceptanceInput {
            previous_energy: -10.0,
            trial_energy,
            previous_gradient: 0.1,
            trial_gradient,
            predicted_reduction: 1.0e-2,
            step_norm: 0.4,
            trust_radius: 0.4,
            trust_radius_hit: true,
        });
        assert_eq!(decision.accept, accept);
        if accept {
            assert!(decision.ratio > 0.75);
            assert!(decision.next_trust_radius > 0.4);
        } else {
            assert!(decision.ratio < 0.0);
            assert!(decision.next_trust_radius < 0.4);
        }
    }

    // A trial refreshes Fermi occupations from the post-step Fock.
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

fn assert_gfn2_pbc_sigma_uses_analytic_response(label: &str, filename: &str, num_unpaired: usize) {
    let mut structure = read_periodic_parity_structure_for_scf_driver(filename);
    structure.num_unpaired = num_unpaired;
    let (basis, h0, coulomb_model, mut prepared) = prepare_gfn2_trace_state(&structure);
    let spin_polarization = SpinPolarization::new(&structure, &basis);
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 1;
    settings.convergence.energy_tolerance = -1.0;
    settings.convergence.density_tolerance = -1.0;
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
        0.0,
        None,
    )
    .unwrap_or_else(|err| panic!("construct {label} AO sigma response: {err}"));
    let nao = basis.nao();
    let [first, second] = [0, 1].map(|seed| {
        (0..nspin)
            .map(|spin| Array2::from_shape_fn((nao, nao), |(mu, nu)| {
                let phase = 1 + mu.min(nu) * (seed + 2) + mu.max(nu) * 17 + 3 * spin;
                0.02 * (phase as f64).cos()
            }))
            .collect::<Vec<_>>()
    });
    assert_trah_response_linearity_and_reciprocity(&problem, &mut ao_response, &first, &second);
}

fn assert_trah_response_linearity_and_reciprocity(
    problem: &OrbitalRotationProblem,
    response: &mut ScfAoSigmaResponse<'_>,
    first: &[Array2<f64>],
    second: &[Array2<f64>],
) {
    let mixed: Vec<_> = first.iter().zip(second).map(|(u, v)| u * 0.3 - v * 0.7).collect();
    let [first_fock, second_fock, mixed_fock] = [first, second, &mixed].map(|direction| {
        response.response_focks_for_density_response(problem, direction).unwrap()
    });
    let mut first_second = 0.0;
    let mut second_first = 0.0;
    let mut norm = 0.0;
    for spin in 0..problem.nspin() {
        let linear = &first_fock[spin] * 0.3 - &second_fock[spin] * 0.7;
        assert!(max_abs_matrix_diff(&linear, &mixed_fock[spin]) < 1e-10);
        assert!(max_abs_matrix_diff(&first_fock[spin], &first_fock[spin].t().to_owned()) < 1e-12);
        first_second += (&first[spin] * &second_fock[spin]).sum();
        second_first += (&second[spin] * &first_fock[spin]).sum();
        norm += (&first_fock[spin] * &first_fock[spin]).sum();
    }
    assert!(norm > 1e-12);
    assert!(
        (first_second - second_first).abs() < 1e-10,
        "TRAH reciprocity: {first_second:e} versus {second_first:e}"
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
        let gxtb_aes = gxtb.aes.as_ref();
        let gxtb_spin = gxtb.spin_polarization.as_ref();
        let gxtb_model = Some(&gxtb.model);
        let gxtb_model_cache = gxtb.model_cache.as_ref();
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

struct LinearDensityDenseFock {
    scale: f64,
    calls: Arc<AtomicUsize>,
}

impl DenseFockContribution for LinearDensityDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<f64>]) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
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
fn scf_info_histories_follow_collect_info_and_use_commutator_gradient() {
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

    // collect_info = false skips every history.
    let quiet = ScfSettings {
        collect_info: false,
        ..ScfSettings::default()
    };
    let result = scf_iterate(&structure, &basis, &h0, &quiet).unwrap();
    assert!(result.info.dipole_history.is_empty());
    assert!(result.info.dipole_magnitude_history.is_empty());
    assert!(result.info.final_dipole.is_none());
    assert!(result.info.energy_history.is_empty());

    let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
    let geometry = geometry.as_problem();
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = 2;
    settings.convergence.energy_tolerance = -1.0;
    settings.convergence.density_tolerance = -1.0;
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
    assert!(!result.info.dipole_history.is_empty());
    assert_eq!(
        result.info.dipole_history.len(),
        result.info.energy_history.len()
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
fn gxtb_exhausted_scf_retains_terminal_residuals_with_and_without_info() {
    use std::sync::{Arc, Mutex};
    for collect_info in [true, false] {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&structure);
        let terminal = Arc::new(Mutex::new(None));
        let collected = terminal.clone();
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy_tolerance = 1e-30;
        settings.convergence.density_tolerance = 1e-30;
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
fn gfn2_water_trah_uses_analytic_sigma_with_empty_interactions_and_d4_dispersion() {
    reset_trah_ao_sigma_response_calls();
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
    settings.convergence.energy_tolerance = -1.0;
    settings.convergence.density_tolerance = -1.0;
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
    assert!(result.energy.is_finite());
}

#[test]
fn trah_ao_sigma_rejects_dense_fock_without_analytical_response() {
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
    let calls = Arc::new(AtomicUsize::new(0));
    let mut dense = LinearDensityDenseFock {
        scale: 0.25,
        calls: Arc::clone(&calls),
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
        Some(&mut dense),
        0.0,
        None,
    )
    .expect("construct dense AO sigma response");
    let error = dense_response
        .response_focks(&problem, step.view())
        .expect_err("dense Fock must supply an analytical tangent");
    assert!(matches!(error, Error::UnsupportedProperty(_)));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn gxtb_trah_response_is_linear_and_reciprocal_for_restricted_unrestricted_and_periodic() {
    let water = water_structure_for_gxtb_trace();
    let mut cation = water.clone();
    cation.total_charge = 1.0;
    cation.num_unpaired = 1;
    let periodic = water.clone().with_lattice(
        Lattice::new(nalgebra::Matrix3::from_diagonal_element(16.0)),
        PeriodicBoundary::Bulk,
    );
    check_native_gxtb_trah_response(water);
    check_native_gxtb_trah_response(cation);
    check_native_gxtb_trah_response(periodic);
}

fn check_native_gxtb_trah_response(structure: Structure) {
    let (basis, h0, prepared) = prepare_gxtb_trace_state(&structure);
    let mut method = crate::xtb::Gxtb::default();
    let expected_spins = if structure.num_unpaired == 0 { 1 } else { 2 };
    if expected_spins == 2 {
        method = method.with_spin_polarization();
    }
    let truncation = if structure.periodic == PeriodicBoundary::None {
        None
    } else {
        method = method.with_gamma_exchange_truncation(3.0, 4.0).unwrap();
        Some(gxtb::GammaExchangeTruncation::new(3.0, 4.0).unwrap())
    };
    let mut calculation = method.prepare(structure.clone()).unwrap();
    let energy = calculation
        .energy(&crate::xtb::ScfOptions::default())
        .unwrap();
    assert!(energy.convergence.converged);
    let wavefunction = calculation.state().unwrap().unwrap();
    let nspin = wavefunction.nspin;
    assert_eq!(nspin, expected_spins);
    let occupations: Vec<_> = (0..nspin)
        .map(|spin| wavefunction.logical_occupation(spin).unwrap())
        .collect();
    // The AO density response uses the orbital chart. The base Fock does not
    // enter the identity checked here.
    let focks = vec![Array2::zeros((basis.nao(), basis.nao())); nspin];
    let problem = OrbitalRotationProblem::build(
        &focks,
        &wavefunction.coeff,
        &wavefunction.emo,
        &occupations,
        nspin,
        1e-6,
    )
    .unwrap();

    let cn = prepared.cn();
    let geometry = prepared
        .geometry()
        .expect("prepared geometry cache should be present");
    let gxtb = prepared
        .gxtb_runtime()
        .expect("prepared g-xTB runtime should be present");
    let multipole = None;
    let third_order = None;
    let gxtb_aes = gxtb.aes.as_ref();
    let gxtb_spin_polarization = gxtb.spin_polarization.as_ref();
    let gxtb_pre_scf_components = gxtb.pre_scf_components.as_deref();
    let gxtb_model = Some(&gxtb.model);
    let mut exchange = crate::xtb::gxtb::exchange::dense_fock::Fock::
        from_gxtb_tables_with_gxtb_production_defaults_and_truncation(
            &structure, &basis, truncation,
        ).unwrap();
    let dispersion = D4Dispersion::from_gxtb(&structure);
    let mut ao_response = ScfAoSigmaResponse::new(
        wavefunction,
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
        Some(&dispersion),
        Some(&mut exchange),
        0.0,
        None,
    )
    .expect("construct reusable TRAH AO sigma response");

    assert!(problem.layout.len() > 1);
    let first_step = deterministic_sigma_probe_step(&problem);
    let mut second_step = Array1::zeros(problem.layout.len());
    second_step[1] = 1.0;
    let first = problem.density_response(first_step.view()).unwrap();
    let second = problem.density_response(second_step.view()).unwrap();
    assert_trah_response_linearity_and_reciprocity(&problem, &mut ao_response, &first, &second);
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
fn gfn2_fe3o4_pbc_trah_sigma_uses_analytic_response() {
    assert_gfn2_pbc_sigma_uses_analytic_response(
        "Fe3O4 magnetite",
        "Fe3O4_magnetite_primitive.poscar",
        4,
    );
}

