//! CPU orbital-escape seed invariants.
//! No test in this file is a voltage or global orbital-stability certificate.

use mctc::io::{read_poscar, CoordinateUnit, Structure};
use ndarray::{Array1, Array2, Array3};
use serde_json::json;
use std::{fs::File, path::PathBuf};
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{
    GxtbPeriodicSampling, Model, PreparedSystem,
};
use tb::xtb::Gxtb;

#[path = "support/gxtb_orbital_escape.rs"]
mod orbital_escape;
#[path = "support/gxtb_voltage_stability.rs"]
mod orbital_stability;

fn phase(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

struct EnergyOwner {
    structure: Structure,
    model: Model,
    prepared: PreparedSystem,
}

impl EnergyOwner {
    fn new(structure: &Structure) -> Result<Self, String> {
        let model = Model::from_gxtb_tables(structure).map_err(|e| e.to_string())?;
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            structure: structure.clone(),
            model,
            prepared,
        })
    }

    fn refresh(&self, density: &[Array2<f64>]) -> Result<ElectronicState, String> {
        self.model
            .fixed_density_wavefunction_from_density_channels(
                &self.structure,
                &self.prepared.acp_basis,
                &self.prepared.scf_integrals,
                density,
            )
            .map_err(|e| e.to_string())
    }
}

// Independent scalar Cholesky/backsolve, C=L^(-T), distinct from the seed's
// rank-two MO update. The actual Li/C Gamma overlaps are nonorthogonal.
fn metric_coefficients(overlap: &Array2<f64>) -> Array2<f64> {
    let n = overlap.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut value = overlap[[i, j]];
            for k in 0..j {
                value -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                assert!(value.is_finite() && value > 0.0);
                l[[i, j]] = value.sqrt();
            } else {
                l[[i, j]] = value / l[[j, j]];
            }
        }
    }
    let mut c = Array2::<f64>::zeros((n, n));
    for column in 0..n {
        for row in (0..n).rev() {
            let mut value = if row == column { 1.0 } else { 0.0 };
            for k in row + 1..n {
                value -= l[[k, row]] * c[[k, column]];
            }
            c[[row, column]] = value / l[[row, row]];
        }
    }
    c
}

fn filling(n: usize, electrons: f64) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| {
        let remaining = electrons - i as f64;
        if remaining >= 1.0 {
            1.0
        } else if remaining > 0.0 {
            remaining
        } else {
            0.0
        }
    })
}

fn check_scalar_populations(state: &ElectronicState, overlap: &Array2<f64>) {
    let mut populations = vec![vec![0.0; state.n0sh.len()]; state.nspin];
    for spin in 0..state.nspin {
        for mu in 0..overlap.nrows() {
            for nu in 0..overlap.ncols() {
                populations[spin][state.ao_to_shell[mu]] +=
                    state.density[spin][[mu, nu]] * overlap[[nu, mu]];
            }
        }
    }
    let mut atoms = vec![vec![0.0; state.n0at.len()]; state.nspin];
    for shell in 0..state.n0sh.len() {
        let alpha = populations[0][shell];
        let beta = if state.nspin == 2 {
            populations[1][shell]
        } else {
            0.0
        };
        let charge = state.n0sh[shell] - alpha - beta;
        assert!((state.qsh[0][shell] - charge).abs() < 2e-11);
        atoms[0][state.shell_to_atom[shell]] += charge;
        if state.nspin == 2 {
            let spin_charge = beta - alpha;
            assert!((state.qsh[1][shell] - spin_charge).abs() < 2e-11);
            atoms[1][state.shell_to_atom[shell]] += spin_charge;
        }
    }
    for spin in 0..state.nspin {
        for atom in 0..state.n0at.len() {
            assert!((state.qat[spin][atom] - atoms[spin][atom]).abs() < 2e-11);
        }
    }
}

#[test]
fn gxtb_orbital_escape_seeds_preserve_metric_and_refresh_li_c_populations() {
    for (name, nspin, unpaired) in [("graphite", 1, 0), ("lic6", 2, 1)] {
        let grid = GxtbPeriodicSampling::new(&phase(name), [1, 1, 1], unpaired, 64).unwrap();
        let owner = EnergyOwner::new(grid.supercell()).unwrap();
        let overlap = &owner.prepared.scf_integrals.overlap;
        let n = overlap.nrows();
        assert!(overlap
            .indexed_iter()
            .any(|((i, j), value)| i != j && value.abs() > 1e-3));
        let c = metric_coefficients(overlap);
        let mut reference = owner.refresh(&vec![Array2::zeros((n, n)); nspin]).unwrap();
        reference.coeff = vec![c; nspin];
        reference.focc = reference
            .nel
            .iter()
            .map(|&count| filling(n, count))
            .collect();
        reference.emo = vec![Array1::from_shape_fn(n, |i| i as f64); nspin];
        reference.update_density();
        reference.compute_charges(overlap);
        reference.refresh_mulliken_atomic_multipoles_from_integrals(&owner.prepared.scf_integrals);
        // Deliberately stale derivative data must never survive a rotated seed.
        reference.xmat = vec![Array2::from_elem((n, n), 37.0); nspin];
        reference.dqatdr =
            vec![
                Array3::from_elem((3, owner.structure.natoms, owner.structure.natoms), 29.0);
                nspin
            ];
        let original = reference.clone();
        let mut largest_population_change = 0.0_f64;
        let mut last = None;
        for spin in 0..nspin {
            for angle in [-0.005, 0.005, -0.01, 0.01, -0.05, 0.05] {
                let rotation = orbital_escape::Rotation {
                    spin,
                    occupied: 0,
                    virtual_orbital: n - 1,
                    angle_rad: angle,
                    source_curvature: -1.0,
                };
                let (seed, report) =
                    orbital_escape::rotated_restart(&reference, overlap, rotation, |density| {
                        owner.refresh(density)
                    })
                    .unwrap();
                assert_eq!(seed.nel, reference.nel);
                assert_eq!(seed.focc, reference.focc);
                assert_eq!(seed.kt.to_bits(), reference.kt.to_bits());
                assert_eq!(seed.nocc.to_bits(), reference.nocc.to_bits());
                assert_eq!(seed.nuhf.to_bits(), reference.nuhf.to_bits());
                assert!(seed.xmat.iter().all(|x| x.dim() == (0, 0)));
                assert!(
                    seed.dqatdr.is_empty()
                        && seed.dqatdL.is_empty()
                        && seed.dqshdr.is_empty()
                        && seed.dqshdL.is_empty()
                );
                assert!(report["spin_particle_count_drift"].as_f64().unwrap() < 2e-11);
                // Independent closed-form rank-two density variation.
                let f = reference.logical_occupation(spin).unwrap();
                let df = f[0] - f[n - 1];
                let (s, c) = angle.sin_cos();
                for channel in 0..nspin {
                    for mu in 0..n {
                        for nu in 0..n {
                            let mut expected = reference.density[channel][[mu, nu]];
                            if channel == spin {
                                let xmu = reference.coeff[spin][[mu, 0]];
                                let xnu = reference.coeff[spin][[nu, 0]];
                                let ymu = reference.coeff[spin][[mu, n - 1]];
                                let ynu = reference.coeff[spin][[nu, n - 1]];
                                expected += df
                                    * (s * s * (ymu * ynu - xmu * xnu)
                                        + s * c * (xmu * ynu + ymu * xnu));
                            }
                            assert!((seed.density[channel][[mu, nu]] - expected).abs() < 2e-11);
                        }
                    }
                }
                check_scalar_populations(&seed, overlap);
                let independently_refreshed = owner.refresh(&seed.density).unwrap();
                assert_eq!(seed.dpat, independently_refreshed.dpat);
                assert_eq!(seed.qpat, independently_refreshed.qpat);
                largest_population_change = seed
                    .qsh
                    .iter()
                    .zip(&reference.qsh)
                    .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()))
                    .fold(largest_population_change, f64::max);
                last = Some(seed);
            }
        }
        assert!(
            largest_population_change > 1e-5,
            "rotations must alter real shell populations"
        );
        assert_eq!(reference.coeff, original.coeff);
        assert_eq!(reference.density, original.density);
        assert_eq!(reference.qsh, original.qsh);
        assert_eq!(reference.xmat, original.xmat);
        // Exercise the actual restart-layout boundary without an SCF solve.
        let mut calculation = Gxtb::default().with_gamma_exchange_truncation(1.5, 2.0).unwrap().prepare(owner.structure.clone()).unwrap();
        calculation.replace_state(last.unwrap()).unwrap();
        let mut broken = reference.clone();
        broken.density[0][[0, 0]] += 0.01;
        let invalid = orbital_escape::rotated_restart(
            &broken,
            overlap,
            orbital_escape::Rotation {
                spin: 0,
                occupied: 0,
                virtual_orbital: n - 1,
                angle_rad: 0.01,
                source_curvature: -1.0,
            },
            |_| panic!("incoherent origin must fail before population refresh"),
        );
        assert!(invalid.is_err());
    }
}

#[test]
fn gxtb_orbital_escape_plan_is_bounded_and_requires_resolved_curvature() {
    let direction = |occupied, curvature| {
        json!({
            "spin":0,"occupied":occupied,"virtual":9,"negative_curvature":true,
            "curvature_hartree_per_rad2":[curvature,curvature],
            "curvature_step_error_estimate":1e-5,"curvature_roundoff_floor":1e-7
        })
    };
    let probe = json!({
        "status":"unstable_negative_curvature",
        "directions":[direction(2,-1.0),direction(3,-4.0),direction(4,-2.0),direction(3,-4.0)]
    });
    let plan = orbital_escape::rotation_plan(&probe).unwrap();
    assert_eq!(plan.len(), 12);
    for (group, expected_occupied) in plan.chunks(6).zip([3, 4]) {
        assert!(group
            .iter()
            .all(|rotation| rotation.occupied == expected_occupied));
        assert_eq!(
            group
                .iter()
                .map(|rotation| rotation.angle_rad)
                .collect::<Vec<_>>(),
            [-0.005, 0.005, -0.01, 0.01, -0.05, 0.05]
        );
    }
    let mut invalid = probe.clone();
    invalid["directions"][0]["curvature_hartree_per_rad2"] = json!([1.0, 1.0]);
    assert!(orbital_escape::rotation_plan(&invalid).is_err());
    invalid["status"] = json!("no_negative_direction_in_limited_probe");
    assert!(orbital_escape::rotation_plan(&invalid).is_err());
}

#[path = "support/gxtb_orbital_line_search.rs"]
mod orbital_line_search;

#[test]
fn gxtb_geodesic_pi_over_two_preserves_li_c_occupations_and_reference_data() {
    for (name, nspin, unpaired) in [("graphite", 1, 0), ("lic6", 2, 1)] {
        let grid = GxtbPeriodicSampling::new(&phase(name), [1, 1, 1], unpaired, 64).unwrap();
        let owner = EnergyOwner::new(grid.supercell()).unwrap();
        let overlap = &owner.prepared.scf_integrals.overlap;
        let n = overlap.nrows();
        let mut original = owner.refresh(&vec![Array2::zeros((n, n)); nspin]).unwrap();
        original.coeff = vec![metric_coefficients(overlap); nspin];
        original.focc = original.nel.iter().map(|&nel| filling(n, nel)).collect();
        original.emo = vec![Array1::from_shape_fn(n, |i| i as f64); nspin];
        original.update_density();
        original.compute_charges(overlap);
        original.refresh_mulliken_atomic_multipoles_from_integrals(&owner.prepared.scf_integrals);
        let snapshot = original.clone();
        for spin in 0..nspin {
            for angle in [
                0.05,
                0.1,
                0.2,
                0.4,
                0.8,
                orbital_line_search::LINE_ANGLE_CAP,
            ] {
                for sign in [-1.0, 1.0] {
                    let rotation = orbital_escape::Rotation {
                        spin,
                        occupied: 0,
                        virtual_orbital: n - 1,
                        angle_rad: sign * angle,
                        source_curvature: -1.0,
                    };
                    let (seed, metrics) = orbital_line_search::geodesic_restart(
                        &original,
                        overlap,
                        rotation,
                        |density| owner.refresh(density),
                    )
                    .unwrap();
                    assert_eq!(seed.focc, original.focc);
                    assert_eq!(seed.nel, original.nel);
                    assert_eq!(seed.n0sh, original.n0sh);
                    assert_eq!(seed.n0at, original.n0at);
                    assert_eq!(seed.ao_to_atom, original.ao_to_atom);
                    assert_eq!(seed.ao_to_shell, original.ao_to_shell);
                    assert_eq!(seed.shell_to_atom, original.shell_to_atom);
                    assert_eq!(seed.nocc.to_bits(), original.nocc.to_bits());
                    assert_eq!(seed.nuhf.to_bits(), original.nuhf.to_bits());
                    assert!(metrics["spin_particle_count_drift"].as_f64().unwrap() < 2e-11);
                    assert!(seed.xmat.iter().all(|x| x.dim() == (0, 0)));
                    let f = original.logical_occupation(spin).unwrap();
                    let df = f[0] - f[n - 1];
                    let (s, c) = (sign * angle).sin_cos();
                    for channel in 0..nspin {
                        for mu in 0..n {
                            for nu in 0..n {
                                let mut expected = original.density[channel][[mu, nu]];
                                if channel == spin {
                                    let xmu = original.coeff[spin][[mu, 0]];
                                    let xnu = original.coeff[spin][[nu, 0]];
                                    let ymu = original.coeff[spin][[mu, n - 1]];
                                    let ynu = original.coeff[spin][[nu, n - 1]];
                                    expected += df
                                        * (s * s * (ymu * ynu - xmu * xnu)
                                            + s * c * (xmu * ynu + ymu * xnu));
                                }
                                assert!((seed.density[channel][[mu, nu]] - expected).abs() < 2e-11);
                            }
                        }
                    }
                    if angle == orbital_line_search::LINE_ANGLE_CAP {
                        // At pi/2 there is a signed column swap, not any change
                        // to the stored occupation vector or shell reference.
                        for mu in 0..n {
                            assert!(
                                (seed.coeff[spin][[mu, 0]]
                                    - sign * original.coeff[spin][[mu, n - 1]])
                                .abs()
                                    < 2e-11
                            );
                            assert!(
                                (seed.coeff[spin][[mu, n - 1]]
                                    + sign * original.coeff[spin][[mu, 0]])
                                .abs()
                                    < 2e-11
                            );
                        }
                    }
                    check_scalar_populations(&seed, overlap);
                    let fresh = owner.refresh(&seed.density).unwrap();
                    assert_eq!(seed.dpat, fresh.dpat);
                    assert_eq!(seed.qpat, fresh.qpat);
                }
            }
        }
        assert_eq!(original.coeff, snapshot.coeff);
        assert_eq!(original.density, snapshot.density);
        assert_eq!(original.focc, snapshot.focc);
        assert_eq!(original.n0sh, snapshot.n0sh);
        assert_eq!(original.qsh, snapshot.qsh);
        let too_far = orbital_escape::Rotation {
            spin: 0,
            occupied: 0,
            virtual_orbital: n - 1,
            angle_rad: orbital_line_search::LINE_ANGLE_CAP + 0.001,
            source_curvature: -1.0,
        };
        assert!(
            orbital_line_search::geodesic_restart(&original, overlap, too_far, |_| panic!(
                "out-of-bound angle must fail before density refresh"
            ))
            .is_err()
        );
    }
}

// The scalar minimizer is tested independently of its quantum-state factory.
// This placeholder state is never submitted to an SCF/root selector.
fn analytic_line_sample(energy: f64) -> orbital_escape::PreparedSeed {
    orbital_escape::PreparedSeed {
        state: ElectronicState::default(),
        total_energy: energy,
        combined_exchange_energy: 0.0,
        diagnostics: json!({"analytic_scalar_test":true}),
    }
}

#[test]
fn gxtb_geodesic_line_brackets_and_recovers_known_double_well_minima() {
    let direction = orbital_escape::Rotation {
        spin: 0,
        occupied: 0,
        virtual_orbital: 1,
        angle_rad: 0.0,
        source_curvature: -2.0,
    };
    for sign in [-1.0, 1.0] {
        let line = orbital_line_search::minimize_line(0.0, 1e-11, direction, sign, |rotation| {
            let population = rotation.angle_rad.sin().powi(2);
            // E=-sin^2(theta)+2sin^4(theta), minima +/-pi/6, E=-1/8.
            Ok(analytic_line_sample(-population + 2.0 * population.powi(2)))
        });
        assert!(line.best_seed.is_some());
        assert!(
            (line.record["best_angle_rad"].as_f64().unwrap() - sign * std::f64::consts::PI / 6.0)
                .abs()
                < 1e-3
        );
        assert!((line.best_seed.unwrap().total_energy + 0.125).abs() < 1e-6);
        assert_eq!(line.record["golden_iterations"], 16);
        assert!(line.record["line_energy_evaluations"].as_u64().unwrap() <= 24);
        assert_eq!(line.record["line_minimum_certified"], false);
    }
    let near_origin = orbital_line_search::minimize_line(0.0, 1e-11, direction, 1.0, |rotation| {
        let population = rotation.angle_rad.sin().powi(2);
        Ok(analytic_line_sample(
            -population + 120.0 * population.powi(2),
        ))
    });
    assert_eq!(
        near_origin.record["bracket"]["angle_magnitudes_rad"],
        json!([0.0, 0.05, 0.1])
    );
    assert_eq!(
        near_origin.record["bracket"]["middle_is_no_higher_than_endpoints"],
        true
    );
}

#[test]
fn gxtb_geodesic_line_retains_boundary_and_failed_samples() {
    let direction = orbital_escape::Rotation {
        spin: 0,
        occupied: 0,
        virtual_orbital: 1,
        angle_rad: 0.0,
        source_curvature: -2.0,
    };
    let boundary = orbital_line_search::minimize_line(0.0, 1e-11, direction, 1.0, |rotation| {
        Ok(analytic_line_sample(-rotation.angle_rad.sin().powi(2)))
    });
    assert_eq!(boundary.record["status"], "angular_boundary_reached");
    assert_eq!(
        boundary.record["best_angle_rad"],
        orbital_line_search::LINE_ANGLE_CAP
    );
    assert_eq!(boundary.record["golden_iterations"], 0);
    assert_eq!(boundary.record["line_minimum_certified"], false);
    let failed = orbital_line_search::minimize_line(0.0, 1e-11, direction, 1.0, |rotation| {
        if rotation.angle_rad > 0.2 {
            Err("injected energy evaluation failure".into())
        } else {
            Ok(analytic_line_sample(-rotation.angle_rad.sin().powi(2)))
        }
    });
    assert!(failed.best_seed.is_some());
    assert_eq!(failed.record["best_angle_rad"], 0.2);
    assert_eq!(failed.record["status"], "expansion_evaluation_failed");
    assert_eq!(
        failed.record["samples"].as_array().unwrap().last().unwrap()["status"],
        "energy_evaluation_failed"
    );
    let flat = orbital_line_search::minimize_line(0.0, 1e-11, direction, 1.0, |_| {
        Ok(analytic_line_sample(0.0))
    });
    assert!(flat.best_seed.is_none());
    assert_eq!(flat.record["status"], "initial_step_did_not_lower_energy");
}

#[test]
fn gxtb_geodesic_flat_objective_rejects_descent_from_allowed_ledger_offset() {
    let direction = orbital_escape::Rotation {
        spin: 0,
        occupied: 0,
        virtual_orbital: 1,
        angle_rad: 0.0,
        source_curvature: -2.0,
    };
    for offset in [-5e-10, 5e-10] {
        let probe = json!({"baseline_total_energy_hartree":offset});
        let origin = orbital_line_search::fixed_density_line_origin(0.0, &probe).unwrap();
        assert_eq!(origin, offset);
        let line = orbital_line_search::minimize_line(origin, 1e-11, direction, 1.0, |_| {
            Ok(analytic_line_sample(offset))
        });
        assert!(line.best_seed.is_none());
        assert_eq!(line.record["status"], "initial_step_did_not_lower_energy");
        assert_eq!(line.record["original_total_energy_hartree"], offset);
        assert_eq!(
            line.record["samples"][1]["minus_original_energy_hartree"],
            0.0
        );
        assert_eq!(line.record["samples"][1]["genuine_descent"], false);
        assert!(line.record["bracket"].is_null());
    }
    assert!(orbital_line_search::fixed_density_line_origin(
        0.0,
        &json!({"baseline_total_energy_hartree":2e-9}),
    )
    .is_err());
}
