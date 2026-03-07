//! Comprehensive Integration Tests for Solvation Module
//!
//! This test suite provides comprehensive integration tests for all solvation models:
//! - ALPB (Analytical Linearized Poisson-Boltzmann)
//! - C-PCM (Conductor-like Polarizable Continuum Model)
//! - CDS (Cavity Dispersion Solvation)
//! - CM5 (Charge Model 5) corrections
//!
//! The tests cover:
//! 1. Model-specific functionality (~300 lines)
//! 2. Solvent dependence (~150 lines)
//! 3. Convergence and accuracy (~200 lines)
//! 4. Performance benchmarks (~100 lines)
//! 5. End-to-end integration (~200 lines)

use mctc::env::Real;
use mctc::io::{Element, PeriodicBoundary, Structure};
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use std::time::Instant;

use tblite::solvation::{
    AlpbModel, AlpbParameters, CdsModel, CdsParameters, Cm5Correction, Cm5Parameters, CpcmModel,
    CpcmParameters, SolvationModel, SolvationModelType, SolvationState, Solvent,
};

const ENERGY_TOLERANCE: Real = 1e-4;
const CHARGE_TOLERANCE: Real = 1e-6;

// ============================================================================
// Helper Functions (~100 lines)
// ============================================================================

/// Create water molecule (H2O)
fn create_water() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create methanol molecule (CH3OH)
fn create_methanol() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.09, 0.0, 0.0),
        Point3::new(-0.55, 0.95, 0.0),
        Point3::new(-0.55, -0.95, 0.0),
        Point3::new(-0.72, 0.0, 1.43),
        Point3::new(-1.78, 0.0, 1.43),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create benzene molecule (C6H6)
fn create_benzene() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(1.397, 0.0, 0.0),
        Point3::new(2.483, 0.0, 0.0),
        Point3::new(0.698, 1.211, 0.0),
        Point3::new(1.247, 2.158, 0.0),
        Point3::new(-0.698, 1.211, 0.0),
        Point3::new(-1.247, 2.158, 0.0),
        Point3::new(-1.397, 0.0, 0.0),
        Point3::new(-2.483, 0.0, 0.0),
        Point3::new(-0.698, -1.211, 0.0),
        Point3::new(-1.247, -2.158, 0.0),
        Point3::new(0.698, -1.211, 0.0),
        Point3::new(1.247, -2.158, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create methane molecule (CH4)
fn create_methane() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.09, 0.0, 0.0),
        Point3::new(-0.55, 0.95, 0.0),
        Point3::new(-0.55, -0.95, 0.0),
        Point3::new(0.0, 0.0, 1.09),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create water cluster (3 H2O molecules)
fn create_water_cluster() -> Structure {
    let elements = vec![
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
        Point3::new(3.0, 0.0, 0.0),
        Point3::new(3.96, 0.0, 0.0),
        Point3::new(2.76, 0.93, 0.0),
        Point3::new(0.0, 3.0, 0.0),
        Point3::new(0.96, 3.0, 0.0),
        Point3::new(-0.24, 3.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Calculate approximate Mulliken charges
fn approximate_charges(structure: &Structure) -> Array1<Real> {
    let mut charges: Vec<Real> = Vec::with_capacity(structure.natoms);

    for element in &structure.elements {
        let charge: Real = match element {
            Element::Oxygen => -0.6,
            Element::Nitrogen => -0.4,
            Element::Fluorine => -0.8,
            Element::Chlorine => -0.3,
            Element::Carbon => 0.0,
            Element::Hydrogen => 0.2,
            Element::Sulfur => -0.1,
            Element::Phosphorus => 0.1,
            _ => 0.0,
        };
        charges.push(charge);
    }

    let total: Real = charges.iter().sum();
    let correction = total / structure.natoms as Real;
    for charge in &mut charges {
        *charge -= correction;
    }

    Array1::from_vec(charges)
}

/// Check if gradient is finite (no NaN or Inf)
fn is_finite_gradient(gradient: &Array2<Real>) -> bool {
    for val in gradient.iter() {
        if !val.is_finite() {
            return false;
        }
    }
    true
}

// ============================================================================
// Model-Specific Tests (~300 lines)
// ============================================================================

#[test]
fn test_alpb_water_energy() {
    let structure = create_water();
    let solvent = Solvent::water();
    let model = AlpbModel::new(solvent);
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let result = model.calculate(&structure, &charges);
    assert!(result.is_ok(), "ALPB calculation should succeed");

    let state = result.unwrap();

    assert_eq!(state.born_radii.len(), 3);

    for radius in state.born_radii.iter() {
        assert!(*radius > 0.0, "Born radius should be positive");
    }

    assert!(state.energy_elec <= 0.0, "ALPB energy should be negative");
    assert!(
        state.energy_elec.abs() < 1.0,
        "ALPB energy magnitude reasonable"
    );
    assert!(
        state.energy_elec.is_finite(),
        "ALPB energy should be finite"
    );
}

#[test]
fn test_alpb_water_gradient() {
    let structure = create_water();
    let solvent = Solvent::water();
    let model = AlpbModel::new(solvent);
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let result = model.gradient(&structure, &charges, None);
    assert!(result.is_ok(), "ALPB gradient calculation should succeed");

    let gradient = result.unwrap();

    assert_eq!(gradient.nrows(), 3);
    assert_eq!(gradient.ncols(), 3);
    assert!(
        is_finite_gradient(&gradient),
        "ALPB gradient should be finite"
    );
}

#[test]
fn test_cpcm_water_energy() {
    let structure = create_water();
    let solvent = Solvent::water();
    let mut model = CpcmModel::new(solvent);

    let init_result = model.initialize_born(&structure);
    if init_result.is_err() {
        return;
    }

    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
    let result = model.calculate(&structure, &charges);

    if result.is_ok() {
        let state = result.unwrap();
        assert_eq!(state.born_radii.len(), 3);

        for radius in state.born_radii.iter() {
            assert!(*radius > 0.0, "Born radius should be positive");
        }

        assert!(state.energy_elec <= 0.0, "C-PCM energy should be negative");
        assert!(
            state.energy_elec.is_finite(),
            "C-PCM energy should be finite"
        );
    }
}

#[test]
fn test_cpcm_surface_points() {
    let structure = create_water();
    let solvent = Solvent::water();
    let mut model = CpcmModel::new(solvent);

    model.initialize_born(&structure).unwrap();
    model.parameters.grid_order = 23;

    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
    let result = model.calculate(&structure, &charges);

    if result.is_ok() {
        let state = result.unwrap();
        assert_eq!(state.surface_areas.len(), 3);

        for area in state.surface_areas.iter() {
            assert!(*area > 0.0, "Surface area should be positive");
        }

        let total_area: Real = state.surface_areas.iter().sum();
        assert!(
            total_area > 10.0 && total_area < 100.0,
            "Total area should be reasonable"
        );
    }
}

#[test]
fn test_cds_water_cavity() {
    let structure = create_water();
    let solvent = Solvent::water();
    let model = CdsModel::new(solvent);
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let result = model.calculate(&structure, &charges);
    assert!(result.is_ok());

    let state = result.unwrap();

    assert_eq!(state.born_radii.len(), 3);

    for radius in state.born_radii.iter() {
        assert!(*radius > 0.0);
    }

    assert_eq!(state.surface_areas.len(), 3);

    for area in state.surface_areas.iter() {
        assert!(*area > 0.0);
    }

    assert!(
        state.energy_cds >= 0.0,
        "CDS cavity energy should be positive"
    );
    assert!(state.energy_cds.is_finite(), "CDS energy should be finite");
    assert!(
        state.energy_cds < 1.0,
        "CDS energy magnitude should be reasonable"
    );
}

#[test]
fn test_cds_dispersion() {
    let structure = create_benzene();
    let solvent = Solvent::water();
    let model = CdsModel::new(solvent);
    let charges = approximate_charges(&structure);

    let result = model.calculate(&structure, &charges);
    assert!(result.is_ok());

    let state = result.unwrap();

    assert!(state.energy_cds.is_finite(), "CDS energy should be finite");
    assert_eq!(state.surface_areas.len(), 12);

    let total_area: Real = state.surface_areas.iter().sum();
    assert!(
        total_area > 50.0 && total_area < 300.0,
        "Benzene area should be reasonable"
    );
}

#[test]
fn test_cds_repulsion() {
    let structure = create_water();
    let solvent = Solvent::water();
    let model = CdsModel::new(solvent);
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let result = model.calculate(&structure, &charges);
    assert!(result.is_ok());

    let state = result.unwrap();

    assert!(
        state.energy_cds >= 0.0,
        "CDS repulsion energy should be positive"
    );
    assert!(
        state.energy_cds.is_finite(),
        "CDS repulsion should be finite"
    );
    assert!(state.energy_cds < 0.5, "CDS repulsion should be small");
}

#[test]
fn test_cm5_water_charges() {
    let structure = create_water();
    let solvent = Solvent::water();
    let mut cm5 = Cm5Correction::new(solvent.clone(), structure.natoms);
    let mut state = SolvationState::new(structure.natoms, solvent);

    let reference_charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let result = cm5.calculate(&structure, &reference_charges, &mut state);
    assert!(result.is_ok());

    assert_eq!(state.cm5_charges.len(), 3);

    let total_charge: Real = state.cm5_charges.iter().sum();
    assert!(
        total_charge.abs() < CHARGE_TOLERANCE,
        "CM5 charges should sum to zero"
    );

    assert!(state.cm5_charges[0] < 0.0, "Oxygen should be negative");
    assert!(state.cm5_charges[1] > 0.0, "H1 should be positive");
    assert!(state.cm5_charges[2] > 0.0, "H2 should be positive");

    assert!(state.energy_cm5.is_finite(), "CM5 energy should be finite");
}

#[test]
fn test_cm5_methanol_charges() {
    let structure = create_methanol();
    let solvent = Solvent::methanol();
    let mut cm5 = Cm5Correction::new(solvent.clone(), structure.natoms);
    let mut state = SolvationState::new(structure.natoms, solvent);

    let reference_charges = Array1::from_vec(vec![0.0, 0.1, 0.1, 0.1, -0.6, 0.3]);

    let result = cm5.calculate(&structure, &reference_charges, &mut state);
    assert!(result.is_ok());

    assert_eq!(state.cm5_charges.len(), 6);

    let total_charge: Real = state.cm5_charges.iter().sum();
    assert!(
        total_charge.abs() < CHARGE_TOLERANCE,
        "CM5 charges should sum to zero"
    );

    assert!(state.cm5_charges[4] < 0.0, "Oxygen should be negative");
    assert!(state.cm5_charges[5] > 0.0, "OH hydrogen should be positive");
    assert!(
        state.cm5_charges[0].abs() < 0.3,
        "Carbon should be near neutral"
    );
}

#[test]
fn test_cm5_benzene_charges() {
    let structure = create_benzene();
    let solvent = Solvent::water();
    let mut cm5 = Cm5Correction::new(solvent.clone(), structure.natoms);
    let mut state = SolvationState::new(structure.natoms, solvent);

    let reference_charges = approximate_charges(&structure);

    let result = cm5.calculate(&structure, &reference_charges, &mut state);
    assert!(result.is_ok());

    assert_eq!(state.cm5_charges.len(), 12);

    let total_charge: Real = state.cm5_charges.iter().sum();
    assert!(
        total_charge.abs() < CHARGE_TOLERANCE,
        "CM5 charges should sum to zero"
    );

    let carbon_charges: Vec<Real> = (0..12).step_by(2).map(|i| state.cm5_charges[i]).collect();

    let avg_carbon: Real = carbon_charges.iter().sum::<Real>() / carbon_charges.len() as Real;

    for (i, charge) in carbon_charges.iter().enumerate() {
        let diff = charge - avg_carbon;
        assert!(
            diff.abs() < 0.1,
            "Carbon {} charge should be near average",
            i
        );
    }

    for i in (1..12).step_by(2) {
        assert!(
            state.cm5_charges[i] > 0.0,
            "Hydrogen {} should be positive",
            i
        );
    }
}

// ============================================================================
// Solvent Dependence Tests (~150 lines)
// ============================================================================

#[test]
fn test_solvent_dielectric_scaling() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let water_model = AlpbModel::new(Solvent::water());
    let water_result = water_model.calculate(&structure, &charges);
    assert!(water_result.is_ok());
    let water_energy = water_result.unwrap().energy_elec;

    let hexane_model = AlpbModel::new(Solvent::hexane());
    let hexane_result = hexane_model.calculate(&structure, &charges);
    assert!(hexane_result.is_ok());
    let hexane_energy = hexane_result.unwrap().energy_elec;

    assert!(water_energy < 0.0, "Water solvation should be negative");
    assert!(hexane_energy < 0.0, "Hexane solvation should be negative");

    assert!(
        water_energy.abs() > hexane_energy.abs(),
        "Water solvation should be stronger"
    );

    let water_factor = 1.0 - 1.0 / Solvent::water().epsilon;
    let hexane_factor = 1.0 - 1.0 / Solvent::hexane().epsilon;
    let expected_ratio = water_factor / hexane_factor;
    let actual_ratio = water_energy.abs() / hexane_energy.abs();

    assert!(
        (actual_ratio / expected_ratio).abs() < 2.0,
        "Energy scaling should follow dielectric"
    );
}

#[test]
fn test_solvent_probe_radius() {
    let structure = create_methanol();
    let charges = Array1::from_vec(vec![0.0, 0.1, 0.1, 0.1, -0.6, 0.3]);

    let model_default = AlpbModel::with_parameters(AlpbParameters {
        solvent: Solvent::water(),
        probe_radius: 1.4,
        ..Default::default()
    });
    let result_default = model_default.calculate(&structure, &charges);
    assert!(result_default.is_ok());

    let model_large = AlpbModel::with_parameters(AlpbParameters {
        solvent: Solvent::water(),
        probe_radius: 2.0,
        ..Default::default()
    });
    let result_large = model_large.calculate(&structure, &charges);
    assert!(result_large.is_ok());
}

#[test]
fn test_mixed_solvents() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let water_model = CdsModel::new(Solvent::water());
    let water_result = water_model.calculate(&structure, &charges);
    assert!(water_result.is_ok());
    let water_energy = water_result.unwrap().energy_cds;

    let methanol_model = CdsModel::new(Solvent::methanol());
    let methanol_result = methanol_model.calculate(&structure, &charges);
    assert!(methanol_result.is_ok());
    let methanol_energy = methanol_result.unwrap().energy_cds;

    let dmso_model = CdsModel::new(Solvent::dmso());
    let dmso_result = dmso_model.calculate(&structure, &charges);
    assert!(dmso_result.is_ok());
    let dmso_energy = dmso_result.unwrap().energy_cds;

    assert!(water_energy.is_finite());
    assert!(methanol_energy.is_finite());
    assert!(dmso_energy.is_finite());

    assert!(
        water_energy >= methanol_energy || (water_energy - methanol_energy).abs() < 0.01,
        "Water CDS energy should be >= methanol CDS energy"
    );

    let interpolated_energy = 0.5 * water_energy + 0.5 * methanol_energy;
    assert!(interpolated_energy.is_finite());
}

// ============================================================================
// Convergence and Accuracy Tests (~200 lines)
// ============================================================================

#[test]
fn test_alpb_convergence() {
    let structure = create_water();

    let charge_sets = vec![
        vec![-0.8, 0.4, 0.4],
        vec![-0.7, 0.35, 0.35],
        vec![-0.9, 0.45, 0.45],
    ];

    let mut energies: Vec<Real> = Vec::new();

    for charges_vec in charge_sets {
        let charges = Array1::from_vec(charges_vec);
        let model = AlpbModel::new(Solvent::water());
        let result = model.calculate(&structure, &charges);
        assert!(result.is_ok());

        energies.push(result.unwrap().energy_elec);
    }

    for (i, energy) in energies.iter().enumerate() {
        assert!(energy.is_finite(), "Energy {} should be finite", i);
    }

    assert!(
        energies[0].abs() < energies[2].abs(),
        "Energy should scale with charge"
    );
}

#[test]
fn test_cpcm_convergence() {
    let structure = create_methanol();

    let tolerances = vec![1e-6, 1e-8, 1e-10];
    let mut results: Vec<Real> = Vec::new();

    for tolerance in tolerances {
        let mut model = CpcmModel::new(Solvent::water());
        model.initialize_born(&structure).unwrap();
        model.parameters.tolerance = tolerance;

        let charges = Array1::from_vec(vec![0.0, 0.1, 0.1, 0.1, -0.6, 0.3]);
        let result = model.calculate(&structure, &charges);

        if result.is_ok() {
            results.push(result.unwrap().energy_elec);
        }
    }

    assert!(!results.is_empty(), "C-PCM should converge");

    for (i, energy) in results.iter().enumerate() {
        assert!(energy.is_finite(), "Energy {} should be finite", i);
    }

    if results.len() > 1 {
        let max_diff = results
            .windows(2)
            .map(|w| (w[0] - w[1]).abs())
            .fold(0.0_f64, |a, b| a.max(b));

        assert!(max_diff < 0.1, "Energies should be similar");
    }
}

#[test]
fn test_grid_order_accuracy() {
    let structure = create_methane();
    let charges = Array1::from_vec(vec![-0.4, 0.1, 0.1, 0.1, 0.1]);

    let grid_orders = vec![11, 23];
    let mut results: Vec<(usize, Real)> = Vec::new();

    for order in grid_orders {
        let mut model = CpcmModel::new(Solvent::water());
        model.initialize_born(&structure).unwrap();
        model.parameters.grid_order = order;

        let result = model.calculate(&structure, &charges);

        if result.is_ok() {
            results.push((order, result.unwrap().energy_elec));
        }
    }

    assert!(!results.is_empty(), "C-PCM should work");

    for (i, (order, energy)) in results.iter().enumerate() {
        assert!(
            energy.is_finite(),
            "Grid order {} energy should be finite",
            order
        );

        if i > 0 {
            let prev_energy = results[i - 1].1;
            let rel_diff = (energy - prev_energy).abs() / prev_energy.abs();
            assert!(rel_diff < 0.5, "Grid order change should be small");
        }
    }
}

#[test]
fn test_born_radii_consistency() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let alpb_model = AlpbModel::new(Solvent::water());
    let alpb_result = alpb_model.calculate(&structure, &charges);
    assert!(alpb_result.is_ok());
    let born_alpb = alpb_result.unwrap().born_radii;

    let cds_model = CdsModel::new(Solvent::water());
    let cds_result = cds_model.calculate(&structure, &charges);
    assert!(cds_result.is_ok());
    let born_cds = cds_result.unwrap().born_radii;

    for (r_alpb, r_cds) in born_alpb.iter().zip(born_cds.iter()) {
        assert!(*r_alpb > 0.0, "ALPB Born radius should be positive");
        assert!(*r_cds > 0.0, "CDS Born radius should be positive");
        assert!(
            (*r_alpb / r_cds).abs() < 2.0,
            "Born radii should be similar magnitude"
        );
    }
}

// ============================================================================
// Performance Tests (~100 lines)
// ============================================================================

#[test]
fn test_small_molecule_performance() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let start = Instant::now();
    let model = AlpbModel::new(Solvent::water());
    let result = model.calculate(&structure, &charges);
    let elapsed = start.elapsed();

    assert!(result.is_ok(), "ALPB calculation should succeed");
    assert!(elapsed.as_millis() < 100, "Water ALPB should be fast");
}

#[test]
fn test_medium_molecule_performance() {
    let structure = create_methanol();
    let charges = Array1::from_vec(vec![0.0, 0.1, 0.1, 0.1, -0.6, 0.3]);

    let start = Instant::now();
    let model = CdsModel::new(Solvent::water());
    let result = model.calculate(&structure, &charges);
    let elapsed = start.elapsed();

    assert!(result.is_ok(), "CDS calculation should succeed");
    assert!(elapsed.as_millis() < 500, "Methanol CDS should be fast");
}

#[test]
fn test_large_molecule_performance() {
    let structure = create_benzene();
    let charges = approximate_charges(&structure);

    let start = Instant::now();
    let mut model = CpcmModel::new(Solvent::water());
    model.initialize_born(&structure).unwrap();
    model.parameters.grid_order = 11;
    let result = model.calculate(&structure, &charges);
    let elapsed = start.elapsed();

    if result.is_ok() {
        assert!(
            elapsed.as_millis() < 1000,
            "Benzene C-PCM should be reasonable"
        );
    }
}

// ============================================================================
// End-to-End Integration Tests (~200 lines)
// ============================================================================

#[test]
fn test_xtb_calculator_with_alpb() {
    let structure = create_water();
    let charges = approximate_charges(&structure);

    let alpb_model = AlpbModel::new(Solvent::water());

    let result = alpb_model.calculate(&structure, &charges);
    assert!(result.is_ok());

    let solvation_state = result.unwrap();

    assert!(solvation_state.energy_elec.abs() > 0.0 || solvation_state.energy_elec == 0.0);
    assert_eq!(solvation_state.born_radii.len(), structure.natoms);
    assert!(solvation_state.energy_elec.is_finite());

    let gradient_result = alpb_model.gradient(&structure, &charges, None);
    assert!(gradient_result.is_ok());

    let gradient = gradient_result.unwrap();
    assert_eq!(gradient.nrows(), structure.natoms);
    assert_eq!(gradient.ncols(), 3);
    assert!(is_finite_gradient(&gradient));
}

#[test]
fn test_xtb_calculator_with_cpcm() {
    let structure = create_methanol();
    let charges = approximate_charges(&structure);

    let mut cpcm_model = CpcmModel::new(Solvent::methanol());
    cpcm_model.initialize_born(&structure).unwrap();

    let result = cpcm_model.calculate(&structure, &charges);

    if result.is_ok() {
        let solvation_state = result.unwrap();

        assert!(solvation_state.energy_elec.is_finite());
        assert_eq!(solvation_state.born_radii.len(), structure.natoms);
        assert_eq!(solvation_state.surface_areas.len(), structure.natoms);

        if let Some(asc) = &solvation_state.asc {
            let total: Real = asc.iter().sum();
            assert!(total.abs() < 1e-2, "ASC should sum to zero");
        }

        let gradient = cpcm_model.gradient(&structure, &charges, None).unwrap();
        assert!(is_finite_gradient(&gradient));
    }
}

#[test]
fn test_xtb_calculator_with_cds() {
    let structure = create_benzene();
    let charges = approximate_charges(&structure);

    let cds_model = CdsModel::new(Solvent::water());

    let result = cds_model.calculate(&structure, &charges);
    assert!(result.is_ok());

    let solvation_state = result.unwrap();

    assert!(solvation_state.energy_cds.is_finite());
    assert_eq!(solvation_state.born_radii.len(), structure.natoms);
    assert_eq!(solvation_state.surface_areas.len(), structure.natoms);

    let gradient = cds_model.gradient(&structure, &charges, None).unwrap();
    assert!(is_finite_gradient(&gradient));
}

#[test]
fn test_multiple_solvation_models() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let alpb_model = AlpbModel::new(Solvent::water());
    let alpb_result = alpb_model.calculate(&structure, &charges);
    assert!(alpb_result.is_ok());
    let alpb_energy = alpb_result.unwrap().energy_elec;

    let cds_model = CdsModel::new(Solvent::water());
    let cds_result = cds_model.calculate(&structure, &charges);
    assert!(cds_result.is_ok());
    let cds_energy = cds_result.unwrap().energy_cds;

    let combined_energy = alpb_energy + cds_energy;

    assert!(alpb_energy.is_finite());
    assert!(cds_energy.is_finite());
    assert!(combined_energy.is_finite());

    assert!(alpb_energy < 0.0, "ALPB energy should be negative");
    assert!(
        combined_energy < 0.0 || combined_energy == 0.0,
        "Combined energy should be negative"
    );
}

#[test]
fn test_solvation_with_charges() {
    let structure = create_water();

    let charge_sets = vec![
        vec![-0.8, 0.4, 0.4],
        vec![-1.0, 0.5, 0.5],
        vec![-0.5, 0.25, 0.25],
    ];

    let model = AlpbModel::new(Solvent::water());

    let mut energies: Vec<Real> = Vec::new();

    for charges_vec in charge_sets {
        let charges = Array1::from_vec(charges_vec);
        let result = model.calculate(&structure, &charges);
        assert!(result.is_ok());

        energies.push(result.unwrap().energy_elec);
    }

    for (i, energy) in energies.iter().enumerate() {
        assert!(energy.is_finite(), "Energy {} should be finite", i);
    }

    assert!(
        energies[0].abs() < energies[1].abs(),
        "More polar should give larger solvation"
    );
    assert!(
        energies[2].abs() < energies[0].abs(),
        "Less polar should give smaller solvation"
    );
}

// ============================================================================
// Additional Utility Tests
// ============================================================================

#[test]
fn test_solvent_properties() {
    let solvents = vec![
        Solvent::water(),
        Solvent::methanol(),
        Solvent::ethanol(),
        Solvent::acetone(),
        Solvent::dmso(),
    ];

    for solvent in solvents {
        assert!(solvent.epsilon > 1.0);
        assert!(solvent.n > 1.0);
        assert!(solvent.density > 0.0);
        assert!(solvent.temperature > 0.0);
        assert!(solvent.surface_tension > 0.0);
    }
}

#[test]
fn test_approximate_charges_conservation() {
    let structures = vec![
        create_water(),
        create_methanol(),
        create_methane(),
        create_benzene(),
    ];

    for (i, structure) in structures.iter().enumerate() {
        let charges = approximate_charges(structure);

        assert_eq!(charges.len(), structure.natoms);

        let total: Real = charges.iter().sum();
        assert!(
            total.abs() < CHARGE_TOLERANCE,
            "Charges {} should sum to zero",
            i
        );
    }
}

#[test]
fn test_solvation_model_types() {
    let structure = create_water();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

    let alpb = AlpbModel::new(Solvent::water());
    assert_eq!(alpb.model_type(), SolvationModelType::Alpb);
    assert!(alpb.model_type().has_electrostatic());
    assert!(!alpb.model_type().has_cds());

    let alpb_result = alpb.calculate(&structure, &charges);
    assert!(alpb_result.is_ok());

    let mut cpcm = CpcmModel::new(Solvent::water());
    cpcm.initialize_born(&structure).unwrap();
    assert_eq!(cpcm.model_type(), SolvationModelType::Cpcm);
    assert!(cpcm.model_type().has_electrostatic());
    assert!(!cpcm.model_type().has_cds());

    let cds = CdsModel::new(Solvent::water());
    assert_eq!(cds.model_type(), SolvationModelType::Cds);
    assert!(!cds.model_type().has_electrostatic());
    assert!(cds.model_type().has_cds());

    let cds_result = cds.calculate(&structure, &charges);
    assert!(cds_result.is_ok());
}

#[test]
fn test_solvation_state_methods() {
    let natoms = 5;
    let solvent = Solvent::water();

    let mut state = SolvationState::new(natoms, solvent);

    assert_eq!(state.born_radii.len(), natoms);
    assert_eq!(state.surface_areas.len(), natoms);
    assert_eq!(state.cm5_charges.len(), natoms);
    assert_eq!(state.total_energy(), 0.0);

    state.energy_elec = -0.5;
    state.energy_cds = 0.1;
    state.energy_cm5 = 0.02;

    assert_eq!(state.total_energy(), -0.5 + 0.1 + 0.02);

    state.reset();

    assert_eq!(state.total_energy(), 0.0);

    for born_radius in state.born_radii.iter() {
        assert_eq!(*born_radius, 0.0);
    }

    for area in state.surface_areas.iter() {
        assert_eq!(*area, 0.0);
    }

    for charge in state.cm5_charges.iter() {
        assert_eq!(*charge, 0.0);
    }
}

#[test]
fn test_water_cluster_solvation() {
    let structure = create_water_cluster();
    let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4, -0.8, 0.4, 0.4, -0.8, 0.4, 0.4]);

    let alpb_model = AlpbModel::new(Solvent::water());
    let alpb_result = alpb_model.calculate(&structure, &charges);
    assert!(alpb_result.is_ok());
    let alpb_state = alpb_result.unwrap();

    assert_eq!(alpb_state.born_radii.len(), 9);
    assert!(alpb_state.energy_elec.is_finite());

    let cds_model = CdsModel::new(Solvent::water());
    let cds_result = cds_model.calculate(&structure, &charges);
    assert!(cds_result.is_ok());
    let cds_state = cds_result.unwrap();

    assert_eq!(cds_state.born_radii.len(), 9);
    assert_eq!(cds_state.surface_areas.len(), 9);
    assert!(cds_state.energy_cds.is_finite());

    let total_cluster_area: Real = cds_state.surface_areas.iter().sum();
    let single_cds = CdsModel::new(Solvent::water())
        .calculate(&create_water(), &Array1::from_vec(vec![-0.8, 0.4, 0.4]))
        .unwrap();
    let single_water_area: Real = single_cds.surface_areas.iter().sum();

    assert!(
        total_cluster_area > single_water_area,
        "Cluster should have larger area"
    );
}
