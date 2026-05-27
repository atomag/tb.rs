//! CEH Integration Tests
//!
//! Comprehensive end-to-end tests for the CEH (Charge Extended Hückel) method.
//! These tests verify:
//! 1. Basic functionality on simple molecules
//! 2. Comparison with Fortran reference values
//! 3. Edge cases (charged systems, spin states)
//! 4. Convergence behavior

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

use tblite::ceh::{ceh_singlepoint, CehCalculator};

// Test tolerance for comparing with reference values
const TEST_TOL: Real = 1e-5;
const TEST_TOL_LOOSE: Real = 1e-4;

// ============================================================================
// Helper Functions for Creating Test Molecules
// ============================================================================

/// H2 molecule (coordinates in Bohr)
fn make_h2() -> Structure {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, -0.70252931147690),
        Point3::new(0.0, 0.0, 0.70252931147690),
    ];
    Structure::new(elements, positions).unwrap()
}

/// H2O molecule (water, coordinates in Bohr)
fn make_h2o() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.809 * 0.529177, 0.0, 0.0), // Converted from Angstrom
        Point3::new(-0.453 * 0.529177, 1.756 * 0.529177, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// CH4 molecule (methane, coordinates in Bohr)
fn make_ch4() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.629 * 0.529177, 0.629 * 0.529177, 0.629 * 0.529177),
        Point3::new(-0.629 * 0.529177, -0.629 * 0.529177, 0.629 * 0.529177),
        Point3::new(-0.629 * 0.529177, 0.629 * 0.529177, -0.629 * 0.529177),
        Point3::new(0.629 * 0.529177, -0.629 * 0.529177, -0.629 * 0.529177),
    ];
    Structure::new(elements, positions).unwrap()
}

/// LiH molecule (coordinates in Bohr)
fn make_lih() -> Structure {
    let elements = vec![Element::Lithium, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, -1.50796743897235),
        Point3::new(0.0, 0.0, 1.50796743897235),
    ];
    Structure::new(elements, positions).unwrap()
}

/// S2 molecule (coordinates in Bohr)
fn make_s2() -> Structure {
    let elements = vec![Element::Sulfur, Element::Sulfur];
    let positions = vec![
        Point3::new(0.0, 0.0, -1.80281271474629),
        Point3::new(0.0, 0.0, 1.80281271474629),
    ];
    Structure::new(elements, positions).unwrap()
}

/// SiH4 molecule (silane, coordinates in Bohr)
fn make_sih4() -> Structure {
    let elements = vec![
        Element::Silicon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.61768389755830, 1.61768389755830, -1.61768389755830),
        Point3::new(-1.61768389755830, -1.61768389755830, -1.61768389755830),
        Point3::new(1.61768389755830, -1.61768389755830, 1.61768389755830),
        Point3::new(-1.61768389755830, 1.61768389755830, 1.61768389755830),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Single H atom
fn make_h_atom() -> Structure {
    let elements = vec![Element::Hydrogen];
    let positions = vec![Point3::new(0.0, 0.0, 0.0)];
    Structure::new(elements, positions).unwrap()
}

/// Single He atom
fn make_he_atom() -> Structure {
    let elements = vec![Element::Helium];
    let positions = vec![Point3::new(0.0, 0.0, 0.0)];
    Structure::new(elements, positions).unwrap()
}

/// Single Li atom
fn make_li_atom() -> Structure {
    let elements = vec![Element::Lithium];
    let positions = vec![Point3::new(0.0, 0.0, 0.0)];
    Structure::new(elements, positions).unwrap()
}

// ============================================================================
// Basic Functionality Tests
// ============================================================================

#[test]
fn test_ceh_h2_energy() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Energy should be finite and negative
    assert!(result.energy.is_finite(), "Energy should be finite");
    assert!(
        result.energy < 0.0,
        "Energy should be negative, got {}",
        result.energy
    );
}

#[test]
fn test_ceh_h2o_energy() {
    let structure = make_h2o();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(result.energy.is_finite(), "Energy should be finite");
    assert!(
        result.energy < 0.0,
        "Energy should be negative, got {}",
        result.energy
    );
}

#[test]
fn test_ceh_ch4_energy() {
    let structure = make_ch4();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(result.energy.is_finite(), "Energy should be finite");
    assert!(
        result.energy < 0.0,
        "Energy should be negative, got {}",
        result.energy
    );
}

#[test]
fn test_ceh_h2_charges_sum_to_zero() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // For neutral H2, charges should sum to approximately zero
    let total_charge: Real = result.charges.sum();
    assert!(
        total_charge.abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to 0 for neutral H2",
        total_charge
    );
}

#[test]
fn test_ceh_h2o_charges_sum_to_zero() {
    let structure = make_h2o();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    let total_charge: Real = result.charges.sum();
    assert!(
        total_charge.abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to 0 for neutral H2O",
        total_charge
    );
}

#[test]
fn test_ceh_ch4_charges_sum_to_zero() {
    let structure = make_ch4();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    let total_charge: Real = result.charges.sum();
    assert!(
        total_charge.abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to 0 for neutral CH4",
        total_charge
    );
}

#[test]
fn test_ceh_h2o_dipole_computed() {
    let structure = make_h2o();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Dipole should be finite
    assert!(
        result.dipole[0].is_finite(),
        "Dipole x-component should be finite"
    );
    assert!(
        result.dipole[1].is_finite(),
        "Dipole y-component should be finite"
    );
    assert!(
        result.dipole[2].is_finite(),
        "Dipole z-component should be finite"
    );

    // Water should have a non-zero dipole moment
    let dipole_magnitude =
        (result.dipole[0].powi(2) + result.dipole[1].powi(2) + result.dipole[2].powi(2)).sqrt();
    assert!(
        dipole_magnitude > 0.1,
        "Water should have significant dipole moment, got {}",
        dipole_magnitude
    );
}

// ============================================================================
// Comparison with Fortran Reference Values
// ============================================================================

#[test]
fn test_ceh_h2_charges_reference() {
    let structure = make_h2();
    // Reference charges from Fortran test_ceh.f90
    let ref_charges = [0.0, 0.0];

    let calc = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calc, &structure, 1.0).unwrap();

    for (i, ref_val) in ref_charges.iter().enumerate() {
        assert!(
            (result.charges[i] - ref_val).abs() < TEST_TOL,
            "charge[{}]: got {}, expected {}",
            i,
            result.charges[i],
            ref_val
        );
    }
}

#[test]
fn test_ceh_lih_charges_reference() {
    let structure = make_lih();
    // Translated CEH one-shot reference charges.
    let ref_charges = [0.1280636003578493, -0.1280636003578497];

    let calc = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calc, &structure, 1.0).unwrap();

    for (i, ref_val) in ref_charges.iter().enumerate() {
        assert!(
            (result.charges[i] - ref_val).abs() < 1e-6,
            "charge[{}]: got {}, expected {}",
            i,
            result.charges[i],
            ref_val
        );
    }
}

#[test]
fn test_ceh_sih4_charges_reference() {
    let structure = make_sih4();
    // Translated CEH one-shot reference charges.
    let ref_charges = [
        0.09505794952873936,   // Si
        -0.023764487382185395, // H
        -0.02376448738218495,
        -0.02376448738218495,
        -0.023764487382185395,
    ];

    let calc = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calc, &structure, 1.0).unwrap();

    for (i, ref_val) in ref_charges.iter().enumerate() {
        assert!(
            (result.charges[i] - ref_val).abs() < 1e-6,
            "charge[{}]: got {}, expected {}",
            i,
            result.charges[i],
            ref_val
        );
    }
}

// ============================================================================
// Edge Cases: Charged Systems
// ============================================================================

#[test]
fn test_ceh_h2o_cation_charges() {
    let mut structure = make_h2o();
    structure.total_charge = 1.0; // H2O+
    structure.num_unpaired = 1; // Doublet

    let calculator = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Energy should be finite
    assert!(
        result.energy.is_finite(),
        "Energy should be finite for H2O+"
    );

    // Charges should sum to +1
    let total_charge: Real = result.charges.sum();
    assert!(
        (total_charge - 1.0).abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to +1 for H2O+",
        total_charge
    );
}

#[test]
fn test_ceh_ch4_anion_charges() {
    let mut structure = make_ch4();
    structure.total_charge = -1.0; // CH4-
    structure.num_unpaired = 1; // Doublet

    let calculator = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Energy should be finite
    assert!(
        result.energy.is_finite(),
        "Energy should be finite for CH4-"
    );

    // Charges should sum to -1
    let total_charge: Real = result.charges.sum();
    assert!(
        (total_charge + 1.0).abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to -1 for CH4-",
        total_charge
    );
}

// ============================================================================
// Edge Cases: Single Atoms
// ============================================================================

#[test]
fn test_ceh_h_atom() {
    let structure = make_h_atom();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(
        result.energy.is_finite(),
        "Energy should be finite for H atom"
    );
    assert_eq!(result.charges.len(), 1, "Should have 1 charge for H atom");
}

#[test]
fn test_ceh_he_atom() {
    let structure = make_he_atom();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(
        result.energy.is_finite(),
        "Energy should be finite for He atom"
    );
    assert_eq!(result.charges.len(), 1, "Should have 1 charge for He atom");
}

#[test]
fn test_ceh_li_atom() {
    let structure = make_li_atom();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(
        result.energy.is_finite(),
        "Energy should be finite for Li atom"
    );
    assert_eq!(result.charges.len(), 1, "Should have 1 charge for Li atom");
}

// ============================================================================
// Edge Cases: Different Spin States
// ============================================================================

#[test]
fn test_ceh_h2_triplet() {
    let mut structure = make_h2();
    structure.num_unpaired = 2; // Triplet state

    let calculator = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(
        result.energy.is_finite(),
        "Energy should be finite for H2 triplet"
    );
}

#[test]
fn test_ceh_lih_cation_charges() {
    let mut structure = make_lih();
    structure.total_charge = 1.0; // LiH+
    structure.num_unpaired = 1; // Doublet

    let calculator = CehCalculator::new(&structure).unwrap();
    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    assert!(
        result.energy.is_finite(),
        "Energy should be finite for LiH+ doublet"
    );

    // Charges should sum to +1
    let total_charge: Real = result.charges.sum();
    assert!(
        (total_charge - 1.0).abs() < TEST_TOL_LOOSE,
        "Total charge {} should be close to +1 for LiH+",
        total_charge
    );
}

// ============================================================================
// Convergence Tests
// ============================================================================

#[test]
fn test_ceh_convergence_h2() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    // Test with different accuracy settings
    for accuracy in [0.1, 1.0, 10.0] {
        let result = ceh_singlepoint(&calculator, &structure, accuracy);
        assert!(
            result.is_ok(),
            "CEH should converge for H2 with accuracy {}",
            accuracy
        );

        let sp = result.unwrap();
        assert!(sp.energy.is_finite(), "Energy should be finite");
    }
}

#[test]
fn test_ceh_convergence_h2o() {
    let structure = make_h2o();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0);
    assert!(result.is_ok(), "CEH should converge for H2O");

    let sp = result.unwrap();
    assert!(sp.energy.is_finite(), "Energy should be finite");
}

#[test]
fn test_ceh_convergence_ch4() {
    let structure = make_ch4();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0);
    assert!(result.is_ok(), "CEH should converge for CH4");

    let sp = result.unwrap();
    assert!(sp.energy.is_finite(), "Energy should be finite");
}

#[test]
fn test_ceh_convergence_lih() {
    let structure = make_lih();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0);
    assert!(result.is_ok(), "CEH should converge for LiH");

    let sp = result.unwrap();
    assert!(sp.energy.is_finite(), "Energy should be finite");
}

#[test]
fn test_ceh_convergence_s2() {
    let structure = make_s2();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0);
    assert!(result.is_ok(), "CEH should converge for S2");

    let sp = result.unwrap();
    assert!(sp.energy.is_finite(), "Energy should be finite");
}

#[test]
fn test_ceh_convergence_sih4() {
    let structure = make_sih4();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0);
    assert!(result.is_ok(), "CEH should converge for SiH4");

    let sp = result.unwrap();
    assert!(sp.energy.is_finite(), "Energy should be finite");
}

// ============================================================================
// Wavefunction Tests
// ============================================================================

#[test]
fn test_ceh_h2_wavefunction() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Check wavefunction data
    assert_eq!(
        result.wavefunction.qat.len(),
        1,
        "Should have 1 spin channel for qat"
    );
    assert_eq!(
        result.wavefunction.qat[0].len(),
        2,
        "Should have 2 atomic charges"
    );
    assert_eq!(
        result.wavefunction.dpat.len(),
        1,
        "Should have 1 spin channel for dpat"
    );
}

#[test]
fn test_ceh_h2o_wavefunction() {
    let structure = make_h2o();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Check wavefunction data
    assert_eq!(
        result.wavefunction.qat.len(),
        1,
        "Should have 1 spin channel for qat"
    );
    assert_eq!(
        result.wavefunction.qat[0].len(),
        3,
        "Should have 3 atomic charges"
    );
}

// ============================================================================
// Consistency Tests
// ============================================================================

#[test]
fn test_ceh_energy_reproducibility() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    // Run calculation twice
    let result1 = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();
    let result2 = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // Energies should match
    assert!(
        (result1.energy - result2.energy).abs() < 1e-10,
        "Energy should be reproducible: {} vs {}",
        result1.energy,
        result2.energy
    );

    // Charges should match
    for i in 0..result1.charges.len() {
        assert!(
            (result1.charges[i] - result2.charges[i]).abs() < 1e-10,
            "Charge[{}] should be reproducible: {} vs {}",
            i,
            result1.charges[i],
            result2.charges[i]
        );
    }
}

#[test]
fn test_ceh_charge_neutrality_multiple_molecules() {
    let molecules = vec![
        ("H2", make_h2()),
        ("H2O", make_h2o()),
        ("CH4", make_ch4()),
        ("LiH", make_lih()),
        ("S2", make_s2()),
        ("SiH4", make_sih4()),
    ];

    for (name, structure) in molecules {
        let calculator = CehCalculator::new(&structure).unwrap();
        let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

        let total_charge: Real = result.charges.sum();
        assert!(
            total_charge.abs() < TEST_TOL_LOOSE,
            "{}: Total charge {} should be close to 0 for neutral molecule",
            name,
            total_charge
        );
    }
}

// ============================================================================
// Dipole Moment Tests
// ============================================================================

#[test]
fn test_ceh_h2_dipole() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // H2 is symmetric, so dipole should be close to zero
    let dipole_magnitude =
        (result.dipole[0].powi(2) + result.dipole[1].powi(2) + result.dipole[2].powi(2)).sqrt();
    assert!(
        dipole_magnitude < TEST_TOL_LOOSE,
        "H2 dipole magnitude {} should be close to zero",
        dipole_magnitude
    );
}

#[test]
fn test_ceh_lih_dipole() {
    let structure = make_lih();
    let calculator = CehCalculator::new(&structure).unwrap();

    let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

    // LiH has a significant dipole moment (Li positive, H negative)
    let dipole_magnitude =
        (result.dipole[0].powi(2) + result.dipole[1].powi(2) + result.dipole[2].powi(2)).sqrt();
    assert!(
        dipole_magnitude > 0.5,
        "LiH should have significant dipole moment, got {}",
        dipole_magnitude
    );
}

// ============================================================================
// Calculator Creation Tests
// ============================================================================

#[test]
fn test_ceh_calculator_creation_simple() {
    let structure = make_h2();
    let calculator = CehCalculator::new(&structure);

    assert!(
        calculator.is_ok(),
        "Should be able to create CEH calculator for H2"
    );

    let calc = calculator.unwrap();
    assert_eq!(calc.natoms, 2, "Should have 2 atoms");
    assert!(calc.nao() > 0, "Should have AOs");
    assert!(calc.nsh() > 0, "Should have shells");
}

#[test]
fn test_ceh_calculator_creation_multiple() {
    let molecules = vec![
        make_h2(),
        make_h2o(),
        make_ch4(),
        make_lih(),
        make_s2(),
        make_sih4(),
    ];

    for (i, structure) in molecules.iter().enumerate() {
        let calculator = CehCalculator::new(structure);
        assert!(
            calculator.is_ok(),
            "Should be able to create CEH calculator for molecule {}",
            i
        );
    }
}
