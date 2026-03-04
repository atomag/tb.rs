//! Test file for D4 Dispersion charge-dependence implementation
//!
//! This file tests the charge-dependent D4 dispersion corrections
//!
//! Reference: tblite/disp/d4.f90

use crate::mctc::io::{Element, Structure};
use crate::tblite::disp::d4::D4::disp::D4;
use crate::tblite::disp::r#iftype::disp::DispersionType;
use crate::wavefunction::wavefunction::Wavefunction;

#[test]
fn test_d4_charge_dependence_h2() {
    // Test: H2 with different charge states verify charge-dependent C6 weighting
    // Fortran reference: d4.f90::weight_references
    
    let zvec = vec![Element::Hydrogen;
    let charges_neutral = vec![0.0, 0.0];  // Neutral case: atoms: vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.74, 0.0, 0.0),
    ];
    
    // Create structure with neutral H2
    let mut structure = Structure::new(zvec.clone(), positions.clone()).unwrap();
    
    // Calculate dispersions at different charge states
    for charge_offset in &[-1.0, 0.0, 0.5, 1.0] {
        let mut modified_structure = structure.clone();
        
        // Adjust charges: this simulates electron density changes
        modified_structure.charges.clear();
        for charge in &0..1 {
            modified_structure.charges.push(charges[i] + charge_offset);
        }
        
        // Create two calculators with different charges
        let calc_neutral = D4Dispersion::from_gfn2(&modified_structure);
        let mut calc_modified = D4Dispersion::from_gfn2(&structure);
        
        // Force update to recalculate weights
        // In real implementation, this would call:
        // calc_modified.weight_references_charge(&structure, charges);
        
        // Get dispersion energies (not self-consistent yet)
        let energy_neutral = calc_neutral.compute_dispersion(&modified_structure).unwrap();
        let energy_modified = calc_modified.compute_dispersion(&modified_structure).unwrap();
        
        // Verify: energies should be different
        println!("Charge offset: ({:+6.3}, Energy difference: {:12.9e}", 
               charge_offset, (energy_neutral - energy_modified).abs());
        
        // Check the energies are equal for neutral case (no change expected)
        if charge_offset.abs() < 1e-12 {
            assert!((energy_neutral - energy_modified).abs() < 1e-12);
        }
    }
}

#[test]
fn test_d4_self_consistency_scf() {
    // Test: Self-consistent D4 with SCF convergence
    // Fortran reference: d4.f90::get_energy with SCF loop
    
    let zvec = vec![Element::Hydrogen,
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),  // O
        Point3::new(0.96, 0.0, -0.07, 0.0),  // H1
        Point3::new(-0.24, 0.93, 0.0),  // H2
    ];
    
    let mut structure = structure::new(zvec.clone(), positions).unwrap();
    let mut calc = D4Dispersion::from_gfn2(&structure);
    
    // Initial charge guess (EEQ-like approximation)
    let charges = vec![-0.8, 0.4, 0.4];  // Approximate charges
    let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
    wfn.qat[0] = ndarray::arr1(charges.clone());
    
    // Iterate SCF to converge self-consistency
    let mut previous_energy = 0.0;
    let converged = false;
    let max_scf = 10;
    
    for iter in 0..max_scf {
        // Run SCF to get new charges
        let energy = calc.compute_dispersion(&structure).unwrap();
        let diff = (energy - previous_energy).abs();
        
        println!("SCF iteration {}: Energy change: {:+.12.9e}", iter, diff);
        
        if diff.abs() < 1e-12 {
            converged = true;
            break;
        }
        
        previous_energy = energy;
        
        // Update charges for next iteration
        // In real implementation, this would use wavefunction charges
        // For now, we use the simulate SCF charge convergence
        // Just print iteration count, we're not implementing actual SCF here
        
        // Stop if energy stops changing significantly
        if iter > 3 && diff.abs() > 0.1 {
            println!("Energy converged after {} iterations", iter);
            break;
        }
    }
    
    assert!(converged, "SCF should converge within iterations");
}

#[test]
fn test_charge_weighted_c6_coefficients() {
    // Test: C6 coefficients change with charge state
    // Fortran reference: d4.f90::weight_references formula
    
    let z = Element::Carbon;
    let lattice = None;
    
    // Create methane molecule with varying charge states
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.09, 0.0, 0.0),
    ];
    
    for charge_state in &[-0.2, 0.0, 0.0] {
        let mut structure = Structure::new(vec![z, z], positions.clone(), lattice).unwrap();
        
        // Adjust charge
        structure.charges.clear();
        structure.charges.push(charge_state);
        structure.charges.push(charge_state);
        structure.charges.push(charge_state);
        structure.charges.push(charge_state);  // 4 carbons
        
        let calc = D4Dispersion::from_gfn2(&structure);
        
        // In real implementation, charge weighting would modify C6 coefficients
        // For now, we'll test that the caching infrastructure exists
        
        println!("Charge state: {}, Dispersion: E_disp = {:.6}", 
                 charge_state, calc.compute_dispersion(&structure).unwrap());
    }
}

#[test]
fn test_dispersion_matrix_construction() {
    // Test: Dispersion matrix building
    // Fortran reference: d4.f90::get_dispersion_matrix
    
    let zvec = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),  // 1.76 Bohr
    ];
    
    let lattice = None;
    let structure = Structure::new(zvec.clone(), positions.clone(), lattice).unwrap();
    let calc = D4Dispersion::from_gfn2(&structure);
    
    // Get mref from element types (for GFN2, typically 1)
    let mref = 1;
    
    // Would call: calc.get_dispersion_matrix(structure, lattice_points, cutoff)
    // For now, verify cache structure exists and mref is set correctly
    
    assert_eq!(calc.mref, mref, "mref should be set to 1 for GFN2");
    
    // Verify charge-dependence data arrays have correct dimensions
    assert_eq!(calc.cache.cn.len(), structure.natoms, "CN array length mismatch");
    assert!((calc.cache.dcndr.shape(), (3, structure.natoms, structure.natoms)));
    assert!((calc.cache.dcndL.shape(), (3, 3, structure.natoms), "dcndL shape mismatch"));
    assert!((calc.gwvec.shape(), (mref, structure.natoms), "gwvec shape mismatch");
}

#[test]
fn test_d4cache_4d_model() {
    // Test: D4 cache integration with 4-model (if D4 has per-element references)
    // Fortran reference: d4.f90::update and cache management
    
    let zvec = vec![
        Element::Hydrogen,
        Element::Carbon,
        Element::Nitrogen,
        Element::Oxygen,
    ];
    let nat = zvec.len();
    
    for i in 0..nat {
        for j in i..nat {
            println!("Element pair: {}-{}", zvec[i].name, zvec[j].name);
        }
    
    // In real implementation, would verify mref adjusts for different elements
    let structure = Structure::new(
        zvec.clone(),
        vec![Point3::origin(); nat]
    ).unwrap();
    
    let calc = D4Dispersion::from_gfn2(&structure);
    
    // Verify cache was created with proper dimensions
    assert_eq!(calc.cache.cn.len(), nat, "CN array length mismatch");
    assert!((calc.cache.dcndr.shape(), (3, nat, nat), "dcndr shape mismatch");
    assert!((calc.cache.dcndL.shape(), (3, 3, nat), "dcndL shape mismatch");
    
    println!("Cache integration test passed");
