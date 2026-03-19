// Test script to verify multipole caching eliminates duplicate work
// Run with: CTB_DEBUG_MPMAT=1 cargo run --example test_multipole_cache

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::basis::BasisSet;
use tblite::calculator::{Calculator, Settings};
use tblite::xtb::gfn2::Gfn2Calculator;

fn main() {
    // Simple water molecule
    let elements = vec![Element::O, Element::H, Element::H];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).expect("valid structure");

    // Create GFN2 calculator
    let calc = Gfn2Calculator::new(&structure).expect("valid calculator");

    // Run single-point calculation
    let mut settings = Settings::default();
    settings.convergence.max_iter = 5; // Limit iterations for quick test

    println!("Running GFN2 calculation with multipole cache...");
    let result = calc.single_point(&structure, Some(&settings)).expect("SCF converged");

    println!("Energy: {} Hartree", result.energy);
    println!("\nWith CTB_DEBUG_MPMAT=1, you should see:");
    println!("  - 1 'DBG_MPMAT_BUILT' message at the start (initialization)");
    println!("  - 0 'DBG_MPMAT_REBUILT' messages during SCF (if CN doesn't change)");
    println!("  - Or 1 'DBG_MPMAT_REBUILT' per iteration if CN changes");
    println!("\nBefore this fix, you would see 2 builds per iteration (duplicate work).");
}
