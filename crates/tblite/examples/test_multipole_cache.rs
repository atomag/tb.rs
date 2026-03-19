// Test script to verify multipole caching eliminates duplicate work
// Run with: CTB_DEBUG_MPMAT=1 cargo run --package tblite --example test_multipole_cache
//
// Expected output:
// - 1 "DBG_MPMAT_BUILT" message at initialization
// - 0 or 1 "DBG_MPMAT_REBUILT" messages per SCF iteration (depending on CN changes)
// - NO duplicate builds per iteration
//
// Before this fix, there would be 2 builds per iteration (duplicate work).

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::calculator::CalculatorBuilder;

fn main() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    println!("Creating GFN2-xTB calculator...");
    let calc = CalculatorBuilder::gfn2(&structure).unwrap();

    println!("Running single-point calculation...");
    println!("(Run with CTB_DEBUG_MPMAT=1 to see multipole matrix build messages)\n");

    let result = calc.single_point(&structure, None).unwrap();

    println!("\nCalculation complete!");
    println!("Converged: {}", result.converged);
    println!("Iterations: {}", result.iterations);
    println!("Total energy: {:.6} Hartree", result.energy);

    println!("\n--- Expected CTB_DEBUG_MPMAT=1 output ---");
    println!("With the multipole cache fix:");
    println!("  - 1 'DBG_MPMAT_BUILT' at initialization");
    println!("  - 0 or 1 'DBG_MPMAT_REBUILT' per SCF iteration (if CN changes)");
    println!("  - Total: ~1 + iterations rebuilds");
    println!("\nBefore the fix (duplicate work):");
    println!("  - 2 builds per iteration (one for energy, one for potential)");
    println!("  - Total: ~2 * iterations builds");
}
