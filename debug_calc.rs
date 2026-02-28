
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::calculator::CalculatorBuilder;
use tblite::basis::BasisSet;
use std::fmt::Debug;

fn print_debug<T: Debug>(label: &str, val: &T) {
    println!("{}: {:?}", label, val);
}

fn main() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements.clone(), positions.clone()).unwrap();
    
    println!("=== Structure ===");
    print_debug("natoms", &structure.natoms);
    print_debug("elements", &elements);
    println!("  Z values:");
    for (i, el) in elements.iter().enumerate() {
        println!("    Atom {}: {} (Z={})", i, el.symbol(), el.atomic_number());
    }
    
    println!("\n=== Basis ===");
    let basis = BasisSet::from_gfn2(&structure).unwrap();
    print_debug("basis", &basis);
    println!("  basis.nsh(): {}", basis.nsh());
    println!("  basis.nao(): {}", basis.nao());
    println!("  basis.atomic_numbers: {:?}", basis.atomic_numbers);
    
    println!("\n=== Calculator ===");
    let calc = CalculatorBuilder::gfn2(&structure).unwrap();
    let result = calc.single_point(&structure, None).unwrap();
    
    println!("\n=== Results ===");
    println!("Converged: {}", result.converged);
    println!("Iterations: {}", result.iterations);
    println!("Total energy: {:.6} Hartree", result.energy);
    println!("SCF energy: {:.6} Hartree", result.scf_energy);
    println!("Classical energy: {:.6} Hartree", result.classical_energy);
}
