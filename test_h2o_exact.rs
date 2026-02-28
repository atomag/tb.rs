
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::calculator::CalculatorBuilder;

fn main() {
    let elements = vec![
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    println!("Structure created!");
    println!("Elements: {:?}", structure.elements);
    println!("Positions (bohr): {:?}", structure.positions);
    println!("Number of electrons: {}", structure.nelectrons());

    let calc = CalculatorBuilder::gfn2(&structure).unwrap();
    let result = calc.single_point(&structure, None).unwrap();

    println!("\nCalculation complete!");
    println!("Total energy: {:.16} Hartree", result.energy);
    println!("SCF energy: {:.16} Hartree", result.scf_energy);
    println!("Classical energy: {:.16} Hartree", result.classical_energy);
    println!("Converged: {}", result.converged);
    println!("Iterations: {}", result.iterations);
}
