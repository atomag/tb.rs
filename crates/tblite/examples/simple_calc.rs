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
    let result = calc.single_point(&structure, None).unwrap();

    println!("Calculation complete!");
    println!("Converged: {}", result.converged);
    println!("Iterations: {}", result.iterations);
    println!("Total energy: {:.6} Hartree", result.energy);
    println!("SCF energy: {:.6} Hartree", result.scf_energy);
    println!("Classical energy: {:.6} Hartree", result.classical_energy);
}
