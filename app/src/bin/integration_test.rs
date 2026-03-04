use mctc::io::Element;
use mctc::io::Structure;
use nalgebra::Point3;
use tblite::solvation::born::{BornParameters, BornRadii};
use tblite::solvation::Solvent;

fn main() {
    // Create a simple test structure (H2O)
    let elements = vec![Element::O, Element::H, Element::H];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    // Create Born radii calculator
    let params = BornParameters::alpb(Solvent::water());
    let calculator = BornRadii::new(params, &structure).unwrap();

    // Calculate Born radii
    let born_radii = calculator.calculate(&structure, None).unwrap();

    println!("Born radii: {:?}", born_radii);

    // Check that radii are positive
    for (i, radius) in born_radii.iter().enumerate() {
        assert!(radius > &0.0, "Radius at atom {} is negative", i);
        println!("Atom {}: {} Bohr", i, radius);
    }

    println!("Test passed!");
}
