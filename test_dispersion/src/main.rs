
use mctc::io::{Element, Structure};
use mctc::env::Real;
use nalgebra::Point3;
use dftd4::damping::RationalDampingParameters;
use tblite::disp::{D3Dispersion, D4Dispersion, NoDispersion, DispersionType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a simple H2O structure
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.9574, 0.0, 0.0),
        Point3::new(-0.239, 0.934, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    // Test NoDispersion
    println!("Testing NoDispersion:");
    let no_dispersion = NoDispersion::default();
    let ctx = tblite::context::Context::default();
    let wfn = tblite::wavefunction::Wavefunction::default();
    let energy = no_dispersion.get_energy(&ctx, &structure, &wfn).unwrap();
    let gradient = no_dispersion.get_gradient(&ctx, &structure, &wfn).unwrap();
    let potential = no_dispersion.get_potential(&ctx, &structure, &wfn).unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    // Test D3Dispersion
    println!("\nTesting D3Dispersion:");
    let d3_params = tblite::disp::D3Parameters::new(
        1.0,
        0.0,
        RationalDampingParameters::default(),
    );
    let d3 = D3Dispersion::new(d3_params);
    let energy = d3.get_energy(&ctx, &structure, &wfn).unwrap();
    let gradient = d3.get_gradient(&ctx, &structure, &wfn).unwrap();
    let potential = d3.get_potential(&ctx, &structure, &wfn).unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    // Test D4Dispersion
    println!("\nTesting D4Dispersion:");
    let d4_params = tblite::disp::D4Parameters::new(
        1.0,
        0.0,
        RationalDampingParameters::default(),
    );
    let d4 = D4Dispersion::new(d4_params, &structure, None);
    let energy = d4.get_energy(&ctx, &structure, &wfn).unwrap();
    let gradient = d4.get_gradient(&ctx, &structure, &wfn).unwrap();
    let potential = d4.get_potential(&ctx, &structure, &wfn).unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    Ok(())
}
