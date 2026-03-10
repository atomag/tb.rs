use dftd4::damping::RationalDampingParameters;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::container::ContainerCache;
use tblite::disp::{D3Dispersion, D4Dispersion, DispersionType, NoDispersion};
use tblite::disp::d4::D4Parameters;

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
    let mut no_dispersion_cache = ContainerCache::new();
    let energy = no_dispersion
        .get_energy(&ctx, &structure, &mut no_dispersion_cache, &wfn)
        .unwrap();
    let gradient = no_dispersion
        .get_gradient(&ctx, &structure, &mut no_dispersion_cache, &wfn)
        .unwrap();
    let potential = no_dispersion
        .get_potential(&ctx, &structure, &mut no_dispersion_cache, &wfn)
        .unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    // Test D3Dispersion
    println!("\nTesting D3Dispersion:");
    let d3_params = tblite::disp::D3Parameters::new(1.0, 0.0, 1.0, 0.0, 0.0);
    let d3 = D3Dispersion::new(d3_params, &structure);
    let mut d3_cache = ContainerCache::new();
    let energy = d3
        .get_energy(&ctx, &structure, &mut d3_cache, &wfn)
        .unwrap();
    let gradient = d3
        .get_gradient(&ctx, &structure, &mut d3_cache, &wfn)
        .unwrap();
    let potential = d3
        .get_potential(&ctx, &structure, &mut d3_cache, &wfn)
        .unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    // Test D4Dispersion
    println!("\nTesting D4Dispersion:");
    let d4_params = D4Parameters::new(1.0, 0.0, RationalDampingParameters::default());
    let d4 = D4Dispersion::new(d4_params, &structure, None);
    let mut d4_cache = ContainerCache::new();
    let energy = d4
        .get_energy(&ctx, &structure, &mut d4_cache, &wfn)
        .unwrap();
    let gradient = d4
        .get_gradient(&ctx, &structure, &mut d4_cache, &wfn)
        .unwrap();
    let potential = d4
        .get_potential(&ctx, &structure, &mut d4_cache, &wfn)
        .unwrap();
    println!("Energy: {}", energy);
    println!("Gradient: {:?}", gradient);
    println!("Potential: {:?}", potential);

    Ok(())
}
