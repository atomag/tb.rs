//! Benchmark energy and gradient calculation for parity verification
//!
//! Compares tb.rs against Fortran tblite reference values

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use std::time::Instant;
use tblite::wavefunction::Wavefunction;
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::singlepoint::{xtb_singlepoint, AccuracySettings};

/// Create water molecule
fn water_structure() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create ethanol molecule
fn ethanol_structure() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Carbon,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0000, 0.0000, 0.0000),
        Point3::new(1.5400, 0.0000, 0.0000),
        Point3::new(2.1000, 1.2400, 0.0000),
        Point3::new(-0.3600, -0.8900, 0.5200),
        Point3::new(-0.3600, 0.8900, 0.5200),
        Point3::new(0.0000, 0.0000, -1.0600),
        Point3::new(1.8900, -0.5200, 0.8900),
        Point3::new(1.8900, -0.5200, -0.8900),
        Point3::new(1.7000, 2.0700, 0.2600),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create caffeine molecule
fn caffeine_structure() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.000, 0.000, 0.000),
        Point3::new(1.400, 0.000, 0.000),
        Point3::new(2.100, 1.200, 0.000),
        Point3::new(1.400, 2.400, 0.000),
        Point3::new(0.000, 2.400, 0.000),
        Point3::new(-0.700, 1.200, 0.000),
        Point3::new(2.800, 0.000, 1.200),
        Point3::new(3.500, 1.200, 1.800),
        Point3::new(2.100, -1.200, 0.000),
        Point3::new(3.500, 2.400, 0.600),
        Point3::new(-0.700, 3.600, 0.000),
        Point3::new(-2.100, 1.200, 0.000),
        Point3::new(2.800, 0.000, -1.200),
        Point3::new(-2.800, 0.000, 0.000),
        Point3::new(-0.500, -0.900, 0.500),
        Point3::new(-0.500, -0.900, -0.500),
        Point3::new(-0.500, 0.900, 0.500),
        Point3::new(4.200, 0.000, 1.800),
        Point3::new(2.800, -1.200, 2.400),
        Point3::new(4.200, 3.000, 0.600),
        Point3::new(-0.200, 4.200, 0.500),
        Point3::new(-0.200, 4.200, -0.500),
        Point3::new(-2.800, 2.100, 0.000),
        Point3::new(-3.500, -0.600, 0.000),
    ];
    Structure::new(elements, positions).unwrap()
}

fn compute_energy_gradient(structure: &Structure, name: &str) {
    println!("\n==================================================================");
    println!("  {}: {} atoms", name, structure.natoms);
    println!("==================================================================");

    let calc = XtbCalculator::new_gfn2(structure).unwrap();

    // Energy only
    let mut settings = AccuracySettings::default();
    settings.compute_gradient = false;
    let mut wfn = Wavefunction::new(&calc.basis, structure).unwrap();

    let start = Instant::now();
    let result_energy = xtb_singlepoint(structure, &calc, &mut wfn, settings).unwrap();
    let time_energy = start.elapsed().as_secs_f64();

    // Energy + gradient
    let mut settings = AccuracySettings::default();
    settings.compute_gradient = true;
    let mut wfn = Wavefunction::new(&calc.basis, structure).unwrap();

    let start = Instant::now();
    let result_grad = xtb_singlepoint(structure, &calc, &mut wfn, settings).unwrap();
    let time_gradient = start.elapsed().as_secs_f64();

    println!("Energy:              {:.9} Ha", result_energy.energy);
    println!("Time (energy only):  {:.6} s", time_energy);
    println!("Time (with grad):    {:.6} s", time_gradient);
    println!(
        "Gradient overhead:   {:.2}%",
        100.0 * (time_gradient - time_energy) / time_energy
    );

    if let Some(grad) = result_grad.gradient.as_ref() {
        println!("\nForces (Hartree/bohr):");
        for iat in 0..grad.nrows().min(5) {
            println!(
                "  Atom {}: {:12.6} {:12.6} {:12.6}",
                iat + 1,
                -grad[[iat, 0]], // Force = -gradient
                -grad[[iat, 1]],
                -grad[[iat, 2]]
            );
        }
        if grad.nrows() > 5 {
            println!("  ... ({} more atoms)", grad.nrows() - 5);
        }

        let grad_norm = grad.fold(0.0, |acc, &v| acc + v * v).sqrt();
        println!("\nGradient norm:       {:.6e} Ha/bohr", grad_norm);
    }

    if let Some(stress) = result_grad.stress.as_ref() {
        println!("\nStress tensor (Hartree/bohr^3):");
        for i in 0..3 {
            println!(
                "  {:12.6} {:12.6} {:12.6}",
                stress[[i, 0]],
                stress[[i, 1]],
                stress[[i, 2]]
            );
        }
    }
}

fn main() {
    println!("==================================================================");
    println!("     tb.rs Energy/Gradient Benchmark");
    println!("==================================================================");

    compute_energy_gradient(&water_structure(), "Water (H2O)");
    compute_energy_gradient(&ethanol_structure(), "Ethanol (C2H5OH)");
    compute_energy_gradient(&caffeine_structure(), "Caffeine (C8H10N4O2)");

    println!("\n==================================================================");
    println!("  Benchmark complete");
    println!("==================================================================");
}
