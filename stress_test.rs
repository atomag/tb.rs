
//!/usr/bin/env rust-script

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::disp::d4::D4Dispersion;
use dftd4::dispersion::RealspaceCutoff;

fn main() {
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.74, 0.0, 0.0), // H-H bond length in Angstrom
    ];

    let structure = Structure::new(elements, positions).unwrap();
    let d4 = D4Dispersion::from_gfn2(&structure);

    // Calculate coordination numbers using D4 method
    let cutoff = RealspaceCutoff::default();
    let cn = dftd4::ncoord::get_coordination_number_d4(&structure, d4.model(), cutoff.cn);

    println!("Coordination numbers: {:?}", cn);

    // Calculate stress tensor (without CN derivatives)
    let sigma = d4.calculate_sigma(&structure, &cn, None, None).unwrap();

    println!("Stress tensor:");
    for a in 0..3 {
        for b in 0..3 {
            print!("{:10.6e} ", sigma[[a, b]]);
        }
        println!();
    }

    // Check that stress tensor is symmetric
    println!("\nSymmetry check:");
    let mut symmetric = true;
    for a in 0..3 {
        for b in a+1..3 {
            let diff = (sigma[[a, b]] - sigma[[b, a]]).abs();
            if diff > 1e-8 {
                symmetric = false;
                println!("Position ({}, {}) differs by {:.2e}", a, b, diff);
            }
        }
    }
    if symmetric {
        println!("Stress tensor is symmetric");
    }

    // Check that largest stress component is along bond direction (x-axis)
    println!("\nLargest stress component:");
    let mut max_val = 0.0;
    let mut max_pos = (0, 0);
    for a in 0..3 {
        for b in 0..3 {
            let val = sigma[[a, b]].abs();
            if val > max_val {
                max_val = val;
                max_pos = (a, b);
            }
        }
    }
    println!("Component ({}, {}) = {:.6e}", max_pos.0, max_pos.1, max_val);

    if max_pos == (0, 0) {
        println!("Largest stress component is along bond direction (x-axis) - correct");
    } else {
        println!("Largest stress component is not along bond direction - unexpected");
    }
}

// Cargo dependencies
//
// tblite = { path = "/Users/boyu/code/ctb.rs/crates/tblite" }
// mctc = { path = "/Users/boyu/code/ctb.rs/crates/mctc" }
// dftd4 = { path = "/Users/boyu/code/ctb.rs/crates/dftd4" }
// nalgebra = "0.32"
