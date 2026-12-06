//! g-xTB single-point energy of water on the CPU.
//!
//! `cargo run --release -p tb --example gxtb_energy`
use mctc::io::{read_xyz, CoordinateUnit};
use tb::xtb::singlepoint::ScfOptions;
use tb::xtb::Gxtb;

const WATER_ANGSTROM: &str = "3\nwater\nO 0.00 0.00 0.00\nH 0.96 0.00 0.00\nH -0.24 0.93 0.00\n";

fn main() -> anyhow::Result<()> {
    let structure = read_xyz(WATER_ANGSTROM.as_bytes(), CoordinateUnit::Angstrom)?;
    let mut calculation = Gxtb::default().prepare(structure)?;
    let result = calculation.energy(&ScfOptions::default())?;
    println!("total energy: {:.9} Ha", result.total);
    Ok(())
}
