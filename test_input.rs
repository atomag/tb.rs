
use mctc::io::{read_structure, CoordinateUnit};
use std::path::Path;

fn main() {
    let path = Path::new("h2o.xyz");
    match read_structure(&path, None, CoordinateUnit::Angstrom) {
        Ok(structure) => {
            println!("Structure read successfully!");
            println!("Number of atoms: {}", structure.natoms);
            println!("Elements: {:?}", structure.elements);
            println!("Positions (in bohr):");
            for (i, pos) in structure.positions.iter().enumerate() {
                println!("  Atom {}: ({:.6}, {:.6}, {:.6})", i, pos.x, pos.y, pos.z);
            }
            println!("Total charge: {}", structure.total_charge);
        }
        Err(e) => eprintln!("Error reading structure: {}", e),
    }
}
