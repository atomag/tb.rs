use mctc::io::{read_structure, CoordinateUnit};
use tblite::container::ContainerCache;
use tblite::context::Context;
use tblite::repulsion::r#type::RepulsionType;
use tblite::wavefunction::Wavefunction;
use tblite::xtb::calculator::XtbCalculator;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: debug_components <geometry>");
        std::process::exit(2);
    }
    let path = std::path::Path::new(&args[1]);
    let structure = read_structure(path, None, CoordinateUnit::Angstrom).expect("read structure");
    let calc = XtbCalculator::new_gfn2(&structure).expect("new_gfn2");
    let mut cache = ContainerCache::new();

    let rep = calc.repulsion.get_energy(&structure);
    let disp = calc
        .dispersion
        .get_energy(
            &Context::default(),
            &structure,
            &mut cache,
            &Wavefunction::default(),
        )
        .expect("dispersion");
    let hal = calc
        .halogen
        .as_ref()
        .map_or(0.0, |h| h.get_energy(&structure));
    println!("nat={} periodic={:?}", structure.natoms, structure.periodic);
    println!("repulsion={:+.12}", rep);
    println!("dispersion={:+.12}", disp);
    println!("halogen={:+.12}", hal);
    println!("classical={:+.12}", rep + disp + hal);
}
