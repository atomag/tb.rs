use mctc::io::Element;
use mctc::io::Structure;
use nalgebra::Point3;
use tblite::scf::iterator::{scf_iterate, ScfSettings};
use tblite::basis::BasisSet;
use tblite::xtb::h0::CoreHamiltonian;

fn main() {
    // Create a simple H2 molecule
    let elements = vec![Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    // Create basis set and Hamiltonian
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    // Create SCF settings
    let settings = ScfSettings::default();

    println!("Running SCF iteration for H2 molecule");
    println!("Basis size: {}", basis.nao());
    println!("Number of electrons: {}", structure.nelectrons());

    // Run SCF iterations
    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

    // Print result
    println!("SCF converged in {} iterations", result.iterations);
    println!("Final energy: {:.6} Ha", result.energy);
    println!("Energy change in last iteration: {:.6} Ha", result.delta_e);
    println!("Density RMS change in last iteration: {:.6}", result.delta_p);

    // Check if SCF converged
    println!("\nConvergence status: {:?}", result.status);
    if let Ok(wfn) = &result.wavefunction {
        println!("Occupied orbitals: {:.0}", wfn.nocc);
        println!("Spin channels: {}", wfn.nspin);
        println!("MO energies: {:?}", wfn.emo[0].slice(ndarray::s![..5]));
    }
}
