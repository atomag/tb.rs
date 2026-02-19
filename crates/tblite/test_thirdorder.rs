use tblite::coulomb::thirdorder::ThirdOrderInteraction;
use tblite::structure::Structure;
use tblite::wavefunction::Wavefunction;
use tblite::basis::BasisSet;
use mctc::io::Element;
use nalgebra::Point3;

fn main() {
    println!("Testing ThirdOrderInteraction...");

    // Create a simple structure with 2 hydrogen atoms
    let structure = Structure {
        atoms: vec![Element::H, Element::H],
        positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        ..Default::default()
    };

    // Create a simple basis set
    let basis = BasisSet::default();

    // Create third-order interaction
    let hubbard_derivs = vec![vec![0.3]]; // H species
    let third_order = ThirdOrderInteraction::new(&structure, hubbard_derivs, None);
    println!("ThirdOrderInteraction created successfully");
    println!("Shell resolved: {}", third_order.shell_resolved);

    // Create wavefunction
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.qat[0][0] = 1.0;
    wfn.qat[0][1] = -1.0;

    println!("Wavefunction created successfully");
    println!("Atomic charges: {:?}", wfn.qat[0]);

    // Compute energy
    let mut energies = vec![0.0; structure.atoms.len()];
    third_order.energy(&wfn, &structure, &mut energies);

    println!("Third-order energy: {:?}", energies);

    // Verify energy
    let expected0 = (1.0).powi(3) * 0.3 / 3.0;
    let expected1 = (-1.0).powi(3) * 0.3 / 3.0;
    println!("Expected energy: [{}, {}]", expected0, expected1);

    assert!((energies[0] - expected0).abs() < 1e-12);
    assert!((energies[1] - expected1).abs() < 1e-12);

    println!("\n✅ Test PASSED!");
}
