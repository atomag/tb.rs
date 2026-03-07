
use super::*;
use mctc::io::Element;
use nalgebra::Point3;

#[test]
fn test_scf_iterator() {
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

    // Run SCF iterations
    let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

    // Check that SCF converged
    assert_eq!(result.status, ConvergenceStatus::FullyConverged);
    assert!(result.iterations <= settings.convergence.max_iter);

    // Check that energy is reasonable (H2 dissociation energy is ~-4.5 eV, ~-0.166 Hartree)
    assert!(result.energy < 0.0);
    assert!(result.energy > -0.2);

    // Check that density matrix is symmetric
    let density = &result.wavefunction.density[0];
    let diff = density - &density.t();
    assert!(diff.mapv(|x| x.abs()).sum() < 1e-10);
}

