//! Regression contracts migrated from the retired xtb/system and execution owners.
use mctc::io::{read_structure, CoordinateUnit};
use tb::xtb::{Gfn2, ScfOptions};

fn periodic_case(name: &str, unpaired: usize) -> f64 {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems")
        .join(name);
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    structure.num_unpaired = unpaired;
    let method = if unpaired == 0 {
        Gfn2::default()
    } else {
        Gfn2::default().with_spin_polarization()
    };
    let mut session = method.prepare(structure).unwrap();
    let result = session.energy(&ScfOptions::default()).unwrap();
    assert!(
        result.convergence.converged,
        "{name}: {} cycles, E={}",
        result.convergence.iterations, result.total
    );
    assert!(result.total.is_finite());
    if unpaired != 0 {
        assert_eq!(session.state().unwrap().nspin, 2);
    }
    result.total
}

#[test]
fn gfn2_rutile_retains_corrected_wigner_seitz_reference() {
    // Migrated verbatim from xtb/system.rs: the inversion-symmetric image
    // indexing intentionally differs from the older tblite get_pairs output.
    assert!((periodic_case("TiO2_rutile.poscar", 0) - (-19.616098005936)).abs() < 1.0e-6);
}

#[test]
fn gfn2_spin_polarized_oxides_converge() {
    for (name, unpaired) in [
        ("Fe3O4_magnetite_primitive.poscar", 4),
        ("Ce2O3_a_type.poscar", 2),
        ("MnO2_pyrolusite.poscar", 6),
    ] {
        periodic_case(name, unpaired);
    }
}
