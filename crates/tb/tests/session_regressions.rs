//! Regression contracts migrated from the retired xtb/system and execution owners.
use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
use tb::xtb::{Gfn2, ScfOptions, StateReuse, XtbModel};

fn water() -> Structure {
    Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap()
}

#[test]
fn maintained_sessions_own_and_move_complete_electronic_state() {
    for model in [XtbModel::gfn2(), XtbModel::gxtb()] {
        let mut session = model.prepare(water()).unwrap();
        let options = ScfOptions::default();
        let first = session.energy(&options).unwrap();
        assert!(first.convergence.converged);
        let n = session.basis().nao();
        let state = session.take_state().unwrap();
        assert!(session.state().unwrap().is_none());
        assert_eq!(state.coeff[0].dim(), (n, n));
        assert_eq!(state.density[0].dim(), (n, n));
        let density = state.density[0].as_ptr();
        session.replace_state(state).unwrap();
        assert_eq!(session.state().unwrap().unwrap().density[0].as_ptr(), density);
        let mut moved = session.structure().clone();
        moved.positions[0].x += 0.002;
        session
            .replace_structure(moved, StateReuse::Preserve)
            .unwrap();
        assert_eq!(session.state().unwrap().unwrap().density[0].as_ptr(), density);
        assert!(session.energy(&options).unwrap().convergence.converged);
        let old = session.structure().clone();
        let bad = Structure::new(vec![Element::Helium], vec![[0.0, 0.0, 0.0].into()]).unwrap();
        assert!(session.replace_structure(bad, StateReuse::Reset).is_err());
        assert_eq!(session.structure().positions, old.positions);
        session.reset_state();
        assert!(session.state().unwrap().is_none());
    }
}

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
fn gfn2_layered_cobalt_oxide_converges() {
    periodic_case("NaCoO2_layered.poscar", 0);
}
#[test]
fn gfn2_magnetite_spin_converges() {
    periodic_case("Fe3O4_magnetite_primitive.poscar", 4);
}
#[test]
fn gfn2_cerium_oxide_spin_converges() {
    periodic_case("Ce2O3_a_type.poscar", 2);
}
#[test]
fn gfn2_manganese_oxide_spin_converges() {
    periodic_case("MnO2_pyrolusite.poscar", 6);
}
