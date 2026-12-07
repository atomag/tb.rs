use spg::{CellInput, Dataset};

fn wurtzite() -> CellInput {
    CellInput {
        lattice: [
            [3.111, -1.5555, 0.0],
            [0.0, 2.6942050311733885, 0.0],
            [0.0, 0.0, 4.988],
        ],
        positions: vec![
            [1.0 / 3.0, 2.0 / 3.0, 0.0],
            [2.0 / 3.0, 1.0 / 3.0, 0.5],
            [1.0 / 3.0, 2.0 / 3.0, 0.6181],
            [2.0 / 3.0, 1.0 / 3.0, 0.1181],
        ],
        types: vec![1, 1, 2, 2],
    }
}

#[test]
fn dataset_owns_and_frees_raw_spglib_result() {
    let dataset = Dataset::new(&wurtzite(), 1.0e-5).expect("wurtzite dataset");

    assert_eq!(dataset.spacegroup_number(), 186);
    assert_eq!(dataset.n_atoms(), 4);
    assert!(dataset.n_operations() > 0);
    assert_eq!(dataset.rotations().len(), dataset.n_operations());
    assert_eq!(dataset.translations().len(), dataset.n_operations());
    assert_eq!(dataset.wyckoffs().len(), dataset.n_atoms());
    assert_eq!(dataset.site_symmetry_symbols().len(), dataset.n_atoms());
    assert_eq!(dataset.equivalent_atoms().len(), dataset.n_atoms());
    assert_eq!(dataset.crystallographic_orbits().len(), dataset.n_atoms());
    assert_eq!(dataset.mapping_to_primitive().len(), dataset.n_atoms());
    assert_eq!(dataset.std_positions().len(), dataset.n_std_atoms());
    assert_eq!(dataset.std_types().len(), dataset.n_std_atoms());
    assert_eq!(
        dataset.std_mapping_to_primitive().len(),
        dataset.n_std_atoms()
    );
    assert!(!dataset.international_symbol().is_empty());
    assert!(!dataset.pointgroup_symbol().is_empty());

    let mut mismatched = wurtzite();
    mismatched.types.pop();
    assert!(Dataset::new(&mismatched, 1.0e-5).is_err());
}

#[test]
fn niggli_reduction_removes_a_cubic_cell_shear() {
    let reduced = spg::niggli_reduce([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 1.0e-8)
        .expect("reduced cubic cell");

    for first in 0..3 {
        for second in 0..3 {
            let product: f64 = (0..3)
                .map(|axis| reduced[axis][first] * reduced[axis][second])
                .sum();
            let expected = if first == second { 1.0 } else { 0.0 };
            assert!((product - expected).abs() < 1.0e-12);
        }
    }
}
