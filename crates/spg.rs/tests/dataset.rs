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
}

#[test]
fn dataset_rejects_mismatched_cell_lengths() {
    let mut cell = wurtzite();
    cell.types.pop();

    let err = Dataset::new(&cell, 1.0e-5).unwrap_err();

    assert!(err.to_string().contains("positions/types length mismatch"));
}

#[test]
fn dataset_api_boundary_uses_safe_rust_only() {
    let source = include_str!("../dataset.rs");

    assert!(
        !source.contains("unsafe"),
        "dataset.rs should keep unsafe code inside the translated spglib boundary"
    );
    assert!(
        !source.contains("*mut SpglibDataset") && !source.contains("*const SpglibDataset"),
        "dataset.rs should not manipulate raw dataset pointers"
    );
    assert!(
        !source.contains(".as_ptr()"),
        "dataset.rs should pass slices/references instead of extracting raw pointers"
    );
}
