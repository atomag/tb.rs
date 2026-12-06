use spg::{CellInput, Dataset};

#[test]
fn translated_spglib_finds_wurtzite_space_group() {
    let cell = CellInput {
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
    };

    let dataset = Dataset::new(&cell, 1.0e-5).expect("wurtzite dataset");

    assert_eq!(dataset.spacegroup_number(), 186);
    assert_eq!(dataset.n_atoms(), 4);
    assert!(dataset.n_operations() > 0);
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
