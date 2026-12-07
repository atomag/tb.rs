//! PySCF reference values for the one-electron overlap and kinetic drivers.

use integral::{Basis, Shell};

#[test]
fn fe_s5_molecular_overlap_kinetic() {
    // Fe 5s shell from def2-SVP (raw coefficient 1.0, exponent 0.033706691021 bohr^-2).
    // Reference values from PySCF 2.13.1 for two Fe atoms at the nearest-image distance
    // in the Fe3O4 primitive cell (6.87101966200383 bohr along [1,1,1]).
    let exp = 0.033706691021;
    let shell = Shell::new(0, [0.0, 0.0, 0.0], vec![exp], vec![1.0]).unwrap();
    let basis = Basis::new(vec![
        shell.clone(),
        Shell::new(
            0,
            [3.96698505, 3.96698505, 3.96698505],
            vec![exp],
            vec![1.0],
        )
        .unwrap(),
    ]);
    let s = basis.overlap();
    let t = basis.kinetic();
    assert!(
        (s[0 * 2 + 0] - 1.0).abs() < 1e-12,
        "self overlap {} != 1.0",
        s[0 * 2 + 0]
    );
    assert!(
        (t[0 * 2 + 0] - 5.056003653e-2).abs() < 1e-9,
        "self kinetic {} != 5.056003653e-2",
        t[0 * 2 + 0]
    );
    assert!(
        (s[0 * 2 + 1] - 4.512824817e-1).abs() < 1e-8,
        "overlap [0,1] {} != 4.512824817e-1",
        s[0 * 2 + 1]
    );
    assert!(
        (t[0 * 2 + 1] - 1.071385697e-2).abs() < 1e-8,
        "kinetic [0,1] {} != 1.071385697e-2",
        t[0 * 2 + 1]
    );
}
