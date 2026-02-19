use super::*;
use mctc_io::element::Element;
use mctc_io::structure::Structure;

#[test]
fn test_wavefunction_initialization() {
    // Create a simple H2O molecule structure
    let atoms = vec![
        (Element::from_symbol("H").unwrap(), [0.0, 0.0, 0.0]),
        (Element::from_symbol("O").unwrap(), [0.96, 0.0, 0.0]),
        (Element::from_symbol("H").unwrap(), [1.80, 0.0, 0.0]),
    ];

    let structure = Structure {
        atoms: atoms
            .iter()
            .map(|(elem, pos)| mctc_io::structure::Atom {
                element: *elem,
                position: pos.clone(),
            })
            .collect(),
        ..Default::default()
    };

    // Create a dummy basis set (in real code this would be from GFN2-xTB)
    let basis = todo!("Create basis set for testing");

    // Test wavefunction creation
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

    // Test initialization
    wfn.initialize_occupation(10, 1); // 10 electrons, RHF
    assert_eq!(wfn.nocc, 10.0);
    assert_eq!(wfn.nspin, 1);
    assert!((wfn.nel[0] - 10.0).abs() < 1e-10);

    // Test initial density matrix is zero
    assert!(wfn.density[0].sum() < 1e-10);

    // Test electron count from density is zero initially
    assert!((wfn.electron_count() - 0.0).abs() < 1e-10);
}

#[test]
fn test_occupation_numbers() {
    // Test occupation numbers for 10 electrons, RHF
    let (nel, focc) = get_occupation(10, 10.0, 0.0, 1);
    assert_eq!(nel.len(), 1);
    assert!((nel[0] - 10.0).abs() < 1e-10);
    assert_eq!(focc.len(), 1);
    assert!(focc[0].iter().sum::<f64>() - 10.0 < 1e-10);

    // Test occupation numbers for 10 electrons, UHF with 2 unpaired electrons
    let (nel, focc) = get_occupation(10, 10.0, 2.0, 2);
    assert_eq!(nel.len(), 2);
    assert!((nel[0] - 6.0).abs() < 1e-10);
    assert!((nel[1] - 4.0).abs() < 1e-10);

    let total = focc[0].iter().sum::<f64>() + focc[1].iter().sum::<f64>();
    assert!((total - 10.0).abs() < 1e-10);
}

#[test]
fn test_fermi_dirac() {
    // Test Fermi-Dirac distribution at T=0
    let temp = 0.0;
    let fermi = 0.0;
    assert!((fermi_dirac(-0.5, fermi, temp) - 1.0).abs() < 1e-10);
    assert!((fermi_dirac(0.5, fermi, temp) - 0.0).abs() < 1e-10);

    // Test Fermi-Dirac distribution at finite T
    let temp = 0.1;
    assert!(fermi_dirac(-0.5, fermi, temp) > 0.9);
    assert!(fermi_dirac(0.5, fermi, temp) < 0.1);
    assert!((fermi_dirac(0.0, fermi, temp) - 0.5).abs() < 1e-10);
}

#[test]
fn test_reference_occupation() {
    let h = Element::from_symbol("H").unwrap();
    let c = Element::from_symbol("C").unwrap();
    let o = Element::from_symbol("O").unwrap();
    let fe = Element::from_symbol("Fe").unwrap();

    // Test H: [1.0] (1s)
    assert_eq!(get_reference_occupation(h), vec![1.0]);

    // Test C: [2.0, 2.0, 2.0] (1s, 2s, 2p)
    assert_eq!(get_reference_occupation(c), vec![2.0, 2.0, 2.0]);

    // Test O: [2.0, 2.0, 4.0] (1s, 2s, 2p)
    assert_eq!(get_reference_occupation(o), vec![2.0, 2.0, 4.0]);

    // Test Fe: should get full d-shell
    let fe_occ = get_reference_occupation(fe);
    assert!(fe_occ.len() > 6); // Should include d-shell
    assert!(fe_occ[5] == 10.0); // 3d should be full
}

#[test]
fn test_nbasis() {
    let h = Element::from_symbol("H").unwrap();
    let li = Element::from_symbol("Li").unwrap();
    let na = Element::from_symbol("Na").unwrap();
    let k = Element::from_symbol("K").unwrap();

    assert_eq!(get_nbasis(h), 2);
    assert_eq!(get_nbasis(li), 4);
    assert_eq!(get_nbasis(na), 6);
    assert_eq!(get_nbasis(k), 9);
}
