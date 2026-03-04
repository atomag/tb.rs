use super::*;
use crate::basis::BasisSet;
use mctc::io::Element;
use mctc::io::Structure;
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn test_wavefunction_initialization() {
    // Create a simple H2O molecule structure
    let structure = Structure::new(
        vec![
            Element::from_symbol("H").unwrap(),
            Element::from_symbol("O").unwrap(),
            Element::from_symbol("H").unwrap(),
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(1.80, 0.0, 0.0),
        ],
    )
    .unwrap();

    let basis = BasisSet::new_gfn2(&structure).unwrap();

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

#[test]
fn test_sad_guess_atomic_charges_parity() {
    let q = sad_guess_atomic_charges(4, 2.0);
    assert_eq!(q.len(), 4);
    for &qi in &q {
        assert!((qi - 0.5).abs() < 1e-12);
    }
}

#[test]
fn test_shell_partition_parity() {
    let n0at = vec![2.0, 4.0];
    let n0sh = vec![1.0, 1.0, 1.0, 3.0];
    let ish_at = vec![0, 2];
    let nsh_at = vec![2, 2];
    let qat = Array1::from(vec![0.4, -0.8]);

    let qsh = shell_partition(&n0at, &n0sh, &ish_at, &nsh_at, &qat);
    assert!((qsh[0] - 0.2).abs() < 1e-12);
    assert!((qsh[1] - 0.2).abs() < 1e-12);
    assert!((qsh[2] - (-0.2)).abs() < 1e-12);
    assert!((qsh[3] - (-0.6)).abs() < 1e-12);
}

#[test]
fn test_spin_updown_magnet_roundtrip_2d() {
    let mut x = Array2::from_shape_vec((2, 2), vec![1.2, 0.2, 0.8, -0.1]).unwrap();
    let original = x.clone();

    magnet_to_updown_2(&mut x);
    updown_to_magnet_2(&mut x);

    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            assert!((x[[i, j]] - original[[i, j]]).abs() < 1e-12);
        }
    }
}

#[test]
fn test_mulliken_atomic_population_sum() {
    let density =
        Array2::from_shape_vec((3, 3), vec![1.0, 0.1, 0.0, 0.1, 0.8, 0.0, 0.0, 0.0, 0.5]).unwrap();
    let overlap = Array2::eye(3);
    let ao_to_atom = vec![0, 0, 1];

    let pop = compute_charges(&density, &overlap, &ao_to_atom);
    assert_eq!(pop.len(), 2);
    assert!((pop[0] - 1.8).abs() < 1e-12);
    assert!((pop[1] - 0.5).abs() < 1e-12);
}

#[test]
fn test_compute_shell_multipoles_diagonal_partition() {
    let density = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 2.0]).unwrap();
    let overlap = Array2::eye(2);
    let dipole_integrals = [
        Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 4.0]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![2.0, 0.0, 0.0, 5.0]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![3.0, 0.0, 0.0, 6.0]).unwrap(),
    ];
    let quadrupole_integrals = [
        Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 2.0]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.5, 0.0, 0.0, 1.5]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.2, 0.0, 0.0, 0.8]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![1.1, 0.0, 0.0, 2.1]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.7, 0.0, 0.0, 1.7]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![1.3, 0.0, 0.0, 2.3]).unwrap(),
    ];
    let ao_to_shell = vec![0, 1];

    let (pop, dip, quad) = compute_shell_multipoles(
        &density,
        &overlap,
        &dipole_integrals,
        &quadrupole_integrals,
        &ao_to_shell,
        2,
    );

    assert!((pop[0] - 1.0).abs() < 1e-12);
    assert!((pop[1] - 2.0).abs() < 1e-12);

    assert!((dip[[0, 0]] - 1.0).abs() < 1e-12);
    assert!((dip[[1, 0]] - 2.0).abs() < 1e-12);
    assert!((dip[[2, 0]] - 3.0).abs() < 1e-12);
    assert!((dip[[0, 1]] - 8.0).abs() < 1e-12);
    assert!((dip[[1, 1]] - 10.0).abs() < 1e-12);
    assert!((dip[[2, 1]] - 12.0).abs() < 1e-12);

    assert!((quad[[0, 0]] - 1.0).abs() < 1e-12);
    assert!((quad[[1, 0]] - 0.5).abs() < 1e-12);
    assert!((quad[[2, 0]] - 0.2).abs() < 1e-12);
    assert!((quad[[3, 0]] - 1.1).abs() < 1e-12);
    assert!((quad[[4, 0]] - 0.7).abs() < 1e-12);
    assert!((quad[[5, 0]] - 1.3).abs() < 1e-12);
    assert!((quad[[0, 1]] - 4.0).abs() < 1e-12);
    assert!((quad[[1, 1]] - 3.0).abs() < 1e-12);
    assert!((quad[[2, 1]] - 1.6).abs() < 1e-12);
    assert!((quad[[3, 1]] - 4.2).abs() < 1e-12);
    assert!((quad[[4, 1]] - 3.4).abs() < 1e-12);
    assert!((quad[[5, 1]] - 4.6).abs() < 1e-12);
}

#[test]
fn test_molecular_moment_helpers() {
    let charges = Array1::from_vec(vec![1.0, -1.0]);
    let positions = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let dipoles = Array2::from_shape_vec((3, 2), vec![0.1, 0.2, 0.0, 0.3, 0.0, 0.4]).unwrap();
    let quadrupoles = Array2::from_shape_vec(
        (6, 2),
        vec![0.2, 0.1, 0.0, 0.3, 0.0, 0.4, 0.5, 0.2, 0.0, 0.1, 0.0, 0.6],
    )
    .unwrap();

    let dipole = get_molecular_dipole_moment(&charges, &positions, &dipoles);
    assert!((dipole[0] - 1.3).abs() < 1e-12);
    assert!((dipole[1] - (-0.7)).abs() < 1e-12);
    assert!((dipole[2] - 0.4).abs() < 1e-12);

    let quad = get_molecular_quadrupole_moment(&charges, &positions, &dipoles, &quadrupoles);
    assert!((quad[0] - 1.5).abs() < 1e-12);
    assert!((quad[1] - 0.5).abs() < 1e-12);
    assert!((quad[2] - 0.4).abs() < 1e-12);
    assert!((quad[3] - 0.3).abs() < 1e-12);
    assert!((quad[4] - 0.5).abs() < 1e-12);
    assert!((quad[5] - 0.6).abs() < 1e-12);
}

#[test]
fn test_save_wavefunction_json_restart_roundtrip() {
    let structure = Structure::new(
        vec![Element::from_symbol("H").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0] = Array1::from(vec![-0.7]);
    wfn.focc[0] = Array1::from(vec![1.0]);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_test_{}.json", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    let payload = fs::read_to_string(&path).unwrap();
    let _ = fs::remove_file(&path);

    let restart: RestartData = serde_json::from_str(&payload).unwrap();
    assert_eq!(restart.nat, 1);
    assert_eq!(restart.n_ao, basis.nao());
    assert_eq!(restart.n_mo, basis.nao());
    assert_eq!(restart.elements, vec![1]);
    assert_eq!(restart.orbital_energies, vec![-0.7]);
    assert_eq!(restart.occupation_numbers, vec![1.0]);
    assert_eq!(
        restart.unflatten_coefficients(),
        Array2::<f64>::eye(basis.nao())
    );
}

#[test]
fn test_load_restart_npz_compatible_keys() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_compat_{}.npz", unique));

    let payload = serde_json::json!({
        "vec": [[1.0], [0.0]],
        "emo": [-0.5, 0.4],
        "focc": [2.0, 0.0],
        "nel": 2,
        "nao": 1,
        "nmo": 2,
        "nat": 1,
        "at": [1]
    });
    fs::write(&path, serde_json::to_string_pretty(&payload).unwrap()).unwrap();

    let restart = load_restart_data(&path).unwrap();
    let _ = fs::remove_file(&path);

    assert_eq!(restart.nat, 1);
    assert_eq!(restart.elements, vec![1]);
    assert_eq!(restart.n_electrons, 2);
    assert_eq!(restart.n_ao, 1);
    assert_eq!(restart.n_mo, 2);
    assert_eq!(restart.orbital_energies, vec![-0.5, 0.4]);
    assert_eq!(restart.occupation_numbers, vec![2.0, 0.0]);
}

#[test]
fn test_save_wavefunction_npz_json_keyset() {
    let structure = Structure::new(
        vec![Element::from_symbol("H").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0] = Array1::from(vec![-0.7]);
    wfn.focc[0] = Array1::from(vec![1.0]);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_keys_{}.npz", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    let payload = fs::read_to_string(&path).unwrap();
    let _ = fs::remove_file(&path);
    let value: serde_json::Value = serde_json::from_str(&payload).unwrap();

    assert!(value.get("vec").is_some());
    assert!(value.get("emo").is_some());
    assert!(value.get("focc").is_some());
    assert!(value.get("nel").is_some());
    assert!(value.get("nao").is_some());
    assert!(value.get("nmo").is_some());
    assert!(value.get("nat").is_some());
    assert!(value.get("at").is_some());
}

#[test]
fn test_mayer_bond_orders_rhf_matches_spin_channel_form() {
    let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.2, 0.2, 1.0]).unwrap();
    let density_total = Array2::from_shape_vec((2, 2), vec![1.0, 0.1, 0.1, 1.0]).unwrap();
    let density_alpha = density_total.mapv(|x| 0.5 * x);
    let density_beta = density_total.mapv(|x| 0.5 * x);
    let ao_to_atom = vec![0usize, 1usize];

    let bo_rhf = get_mayer_bond_orders(&density_total, &overlap, &ao_to_atom, 2).unwrap();
    let bo_spin =
        get_mayer_bond_orders_by_spin(&[&density_alpha, &density_beta], &overlap, &ao_to_atom, 2)
            .unwrap();
    let bo_uhf =
        get_mayer_bond_orders_uhf(&density_alpha, &density_beta, &overlap, &ao_to_atom, 2).unwrap();

    assert!((bo_rhf[[0, 1]] - bo_spin[[0, 1]]).abs() < 1e-12);
    assert!((bo_spin[[0, 1]] - bo_uhf[[0, 1]]).abs() < 1e-12);
    assert!((bo_rhf[[0, 1]] - bo_rhf[[1, 0]]).abs() < 1e-12);
}

#[test]
fn test_eeq_guess_atomic_charges_conserve_total_charge() {
    let structure = Structure::new(
        vec![
            Element::from_symbol("O").unwrap(),
            Element::from_symbol("H").unwrap(),
            Element::from_symbol("H").unwrap(),
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ],
    )
    .unwrap();
    let qat = eeq_guess_atomic_charges(&structure).unwrap();
    assert_eq!(qat.len(), structure.natoms);
    assert!((qat.sum() - structure.total_charge).abs() < 1e-8);
}
