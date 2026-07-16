use super::*;
use crate::basis::BasisSet;
use mctc::io::Element;
use mctc::io::Structure;
use nalgebra::Point3;
use ndarray::{Array1, Array2};
#[cfg(feature = "restart-json")]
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
    assert_eq!(wfn.nel.len(), 2);
    assert!((wfn.nel[0] - 5.0).abs() < 1e-10);
    assert!((wfn.nel[1] - 5.0).abs() < 1e-10);
    assert_eq!(wfn.focc.len(), 2);

    // Test initial density matrix is zero
    assert!(wfn.density[0].sum() < 1e-10);

    // Test electron count from density is zero initially
    assert!((wfn.electron_count() - 0.0).abs() < 1e-10);
}

#[test]
fn test_derivative_buffers_are_lazy_by_default() {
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
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 2);

    assert!(!wfn.derivative_buffers_initialized());
    assert!(wfn.dqatdr.is_empty());
    assert!(wfn.dqatdL.is_empty());
    assert!(wfn.dqshdr.is_empty());
    assert!(wfn.dqshdL.is_empty());
}

#[test]
fn test_ensure_derivative_buffers_allocates_and_resets() {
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
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 2);
    wfn.ensure_derivative_buffers();

    assert!(wfn.derivative_buffers_initialized());
    assert_eq!(wfn.dqatdr.len(), 2);
    assert_eq!(wfn.dqshdr.len(), 2);

    wfn.dqatdr[0][[0, 0, 0]] = 1.0;
    wfn.dqshdr[1][[1, 0, 0]] = -2.0;
    wfn.ensure_derivative_buffers();
    assert_eq!(wfn.dqatdr[0][[0, 0, 0]], 0.0);
    assert_eq!(wfn.dqshdr[1][[1, 0, 0]], 0.0);

    wfn.initialize_occupation(structure.nelectrons(), 1);
    assert!(!wfn.derivative_buffers_initialized());
    assert!(wfn.dqatdr.is_empty());
    assert!(wfn.dqshdr.is_empty());
}

#[test]
fn test_occupation_numbers() {
    // Test occupation numbers for 10 electrons, RHF
    let (nel, focc) = get_occupation(10, 10.0, 0.0, 1);
    assert_eq!(nel.len(), 2);
    assert!((nel[0] - 5.0).abs() < 1e-10);
    assert!((nel[1] - 5.0).abs() < 1e-10);
    assert_eq!(focc.len(), 2);
    assert!((focc[0].iter().sum::<f64>() - 5.0).abs() < 1e-10);
    assert!((focc[1].iter().sum::<f64>() - 5.0).abs() < 1e-10);
    assert_eq!(focc[0], focc[1]);

    // Test occupation numbers for 10 electrons, UHF with 2 unpaired electrons
    let (nel, focc) = get_occupation(10, 10.0, 2.0, 2);
    assert_eq!(nel.len(), 2);
    assert!((nel[0] - 6.0).abs() < 1e-10);
    assert!((nel[1] - 4.0).abs() < 1e-10);

    let total = focc[0].iter().sum::<f64>() + focc[1].iter().sum::<f64>();
    assert!((total - 10.0).abs() < 1e-10);
}

#[test]
fn test_rhf_density_uses_spin_sum_of_raw_occupations() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;
    wfn.emo[0][0] = -0.5;

    wfn.update_density();
    wfn.update_energy_weighted_density();

    assert!((wfn.density[0][[0, 0]] - 2.0).abs() < 1.0e-12);
    assert!((wfn.xmat[0][[0, 0]] + 1.0).abs() < 1.0e-12);
}

#[test]
fn test_update_density_handles_exact_zero_trailing_columns_with_finite_coefficients() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 2);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0].fill(0.0);
    wfn.coeff[0][[0, 0]] = 1.0;
    wfn.coeff[0][[1, 1]] = 42.0;
    wfn.focc[0].fill(0.0);
    wfn.focc[1].fill(0.0);
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    wfn.update_density();

    assert!(wfn.density[0].iter().all(|value| value.is_finite()));
    assert!((wfn.density[0][[0, 0]] - 2.0).abs() < 1.0e-12);
    assert!(wfn.density[0][[1, 1]].abs() < 1.0e-12);
}

#[test]
fn test_update_energy_weighted_density_handles_exact_zero_trailing_columns_with_finite_energy() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 2);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0].fill(0.0);
    wfn.emo[0][0] = -0.5;
    wfn.emo[0][1] = f64::INFINITY;
    wfn.focc[0].fill(0.0);
    wfn.focc[1].fill(0.0);
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    wfn.update_energy_weighted_density();

    assert!(wfn.xmat[0].iter().all(|value| value.is_finite()));
    assert!((wfn.xmat[0][[0, 0]] + 1.0).abs() < 1.0e-12);
    assert!(wfn.xmat[0][[1, 1]].abs() < 1.0e-12);
}

#[test]
fn test_update_density_matches_dense_formula_with_interior_zero_occupation() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 3);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0].fill(0.0);
    wfn.coeff[0][[0, 0]] = 1.0;
    wfn.coeff[0][[1, 0]] = 0.2;
    wfn.coeff[0][[0, 2]] = -0.3;
    wfn.coeff[0][[2, 2]] = 0.8;
    wfn.focc[0].fill(0.0);
    wfn.focc[1].fill(0.0);
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;
    wfn.focc[0][2] = 0.25;
    wfn.focc[1][2] = 0.5;

    let mut scaled = wfn.coeff[0].clone();
    for col in 0..scaled.ncols() {
        let scale = wfn.focc[0][col] + wfn.focc[1][col];
        for row in 0..scaled.nrows() {
            scaled[[row, col]] *= scale;
        }
    }
    let expected = scaled.dot(&wfn.coeff[0].t());

    wfn.update_density();

    assert_eq!(wfn.density[0].dim(), expected.dim());
    for row in 0..expected.nrows() {
        for col in 0..expected.ncols() {
            assert!((wfn.density[0][[row, col]] - expected[[row, col]]).abs() < 1.0e-12);
        }
    }
}

#[test]
fn test_update_energy_weighted_density_matches_dense_formula_with_interior_zero_occupation() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 3);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0].fill(0.0);
    wfn.coeff[0][[0, 0]] = 1.0;
    wfn.coeff[0][[1, 0]] = -0.4;
    wfn.coeff[0][[0, 2]] = 0.1;
    wfn.coeff[0][[2, 2]] = 0.7;
    wfn.emo[0].fill(0.0);
    wfn.emo[0][0] = -0.5;
    wfn.emo[0][2] = 0.25;
    wfn.focc[0].fill(0.0);
    wfn.focc[1].fill(0.0);
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;
    wfn.focc[0][2] = 0.25;
    wfn.focc[1][2] = 0.5;

    let mut scaled = wfn.coeff[0].clone();
    for col in 0..scaled.ncols() {
        let scale = (wfn.focc[0][col] + wfn.focc[1][col]) * wfn.emo[0][col];
        for row in 0..scaled.nrows() {
            scaled[[row, col]] *= scale;
        }
    }
    let expected = scaled.dot(&wfn.coeff[0].t());

    wfn.update_energy_weighted_density();

    assert_eq!(wfn.xmat[0].dim(), expected.dim());
    for row in 0..expected.nrows() {
        for col in 0..expected.ncols() {
            assert!((wfn.xmat[0][[row, col]] - expected[[row, col]]).abs() < 1.0e-12);
        }
    }
}

#[test]
fn test_density_and_xmat_reuse_orbital_scratch_for_stable_prefix_size() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 2);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0][0] = -0.5;
    for energy in wfn.emo[0].iter_mut().skip(1) {
        *energy = f64::INFINITY;
    }
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    wfn.update_density();
    let density_scratch_ptr = wfn.orbital_scratch_ptr(0).unwrap();
    assert_eq!(wfn.orbital_scratch_dim(0), Some((basis.nao(), 1)));

    wfn.update_energy_weighted_density();
    let xmat_scratch_ptr = wfn.orbital_scratch_ptr(0).unwrap();

    assert_eq!(density_scratch_ptr, xmat_scratch_ptr);
    assert_eq!(wfn.orbital_scratch_dim(0), Some((basis.nao(), 1)));
}

#[test]
fn test_density_and_xmat_reuse_output_buffers_for_stable_shapes() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0][0] = -0.5;
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    let density_ptr = wfn.density[0].as_ptr();
    wfn.update_density();
    assert_eq!(wfn.density[0].as_ptr(), density_ptr);

    wfn.update_energy_weighted_density();
    let xmat_ptr = wfn.xmat[0].as_ptr();
    wfn.update_energy_weighted_density();
    assert_eq!(wfn.xmat[0].as_ptr(), xmat_ptr);
}

#[test]
fn test_density_and_xmat_use_active_prefix_with_finite_virtual_energies() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 2);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0].fill(0.25);
    wfn.emo[0][0] = -0.5;
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    wfn.update_density();
    assert_eq!(wfn.orbital_scratch_dim(0), Some((basis.nao(), 1)));
    assert!((wfn.density[0][[0, 0]] - 2.0).abs() < 1.0e-12);

    wfn.update_energy_weighted_density();
    assert_eq!(wfn.orbital_scratch_dim(0), Some((basis.nao(), 1)));
    assert!((wfn.xmat[0][[0, 0]] + 1.0).abs() < 1.0e-12);
}

#[test]
fn test_active_orbital_density_uses_nonzero_occupation_width() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 2);

    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(2, 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0][0] = -0.5;
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;

    wfn.update_density_active_orbitals();
    assert_eq!(wfn.orbital_scratch_dim(0), Some((1, basis.nao())));
    assert!((wfn.density[0][[0, 0]] - 2.0).abs() < 1.0e-12);

    wfn.update_energy_weighted_density_active_orbitals();
    assert_eq!(wfn.orbital_scratch_dim(0), Some((1, basis.nao())));
    assert!((wfn.xmat[0][[0, 0]] + 1.0).abs() < 1.0e-12);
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
fn test_compute_shell_multipoles_streamed_matches_dense_diagonal_for_asymmetric_inputs() {
    let density =
        Array2::from_shape_vec((3, 3), vec![1.0, 2.0, -1.0, 0.5, 3.0, 4.0, -2.0, 1.5, 5.0])
            .unwrap();
    let overlap =
        Array2::from_shape_vec((3, 3), vec![0.7, -0.2, 0.1, 1.1, 0.8, 0.4, -0.5, 0.3, 0.9])
            .unwrap();
    let dipole_integrals = [
        Array2::from_shape_vec((3, 3), vec![1.0, 0.2, 0.3, -0.4, 0.5, 0.6, 0.7, -0.8, 0.9])
            .unwrap(),
        Array2::from_shape_vec(
            (3, 3),
            vec![0.9, -0.7, 0.5, 0.3, -0.1, 0.2, -0.4, 0.6, -0.8],
        )
        .unwrap(),
        Array2::from_shape_vec((3, 3), vec![0.4, 0.8, -0.6, 1.2, -1.0, 0.2, 0.1, -0.3, 0.5])
            .unwrap(),
    ];
    let quadrupole_integrals = [
        overlap.clone(),
        dipole_integrals[0].clone(),
        dipole_integrals[1].clone(),
        dipole_integrals[2].clone(),
        Array2::from_shape_vec(
            (3, 3),
            vec![0.6, -0.1, 0.8, -0.9, 1.0, -1.1, 1.2, -1.3, 1.4],
        )
        .unwrap(),
        Array2::from_shape_vec(
            (3, 3),
            vec![-0.5, 0.7, -0.9, 1.1, -1.3, 1.5, -1.7, 1.9, -2.1],
        )
        .unwrap(),
    ];
    let ao_to_shell = vec![0, 1, 0];

    let (pop, dip, quad) = compute_shell_multipoles(
        &density,
        &overlap,
        &dipole_integrals,
        &quadrupole_integrals,
        &ao_to_shell,
        2,
    );

    let ps = density.dot(&overlap);
    let pd = dipole_integrals
        .iter()
        .map(|matrix| density.dot(matrix))
        .collect::<Vec<_>>();
    let pq = quadrupole_integrals
        .iter()
        .map(|matrix| density.dot(matrix))
        .collect::<Vec<_>>();
    let mut expected_pop = Array1::<f64>::zeros(2);
    let mut expected_dip = Array2::<f64>::zeros((3, 2));
    let mut expected_quad = Array2::<f64>::zeros((6, 2));
    for ao in 0..3 {
        let shell = ao_to_shell[ao];
        expected_pop[shell] += ps[[ao, ao]];
        for ic in 0..3 {
            expected_dip[[ic, shell]] += pd[ic][[ao, ao]];
        }
        for ic in 0..6 {
            expected_quad[[ic, shell]] += pq[ic][[ao, ao]];
        }
    }

    for shell in 0..2 {
        assert!((pop[shell] - expected_pop[shell]).abs() < 1e-12);
        for ic in 0..3 {
            assert!((dip[[ic, shell]] - expected_dip[[ic, shell]]).abs() < 1e-12);
        }
        for ic in 0..6 {
            assert!((quad[[ic, shell]] - expected_quad[[ic, shell]]).abs() < 1e-12);
        }
    }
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

#[cfg(feature = "restart-json")]
#[test]
fn test_save_wavefunction_json_restart_roundtrip() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.kt = 0.01;
    wfn.n0at = vec![2.0];
    wfn.n0sh = vec![1.0; basis.nsh()];
    wfn.density[0] = Array2::<f64>::zeros((nao, nao));
    wfn.density[0][[0, 0]] = 2.0;
    wfn.coeff[0] = Array2::eye(nao);
    let mut emo = Array1::zeros(nao);
    emo[0] = -0.7;
    wfn.emo[0] = emo;
    let mut alpha = Array1::zeros(nao);
    alpha[0] = 1.0;
    wfn.focc[0] = alpha.clone();
    wfn.focc[1] = alpha;
    wfn.qat[0] = Array1::from(vec![0.0]);
    wfn.qsh[0] = Array1::from(vec![0.0; basis.nsh()]);
    wfn.dpat[0] = Array2::zeros((3, structure.natoms));
    wfn.qpat[0] = Array2::zeros((6, structure.natoms));

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_test_{}.json", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    let payload = fs::read_to_string(&path).unwrap();
    let _ = fs::remove_file(&path);

    let restart: RestartData = serde_json::from_str(&payload).unwrap();
    assert!((restart.kt - 0.01).abs() < 1.0e-12);
    assert_eq!(restart.nel, vec![1.0, 1.0]);
    assert_eq!(restart.n0at, vec![2.0]);
    assert_eq!(restart.n0sh, vec![1.0; basis.nsh()]);
    let mut expected_mo_energies = vec![0.0; nao];
    expected_mo_energies[0] = -0.7;
    let mut expected_raw_occ = vec![0.0; nao];
    expected_raw_occ[0] = 1.0;
    let mut expected_density = vec![vec![0.0; nao]; nao];
    expected_density[0][0] = 2.0;
    assert_eq!(restart.emo, vec![expected_mo_energies]);
    assert_eq!(
        restart.focc,
        vec![expected_raw_occ.clone(), expected_raw_occ.clone()]
    );
    assert_eq!(restart.density, vec![expected_density]);

    let loaded = restart.to_wavefunction(&basis, &structure).unwrap();
    assert_eq!(loaded.nspin, 1);
    assert_eq!(loaded.focc.len(), 2);
    assert_eq!(loaded.focc[0], Array1::from(expected_raw_occ.clone()));
    assert_eq!(loaded.focc[1], Array1::from(expected_raw_occ));
    assert_eq!(loaded.density[0], {
        let mut density = Array2::<f64>::zeros((nao, nao));
        density[[0, 0]] = 2.0;
        density
    });
}

#[cfg(feature = "restart-json")]
#[test]
fn test_load_restart_npz_compatible_keys() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_compat_{}.npz", unique));

    let payload = serde_json::json!({
        "tblite0_kt": [0.0],
        "tblite0_nel": [1.0, 1.0],
        "tblite0_n0at": [1.0],
        "tblite0_n0sh": [1.0],
        "tblite0_density": [[[2.0]]],
        "tblite0_coeff": [[[1.0]]],
        "tblite0_emo": [[-0.5]],
        "tblite0_focc": [[1.0], [1.0]],
        "tblite0_qat": [[0.0]],
        "tblite0_qsh": [[0.0]],
        "tblite0_dpat": [[[0.0], [0.0], [0.0]]],
        "tblite0_qpat": [[[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]]]
    });
    fs::write(&path, serde_json::to_string_pretty(&payload).unwrap()).unwrap();

    let restart = load_restart_data(&path).unwrap();
    let _ = fs::remove_file(&path);

    assert_eq!(restart.nel, vec![1.0, 1.0]);
    assert_eq!(restart.emo, vec![vec![-0.5]]);
    assert_eq!(restart.focc, vec![vec![1.0], vec![1.0]]);
    assert_eq!(restart.density, vec![vec![vec![2.0]]]);
}

#[test]
fn test_save_wavefunction_npz_restart_roundtrip() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.kt = 0.01;
    wfn.n0at = vec![2.0];
    wfn.n0sh = vec![1.0; basis.nsh()];
    wfn.density[0] = Array2::<f64>::zeros((nao, nao));
    wfn.density[0][[0, 0]] = 2.0;
    wfn.coeff[0] = Array2::eye(nao);
    wfn.emo[0] = Array1::from(vec![-0.7; nao]);
    wfn.focc[0] = Array1::from(vec![1.0; nao]);
    wfn.focc[1] = Array1::from(vec![1.0; nao]);
    wfn.qat[0] = Array1::from(vec![0.0]);
    wfn.qsh[0] = Array1::from(vec![0.0; basis.nsh()]);
    wfn.dpat[0] = Array2::zeros((3, structure.natoms));
    wfn.qpat[0] = Array2::zeros((6, structure.natoms));

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_roundtrip_{}.npz", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    let loaded = load_restart_data(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!((loaded.kt - 0.01).abs() < 1.0e-12);
    assert_eq!(loaded.nel, vec![1.0, 1.0]);
    assert_eq!(loaded.n0at, vec![2.0]);
    assert_eq!(loaded.n0sh, vec![1.0; basis.nsh()]);
    assert_eq!(loaded.emo, vec![vec![-0.7; nao]]);
    assert_eq!(loaded.focc, vec![vec![1.0; nao], vec![1.0; nao]]);
    assert_eq!(loaded.density[0][0][0], 2.0);

    let rebuilt = loaded.to_wavefunction(&basis, &structure).unwrap();
    assert_eq!(rebuilt.nspin, 1);
    assert_eq!(rebuilt.density[0], wfn.density[0]);
    assert_eq!(rebuilt.coeff[0], wfn.coeff[0]);
}

#[test]
fn test_load_wavefunction_npz_rebuilds_wavefunction_directly() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.kt = 0.02;
    wfn.density[0] = Array2::<f64>::zeros((nao, nao));
    wfn.density[0][[0, 0]] = 2.0;
    wfn.coeff[0] = Array2::eye(nao);
    wfn.emo[0] = Array1::from(vec![-0.6; nao]);
    wfn.focc[0] = Array1::from(vec![1.0; nao]);
    wfn.focc[1] = Array1::from(vec![1.0; nao]);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_direct_{}.npz", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    let loaded = load_wavefunction(&path, &basis, &structure).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.nspin, 1);
    assert!((loaded.kt - 0.02).abs() < 1.0e-12);
    assert_eq!(loaded.density[0], wfn.density[0]);
    assert_eq!(loaded.coeff[0], wfn.coeff[0]);
    assert_eq!(loaded.emo[0], wfn.emo[0]);
}

#[cfg(feature = "restart-json")]
#[test]
fn test_save_wavefunction_npz_keyset() {
    use crate::io::numpy::{load_npz_rdp, load_npz_rdp_2d, load_npz_rdp_3d};

    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![[0.0, 0.0, 0.0].into()],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.coeff[0] = Array2::eye(basis.nao());
    wfn.emo[0] = Array1::from(vec![-0.7]);
    wfn.focc[0] = Array1::from(vec![1.0]);
    wfn.focc[1] = Array1::from(vec![1.0]);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_npz_keys_{}.npz", unique));

    save_wavefunction(&path, &wfn, &structure).unwrap();
    assert_eq!(load_npz_rdp(&path, "tblite0_kt").unwrap(), vec![0.0]);
    assert_eq!(load_npz_rdp(&path, "tblite0_nel").unwrap(), vec![1.0, 1.0]);
    assert_eq!(load_npz_rdp(&path, "tblite0_n0at").unwrap().len(), 1);
    assert_eq!(
        load_npz_rdp(&path, "tblite0_n0sh").unwrap().len(),
        basis.nsh()
    );
    assert!(load_npz_rdp_3d(&path, "tblite0_density").is_ok());
    assert!(load_npz_rdp_3d(&path, "tblite0_coeff").is_ok());
    assert!(load_npz_rdp_2d(&path, "tblite0_emo").is_ok());
    assert!(load_npz_rdp_2d(&path, "tblite0_focc").is_ok());
    assert!(load_npz_rdp_2d(&path, "tblite0_qat").is_ok());
    assert!(load_npz_rdp_2d(&path, "tblite0_qsh").is_ok());
    assert!(load_npz_rdp_3d(&path, "tblite0_dpat").is_ok());
    assert!(load_npz_rdp_3d(&path, "tblite0_qpat").is_ok());
    let _ = fs::remove_file(&path);
}

#[test]
fn test_mayer_bond_orders_follow_source_channel_weights() {
    let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.2, 0.2, 1.0]).unwrap();
    let density_total = Array2::from_shape_vec((2, 2), vec![1.0, 0.1, 0.1, 1.0]).unwrap();
    let density_alpha = density_total.mapv(|x| 0.6 * x);
    let density_beta = density_total.mapv(|x| 0.4 * x);
    let ao_to_atom = vec![0usize, 1usize];

    let bo_rhf = get_mayer_bond_orders(&density_total, &overlap, &ao_to_atom, 2).unwrap();
    let bo_one_channel =
        get_mayer_bond_orders_by_spin(&[&density_total], &overlap, &ao_to_atom, 2).unwrap();
    let bo_spin =
        get_mayer_bond_orders_by_spin(&[&density_alpha, &density_beta], &overlap, &ao_to_atom, 2)
            .unwrap();
    let bo_uhf =
        get_mayer_bond_orders_uhf(&density_alpha, &density_beta, &overlap, &ao_to_atom, 2).unwrap();

    assert!((bo_rhf[[0, 1]] - bo_one_channel[[0, 1]]).abs() < 1e-12);
    assert!((bo_spin[[0, 1]] - bo_uhf[[0, 1]]).abs() < 1e-12);
    assert!((bo_rhf[[0, 1]] - bo_rhf[[1, 0]]).abs() < 1e-12);
    assert_eq!(bo_rhf[[0, 0]], 0.0);
    assert_eq!(bo_rhf[[1, 1]], 0.0);
}

#[test]
fn test_released_gxtb_mayer_channels_keep_binary_two_spin_factor_separate() {
    let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.2, 0.2, 1.0]).unwrap();
    let density_alpha = Array2::from_shape_vec((2, 2), vec![0.6, 0.1, 0.1, 0.4]).unwrap();
    let density_beta = Array2::from_shape_vec((2, 2), vec![0.3, 0.05, 0.05, 0.2]).unwrap();
    let ao_to_atom = vec![0usize, 1usize];

    let alpha = get_mayer_bond_orders_by_spin(&[&density_alpha], &overlap, &ao_to_atom, 2).unwrap();
    let beta = get_mayer_bond_orders_by_spin(&[&density_beta], &overlap, &ao_to_atom, 2).unwrap();
    let released = get_mayer_bond_order_channels_released_gxtb(
        &[&density_alpha, &density_beta],
        &overlap,
        &ao_to_atom,
        2,
    )
    .unwrap();

    assert_eq!(released.len(), 2);
    assert!((released[0][[0, 1]] - 2.0 * (alpha[[0, 1]] + beta[[0, 1]])).abs() < 1e-12);
    assert!((released[1][[0, 1]] - 2.0 * (alpha[[0, 1]] - beta[[0, 1]])).abs() < 1e-12);
    assert_eq!(released[0][[0, 0]], 0.0);
    assert_eq!(released[1][[1, 1]], 0.0);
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
