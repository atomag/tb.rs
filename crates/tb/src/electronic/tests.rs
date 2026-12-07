use super::*;
use crate::basis::BasisSet;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{Array1, Array2};
#[cfg(feature = "restart-json")]
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn test_density_and_xmat_match_dense_formula_on_active_occupations() {
    // Restricted P and X use the raw alpha+beta occupation sum. Columns with
    // zero occupation (interior or trailing, with large coefficients and
    // infinite or finite orbital energies) must not enter either product.
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![Point3::new(0.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    assert!(basis.nao() >= 4);

    for virtual_energy in [f64::INFINITY, 0.25] {
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        wfn.coeff[0].fill(0.0);
        wfn.coeff[0][[0, 0]] = 1.0;
        wfn.coeff[0][[1, 0]] = 0.2;
        wfn.coeff[0][[1, 1]] = 42.0;
        wfn.coeff[0][[0, 2]] = -0.3;
        wfn.coeff[0][[2, 2]] = 0.8;
        wfn.coeff[0][[3, 3]] = 42.0;
        wfn.emo[0].fill(virtual_energy);
        wfn.emo[0][0] = -0.5;
        wfn.emo[0][2] = 0.25;
        wfn.focc[0].fill(0.0);
        wfn.focc[1].fill(0.0);
        wfn.focc[0][0] = 1.0;
        wfn.focc[1][0] = 1.0;
        wfn.focc[0][2] = 0.25;
        wfn.focc[1][2] = 0.5;

        let mut weighted_p = wfn.coeff[0].clone();
        let mut weighted_x = wfn.coeff[0].clone();
        for col in 0..weighted_p.ncols() {
            let occ = wfn.focc[0][col] + wfn.focc[1][col];
            let energy = if occ == 0.0 { 0.0 } else { occ * wfn.emo[0][col] };
            for row in 0..weighted_p.nrows() {
                weighted_p[[row, col]] *= occ;
                weighted_x[[row, col]] *= energy;
            }
        }
        let expected_p = weighted_p.dot(&wfn.coeff[0].t());
        let expected_x = weighted_x.dot(&wfn.coeff[0].t());

        wfn.update_density();
        wfn.update_energy_weighted_density();

        for (actual, expected) in [(&wfn.density[0], &expected_p), (&wfn.xmat[0], &expected_x)] {
            assert_eq!(actual.dim(), expected.dim());
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert!(a.is_finite());
                assert!((a - e).abs() < 1.0e-12, "virtual energy {virtual_energy}");
            }
        }
    }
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

#[test]
fn test_save_wavefunction_hdf5_restricted_schema_signature_and_lattice() {
    let structure = Structure::new(
        vec![Element::from_symbol("He").unwrap()],
        vec![[0.25, -0.5, 0.75].into()],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(4.0, 0.5, 0.25, 0.1, 5.0, 0.75, 0.2, 0.3, 6.0)),
        PeriodicBoundary::Bulk,
    );
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.kt = 0.0125;
    wfn.n0at = vec![2.0];
    wfn.n0sh = vec![1.5; basis.nsh()];
    wfn.density[0][[0, 0]] = 2.0;
    wfn.coeff[0] = Array2::eye(nao);
    wfn.emo[0] = Array1::from_iter((0..nao).map(|index| -0.8 + index as f64 * 0.1));
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 1.0;
    wfn.qat[0][0] = -0.125;
    wfn.qsh[0].fill(0.25);
    wfn.dpat[0][[0, 0]] = 0.3;
    wfn.qpat[0][[5, 0]] = 0.6;

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tb_native_wfn_restricted_{unique}.h5"));
    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();
    assert_eq!(&std::fs::read(&path).unwrap()[..8], b"\x89HDF\r\n\x1a\n");

    let file = atomio::hdf5::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("tb/structure/periodicity")
            .unwrap()
            .read_u8()
            .unwrap(),
        vec![3]
    );
    assert_eq!(
        file.dataset("tb/structure/lattice_vectors")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![4.0, 0.5, 0.25, 0.1, 5.0, 0.75, 0.2, 0.3, 6.0]
    );
    assert_eq!(
        file.dataset("tb/schema_version")
            .unwrap()
            .read_u64()
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("tb/format").unwrap().read_string().unwrap(),
        vec!["ctb-wavefunction"]
    );
    assert_eq!(
        file.dataset("scf/mo_energy").unwrap().shape().unwrap(),
        vec![nao as u64]
    );
    assert_eq!(
        file.dataset("scf/mo_energy").unwrap().read_f64().unwrap(),
        wfn.emo[0].to_vec()
    );
    assert_eq!(
        file.dataset("scf/mo_occ").unwrap().read_f64().unwrap(),
        wfn.logical_occupation(0).unwrap().to_vec()
    );
    assert_eq!(
        file.dataset("scf/mo_coeff").unwrap().shape().unwrap(),
        vec![nao as u64, nao as u64]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/kt")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![wfn.kt]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/density")
            .unwrap()
            .shape()
            .unwrap(),
        vec![1, nao as u64, nao as u64]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/focc")
            .unwrap()
            .shape()
            .unwrap(),
        vec![2, nao as u64]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/qat")
            .unwrap()
            .read_f64()
            .unwrap(),
        wfn.qat[0].to_vec()
    );
    assert_eq!(
        file.dataset("tb/wavefunction/dpat")
            .unwrap()
            .shape()
            .unwrap(),
        vec![1, 3, 1]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/qpat")
            .unwrap()
            .shape()
            .unwrap(),
        vec![1, 6, 1]
    );

    let _ = std::fs::remove_file(path);
}

#[test]
fn test_save_wavefunction_hdf5_unrestricted_and_metadata() {
    let mut structure = Structure::new(
        vec![Element::from_symbol("H").unwrap()],
        vec![[0.125, -0.25, 0.5].into()],
    )
    .unwrap();
    structure.num_unpaired = 1;
    structure.charges = Some(vec![0.125]);
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let shells = (0..structure.natoms)
        .flat_map(|atom| basis.get_atom_shells(atom))
        .collect::<Vec<_>>();
    let mut primitive_offsets = vec![0_u64];
    let mut primitive_exponents = Vec::new();
    let mut contraction_coefficients = Vec::new();
    for shell in &shells {
        primitive_exponents.extend_from_slice(&shell.cgto.exponents);
        contraction_coefficients.extend_from_slice(&shell.cgto.coefficients);
        primitive_offsets.push(primitive_exponents.len() as u64);
    }
    let nao = basis.nao();
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
    wfn.nuhf = 1.0;
    wfn.initialize_occupation(1, 2);
    wfn.emo[0].fill(-0.6);
    wfn.emo[1].fill(-0.4);
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 0.0;
    wfn.density[0][[0, 0]] = 1.0;

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tb_native_wfn_uhf_{unique}.hdf5"));
    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();

    let file = atomio::hdf5::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("scf/mo_energy").unwrap().shape().unwrap(),
        vec![2, nao as u64]
    );
    assert_eq!(
        file.dataset("scf/mo_occ").unwrap().read_f64().unwrap(),
        vec![1.0, 0.0]
    );
    assert_eq!(
        file.dataset("scf/mo_coeff").unwrap().shape().unwrap(),
        vec![2, nao as u64, nao as u64]
    );
    assert_eq!(
        file.dataset("tb/wavefunction/density")
            .unwrap()
            .shape()
            .unwrap(),
        vec![2, nao as u64, nao as u64]
    );
    assert_eq!(
        file.dataset("tb/structure/atomic_numbers")
            .unwrap()
            .read_u64()
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("tb/structure/coordinates_bohr")
            .unwrap()
            .shape()
            .unwrap(),
        vec![1, 3]
    );
    assert_eq!(
        file.dataset("tb/structure/coordinates_bohr")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![0.125, -0.25, 0.5]
    );
    assert_eq!(
        file.dataset("tb/structure/num_unpaired")
            .unwrap()
            .read_u64()
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("tb/structure/total_charge")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![0.0]
    );
    assert_eq!(
        file.dataset("tb/structure/atomic_charges")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![0.125]
    );
    assert_eq!(
        file.dataset("tb/basis/ao_to_atom")
            .unwrap()
            .read_u64()
            .unwrap(),
        basis
            .ao2at
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/ao_to_shell")
            .unwrap()
            .read_u64()
            .unwrap(),
        basis
            .ao2sh
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/shell_to_atom")
            .unwrap()
            .read_u64()
            .unwrap(),
        basis
            .sh2at
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/primitive_offsets")
            .unwrap()
            .read_u64()
            .unwrap(),
        primitive_offsets
    );
    assert_eq!(
        file.dataset("tb/basis/shell_angular_momentum")
            .unwrap()
            .read_u64()
            .unwrap(),
        shells
            .iter()
            .map(|shell| shell.cgto.angular as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/shell_ao_offset")
            .unwrap()
            .read_u64()
            .unwrap(),
        shells
            .iter()
            .map(|shell| shell.ao_offset as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/shell_nfunc")
            .unwrap()
            .read_u64()
            .unwrap(),
        shells
            .iter()
            .map(|shell| shell.nfunc as u64)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("tb/basis/primitive_exponents")
            .unwrap()
            .read_f64()
            .unwrap(),
        primitive_exponents
    );
    assert_eq!(
        file.dataset("tb/basis/contraction_coefficients")
            .unwrap()
            .read_f64()
            .unwrap(),
        contraction_coefficients
    );
    assert_eq!(
        file.dataset("tb/basis/integral_cutoff")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![basis.intcut]
    );

    let _ = std::fs::remove_file(path);
}

#[test]
fn test_load_wavefunction_hdf5_unrestricted_roundtrip() {
    let mut structure = Structure::new(
        vec![Element::from_symbol("H").unwrap()],
        vec![[0.125, -0.25, 0.5].into()],
    )
    .unwrap();
    structure.num_unpaired = 1;
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
    wfn.initialize_occupation(1, 2);
    wfn.kt = 0.015;
    wfn.n0at = vec![0.875];
    wfn.n0sh = (0..basis.nsh()).map(|index| 0.2 + index as f64).collect();
    for spin in 0..2 {
        wfn.density[spin].fill(0.0);
        wfn.density[spin][[0, 0]] = 0.7 - 0.2 * spin as f64;
        wfn.coeff[spin] = Array2::eye(nao);
        wfn.coeff[spin][[0, 0]] = 1.0 + 0.1 * spin as f64;
        wfn.emo[spin] =
            Array1::from_iter((0..nao).map(|index| -0.9 + 0.2 * spin as f64 + 0.03 * index as f64));
        wfn.qat[spin][0] = 0.1 + 0.2 * spin as f64;
        wfn.qsh[spin].fill(0.25 + 0.1 * spin as f64);
        wfn.dpat[spin][[2, 0]] = 0.4 + spin as f64;
        wfn.qpat[spin][[5, 0]] = 0.6 + spin as f64;
    }
    wfn.focc[0][0] = 1.0;
    wfn.focc[1][0] = 0.0;

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tb_native_wfn_roundtrip_{unique}.h5"));
    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();
    let loaded = load_wavefunction(&path, &basis, &structure).unwrap();
    let restart = load_restart_data(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.kt, wfn.kt);
    assert_eq!(loaded.nocc, wfn.nocc);
    assert_eq!(loaded.nuhf, wfn.nuhf);
    assert_eq!(loaded.nspin, wfn.nspin);
    assert_eq!(loaded.nel, wfn.nel);
    assert_eq!(loaded.n0at, wfn.n0at);
    assert_eq!(loaded.n0sh, wfn.n0sh);
    assert_eq!(loaded.density, wfn.density);
    assert_eq!(loaded.coeff, wfn.coeff);
    assert_eq!(loaded.emo, wfn.emo);
    assert_eq!(loaded.focc, wfn.focc);
    assert_eq!(loaded.qat, wfn.qat);
    assert_eq!(loaded.qsh, wfn.qsh);
    assert_eq!(loaded.dpat, wfn.dpat);
    assert_eq!(loaded.qpat, wfn.qpat);
    assert_eq!(
        restart.density,
        RestartData::from_wavefunction(&wfn).density
    );
    assert_eq!(restart.coeff, RestartData::from_wavefunction(&wfn).coeff);
}

#[test]
fn test_load_wavefunction_hdf5_rejects_unsupported_schema_and_malformed_tensors() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tb_native_wfn_schema_{unique}.h5"));
    let mut file = atomio::hdf5::FileBuilder::new();
    let mut native = file.create_group("tb");
    native
        .create_dataset("schema_version")
        .with_u64_data(&[2])
        .with_shape(&[]);
    native
        .create_dataset("format")
        .with_vlen_strings(&["ctb-wavefunction"])
        .with_shape(&[]);
    file.add_group(native.finish());
    file.write(&path).unwrap();

    let error = load_restart_data(&path).unwrap_err().to_string();
    let _ = std::fs::remove_file(&path);
    assert!(error.contains(path.to_string_lossy().as_ref()));
    assert!(error.contains("tb/schema_version"));
    assert!(error.contains("supported version is 1"));

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tb_native_wfn_shape_{unique}.h5"));
    let mut file = atomio::hdf5::FileBuilder::new();
    let mut native = file.create_group("tb");
    native
        .create_dataset("schema_version")
        .with_u64_data(&[1])
        .with_shape(&[]);
    native
        .create_dataset("format")
        .with_vlen_strings(&["ctb-wavefunction"])
        .with_shape(&[]);
    let mut wavefunction = native.create_group("wavefunction");
    for (field, value) in [("kt", 0.0), ("nocc", 2.0), ("nuhf", 0.0)] {
        wavefunction
            .create_dataset(field)
            .with_f64_data(&[value])
            .with_shape(&[]);
    }
    wavefunction
        .create_dataset("nspin")
        .with_u64_data(&[1])
        .with_shape(&[]);
    wavefunction
        .create_dataset("nel")
        .with_f64_data(&[1.0, 1.0])
        .with_shape(&[2]);
    wavefunction
        .create_dataset("n0at")
        .with_f64_data(&[2.0])
        .with_shape(&[1]);
    wavefunction
        .create_dataset("n0sh")
        .with_f64_data(&[1.0])
        .with_shape(&[1]);
    wavefunction
        .create_dataset("density")
        .with_f64_data(&[2.0])
        .with_shape(&[1, 1]);
    native.add_group(wavefunction.finish());
    file.add_group(native.finish());
    file.write(&path).unwrap();

    let error = load_restart_data(&path).unwrap_err().to_string();
    let _ = std::fs::remove_file(&path);
    assert!(error.contains(path.to_string_lossy().as_ref()));
    assert!(error.contains("tb/wavefunction/density"));
    assert!(error.contains("rank 2, expected 3"));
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
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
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

    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();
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
fn test_load_restart_json_npz_compatible_keys() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tblite_restart_json_compat_{}.json", unique));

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
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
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

    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();
    assert_eq!(&std::fs::read(&path).unwrap()[..4], b"PK\x03\x04");
    let loaded = load_restart_data(&path).unwrap();
    let direct = load_wavefunction(&path, &basis, &structure).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(direct.nspin, 1);
    assert!((direct.kt - 0.01).abs() < 1.0e-12);
    assert_eq!(direct.density[0], wfn.density[0]);
    assert_eq!(direct.coeff[0], wfn.coeff[0]);
    assert_eq!(direct.emo[0], wfn.emo[0]);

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
    let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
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

    save_wavefunction(&path, &wfn, &structure, &basis).unwrap();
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
fn test_mayer_bond_order_channel_variants_are_consistent() {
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

    let density_alpha = Array2::from_shape_vec((2, 2), vec![0.6, 0.1, 0.1, 0.4]).unwrap();
    let density_beta = Array2::from_shape_vec((2, 2), vec![0.3, 0.05, 0.05, 0.2]).unwrap();

    let alpha = get_mayer_bond_orders_by_spin(&[&density_alpha], &overlap, &ao_to_atom, 2).unwrap();
    let beta = get_mayer_bond_orders_by_spin(&[&density_beta], &overlap, &ao_to_atom, 2).unwrap();
    let released = get_mayer_bond_order_channels_gxtb_ordered(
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

