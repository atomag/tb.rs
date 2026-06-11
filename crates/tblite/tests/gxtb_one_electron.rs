use std::fs;
use std::path::PathBuf;

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2};
use tblite::basis::BasisSet;
use tblite::scf::build_integral_bundle_for_structure;
use tblite::xtb::gxtb::{GxtbModel, GxtbPrescfInput};
use tblite::xtb::h0::CoreHamiltonian;
use tblite::xtb::qvszp::parse_qvszp_basis_table;

fn assert_matrix_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
    let mut max_diff = 0.0;
    let mut max_pos = (0, 0);
    for row in 0..actual.nrows() {
        for col in 0..actual.ncols() {
            let diff = (actual[[row, col]] - expected[[row, col]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = (row, col);
            }
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        max_pos.0,
        max_pos.1,
        actual[[max_pos.0, max_pos.1]],
        expected[[max_pos.0, max_pos.1]]
    );
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("crates/tblite should be two levels below workspace root")
        .to_path_buf()
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

fn source_gxtb_qvszp_table() -> tblite::xtb::qvszp::QvszpBasisTable {
    parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("read source q-vSZP g-xTB basis table"),
    )
    .expect("parse source q-vSZP g-xTB basis table")
}

fn shell_selfenergy_from_cn(
    h0: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    coordination_numbers: &[Real],
) -> Vec<Real> {
    assert_eq!(coordination_numbers.len(), structure.natoms);
    let mut shell_selfenergy = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let type_idx = basis.atom_types[iat];
        let shell_start = basis.ish_at[iat];
        for local_shell in 0..basis.nsh_at[iat] {
            let shell = shell_start + local_shell;
            shell_selfenergy[shell] = h0.selfenergy[[local_shell, type_idx]]
                - h0.kcn[[local_shell, type_idx]] * coordination_numbers[iat];
        }
    }
    shell_selfenergy
}

#[test]
fn gxtb_one_electron_matrix_assembles_eht_plus_acp_from_prescf_state() {
    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let positions = model
        .positions_from_structure(&structure)
        .expect("lower water positions");
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            GxtbPrescfInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .expect("solve closed g-xTB EEQBC");
    let d4s_rev_cn = [0.0, 0.0, 0.0];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .expect("build g-xTB pre-SCF state");
    let table = source_gxtb_qvszp_table();
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower H0 q-vSZP basis");
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 q-vSZP integral bundle");

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state(&structure, &basis, integrals.clone(), &state)
        .expect("assemble g-xTB one-electron matrix");

    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let shell_selfenergy = shell_selfenergy_from_cn(
        &h0,
        &basis,
        &structure,
        state.coordination_numbers().internal(),
    );
    let expected_eht = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&shell_selfenergy),
        )
        .expect("assemble paper EHT/H0 matrix")
        .hamiltonian;
    let expected_acp = model
        .acp_hamiltonian_from_pre_scf_state(&structure, &basis, &state)
        .expect("assemble paper ACP matrix");
    let expected_total = &expected_eht + &expected_acp;

    assert_matrix_close(
        &one_electron.h_eht,
        &expected_eht,
        3.0e-12,
        "g-xTB EHT component",
    );
    assert_matrix_close(
        &one_electron.h_acp,
        &expected_acp,
        3.0e-12,
        "g-xTB ACP component",
    );
    assert_matrix_close(
        &one_electron.hamiltonian,
        &expected_total,
        3.0e-12,
        "g-xTB Eq. 15 one-electron H_EHT + H_ACP",
    );

    let density = Array2::from_shape_fn(one_electron.hamiltonian.dim(), |(row, col)| {
        if row == col {
            0.25 + 0.05 * row as Real
        } else {
            0.01 * (row + col + 1) as Real
        }
    });
    let energy = one_electron
        .energy(density.view())
        .expect("contract g-xTB one-electron energy");
    let expected_eht_energy = (&expected_eht * &density).sum();
    let expected_acp_energy = (&expected_acp * &density).sum();

    assert!(
        (energy.e_eht - expected_eht_energy).abs() < 3.0e-12,
        "E_EHT mismatch: actual={}, expected={expected_eht_energy}",
        energy.e_eht
    );
    assert!(
        (energy.e_acp - expected_acp_energy).abs() < 3.0e-12,
        "E_ACP mismatch: actual={}, expected={expected_acp_energy}",
        energy.e_acp
    );
    assert!(
        (energy.total - (expected_eht_energy + expected_acp_energy)).abs() < 3.0e-12,
        "one-electron total mismatch: actual={}, expected={}",
        energy.total,
        expected_eht_energy + expected_acp_energy
    );

    let mut malformed = one_electron.clone();
    malformed.h_acp = Array2::zeros((1, 1));
    assert!(
        malformed.energy(density.view()).is_err(),
        "malformed one-electron component dimensions should be rejected"
    );
}
