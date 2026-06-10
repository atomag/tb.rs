use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use std::fs;
use std::path::{Path, PathBuf};
use tblite::xtb::gxtb_xtb_param_data;
use tblite::xtb::h0::{
    gxtb_h0_angular_hscale, gxtb_h0_cn_shift, gxtb_h0_diatomic_scale, gxtb_h0_qvszp_exp_scale,
    gxtb_h0_radius, gxtb_h0_reference_occ, gxtb_h0_selfenergy, gxtb_h0_shell_count,
    gxtb_h0_shpoly2, gxtb_h0_shpoly4, CoreHamiltonian,
};
use tblite::xtb::qvszp::parse_qvszp_basis_table;
use tblite::xtb::spec::BondType;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn harmonic_mean(lhs: Real, rhs: Real) -> Real {
    if lhs == 0.0 || rhs == 0.0 {
        0.0
    } else {
        2.0 / (1.0 / lhs + 1.0 / rhs)
    }
}

#[test]
fn gxtb_h0_shell_accessors_use_real_extracted_tables() {
    assert_eq!(gxtb_h0_shell_count(1), Some(1));
    assert_eq!(gxtb_h0_shell_count(26), Some(3));
    assert_eq!(gxtb_h0_shell_count(0), None);
    assert_eq!(gxtb_h0_shell_count(gxtb_xtb_param_data::MAX_ELEM + 1), None);

    assert_close(
        gxtb_h0_selfenergy(1, 0).unwrap(),
        -0.2089753705,
        1.0e-14,
        "hydrogen H0 selfenergy",
    );
    assert_eq!(gxtb_h0_selfenergy(1, 1), None);

    assert_close(
        gxtb_h0_cn_shift(8, 1).unwrap(),
        0.0466200127,
        1.0e-14,
        "oxygen H0 CN shift",
    );
    assert_close(
        gxtb_h0_reference_occ(26, 2).unwrap(),
        6.72743286700438,
        1.0e-13,
        "iron H0 reference occupation",
    );
    assert_close(
        gxtb_h0_qvszp_exp_scale(6, 1).unwrap(),
        1.3138642534,
        1.0e-14,
        "carbon q-vSZP exponent scale",
    );
}

#[test]
fn gxtb_h0_shpoly2_matches_decompiled_accessor_formula() {
    let expected_h_s =
        2.0 * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[0] * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[0];
    let expected_h_d =
        2.0 * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[0] * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[2];
    let expected_fe_f =
        2.0 * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[25] * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[3];

    assert_close(
        gxtb_h0_shpoly2(1, 0).unwrap(),
        expected_h_s,
        1.0e-14,
        "hydrogen s shpoly2",
    );
    assert_close(
        gxtb_h0_shpoly2(1, 2).unwrap(),
        expected_h_d,
        1.0e-14,
        "hydrogen d shpoly2",
    );
    assert_close(
        gxtb_h0_shpoly2(26, 3).unwrap(),
        expected_fe_f,
        1.0e-14,
        "iron f shpoly2",
    );
    assert_eq!(gxtb_h0_shpoly2(1, gxtb_xtb_param_data::MAX_SHELL), None);
}

#[test]
fn gxtb_h0_shpoly4_matches_decompiled_accessor_formula() {
    const SHPOLY4_SCALE: Real = 0.0804696812;

    let expected_o_p = SHPOLY4_SCALE
        * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[7]
        * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[1];
    let expected_fe_d = SHPOLY4_SCALE
        * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[25]
        * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[2];

    assert_close(
        gxtb_h0_shpoly4(8, 1).unwrap(),
        expected_o_p,
        1.0e-14,
        "oxygen p shpoly4",
    );
    assert_close(
        gxtb_h0_shpoly4(26, 2).unwrap(),
        expected_fe_d,
        1.0e-14,
        "iron d shpoly4",
    );
    assert_eq!(gxtb_h0_shpoly4(8, gxtb_xtb_param_data::MAX_SHELL), None);
}

#[test]
fn gxtb_h0_radius_matches_decompiled_get_rad_accessor() {
    const H_RAD_OVERRIDE: Real = 0.7615595574470001;
    const F_RAD_OVERRIDE: Real = 0.9448629745;
    const NE_RAD_OVERRIDE: Real = 1.15273282889;
    const AATOAU_BINARY: Real = 1.889725949;
    const AATOAU_MCTC: Real = 1.88972612462044;

    let covalent_radius = mctc::data::covalent_radius(8);
    let expected_oxygen = covalent_radius * 0.75 / AATOAU_MCTC * AATOAU_BINARY;

    assert_close(
        gxtb_h0_radius(1).unwrap(),
        H_RAD_OVERRIDE,
        1.0e-14,
        "hydrogen get_rad override",
    );
    assert_close(
        gxtb_h0_radius(9).unwrap(),
        F_RAD_OVERRIDE,
        1.0e-14,
        "fluorine get_rad override",
    );
    assert_close(
        gxtb_h0_radius(10).unwrap(),
        NE_RAD_OVERRIDE,
        1.0e-14,
        "neon get_rad override",
    );
    assert_close(
        gxtb_h0_radius(8).unwrap(),
        expected_oxygen,
        1.0e-14,
        "oxygen get_rad covalent-radius path",
    );
    assert_eq!(gxtb_h0_radius(0), None);
}

#[test]
fn gxtb_h0_hscale_matches_decompiled_h0spec_constructor() {
    let kshell = gxtb_xtb_param_data::H0_KSHELL_GLOBAL;

    assert_close(
        gxtb_h0_angular_hscale(0, 0).unwrap(),
        kshell[0],
        1.0e-14,
        "s/s hscale",
    );
    assert_close(
        gxtb_h0_angular_hscale(0, 1).unwrap(),
        0.5 * (kshell[0] + kshell[1]),
        1.0e-14,
        "s/p hscale",
    );
    assert_close(
        gxtb_h0_angular_hscale(1, 3).unwrap(),
        0.5 * (kshell[1] + kshell[3]),
        1.0e-14,
        "p/f hscale",
    );
    assert_close(
        gxtb_h0_angular_hscale(2, 3).unwrap(),
        0.75 * (kshell[2] + kshell[3]),
        1.0e-14,
        "d/f hscale",
    );
    assert_close(
        gxtb_h0_angular_hscale(3, 2).unwrap(),
        0.75 * (kshell[3] + kshell[2]),
        1.0e-14,
        "f/d hscale",
    );

    assert_eq!(
        gxtb_h0_angular_hscale(gxtb_xtb_param_data::MAX_SHELL, 0),
        None
    );
    assert_eq!(
        gxtb_h0_angular_hscale(0, gxtb_xtb_param_data::MAX_SHELL),
        None
    );
}

#[test]
fn gxtb_h0_diatomic_scale_uses_harmonic_means() {
    let h = 0;
    let o = 7;
    let fe = 25;

    let expected_sigma = harmonic_mean(
        gxtb_xtb_param_data::H0_DIAT_SCALE[h][0],
        gxtb_xtb_param_data::H0_DIAT_SCALE[o][0],
    );
    let expected_delta = harmonic_mean(
        gxtb_xtb_param_data::H0_DIAT_SCALE[h][2],
        gxtb_xtb_param_data::H0_DIAT_SCALE[o][2],
    );
    let expected_fe_o_pi = harmonic_mean(
        gxtb_xtb_param_data::H0_DIAT_SCALE[fe][1],
        gxtb_xtb_param_data::H0_DIAT_SCALE[o][1],
    );

    assert_close(
        gxtb_h0_diatomic_scale(1, 8, BondType::Sigma).unwrap(),
        expected_sigma,
        1.0e-14,
        "H/O sigma diatomic scale",
    );
    assert_close(
        gxtb_h0_diatomic_scale(1, 8, BondType::Pi).unwrap(),
        0.0,
        1.0e-14,
        "H/O pi diatomic scale with zero hydrogen pi entry",
    );
    assert_close(
        gxtb_h0_diatomic_scale(1, 8, BondType::Delta).unwrap(),
        expected_delta,
        1.0e-14,
        "H/O delta diatomic scale",
    );
    assert_close(
        gxtb_h0_diatomic_scale(26, 8, BondType::Pi).unwrap(),
        expected_fe_o_pi,
        1.0e-14,
        "Fe/O pi diatomic scale",
    );
    assert_eq!(gxtb_h0_diatomic_scale(0, 8, BondType::Sigma), None);
}

#[test]
fn gxtb_h0_default_constructor_maps_real_qvszp_shells() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let structure = Structure::new(
        vec![Element::Iron, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.2, -0.1)],
    )
    .unwrap();
    let basis = table
        .gxtb_basis_set(&structure, &[0.0, 0.0])
        .expect("lower real q-vSZP basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");

    assert!(h0.is_gxtb());
    assert_eq!(h0.element_map, vec![Element::Iron, Element::Oxygen]);

    let fe_shells = basis.get_atom_shells(0);
    assert_eq!(fe_shells.len(), gxtb_h0_shell_count(26).unwrap());
    for (shell, shell_info) in fe_shells.iter().enumerate() {
        let angular = shell_info.cgto.angular;
        assert_close(
            h0.selfenergy[[shell, 0]],
            gxtb_h0_selfenergy(26, shell).unwrap(),
            1.0e-14,
            "Fe shell-indexed selfenergy",
        );
        assert_close(
            h0.kcn[[shell, 0]],
            gxtb_h0_cn_shift(26, shell).unwrap(),
            1.0e-14,
            "Fe shell-indexed CN shift",
        );
        assert_close(
            h0.refocc[[shell, 0]],
            gxtb_h0_reference_occ(26, shell).unwrap(),
            1.0e-14,
            "Fe shell-indexed reference occupation",
        );
        assert_close(
            h0.shpoly[[shell, 0]],
            0.0,
            1.0e-14,
            "Fe base shell polynomial slot from tblite_xtb_spec_mp_get_shpoly_",
        );
        assert_close(
            h0.shpoly2[[shell, 0]],
            gxtb_h0_shpoly2(26, angular).unwrap(),
            1.0e-14,
            "Fe angular shpoly2 slot",
        );
        assert_close(
            h0.shpoly4[[shell, 0]],
            gxtb_h0_shpoly4(26, angular).unwrap(),
            1.0e-14,
            "Fe angular shpoly4 slot",
        );
    }

    let o_shells = basis.get_atom_shells(1);
    let fe_d_shell = fe_shells
        .iter()
        .position(|shell| shell.cgto.angular == 2)
        .expect("Fe q-vSZP d shell");
    let o_p_shell = o_shells
        .iter()
        .position(|shell| shell.cgto.angular == 1)
        .expect("O q-vSZP p shell");

    assert_close(
        h0.hscale[[fe_d_shell, o_p_shell, 0, 1]],
        gxtb_h0_angular_hscale(2, 1).unwrap(),
        1.0e-14,
        "Fe d / O p angular hscale",
    );
    assert_close(
        h0.ksig[[0, 1]],
        gxtb_h0_diatomic_scale(26, 8, BondType::Sigma).unwrap(),
        1.0e-14,
        "Fe/O sigma scale",
    );
    assert_close(
        h0.kpi[[0, 1]],
        gxtb_h0_diatomic_scale(26, 8, BondType::Pi).unwrap(),
        1.0e-14,
        "Fe/O pi scale",
    );
    assert_close(
        h0.kdel[[0, 1]],
        gxtb_h0_diatomic_scale(26, 8, BondType::Delta).unwrap(),
        1.0e-14,
        "Fe/O delta scale",
    );
    assert_close(
        h0.rad[0],
        gxtb_h0_radius(26).unwrap(),
        1.0e-14,
        "Fe H0 radius uses decompiled get_rad path",
    );
    assert_close(
        h0.rad[1],
        gxtb_h0_radius(8).unwrap(),
        1.0e-14,
        "O H0 radius uses decompiled get_rad path",
    );
    assert_eq!(h0.kq1[[0, 0]], 0.0);
    assert_eq!(h0.kq2[[0, 0]], 0.0);
}

#[test]
fn gxtb_h0_default_constructor_uses_atom_specific_qvszp_basis_types() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap();
    let basis = table
        .gxtb_basis_set(&structure, &[-0.2, 0.1, 0.3])
        .expect("lower real atom-specific q-vSZP basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");

    assert_eq!(h0.ntyp, basis.nsh_id.len());
    assert_eq!(
        h0.element_map,
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen]
    );
    assert_close(
        h0.shpoly[[1, 0]],
        0.0,
        1.0e-14,
        "oxygen p-shell base shpoly slot must use zero tblite_xtb_spec default",
    );
    assert_close(
        h0.shpoly2[[1, 0]],
        gxtb_h0_shpoly2(8, 1).unwrap(),
        1.0e-14,
        "oxygen p-shell shpoly2 must use oxygen basis type, not a hydrogen duplicate",
    );
    assert_close(
        h0.shpoly4[[1, 0]],
        gxtb_h0_shpoly4(8, 1).unwrap(),
        1.0e-14,
        "oxygen p-shell shpoly4 must use oxygen basis type, not a hydrogen duplicate",
    );
    assert_close(
        h0.hscale[[1, 0, 0, 2]],
        gxtb_h0_angular_hscale(1, 0).unwrap(),
        1.0e-14,
        "oxygen p / second hydrogen s hscale",
    );
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/tblite should be two levels below workspace root")
        .to_path_buf()
}
