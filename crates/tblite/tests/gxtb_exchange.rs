use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::array;
use tblite::basis::r#type::Cgto;
use tblite::basis::BasisSet;
use tblite::xtb::gxtb::{GxtbCoordinationNumberInput, GxtbModel};
use tblite::xtb::gxtb_exchange::{
    gxtb_mfx_ao_gamma_from_tables, gxtb_mfx_atom_parameters_from_tables, gxtb_mfx_average_exponent,
    gxtb_mfx_coefficient_radius, gxtb_mfx_coefficient_scale,
    gxtb_mfx_reference_distances_from_tables, gxtb_mfx_shell_hardness, mfx_average,
    mfx_fock_matrix_compact, mfx_screened_gamma, GxtbMfxDenseFock, GxtbMfxKernelParameters,
};
use tblite::xtb::gxtb_xtb_param_data;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
    );
}

fn direct_mfx_fock_eq_152(
    overlap: ndarray::ArrayView2<'_, Real>,
    density: ndarray::ArrayView2<'_, Real>,
    gamma: ndarray::ArrayView2<'_, Real>,
) -> ndarray::Array2<Real> {
    let nao = overlap.nrows();
    let mut fock = ndarray::Array2::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            let mut contracted = 0.0;
            for kappa in 0..nao {
                for lambda in 0..nao {
                    contracted += overlap[[mu, lambda]]
                        * density[[lambda, kappa]]
                        * overlap[[kappa, nu]]
                        * (gamma[[mu, kappa]]
                            + gamma[[mu, nu]]
                            + gamma[[lambda, kappa]]
                            + gamma[[lambda, nu]]);
                }
            }
            fock[[mu, nu]] = -0.25 * contracted;
        }
    }
    fock
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap()
}

fn water_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    BasisSet::from_atom_cgtos(
        structure,
        vec![
            vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap()
}

#[test]
fn gxtb_mfx_tables_match_x64_symbols_and_accessor_formula() {
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[0][0],
        3.3736927441,
        1.0e-15,
        "H ps_fock_shell_hubbard(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[7][0],
        5.1575887922000003,
        1.0e-15,
        "O ps_fock_shell_hubbard(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[7][1],
        1.7604336086000001,
        1.0e-15,
        "O ps_fock_shell_hubbard(p)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_AVERAGE_EXPONENT[7][1],
        1.0,
        0.0,
        "O ps_fock_avg_exp(p)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_OFFDIAGONAL_ANGULAR_SCALE[0],
        0.05,
        0.0,
        "pg_fock_offdiag_l(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE[0],
        1.1,
        0.0,
        "pg_fock_kq(s)",
    );

    assert_close(
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.5943831701693221,
        1.0e-15,
        "H MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        3.0270849480213791,
        1.0e-15,
        "O(s) MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        1.0332312817654683,
        1.0e-15,
        "O(p) MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_coefficient_scale(1).unwrap(),
        -0.0098632492000000002,
        1.0e-18,
        "H pa_fock_cscale from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_radius(1).unwrap(),
        14.383925900099999,
        1.0e-13,
        "H pa_fock_crad from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_scale(8).unwrap(),
        -0.0178181598,
        1.0e-18,
        "O pa_fock_cscale from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_radius(8).unwrap(),
        2.7996336557000001,
        1.0e-15,
        "O pa_fock_crad from x64 add_exchange copy",
    );
    assert_eq!(gxtb_mfx_shell_hardness(1, 1), None);
    assert_eq!(gxtb_mfx_average_exponent(104, 0), None);
    assert_eq!(gxtb_mfx_coefficient_scale(104), None);
    assert_eq!(gxtb_mfx_coefficient_radius(104), None);
}

#[test]
fn gxtb_mfx_constructor_atom_tables_follow_structure_order() {
    let structure = water_structure();

    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(&structure).unwrap();

    assert_eq!(atom_parameters.len(), 3);
    assert_close(
        atom_parameters.coefficient_scale()[0],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[7],
        0.0,
        "O pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_scale()[1],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[0],
        0.0,
        "H1 pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_scale()[2],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[0],
        0.0,
        "H2 pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[0],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[7],
        0.0,
        "O pa_fock_crad in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[1],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[0],
        0.0,
        "H1 pa_fock_crad in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[2],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[0],
        0.0,
        "H2 pa_fock_crad in water atom order",
    );
}

#[test]
fn gxtb_mfx_reference_distances_match_x64_add_exchange_constructor() {
    let structure = water_structure();

    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();

    assert_close(
        reference_distances[[0, 0]],
        5.06491198934819,
        1.0e-14,
        "O-O MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[0, 1]],
        4.278098061196726,
        1.0e-14,
        "O-H MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[1, 0]],
        4.278098061196726,
        1.0e-14,
        "symmetric H-O MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[1, 2]],
        4.123949321759188,
        1.0e-15,
        "H-H MFX R0 from x64 add_exchange",
    );
}

#[test]
fn mfx_screened_gamma_matches_si_eq_149() {
    let parameters = GxtbMfxKernelParameters {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_k1: 0.44,
        screening_k2: 0.07,
    };
    let distance = 1.7804493814764855;
    let reference_distance = 1.65;
    let u_oxygen_p = gxtb_mfx_shell_hardness(8, 1).unwrap();
    let u_hydrogen_s = gxtb_mfx_shell_hardness(1, 0).unwrap();
    let xi = gxtb_mfx_average_exponent(8, 1)
        .unwrap()
        .max(gxtb_mfx_average_exponent(1, 0).unwrap());
    let avg = mfx_average(u_oxygen_p, u_hydrogen_s, xi);
    let expected = (parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction)
            * libm::erf(parameters.range_separation * distance))
        / (distance
            + avg
                * (-(parameters.screening_k1 + parameters.screening_k2 * reference_distance)
                    * distance)
                    .exp());

    let actual = mfx_screened_gamma(
        distance,
        reference_distance,
        u_oxygen_p,
        u_hydrogen_s,
        xi,
        parameters,
    )
    .unwrap();

    assert_close(actual, expected, 1.0e-15, "SI Eq. 149 gamma_MFX");
}

#[test]
fn mfx_kernel_range_defaults_match_x64_add_exchange_constructor() {
    let parameters = GxtbMfxKernelParameters::with_gxtb_2025_range_defaults(1.23, -0.04);

    assert_close(
        parameters.fock_exchange_fraction,
        0.15,
        0.0,
        "x64 add_exchange alpha / base Fock exchange fraction",
    );
    assert_close(
        1.0 - parameters.fock_exchange_fraction,
        0.85,
        1.0e-16,
        "x64 add_exchange one-minus-alpha constructor argument",
    );
    assert_close(
        parameters.range_separation,
        0.2,
        0.0,
        "x64 add_exchange omega / range separation",
    );
    assert_close(
        parameters.screening_k1,
        1.23,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,1",
    );
    assert_close(
        parameters.screening_k2,
        -0.04,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,2",
    );
}

#[test]
fn mfx_kernel_defaults_match_x64_get_gmulliken_screening_slots() {
    let parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();

    assert_close(
        parameters.fock_exchange_fraction,
        0.15,
        0.0,
        "x64 add_exchange slot 0x30 / SI Eq. 149 alpha",
    );
    assert_close(
        parameters.range_separation,
        0.2,
        0.0,
        "x64 add_exchange slot 0x38 / SI Eq. 149 omega",
    );
    assert_close(
        parameters.screening_k1,
        0.018511538388678535,
        1.0e-18,
        "x64 new_exchange_fock slot 0x320 / SI Eq. 149 k_MFX,1",
    );
    assert_close(
        parameters.screening_k2,
        1.0,
        0.0,
        "x64 new_exchange_fock slot 0x328 / SI Eq. 149 k_MFX,2",
    );

    let distance = 1.7804493814764855;
    let reference_distance = 1.65;
    let expected_screening = libm::exp(-(0.018511538388678535 + reference_distance) * distance);
    let expected_range = 0.15 + 0.85 * libm::erf(0.2 * distance);
    let averaged_hubbard = mfx_average(
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
    );
    let expected = expected_range / (distance + averaged_hubbard * expected_screening);
    let actual = mfx_screened_gamma(
        distance,
        reference_distance,
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();

    assert_close(
        actual,
        expected,
        1.0e-15,
        "default g-xTB MFX SI Eq. 149 kernel",
    );
}

#[test]
fn gxtb_mfx_ao_gamma_from_tables_expands_shell_pairs_to_ao_pairs() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = array![[0.0, 1.65, 1.65], [1.65, 0.0, 1.8], [1.65, 1.8, 0.0]];
    let parameters = GxtbMfxKernelParameters::with_gxtb_2025_range_defaults(0.44, 0.07);

    let gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let oxygen_p_hydrogen_distance = (1.4_f64 * 1.4 + 1.1_f64 * 1.1).sqrt();
    let oxygen_p_hydrogen = mfx_screened_gamma(
        oxygen_p_hydrogen_distance,
        1.65,
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();
    assert_close(
        gamma[[1, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_x)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[2, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_y)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[3, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_z)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[4, 1]],
        oxygen_p_hydrogen,
        1.0e-15,
        "symmetric H(1s)-O(p_x) AO-expanded gamma",
    );

    let oxygen_sp_onsite = mfx_screened_gamma(
        0.0,
        0.0,
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();
    assert_close(
        gamma[[0, 1]],
        oxygen_sp_onsite,
        1.0e-15,
        "onsite O(s)-O(p) AO-expanded gamma",
    );
}

#[test]
fn mfx_compact_eq_153_matches_direct_eq_152_contraction() {
    let overlap = array![[1.0, 0.18, -0.07], [0.18, 1.0, 0.24], [-0.07, 0.24, 1.0]];
    let density = array![[0.82, -0.11, 0.07], [-0.11, 0.53, 0.19], [0.07, 0.19, 0.31]];
    let gamma = array![[0.74, 0.29, 0.21], [0.29, 0.62, 0.34], [0.21, 0.34, 0.58]];

    let direct = direct_mfx_fock_eq_152(overlap.view(), density.view(), gamma.view());
    let compact = mfx_fock_matrix_compact(overlap.view(), density.view(), gamma.view()).unwrap();

    for ((mu, nu), &actual) in compact.indexed_iter() {
        assert_close(
            actual,
            direct[[mu, nu]],
            1.0e-13,
            &format!("SI Eq. 153 compact MFX F({mu},{nu})"),
        );
    }
}

#[test]
fn mfx_dense_fock_can_be_constructed_from_gxtb_tables_and_prescf_state() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = array![[0.0, 1.65, 1.65], [1.65, 0.0, 1.8], [1.65, 1.8, 0.0]];
    let parameters = GxtbMfxKernelParameters {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_k1: 0.44,
        screening_k2: 0.07,
    };

    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct = GxtbMfxDenseFock::from_gxtb_tables(
        &structure,
        &basis,
        reference_distances.view(),
        parameters,
    )
    .unwrap();
    assert_close(
        direct.gamma()[[1, 4]],
        expected_gamma[[1, 4]],
        1.0e-15,
        "direct dense MFX gamma from table constructor",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0, 0.0, 0.0],
        qvszp: &[0.0, 0.0, 0.0],
        internal: &[0.0, 0.0, 0.0],
        d4s_rev: &[0.0, 0.0, 0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
    let from_model = model
        .mfx_dense_fock_from_pre_scf_state(
            &structure,
            &basis,
            &state,
            reference_distances.view(),
            parameters,
        )
        .unwrap();

    assert_close(
        from_model.gamma()[[4, 1]],
        expected_gamma[[4, 1]],
        1.0e-15,
        "model dense MFX gamma from pre-SCF state",
    );
}

#[test]
fn mfx_dense_fock_default_constructor_uses_recovered_gxtb_r0_and_kernel() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();
    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    assert_close(
        direct.gamma()[[1, 4]],
        expected_gamma[[1, 4]],
        1.0e-15,
        "direct dense MFX gamma with recovered g-xTB defaults",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0, 0.0, 0.0],
        qvszp: &[0.0, 0.0, 0.0],
        internal: &[0.0, 0.0, 0.0],
        d4s_rev: &[0.0, 0.0, 0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
    let from_model = model
        .mfx_dense_fock_from_pre_scf_state_with_gxtb_defaults(&structure, &basis, &state)
        .unwrap();

    assert_close(
        from_model.gamma()[[4, 1]],
        expected_gamma[[4, 1]],
        1.0e-15,
        "model dense MFX gamma with recovered g-xTB defaults",
    );
}
