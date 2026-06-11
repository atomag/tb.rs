use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array1};
use tblite::basis::r#type::Cgto;
use tblite::basis::BasisSet;
use tblite::coulomb::shell::shell_coulomb_cache;
use tblite::xtb::gxtb_shell_tb::{
    gxtb_tb1_discontinuity_derivative, gxtb_tb1_discontinuity_switch,
    gxtb_tb1_onsite_chemical_potential, gxtb_tb1_reference_shell_charge,
    gxtb_tb2_base_shell_hardness, gxtb_tb2_shell_hardness, GxtbFirstOrderShellTb,
    GxtbSecondOrderShellTb, GXTB_TB1_CHARGE_OFFSET, GXTB_TB1_CN_SQRT_EPS, GXTB_TB1_CN_SQRT_SHIFT,
    GXTB_TB1_DAMPING_STRENGTH, GXTB_TB1_ERF_SCALE, GXTB_TB2_AVERAGE_MODE, GXTB_TB2_CN_SQRT_EPS,
    GXTB_TB2_CN_SQRT_SHIFT, GXTB_TB2_GEXP, GXTB_TB2_SCREENING_KX,
};
use tblite::xtb::gxtb_xtb_param_data;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn harmonic_mean(lhs: Real, rhs: Real) -> Real {
    2.0 / (1.0 / lhs + 1.0 / rhs)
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
fn gxtb_tb2_shell_hardness_uses_decompiled_tables_and_si_eq_102() {
    assert_close(GXTB_TB2_GEXP, 1.0, 0.0, "g-xTB TB2 gexp");
    assert_eq!(GXTB_TB2_AVERAGE_MODE, "harmonic");
    assert_close(
        GXTB_TB2_SCREENING_KX,
        0.294621155,
        0.0,
        "g-xTB TB2 Eq. 101 screening literal",
    );
    assert_close(
        GXTB_TB2_CN_SQRT_EPS,
        1.0e-12,
        0.0,
        "g-xTB TB2 CN sqrt epsilon",
    );
    assert_close(
        GXTB_TB2_CN_SQRT_SHIFT,
        1.0e-6,
        0.0,
        "g-xTB TB2 CN sqrt shift",
    );

    let oxygen_s = gxtb_tb2_base_shell_hardness(8, 0).unwrap();
    let expected_oxygen_s =
        gxtb_xtb_param_data::HUBBARD_PARAMETER[7] * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[7][0];
    assert_close(
        oxygen_s,
        expected_oxygen_s,
        1.0e-15,
        "oxygen s base TB2 shell hardness",
    );

    let scaled = gxtb_tb2_shell_hardness(8, 1, 1.75).unwrap();
    let cn_factor = (1.75 + GXTB_TB2_CN_SQRT_EPS).sqrt() - GXTB_TB2_CN_SQRT_SHIFT;
    let expected_scaled = gxtb_xtb_param_data::HUBBARD_PARAMETER[7]
        * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[7][1]
        * (1.0 + gxtb_xtb_param_data::TB2_HUBBARD_CN[7] * cn_factor);
    assert_close(
        scaled,
        expected_scaled,
        1.0e-15,
        "oxygen p CN-scaled TB2 shell hardness",
    );

    assert_eq!(gxtb_tb2_base_shell_hardness(8, 2), None);
    assert_eq!(gxtb_tb2_shell_hardness(0, 0, 0.0), None);
}

#[test]
fn gxtb_tb1_onsite_model_uses_paper_eqs_83_89_and_binary_sqrt_cn_scaling() {
    assert_close(GXTB_TB1_ERF_SCALE, 1.0, 0.0, "g-xTB TB1 erf scale literal");
    assert_close(
        GXTB_TB1_DAMPING_STRENGTH,
        0.025,
        0.0,
        "g-xTB TB1 damping literal",
    );
    assert_close(
        GXTB_TB1_CHARGE_OFFSET,
        0.666666666,
        0.0,
        "g-xTB TB1 charge-offset literal",
    );

    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];
    let atomic_charges = array![0.2, -0.12, -0.08];
    let shell_charges = array![0.08, 0.12, -0.12, -0.08];

    let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB TB1 shell model");

    let oxygen_p_mu = gxtb_tb1_onsite_chemical_potential(8, 1, coordination_numbers[0]).unwrap();
    let cn_factor =
        (coordination_numbers[0] + GXTB_TB1_CN_SQRT_EPS).sqrt() - GXTB_TB1_CN_SQRT_SHIFT;
    let expected_oxygen_p_mu = gxtb_xtb_param_data::TB1_SHELL_IPEA[7][1]
        * (1.0 + gxtb_xtb_param_data::TB1_IPEA_CN[7] * cn_factor);
    assert_close(
        oxygen_p_mu,
        expected_oxygen_p_mu,
        1.0e-15,
        "oxygen p first-order onsite chemical potential",
    );

    let oxygen_p_reference = gxtb_tb1_reference_shell_charge(8, 1).unwrap();
    let expected_oxygen_p_reference =
        gxtb_xtb_param_data::H0_REFERENCE_OCC[7][1] - gxtb_xtb_param_data::TB1_ZEFFSH[7][1];
    assert_close(
        oxygen_p_reference,
        expected_oxygen_p_reference,
        1.0e-15,
        "oxygen p first-order reference shell charge",
    );
    assert_close(
        tb1.onsite_chemical_potential()[1],
        oxygen_p_mu,
        1.0e-15,
        "oxygen p model chemical potential",
    );
    assert_close(
        tb1.reference_shell_charge()[1],
        oxygen_p_reference,
        1.0e-15,
        "oxygen p model reference shell charge",
    );

    let expected_energy = (0..basis.nsh)
        .map(|ish| {
            let iat = basis.sh2at[ish];
            tb1.onsite_chemical_potential()[ish]
                * gxtb_tb1_discontinuity_switch(atomic_charges[iat])
                * shell_charges[ish]
        })
        .sum::<Real>();
    let actual_energy = tb1
        .onsite_energy(&basis, atomic_charges.view(), shell_charges.view())
        .expect("evaluate TB1 onsite energy");
    assert_close(actual_energy, expected_energy, 1.0e-14, "TB1 onsite energy");

    let mut vat = Array1::zeros(structure.natoms);
    let mut vsh = Array1::zeros(basis.nsh);
    tb1.accumulate_onsite_potential_into(
        &basis,
        atomic_charges.view(),
        shell_charges.view(),
        vat.view_mut(),
        vsh.view_mut(),
    )
    .expect("accumulate TB1 onsite potential");

    let expected_oxygen_atom_derivative = [0, 1]
        .iter()
        .map(|&ish| {
            tb1.onsite_chemical_potential()[ish]
                * shell_charges[ish]
                * gxtb_tb1_discontinuity_derivative(atomic_charges[0])
        })
        .sum::<Real>();
    assert_close(
        vat[0],
        expected_oxygen_atom_derivative,
        1.0e-14,
        "oxygen TB1 onsite atom-potential contribution",
    );
    assert_close(
        vsh[1],
        oxygen_p_mu * gxtb_tb1_discontinuity_switch(atomic_charges[0]),
        1.0e-14,
        "oxygen p TB1 onsite shell-potential contribution",
    );

    let kernel = array![
        [0.0, 0.1, 0.2, 0.3],
        [0.1, 0.0, 0.4, 0.5],
        [0.2, 0.4, 0.0, 0.6],
        [0.3, 0.5, 0.6, 0.0],
    ];
    let offsite_potential = tb1
        .offsite_potential_from_kernel(&basis, &kernel)
        .expect("evaluate TB1 offsite fixed-source potential");
    let expected_o_p_offsite = kernel[[2, 1]] * tb1.reference_shell_charge()[2]
        + kernel[[3, 1]] * tb1.reference_shell_charge()[3];
    assert_close(
        offsite_potential[1],
        expected_o_p_offsite,
        1.0e-14,
        "oxygen p TB1 offsite fixed-source potential",
    );
    assert_close(
        tb1.offsite_energy_from_potential(shell_charges.view(), offsite_potential.view())
            .unwrap(),
        shell_charges.dot(&offsite_potential),
        1.0e-14,
        "TB1 offsite energy",
    );
}

#[test]
fn gxtb_tb2_model_builds_cn_scaled_effective_coulomb_matrix() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];

    let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB TB2 shell Coulomb model");

    assert_eq!(tb2.atom_types(), &[0, 1, 2]);
    assert_eq!(
        tb2.shell_hardness().dim(),
        (gxtb_xtb_param_data::MAX_SHELL, 3)
    );
    assert_close(
        tb2.effective_coulomb().charge.gexp,
        1.0,
        0.0,
        "g-xTB TB2 effective Coulomb gexp",
    );
    assert_eq!(
        tb2.effective_coulomb().charge.hubbard_screening,
        Some(GXTB_TB2_SCREENING_KX)
    );

    let oxygen_p = gxtb_tb2_shell_hardness(8, 1, coordination_numbers[0]).unwrap();
    let hydrogen_1s = gxtb_tb2_shell_hardness(1, 0, coordination_numbers[1]).unwrap();
    let hydrogen_2s = gxtb_tb2_shell_hardness(1, 0, coordination_numbers[2]).unwrap();
    assert_close(
        tb2.shell_hardness()[[1, 0]],
        oxygen_p,
        1.0e-15,
        "oxygen p hardness in model",
    );
    assert_close(
        tb2.shell_hardness()[[0, 1]],
        hydrogen_1s,
        1.0e-15,
        "first hydrogen s hardness in model",
    );
    assert_close(
        tb2.shell_hardness()[[0, 2]],
        hydrogen_2s,
        1.0e-15,
        "second hydrogen s hardness in model",
    );
    assert!(
        (hydrogen_1s - hydrogen_2s).abs() > 1.0e-12,
        "atom-local CN scaling must keep same-element atoms distinct"
    );

    let hubbard = tb2
        .effective_coulomb()
        .charge
        .hubbard
        .as_ref()
        .expect("g-xTB TB2 Hubbard tensor");
    let expected_pair_hubbard = harmonic_mean(oxygen_p, hydrogen_1s);
    assert_close(
        hubbard[[0, 1, 1, 0]],
        expected_pair_hubbard,
        1.0e-15,
        "O(p)-H(s) harmonic pair Hubbard",
    );

    let mut cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis)
        .expect("build shell Coulomb cache");
    let r_oh = (structure.positions[1] - structure.positions[0]).norm();
    let expected_oh_kernel =
        1.0 / (r_oh + (-GXTB_TB2_SCREENING_KX * r_oh).exp() / expected_pair_hubbard);
    assert_close(
        cache.amat()[[2, 1]],
        expected_oh_kernel,
        1.0e-14,
        "O(p)-H1(s) TB2 shell Coulomb kernel",
    );

    let qsh = array![0.1, -0.2, 0.04, 0.06];
    let expected_potential: Array1<Real> = cache.amat().dot(&qsh);
    let mut potential = Array1::zeros(cache.dimension());
    cache
        .accumulate_potential_into(&qsh, potential.view_mut())
        .expect("accumulate TB2 potential");
    for ish in 0..cache.dimension() {
        assert_close(
            potential[ish],
            expected_potential[ish],
            1.0e-14,
            "TB2 potential",
        );
    }

    let expected_energy = 0.5 * qsh.dot(&expected_potential);
    let actual_energy = cache.energy(&qsh).expect("evaluate TB2 energy");
    assert_close(actual_energy, expected_energy, 1.0e-14, "TB2 energy");
}
