use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array1};
use tblite::basis::r#type::Cgto;
use tblite::basis::BasisSet;
use tblite::coulomb::shell::shell_coulomb_cache;
use tblite::xtb::gxtb_shell_tb::{
    gxtb_tb2_base_shell_hardness, gxtb_tb2_shell_hardness, GxtbSecondOrderShellTb,
    GXTB_TB2_AVERAGE_MODE, GXTB_TB2_GEXP,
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
    let expected_scaled = gxtb_xtb_param_data::HUBBARD_PARAMETER[7]
        * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[7][1]
        * (1.0 + gxtb_xtb_param_data::TB2_HUBBARD_CN[7] * 1.75);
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
    let expected_oh_kernel = 1.0 / (r_oh + 1.0 / expected_pair_hubbard);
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
