use integral::{Basis, CartesianMomentLayout, Factor, Operator, Shell, Term};

#[test]
fn cartesian_moments_use_total_degree_component_order() {
    let layout = CartesianMomentLayout::new(2);

    assert_eq!(
        layout.indices(),
        &[
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 2, 0],
            [0, 1, 1],
            [0, 0, 2],
        ]
    );
}

#[test]
fn order_zero_coulomb_tensor_contains_the_monopole_kernel() {
    let layout = CartesianMomentLayout::new(0);
    let tensor = layout.coulomb_tensor([4.0, 0.0, 0.0]);

    assert_eq!(layout.indices(), &[[0, 0, 0]]);
    assert!((tensor.contract(&[2.0], &[3.0]) - 1.5).abs() < 1e-14);
}

#[test]
fn coulomb_tensor_reproduces_point_charge_and_dipole_terms() {
    let layout = CartesianMomentLayout::new(1);
    let tensor = layout.coulomb_tensor([4.0, 0.0, 0.0]);

    let mut left = vec![0.0; layout.len()];
    let mut right = vec![0.0; layout.len()];
    left[0] = 2.0;
    right[0] = 3.0;
    assert!((tensor.contract(&left, &right) - 1.5).abs() < 1e-14);

    left[1] = 0.5;
    let expected_left_dipole = 1.5 + 0.5 * 3.0 / 4.0_f64.powi(2);
    assert!((tensor.contract(&left, &right) - expected_left_dipole).abs() < 1e-14);

    left[1] = 0.0;
    right[1] = 0.5;
    let expected_right_dipole = 1.5 - 2.0 * 0.5 / 4.0_f64.powi(2);
    assert!((tensor.contract(&left, &right) - expected_right_dipole).abs() < 1e-14);
}

#[test]
fn coulomb_tensor_is_symmetric_under_distribution_exchange() {
    let layout = CartesianMomentLayout::new(2);
    let left = [1.2, 0.3, -0.2, 0.1, 0.7, -0.4, 0.2, 0.5, -0.1, 0.6];
    let right = [0.8, -0.1, 0.4, 0.2, 0.3, 0.1, -0.3, 0.2, 0.4, 0.9];

    let forward = layout
        .coulomb_tensor([4.0, -3.0, 2.0])
        .contract(&left, &right);
    let reverse = layout
        .coulomb_tensor([-4.0, 3.0, -2.0])
        .contract(&right, &left);

    assert!((forward - reverse).abs() < 1e-13);
}

#[test]
fn coulomb_tensor_reproduces_quadrupole_terms() {
    let layout = CartesianMomentLayout::new(2);
    let tensor = layout.coulomb_tensor([5.0, 0.0, 0.0]);
    let mut left = vec![0.0; layout.len()];
    let mut right = vec![0.0; layout.len()];
    left[4] = 2.0;
    right[0] = 3.0;
    assert!((tensor.contract(&left, &right) - 6.0 / 5.0_f64.powi(3)).abs() < 1e-14);

    left.fill(0.0);
    left[7] = 2.0;
    assert!((tensor.contract(&left, &right) + 3.0 / 5.0_f64.powi(3)).abs() < 1e-14);

    left.fill(0.0);
    right.fill(0.0);
    left[1] = 2.0;
    right[1] = 3.0;
    assert!((tensor.contract(&left, &right) + 12.0 / 5.0_f64.powi(3)).abs() < 1e-14);
}

#[test]
fn normalized_s_gaussian_function_moments_are_analytic() {
    let exponent = 0.8_f64;
    let center = [0.3, -0.2, 0.4];
    let basis = Basis::new(vec![
        Shell::new(0, center, vec![exponent], vec![1.0]).unwrap()
    ]);
    let layout = CartesianMomentLayout::new(2);

    let moments = basis.shell_multipole_moments(&layout, 0, center);
    let normalization = (2.0 * exponent / std::f64::consts::PI).powf(0.75);
    let charge = normalization * (std::f64::consts::PI / exponent).powf(1.5);

    assert!((moments[0] - charge).abs() < 1e-13);
    assert!(moments[1..4].iter().all(|value| value.abs() < 1e-14));
    for index in [4, 7, 9] {
        assert!((moments[index] - charge / (2.0 * exponent)).abs() < 1e-13);
    }
    for index in [5, 6, 8] {
        assert!(moments[index].abs() < 1e-14);
    }
}

#[test]
fn shell_pair_moments_match_the_operator_dsl() {
    let first = Shell::new(0, [-0.4, 0.1, 0.2], vec![0.7, 1.3], vec![0.6, 0.4]).unwrap();
    let second =
        Shell::new_spherical(2, [0.5, -0.3, 0.1], vec![0.5, 1.1], vec![0.7, -0.2]).unwrap();
    let basis = Basis::new(vec![first, second]);
    let layout = CartesianMomentLayout::new(2);
    let origin = [0.2, -0.1, 0.4];
    let moments = basis.shell_pair_multipole_moments(&layout, 0, 1, origin);
    let nao = basis.nao();

    for (moment, &powers) in layout.indices().iter().enumerate() {
        let mut factors = Vec::new();
        for (axis, &power) in powers.iter().enumerate() {
            factors.extend(std::iter::repeat_n(Factor::R(axis), power));
        }
        let matrix = basis
            .int1e(&Operator::new(vec![Term::new(1.0, factors)], origin))
            .unwrap();
        for output in 0..basis.shells()[1].n_func() {
            let expected = matrix.real()[output + 1];
            let actual = moments[output * layout.len() + moment];
            assert!(
                (actual - expected).abs() < 2e-13,
                "moment={powers:?} output={output} actual={actual:.16e} expected={expected:.16e} nao={nao}"
            );
        }
    }
}

#[test]
fn raw_moments_translate_between_origins() {
    let center = [0.3, -0.2, 0.4];
    let new_origin = [-0.7, 0.5, 0.1];
    let basis = Basis::new(vec![Shell::new(0, center, vec![0.8], vec![1.0]).unwrap()]);
    let layout = CartesianMomentLayout::new(2);
    let centered = basis.shell_multipole_moments(&layout, 0, center);
    let direct = basis.shell_multipole_moments(&layout, 0, new_origin);
    let shift = [
        center[0] - new_origin[0],
        center[1] - new_origin[1],
        center[2] - new_origin[2],
    ];

    let translated = layout.translate(&centered, shift);

    for (index, (&actual, &expected)) in translated.iter().zip(&direct).enumerate() {
        assert!(
            (actual - expected).abs() < 2e-13,
            "index={index} actual={actual:.16e} expected={expected:.16e}"
        );
    }
}

fn three_center_multipole_relative_error(separation: f64, order: usize) -> f64 {
    let main = Basis::new(vec![
        Shell::new(1, [0.3, -0.1, 0.2], vec![0.8, 1.5], vec![0.7, 0.2]).unwrap(),
        Shell::new(0, [-0.2, 0.2, -0.1], vec![0.6], vec![1.0]).unwrap(),
    ]);
    let auxiliary_center = [separation, 0.1, -0.2];
    let auxiliary = Basis::new(vec![Shell::new(
        1,
        auxiliary_center,
        vec![0.5, 1.2],
        vec![0.8, -0.1],
    )
    .unwrap()]);
    let layout = CartesianMomentLayout::new(order);
    let main_origin = [0.0, 0.0, 0.0];
    let pair_moments = main.shell_pair_multipole_moments(&layout, 0, 1, main_origin);
    let auxiliary_moments = auxiliary.shell_multipole_moments(&layout, 0, auxiliary_center);
    let tensor = layout.coulomb_tensor([
        auxiliary_center[0] - main_origin[0],
        auxiliary_center[1] - main_origin[1],
        auxiliary_center[2] - main_origin[2],
    ]);
    let exact = main.eri_3c_block(&auxiliary, 0, 1, 0);
    let mut maximum_error = 0.0_f64;
    let mut maximum_exact = 0.0_f64;
    for pair in 0..3 {
        let pair_row = &pair_moments[pair * layout.len()..(pair + 1) * layout.len()];
        for function in 0..3 {
            let function_row =
                &auxiliary_moments[function * layout.len()..(function + 1) * layout.len()];
            let approximate = tensor.contract(pair_row, function_row);
            let reference = exact[pair * 3 + function];
            maximum_error = maximum_error.max((approximate - reference).abs());
            maximum_exact = maximum_exact.max(reference.abs());
        }
    }
    maximum_error / maximum_exact
}

#[test]
fn three_center_multipole_error_decreases_with_separation() {
    let near = three_center_multipole_relative_error(8.0, 3);
    let middle = three_center_multipole_relative_error(12.0, 3);
    let far = three_center_multipole_relative_error(20.0, 3);

    assert!(middle < near, "near={near:.3e} middle={middle:.3e}");
    assert!(far < middle, "middle={middle:.3e} far={far:.3e}");
    assert!(
        far < 5.0e-7,
        "near={near:.3e} middle={middle:.3e} far={far:.3e}"
    );
}
