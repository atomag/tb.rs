use integral::{Basis, CartesianMomentLayout, Shell};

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
