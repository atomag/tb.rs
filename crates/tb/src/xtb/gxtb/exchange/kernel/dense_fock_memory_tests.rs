use super::*;
use mctc::io::Element;
use nalgebra::Point3;

fn fixture() -> (Structure, BasisSet, GxtbKfockDenseFock) {
    let mol = Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(0.1, -0.2, 0.3),
            Point3::new(2.2, 0.4, -0.8),
            Point3::new(-1.4, 0.6, 0.7),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&mol).unwrap();
    let q = Array1::from_shape_fn(basis.nsh, |i| (i as f64 - 2.0) / 32.0);
    let kernel =
        GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&mol, &basis, q.view()).unwrap();
    (mol, basis, kernel)
}

#[test]
fn recycled_invariant_sources_match_captured_hadamard_helpers() {
    let (_mol, basis, kernel) = fixture();
    let n = basis.nao;
    let table = kernel.parameter_table.as_ref().unwrap();
    let cache = kernel.live_cache_fields.as_ref().unwrap();
    let scales = kernel.live_rotational_shell_scales.as_ref().unwrap();
    for disconnected in [false, true] {
        let source = Array2::from_shape_fn((n, n), |(i, j)| {
            if (disconnected && i / 4 != j / 4) || (i + j) % 3 == 0 {
                0.0
            } else {
                (i as f64 - 0.4 * j as f64) / 16.0
            }
        });
        let blocks = GxtbExactAoBlocks::from_joint_support(source.view(), source.view()).unwrap();
        let expected = gxtb_kfock_invariant_product_source_from_prepared_fields(
            &basis,
            source.view(),
            table,
            cache,
            scales.view(),
        )
        .unwrap();
        let mut target = blocks.product(source.view(), source.view()).unwrap();
        let pointer = target.as_ptr();
        gxtb_kfock_write_invariant_source_in_blocks(
            &mut target,
            &basis,
            table,
            cache,
            scales.view(),
            &blocks,
            |i, j, _| source[[i, j]],
        )
        .unwrap();
        assert_eq!(target.as_ptr(), pointer);
        assert_eq!(target, expected);
        let mut in_place = source.clone();
        let pointer = in_place.as_ptr();
        gxtb_kfock_write_invariant_source_in_blocks(
            &mut in_place,
            &basis,
            table,
            cache,
            scales.view(),
            &blocks,
            |_, _, v| v,
        )
        .unwrap();
        assert_eq!(in_place.as_ptr(), pointer);
        assert_eq!(in_place, expected);
    }
}

#[test]
fn recycled_finite_cache_matches_full_replay_for_both_spin_counts() {
    let (mol, basis, kernel) = fixture();
    let n = basis.nao;
    let mut p = Array2::eye(n);
    let mut s = Array2::eye(n);
    for i in 1..n {
        p[[i, i - 1]] = 0.015625;
        p[[i - 1, i]] = 0.015625;
        s[[i, i - 1]] = 0.03125;
        s[[i - 1, i]] = 0.03125;
    }
    // The full replay uses symmetric-density products. The original compact
    // route already differed for nonsymmetric diagnostic input; that control
    // is recorded in var/memory-next3/kfock-asymmetric-original-control.json.
    // Arbitrary nonsymmetric Hadamard sources are covered separately above.
    for spin in [1, 2] {
        let (actual, response) = kernel
            .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                &mol,
                &basis,
                s.view(),
                p.view(),
                spin,
                None,
            )
            .unwrap();
        let expected = kernel
            .fock_matrix_for_density_with_nspin(&mol, &basis, s.view(), p.view(), spin)
            .unwrap();
        let expected_response = gxtb_get_kfock_scalar_response_replay_with_blocks(
            &basis,
            p.view(),
            s.view(),
            kernel.live_cache_fields.as_ref().unwrap(),
            gxtb_get_kfock_spin_scale(spin).unwrap(),
            None,
        )
        .unwrap();
        for (a, b) in actual.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 2e-13, "cache {a} != {b}, spin={spin}");
        }
        for (a, b) in response.iter().zip(expected_response.iter()) {
            assert!((a - b).abs() < 2e-13);
        }
    }
}

#[test]
fn recycled_invariant_rejects_invalid_destination_and_nonfinite_source() {
    let (_mol, basis, kernel) = fixture();
    let n = basis.nao;
    let source = Array2::eye(n);
    let blocks = GxtbExactAoBlocks::from_joint_support(source.view(), source.view()).unwrap();
    let table = kernel.parameter_table.as_ref().unwrap();
    let cache = kernel.live_cache_fields.as_ref().unwrap();
    let scales = kernel.live_rotational_shell_scales.as_ref().unwrap();
    let mut bad_shape = Array2::zeros((n, n - 1));
    assert!(gxtb_kfock_write_invariant_source_in_blocks(
        &mut bad_shape,
        &basis,
        table,
        cache,
        scales.view(),
        &blocks,
        |_, _, _| 1.0
    )
    .is_err());
    let mut target = source.clone();
    assert!(gxtb_kfock_write_invariant_source_in_blocks(
        &mut target,
        &basis,
        table,
        cache,
        scales.view(),
        &blocks,
        |_, _, _| f64::NAN
    )
    .is_err());
}
