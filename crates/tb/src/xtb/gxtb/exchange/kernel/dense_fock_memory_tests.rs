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
fn live_charge_refresh_matches_fresh_fields_and_preserves_derivatives() {
    let (mol, basis, mut kernel) = fixture();
    let derivatives = kernel.live_cache_fields.as_ref().unwrap().lambda_charge_derivative.as_ptr();
    for scale in [-0.87, 0.31, -0.87] {
        let charges = Array1::from_shape_fn(basis.nsh, |i| scale * (i as f64 + 0.23));
        kernel.install_live_shell_charge_source(&mol, &basis, charges.view()).unwrap();
        let expected = gxtb_onsite_exchange_cache_from_shell_charges(&mol, &basis, charges.view()).unwrap();
        let fields = kernel.live_cache_fields.as_ref().unwrap();
        assert_eq!(fields, &expected);
        assert_eq!(fields.lambda_charge_derivative.as_ptr(), derivatives);
        assert_eq!(kernel.onecenter_shell_tensor(), expected.charge_scaled_lambda);
    }
    let fields = kernel.live_cache_fields.clone();
    let invalid = Array1::from_elem(basis.nsh, f64::MAX);
    assert!(kernel.install_live_shell_charge_source(&mol, &basis, invalid.view()).is_err());
    assert_eq!(kernel.live_cache_fields, fields);
    assert_eq!(kernel.onecenter_shell_tensor(), fields.unwrap().charge_scaled_lambda);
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
        let expected_response = gxtb_kfock_shell_charge_response_with_blocks(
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
#[cfg(feature = "gxtb-audit")]
fn canonical_bulk_cache() {
    use mctc::io::Lattice;
    use nalgebra::Matrix3;

    let (molecule, _, _) = fixture();
    let structure = molecule.with_lattice(
        Lattice::new(Matrix3::new(26.0, 3.0, 1.0, 0.0, 27.0, 2.0, 0.0, 0.0, 28.0)),
        PeriodicBoundary::Bulk,
    );
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let q = Array1::from_shape_fn(basis.nsh, |i| (i as f64 - 2.0) / 32.0);
    let mut kernel = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
        &structure, &basis, q.view(),
    ).unwrap();
    kernel.local_correction_scales.as_mut().unwrap()
        .atom_bond_order_damping_matrix.fill(0.0);
    assert!(!kernel.periodic_translation_blocks_active);
    assert_ne!(kernel.parameter_table.as_ref().unwrap().density[[0, basis.nsh - 1]], 0.0);
    assert!(kernel.local_correction_scales.as_ref().unwrap()
        .atom_bond_order_damping_matrix.iter().all(|x| *x == 0.0));

    let n = basis.nao;
    let overlap = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j { 1.0 } else { 0.03 / (1 + i.abs_diff(j)) as f64 }
    });
    for nspin in [1, 2] {
        for symmetric in [true, false] {
            let mut density = Array2::from_shape_fn((n, n), |(i, j)| {
                if i == j { 0.3 + i as f64 / 64.0 }
                else { 0.02 / (1 + i.abs_diff(j)) as f64 }
            });
            if !symmetric { density[[0, 1]] += 0.001; }
            let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();
            reset_gxtb_kfock_symmetric_product_call_count();
            let (actual, response) = kernel
                .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                    &structure, &basis, overlap.view(), density.view(), nspin, Some(&blocks),
                ).unwrap();
            let product_count = gxtb_kfock_symmetric_product_call_count();
            let expected = kernel.fock_matrix_for_density_with_nspin(
                &structure, &basis, overlap.view(), density.view(), nspin,
            ).unwrap();
            let expected_response = gxtb_kfock_shell_charge_response_with_blocks(
                &basis, density.view(), overlap.view(), kernel.live_cache_fields.as_ref().unwrap(),
                gxtb_get_kfock_spin_scale(nspin).unwrap(), Some(&blocks),
            ).unwrap();
            for (actual, expected) in actual.iter().zip(expected.iter()) {
                assert!((actual - expected).abs() < 2e-13, "cache {actual} != {expected}");
            }
            for (actual, expected) in response.iter().zip(expected_response.iter()) {
                assert!((actual - expected).abs() < 2e-13, "response {actual} != {expected}");
            }
            assert_eq!(product_count, usize::from(symmetric));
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
