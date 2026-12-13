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
        // Recycled buffers contain nonzero values even at exact source zeros.
        let blocks = GxtbExactAoBlocks::from_joint_support(p.view(), s.view()).unwrap();
        kernel.matrix_pool.clear();
        for _ in 0..6 {
            kernel.matrix_pool.recycle(Array2::from_elem((n, n), -1.0));
        }
        let (cache, scalar, products) = kernel.production_cache_with_gradient_products(
            &mol, &basis, s.view(), p.view(), spin, &blocks,
        ).unwrap();
        assert_eq!(cache, actual);
        assert_eq!(scalar, response);
        let products = products.unwrap();
        let ps = blocks.product(p.view(), s.view()).unwrap();
        assert_eq!(products.density_overlap, ps);
        assert_eq!(
            products.half_overlap_density_overlap,
            blocks.symmetric_product(ps.t(), s.view()).unwrap() * 0.5,
        );
        // The gradient needs C1 + S*X before the Fock column correction.
        let sources = kernel.prepare_cache_sources_retaining(
            &mol, &basis, s.view(), p.view(), spin, &blocks, None, true,
        ).unwrap();
        let sx = blocks.product(s.view(), sources.invariant.as_ref().unwrap().view()).unwrap();
        assert_eq!(products.first_product, sources.accumulator + sx);
    }
}

