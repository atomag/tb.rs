use integral::{Basis, CoulombS8ExceptionPolicy, EriBuilder, EriKernel, IntegralError, Shell};

fn basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.2], vec![1.0]).unwrap(),
        Shell::new(1, [0.7, -0.2, 0.3], vec![0.8], vec![1.0]).unwrap(),
    ])
}

#[test]
fn bounds_exact() {
    let basis = basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let mut changed = bounds.clone();
    changed[0] = f64::from_bits(changed[0].to_bits() + 1);
    assert!(matches!(
        builder.build_coulomb_s8_cache(&changed, plan, &[0, builder.bra_pairs().len()]),
        Err(IntegralError::CoulombS8IdentityMismatch {
            what: "Schwarz bounds"
        })
    ));
}

#[test]
fn kernel_rejected() {
    let basis = basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let erf = EriBuilder::new(&basis).kernel(EriKernel::Erf { omega: 0.3 });
    assert!(matches!(
        erf.build_coulomb_s8_cache(&bounds, plan, &[0, builder.bra_pairs().len()]),
        Err(IntegralError::CoulombS8IdentityMismatch { what: "ERI kernel" })
    ));
}

#[test]
fn storage_admission() {
    let basis = basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();
    let plan = builder
        .coulomb_s8_cache_plan(
            &bounds,
            0.0,
            usize::MAX,
            CoulombS8ExceptionPolicy::none(),
            None,
        )
        .unwrap();
    let bytes = plan.hot_bytes();
    let capped = builder
        .coulomb_s8_cache_plan(&bounds, 0.0, bytes, CoulombS8ExceptionPolicy::none(), None)
        .unwrap();
    assert!(capped.is_full_store());
    let cache = builder
        .build_coulomb_s8_cache(&bounds, capped, &[0, builder.bra_pairs().len()])
        .unwrap();
    assert_eq!(cache.capacity_payload_bytes(), bytes);
    assert_eq!(cache.logical_bytes(), bytes);
}
