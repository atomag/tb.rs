use tb::xtb::revgxtb::metal::FermiResponse;

#[test]
fn exactly_degenerate_bands_have_finite_response() {
    let m = FermiResponse::new(&[vec![0.0, 0.0]], &[1.0], 2.0, 0.01, 2).unwrap();
    assert!((m.electron_count() - 2.0).abs() < 1e-13);
    let h = [0.1, 0.2, 0.2, -0.1];
    let mut dr = [0.0; 4];
    let mut di = [0.0; 4];
    let result = m.apply(&h, &[0.0; 4], &mut dr, &mut di).unwrap();
    assert!((dr[0] + 5.0).abs() < 1e-12);
    assert!((dr[1] + 10.0).abs() < 1e-12);
    assert!((dr[3] - 5.0).abs() < 1e-12);
    assert!(result.electron_number_response.abs() < 1e-12);
    assert!(result.quadratic_free_energy_hartree < 0.0);
}

#[test]
fn near_degeneracy_is_continuous_and_has_no_gap_floor() {
    for gap in [0.0, 1e-14, 1e-10, 1e-7] {
        let m = FermiResponse::new(&[vec![-gap / 2.0, gap / 2.0]], &[1.0], 2.0, 0.01, 2).unwrap();
        let mut dr = [0.0; 4];
        let mut di = [0.0; 4];
        m.apply(&[0.0, 1.0, 1.0, 0.0], &[0.0; 4], &mut dr, &mut di)
            .unwrap();
        assert!((dr[1] + 50.0).abs() < 2e-9);
    }
}

#[test]
fn chemical_potential_response_preserves_charge_and_gauge() {
    let m = FermiResponse::new(
        &[vec![-0.02, 0.03], vec![-0.01, 0.01]],
        &[0.25, 0.75],
        1.5,
        0.005,
        2,
    )
    .unwrap();
    let mut dr = [0.0; 8];
    let mut di = [0.0; 8];
    let shift = m
        .apply(
            &[0.7, 0.0, 0.0, 0.7, 0.7, 0.0, 0.0, 0.7],
            &[0.0; 8],
            &mut dr,
            &mut di,
        )
        .unwrap();
    assert!((shift.chemical_potential_shift_hartree - 0.7).abs() < 1e-13);
    assert!(dr.iter().all(|v| v.abs() < 1e-11));
    let h = [0.2, 0.1, 0.1, -0.3, 0.4, 0.2, 0.2, 0.1];
    let im = [0.0, 0.05, -0.05, 0.0, 0.0, -0.1, 0.1, 0.0];
    let r = m.apply(&h, &im, &mut dr, &mut di).unwrap();
    assert!(r.electron_number_response.abs() < 1e-12);
    assert!(r.quadratic_free_energy_hartree < 0.0);
    assert_eq!(di[1], -di[2]);
    assert_eq!(di[5], -di[6]);
}

#[test]
fn small_thermal_tails_preserve_midgap_symmetry() {
    let model = FermiResponse::new(&[vec![-0.025, 0.025]], &[1.0], 2.0, 0.001, 2).unwrap();
    assert!(model.chemical_potential().abs() < 1e-14);
    let mut dr = [0.0; 4];
    let mut di = [0.0; 4];
    let r = model
        .apply(&[0.3, 0.0, 0.0, -0.1], &[0.0; 4], &mut dr, &mut di)
        .unwrap();
    assert!((r.chemical_potential_shift_hartree - 0.1).abs() < 1e-13);
    assert!((dr[0] + dr[3]).abs() < 1e-20);
}

#[test]
fn thermal_response_rejects_invalid_inputs() {
    assert!(FermiResponse::new(&[vec![0.0, 1.0]], &[1.0], 1.0, 0.0, 2).is_err());
    assert!(FermiResponse::new(&[vec![0.0, 1.0]], &[-1.0], 1.0, 0.1, 2).is_err());
    assert!(FermiResponse::new(&[vec![0.0, 1.0]], &[1.0], 4.0, 0.1, 2).is_err());
    let m = FermiResponse::new(&[vec![0.0, 0.0]], &[1.0], 2.0, 0.01, 2).unwrap();
    assert!(
        m.apply(
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0; 4],
            &mut [0.0; 4],
            &mut [0.0; 4]
        )
        .is_err()
    );
    assert!(
        m.apply(
            &[0.0; 4],
            &[1.0, 0.0, 0.0, 0.0],
            &mut [0.0; 4],
            &mut [0.0; 4]
        )
        .is_err()
    );
}
