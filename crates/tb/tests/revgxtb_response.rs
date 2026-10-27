use tb::xtb::revgxtb::{
    CarbonLithiumEndpoint as Endpoint, MODEL_NAME, RevGxtbResponse, formal_insertion_voltage,
};

#[test]
fn coupled_response_has_exact_minimum_and_derivative() {
    let model = RevGxtbResponse::new(-12.0, vec![1.0, -2.0], vec![4.0, 1.0, 1.0, 3.0]).unwrap();
    let minimum = model.minimum().unwrap();
    assert!((minimum.coordinates[0] + 5.0 / 11.0).abs() < 1e-14);
    assert!((minimum.coordinates[1] - 9.0 / 11.0).abs() < 1e-14);
    assert!((minimum.relaxation_hartree + 23.0 / 22.0).abs() < 1e-14);
    assert!(minimum.residual_norm < 1e-14);
    let x = [0.12, -0.31];
    let mut gradient = [0.0; 2];
    model.energy_gradient(&x, &mut gradient).unwrap();
    for i in 0..2 {
        let mut plus = x;
        plus[i] += 1e-5;
        let mut minus = x;
        minus[i] -= 1e-5;
        let ep = model.energy_gradient(&plus, &mut [0.0; 2]).unwrap();
        let em = model.energy_gradient(&minus, &mut [0.0; 2]).unwrap();
        assert!(((ep - em) / 2e-5 - gradient[i]).abs() < 2e-9);
    }
    let diagonal = RevGxtbResponse::new(0.0, vec![1.0, -2.0], vec![4.0, 0.0, 0.0, 3.0]).unwrap();
    assert!(
        (minimum.relaxation_hartree - diagonal.minimum().unwrap().relaxation_hartree).abs() > 0.2
    );
}

#[test]
fn direct_sum_is_size_consistent_and_zero_channel_inactive() {
    let a = RevGxtbResponse::new(-1.0, vec![0.3], vec![2.0])
        .unwrap()
        .minimum()
        .unwrap();
    let b = RevGxtbResponse::new(-2.0, vec![-0.5], vec![3.0])
        .unwrap()
        .minimum()
        .unwrap();
    let ab = RevGxtbResponse::new(-3.0, vec![0.3, -0.5], vec![2.0, 0.0, 0.0, 3.0])
        .unwrap()
        .minimum()
        .unwrap();
    assert!((ab.energy_hartree - a.energy_hartree - b.energy_hartree).abs() < 1e-14);
    let zero = RevGxtbResponse::new(-3.0, vec![0.0, 0.0], vec![2.0, 0.0, 0.0, 3.0])
        .unwrap()
        .minimum()
        .unwrap();
    assert_eq!(zero.energy_hartree, -3.0);
    assert_eq!(MODEL_NAME, "revgxtb");
}

#[test]
fn invalid_or_soft_response_is_rejected_without_flooring() {
    assert!(RevGxtbResponse::new(0.0, vec![], vec![]).is_err());
    assert!(RevGxtbResponse::new(0.0, vec![1.0], vec![f64::NAN]).is_err());
    assert!(RevGxtbResponse::new(0.0, vec![1.0, 2.0], vec![1.0, 1.0, 0.0, 1.0]).is_err());
    for value in [-1.0, 0.0] {
        assert!(
            RevGxtbResponse::new(0.0, vec![1.0], vec![value])
                .unwrap()
                .minimum()
                .is_err()
        );
    }
    let model = RevGxtbResponse::new(0.0, vec![1.0], vec![2.0]).unwrap();
    assert!(model.energy_gradient(&[f64::INFINITY], &mut [0.0]).is_err());
    assert!(model.energy_gradient(&[], &mut [0.0]).is_err());
}

#[test]
fn voltage_bookkeeping_requires_all_three_matched_endpoints() {
    let lower = Endpoint {
        energy_hartree: -100.0,
        energy_convention: tb::xtb::revgxtb::EndpointEnergy::ZeroTemperature,
        kt_hartree: 0.0,
        carbon_atoms: 12,
        lithium_atoms: 0,
        target: "wb97m_v",
        protocol_id: "test-only-common-recipe",
        converged: true,
    };
    let upper = Endpoint {
        energy_hartree: -102.04,
        lithium_atoms: 2,
        ..lower
    };
    let metal = Endpoint {
        energy_hartree: -2.0,
        carbon_atoms: 0,
        lithium_atoms: 2,
        ..lower
    };
    assert!(
        (formal_insertion_voltage(lower, upper, metal).unwrap() - 0.02 * 27.211386245988).abs()
            < 1e-12
    );
    assert!(
        formal_insertion_voltage(
            lower,
            Endpoint {
                target: "pbe",
                ..upper
            },
            metal
        )
        .is_err()
    );
    assert!(
        formal_insertion_voltage(
            lower,
            Endpoint {
                carbon_atoms: 6,
                ..upper
            },
            metal
        )
        .is_err()
    );
    assert!(
        formal_insertion_voltage(
            lower,
            upper,
            Endpoint {
                converged: false,
                ..metal
            }
        )
        .is_err()
    );
    assert!(
        formal_insertion_voltage(
            lower,
            upper,
            Endpoint {
                protocol_id: "other",
                ..metal
            }
        )
        .is_err()
    );
    use tb::xtb::revgxtb::EndpointEnergy;
    let lower_t = Endpoint {
        energy_convention: EndpointEnergy::ThermalFree,
        kt_hartree: 0.001,
        ..lower
    };
    let upper_t = Endpoint {
        energy_convention: EndpointEnergy::ThermalFree,
        kt_hartree: 0.001,
        ..upper
    };
    let metal_t = Endpoint {
        energy_convention: EndpointEnergy::ThermalFree,
        kt_hartree: 0.001,
        ..metal
    };
    assert!(formal_insertion_voltage(lower_t, upper_t, metal_t).is_ok());
    assert!(
        formal_insertion_voltage(
            lower_t,
            Endpoint {
                energy_convention: EndpointEnergy::ThermalInternal,
                ..upper_t
            },
            metal_t
        )
        .is_err()
    );
    assert!(
        formal_insertion_voltage(
            lower_t,
            upper_t,
            Endpoint {
                kt_hartree: 0.002,
                ..metal_t
            }
        )
        .is_err()
    );
    assert!(
        formal_insertion_voltage(
            lower,
            Endpoint {
                kt_hartree: 0.001,
                ..upper
            },
            metal
        )
        .is_err()
    );
}
