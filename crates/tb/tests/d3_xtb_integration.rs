use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::calculation::{CalculationOptions, CalculationRequest, CalculatorBuilder};
use tb::disp::{D3Parameters, DispersionKind};
use tb::XtbMethod;

fn water() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

#[test]
fn public_builders_select_independent_d3_for_gfn2_and_gxtb() {
    let structure = water();
    let gfn2 = CalculatorBuilder::gfn2_with_d3(&structure, D3Parameters::PBE_BJ).unwrap();
    let gfn2 = gfn2.as_xtb().expect("GFN2 xTB calculator");
    assert_eq!(gfn2.method(), XtbMethod::Gfn2);
    assert_eq!(gfn2.dispersion_kind(), DispersionKind::D3);
    assert_eq!(gfn2.dispersion_model_name(), "DFT-D3(BJ)");

    let gxtb = CalculatorBuilder::gxtb_with_d3(&structure, D3Parameters::PBE_BJ).unwrap();
    let gxtb = gxtb.as_xtb().expect("g-xTB calculator");
    assert_eq!(gxtb.method(), XtbMethod::Gxtb);
    assert_eq!(gxtb.dispersion_kind(), DispersionKind::D3);
    assert_eq!(gxtb.dispersion_model_name(), "DFT-D3(BJ)");
}

#[test]
fn independent_d3_runs_full_gfn2_and_gxtb_single_points() {
    let structure = water();
    let calculators = [
        (
            "GFN2-xTB",
            CalculatorBuilder::gfn2_with_d3(&structure, D3Parameters::PBE_BJ).unwrap(),
        ),
        (
            "g-xTB",
            CalculatorBuilder::gxtb_with_d3(&structure, D3Parameters::PBE_BJ).unwrap(),
        ),
    ];

    for (label, calculator) in calculators {
        let request = CalculationRequest::with_options(CalculationOptions {
            compute_gradient: true,
            ..CalculationOptions::default()
        });
        let result = calculator
            .calculate(&structure, request)
            .unwrap_or_else(|error| panic!("{label}+D3 single point failed: {error}"));
        assert!(result.converged, "{label}+D3 failed to converge");
        assert!(result.energy.is_finite());
        assert!(result.classical_energy.is_finite());
        assert!(result.scf_energy.is_finite());
        let gradient = result.gradient.expect("requested Cartesian gradient");
        let stress = result.stress.expect("requested virial/stress tensor");
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(stress.iter().all(|value| value.is_finite()));
    }
}
