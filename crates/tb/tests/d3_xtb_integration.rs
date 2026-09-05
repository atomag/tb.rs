use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::ScfOptions;
use dftd3::D3Parameters;
use tb::disp::DispersionKind;
use tb::xtb::{Gfn2, Gxtb};
use tb::xtb::XtbCalculation;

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
    let gfn2 = Gfn2::default()
        .with_d3(D3Parameters::PBE_BJ)
        .prepare(structure.clone())
        .unwrap();
    assert_eq!(gfn2.method_name(), "GFN2-xTB");
    assert_eq!(gfn2.dispersion_kind(), DispersionKind::D3);
    assert_eq!(gfn2.dispersion_model_name(), "DFT-D3(BJ)");

    let gxtb = Gxtb::default()
        .with_d3(D3Parameters::PBE_BJ)
        .prepare(structure.clone())
        .unwrap();
    assert_eq!(gxtb.method_name(), "g-xTB");
    assert_eq!(gxtb.dispersion_kind(), DispersionKind::D3);
    assert_eq!(gxtb.dispersion_model_name(), "DFT-D3(BJ)");
}

#[test]
fn independent_d3_runs_full_gfn2_and_gxtb_single_points() {
    let structure = water();
    let calculations = [
        (
            "GFN2-xTB",
            XtbCalculation::Gfn2(
                Gfn2::default()
                    .with_d3(D3Parameters::PBE_BJ)
                    .prepare(structure.clone())
                    .unwrap(),
            ),
        ),
        (
            "g-xTB",
            XtbCalculation::Gxtb(
                Gxtb::default()
                    .with_d3(D3Parameters::PBE_BJ)
                    .prepare(structure.clone())
                    .unwrap(),
            ),
        ),
    ];

    for (label, mut calculation) in calculations {
        let result = calculation
            .gradient(&ScfOptions::default())
            .unwrap_or_else(|error| panic!("{label}+D3 gradient failed: {error}"));
        assert!(
            result.energy.convergence.converged,
            "{label}+D3 failed to converge"
        );
        assert!(result.energy.total.is_finite());
        assert!(result.energy.pre_scf.is_finite());
        assert!(result.energy.electronic.is_finite());
        assert!(result.gradient.iter().all(|value| value.is_finite()));
        let stress = result.stress.expect("requested virial/stress tensor");
        assert!(stress.iter().all(|value| value.is_finite()));
    }
}
