use mctc::io::{Element, Structure};
use nalgebra::Point3;
use crate::calculator::CalculatorBuilder;
use crate::xtb::calculator::XtbCalculator;

#[test]
fn test_xtb_calculator_h2o() {
    let elements = vec![
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    let structure = Structure::new(elements, positions).unwrap();

    let calc = CalculatorBuilder::gfn2(&structure).unwrap();
    let xcalc = calc
        .as_ref()
        .downcast_ref::<XtbCalculator>()
        .expect("calculator type should be XtbCalculator");
    let wfn = crate::wavefunction::Wavefunction::new(&xcalc.basis, &structure).unwrap();

    let result = calc.single_point(&structure, Some(&wfn)).unwrap();

    assert!(result.converged);
    assert!(result.energy < 0.0); // Should be negative for bound molecule
    assert!(result.iterations > 0);
    assert!(result.classical_energy > 0.0); // Classical energy should be positive (repulsion)
}
