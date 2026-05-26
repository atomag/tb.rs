use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::ceh::{ceh_singlepoint, CehCalculator};

fn make_h2o() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.809 * 0.529177, 0.0, 0.0),
        Point3::new(-0.453 * 0.529177, 1.756 * 0.529177, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

fn make_ch4() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.629 * 0.529177, 0.629 * 0.529177, 0.629 * 0.529177),
        Point3::new(-0.629 * 0.529177, -0.629 * 0.529177, 0.629 * 0.529177),
        Point3::new(-0.629 * 0.529177, 0.629 * 0.529177, -0.629 * 0.529177),
        Point3::new(0.629 * 0.529177, -0.629 * 0.529177, -0.629 * 0.529177),
    ];
    Structure::new(elements, positions).unwrap()
}

#[test]
fn ceh_charges_conserve_neutral_total_charge() {
    for structure in [make_h2o(), make_ch4()] {
        let calculator = CehCalculator::new(&structure).unwrap();
        let result = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();

        assert_eq!(result.charges.len(), structure.natoms);
        assert!(
            result.charges.iter().all(|charge| charge.is_finite()),
            "CEH charges must be finite"
        );
        assert!(
            result.charges.sum().abs() < 1.0e-10,
            "neutral CEH charge sum was {}",
            result.charges.sum()
        );
    }
}
