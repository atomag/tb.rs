use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use tb::xtb::revgxtb::PhysicalRHF;
fn helium() -> Structure {
    Structure::new(vec![Element::HE], vec![Point3::origin()]).unwrap()
}
fn scalar(x: f64) -> Array2<f64> {
    Array2::from_elem((1, 1), x)
}
#[test]
fn one_center_coulomb_energy_and_exchange_are_counted_once() {
    // Two electrons in a normalized hydrogenic 1s orbital, Z=zeta=2:
    // h=-Z^2/2=-2 and (ss|ss)=5*zeta/8=1.25 Hartree.
    // This is a finite one-orbital HF trial, with no exact-helium claim.
    let model = PhysicalRHF::new(helium(), scalar(1.), scalar(-2.), vec![1.25]).unwrap();
    let (e, f) = model.energy_fock(&scalar(2.)).unwrap();
    assert_eq!(e, -2.75);
    assert_eq!(f[[0, 0]], -0.75);
    assert!(model.energy_fock(&scalar(1.)).is_err());
    assert!(model.energy_fock(&scalar(f64::NAN)).is_err());
}
#[test]
fn metric_electron_and_element_domains_are_checked() {
    for s in [0., -1., f64::NAN] {
        assert!(PhysicalRHF::new(helium(), scalar(s), scalar(-2.), vec![1.25]).is_err());
    }
    let mut charged = helium();
    charged.total_charge = 1.;
    assert!(PhysicalRHF::new(charged, scalar(1.), scalar(-2.), vec![1.25]).is_err());
    let li = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    assert!(PhysicalRHF::new(li, scalar(1.), scalar(-2.), vec![1.25]).is_err());
    assert!(PhysicalRHF::new(helium(), scalar(1.), scalar(-2.), vec![1.25, 0.]).is_err());
    let mut eri = vec![0.; 16];
    eri[1] = 0.1;
    assert!(PhysicalRHF::new(helium(), Array2::eye(2), Array2::eye(2), eri).is_err());
}
