//! Closed-owner integration for charge-independent D3.

use dftd3::D3Dispersion;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::container::ContainerCache;
use tb::disp::{DispersionCorrection, DispersionKind};

#[test]
fn d3_runs_through_the_closed_owner_exclusively_as_a_non_scf_correction() {
    let structure = Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.3, 0.2, 0.0),
            Point3::new(-0.4, 1.8, 0.5),
        ],
    )
    .unwrap();
    let direct = D3Dispersion::pbe_bj(&structure).unwrap();
    let direct_energy = direct.energy(&structure).unwrap();
    let model = DispersionCorrection::from(direct);
    let mut cache = ContainerCache::new();

    assert_eq!(model.kind(), DispersionKind::D3);
    assert_eq!(model.model_name(), "DFT-D3(BJ)");
    assert!(model.scf_d4().is_none());
    model.update(&structure, &mut cache).unwrap();

    let (energy, energies, gradient, sigma) =
        model.non_scf_full_atomwise(&structure, &mut cache).unwrap();
    assert_eq!(energy.to_bits(), direct_energy.to_bits());
    assert_eq!(energies.len(), structure.natoms);
    assert_eq!(energies.sum().to_bits(), energy.to_bits());
    assert_eq!(gradient.dim(), (structure.natoms, 3));
    assert!(gradient.iter().all(|value| value.is_finite()));
    assert_eq!(sigma.dim(), (3, 3));
    assert!(sigma.iter().all(|value| value.is_finite()));
}
