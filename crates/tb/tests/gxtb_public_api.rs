use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::Gfn2;
use tb::ScfOptions;

fn h2() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap()
}

// Recovered from the retired xtb/system.rs tests. Reference values and tolerances
// are unchanged; only the public method/session entry points have been migrated.
#[test]
fn atomic_reference_energies_are_preserved() {
    for (element, unpaired, reference) in [
        (Element::Hydrogen, 1, -0.3934827590437188),
        (Element::Oxygen, 0, -3.7694210954143372),
    ] {
        let mut structure = Structure::new(vec![element], vec![Point3::origin()]).unwrap();
        structure.num_unpaired = unpaired;
        let mut calculation = Gfn2::default().prepare(structure).unwrap();
        let result = calculation.energy(&ScfOptions::default()).unwrap();
        assert!(result.convergence.converged);
        assert!(
            (result.total - reference).abs() < 1.0e-6,
            "{element:?}: energy={} reference={reference}",
            result.total
        );
    }
}

#[test]
fn property_requests_return_physical_results_or_explicit_errors() {
    use tb::properties::{
        AtomicPolarizabilityMethod, ExcitationMethod, ExcitationRequest, PropertyRequest,
        PropertyResult,
    };

    // D4 reference polarizabilities are positive, translation invariant, and
    // do not leave an electronic state behind.
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            [0.0, 0.0, 0.0].into(),
            [1.8, 0.0, 0.0].into(),
            [-0.45, 1.7, 0.0].into(),
        ],
    )
    .unwrap();
    let mut shifted = structure.clone();
    for position in &mut shifted.positions {
        position.x += 4.0;
        position.y -= 2.0;
        position.z += 1.0;
    }
    let request = PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference);
    let mut reference = Gfn2::default().prepare(structure).unwrap();
    let mut translated = Gfn2::default().prepare(shifted).unwrap();
    let PropertyResult::AtomicPolarizabilities(a) = reference
        .property(request.clone(), &ScfOptions::default())
        .unwrap()
    else {
        panic!("atomic result")
    };
    let PropertyResult::AtomicPolarizabilities(b) = translated
        .property(request, &ScfOptions::default())
        .unwrap()
    else {
        panic!("atomic result")
    };
    assert_eq!(a.values_au.len(), 3);
    assert!(a.values_au.iter().all(|&v| v > 0.0));
    for (a, b) in a.values_au.iter().zip(&b.values_au) {
        assert!((a - b).abs() <= 1.0e-12);
    }
    assert!(reference.state().is_none());
    assert!(translated.state().is_none());

    // Unsupported and unavailable responses are errors, not empty results.
    let mut calculation = Gfn2::default().prepare(h2()).unwrap();
    assert!(matches!(
        calculation.property(PropertyRequest::MolecularPolarizability, &ScfOptions::default()),
        Err(tb::Error::UnsupportedProperty(_))
    ));
    let unavailable = PropertyRequest::Excitations(ExcitationRequest {
        method: ExcitationMethod::TdDftb,
        nstates: 3,
        include_transition_vectors: false,
    });
    assert!(matches!(
        calculation.property(unavailable, &ScfOptions::default()),
        Err(tb::Error::UnsupportedProperty(_))
    ));
    assert!(calculation.state().is_none());

    // A required backend that is not compiled in is never silently replaced.
    #[cfg(not(feature = "webgpu"))]
    {
        let method = tb::xtb::Gxtb::default()
            .with_execution(tb::xtb::gxtb::scf::ExecutionPolicy::resident_webgpu_required());
        let mut calculation = method.prepare(h2()).unwrap();
        assert!(calculation
            .property(PropertyRequest::MolecularPolarizability, &ScfOptions::default())
            .is_err());
    }
}
