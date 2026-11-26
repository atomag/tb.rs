use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::{Gfn2, Gfn2Calculation, Gxtb, GxtbCalculation, StateReuse, XtbCalculation, XtbModel};
use tb::{AtomicEnergyResult, EnergyResult, GradientResult, ScfOptions};

fn h2() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap()
}

#[test]
fn public_facade_exposes_concrete_maintained_method_lifecycles() {
    let _gfn2_prepare: fn(Gfn2, Structure) -> tb::Result<Gfn2Calculation> = Gfn2::prepare;
    let _gxtb_prepare: fn(Gxtb, Structure) -> tb::Result<GxtbCalculation> = Gxtb::prepare;
    let _gfn2_energy: fn(&mut Gfn2Calculation, &ScfOptions) -> tb::Result<EnergyResult> =
        Gfn2Calculation::energy;
    let _gxtb_gradient: fn(&mut GxtbCalculation, &ScfOptions) -> tb::Result<GradientResult> =
        GxtbCalculation::gradient;
    let _gxtb_atom_energies: fn(
        &mut GxtbCalculation,
        &ScfOptions,
    ) -> tb::Result<AtomicEnergyResult> = GxtbCalculation::atomic_energies;
    let _replace: fn(&mut GxtbCalculation, Structure, StateReuse) -> tb::Result<()> =
        GxtbCalculation::replace_structure;
}

#[test]
fn closed_runtime_dispatch_prepares_only_concrete_xtb_sessions() {
    let structure = h2();
    let model = XtbModel::Gxtb(Gxtb::default());
    let calculation = model.prepare(structure).unwrap();
    assert!(matches!(calculation, XtbCalculation::Gxtb(_)));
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
fn capabilities_are_metadata_only() {
    let calculation = Gfn2::default().prepare(h2()).unwrap();
    let capabilities = calculation.capabilities();
    assert!(capabilities.atomic_d4_reference_polarizability);
    assert!(!capabilities.molecular_polarizability);
    assert!(!capabilities.excitations);
    assert!(!capabilities.transition_response);
    assert!(calculation.state().is_none());
}

#[test]
fn d4_polarizability_is_translation_invariant() {
    use tb::properties::{AtomicPolarizabilityMethod, PropertyRequest, PropertyResult};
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
}

#[test]
fn invalid_and_unavailable_responses_are_errors() {
    use tb::properties::{
        ExcitationMethod, ExcitationRequest, PropertyRequest,
    };
    let mut calculation = Gfn2::default().prepare(h2()).unwrap();
    assert!(matches!(calculation.property(PropertyRequest::MolecularPolarizability, &ScfOptions::default()), Err(tb::Error::UnsupportedProperty(_))));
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
}

#[cfg(not(feature = "webgpu"))]
#[test]
fn required_backend_is_preserved_for_properties() {
    use tb::properties::{PropertyRequest};

    let method = Gxtb::default().with_execution(tb::xtb::gxtb::scf::ExecutionPolicy {
        scf: tb::xtb::gxtb::scf::IterationPolicy::WebGpuF32Required,
        ..tb::xtb::gxtb::scf::ExecutionPolicy::default()
    });
    let mut calculation = method.prepare(h2()).unwrap();
    let request = PropertyRequest::MolecularPolarizability;
    assert!(calculation
        .property(request, &ScfOptions::default())
        .is_err());
    assert!(calculation
        .state()
        .expect("read uninitialized state")
        .is_none());
}

#[test]
fn operation_specific_results_leave_state_in_the_session() {
    let mut calculation = Gfn2::default().prepare(h2()).unwrap();
    let result = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(result.convergence.converged);
    assert!(result.total.is_finite());
    assert!(calculation.state().is_some());
}
