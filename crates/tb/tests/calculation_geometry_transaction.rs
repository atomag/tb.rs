use mctc::io::{Element, Structure};
use nalgebra::Point3;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tb::container::{ContainerCache, InteractionType};
use tb::solvation::input::SolvationReferenceFamily;
use tb::solvation::{get_solvent_data, AlpbInput, SolvationInput};
use tb::xtb::{Gfn2, Gxtb, ScfOptions, StateReuse, XtbCalculation, XtbModel};

fn h2(distance: f64) -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(distance, 0.0, 0.0)],
    )
    .unwrap()
}

fn calculations() -> [XtbCalculation; 2] {
    [
        XtbModel::Gfn2(Gfn2::default()).prepare(h2(1.4)).unwrap(),
        XtbModel::Gxtb(Gxtb::default()).prepare(h2(1.4)).unwrap(),
    ]
}

struct GeometryProbe {
    calls: Arc<AtomicUsize>,
    reject_distance: Option<f64>,
}

impl InteractionType for GeometryProbe {
    fn update(&self, structure: &Structure, _: &mut ContainerCache) -> tb::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self
            .reject_distance
            .is_some_and(|limit| structure.positions[1].x > limit)
        {
            return Err(tb::Error::InvalidInput(
                "test interaction geometry rejected".into(),
            ));
        }
        Ok(())
    }
}

#[test]
fn geometry_update_retains_configured_solvation() {
    let input = SolvationInput::new(SolvationReferenceFamily::Gfn2)
        .with_alpb(AlpbInput::new(get_solvent_data("water").unwrap()).with_alpb(true));
    let mut calculation = Gfn2::default()
        .with_solvation(input.clone())
        .prepare(h2(1.4))
        .unwrap();
    calculation.energy(&ScfOptions::default()).unwrap();
    calculation
        .replace_structure(h2(1.45), StateReuse::Reset)
        .unwrap();
    assert!(calculation.has_solvation());
    let updated = calculation.energy(&ScfOptions::default()).unwrap();
    let mut fresh = Gfn2::default()
        .with_solvation(input)
        .prepare(h2(1.45))
        .unwrap();
    let reference = fresh.energy(&ScfOptions::default()).unwrap();
    assert_eq!(
        updated.convergence.converged,
        reference.convergence.converged
    );
    assert!((updated.total - reference.total).abs() <= 1.0e-12);
    assert_eq!(
        updated.solvation.unwrap().model,
        reference.solvation.unwrap().model
    );
}

#[test]
fn geometry_update_moves_installed_interactions() {
    for mut calculation in calculations() {
        let calls = Arc::new(AtomicUsize::new(0));
        calculation.add_interaction(Box::new(GeometryProbe {
            calls: calls.clone(),
            reject_distance: None,
        }));
        calculation.energy(&ScfOptions::default()).unwrap();
        let count = calls.load(Ordering::SeqCst);
        calculation
            .replace_structure(h2(1.45), StateReuse::Preserve)
            .unwrap();
        assert_eq!(
            Arc::strong_count(&calls),
            2,
            "the same interaction owner must survive"
        );
        calculation.energy(&ScfOptions::default()).unwrap();
        assert!(calls.load(Ordering::SeqCst) > count);
    }
}

#[test]
fn interaction_preparation_failure_leaves_the_active_session_intact() {
    for mut calculation in calculations() {
        let calls = Arc::new(AtomicUsize::new(0));
        calculation.add_interaction(Box::new(GeometryProbe {
            calls: calls.clone(),
            reject_distance: Some(1.42),
        }));
        calculation.energy(&ScfOptions::default()).unwrap();
        let density = calculation.state().unwrap().density[0].as_ptr();
        let error = calculation
            .replace_structure(h2(1.45), StateReuse::Preserve)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("test interaction geometry rejected"));
        assert_eq!(calculation.structure(), &h2(1.4));
        assert_eq!(calculation.state().unwrap().density[0].as_ptr(), density);
        assert_eq!(Arc::strong_count(&calls), 2);
        assert!(
            calculation
                .energy(&ScfOptions::default())
                .unwrap()
                .convergence
                .converged
        );
    }
}
