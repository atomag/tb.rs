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

#[test]
fn operation_specific_results_leave_state_in_the_session() {
    let mut calculation = Gfn2::default().prepare(h2()).unwrap();
    let result = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(result.convergence.converged);
    assert!(result.total.is_finite());
    assert!(calculation.state().is_some());
}
