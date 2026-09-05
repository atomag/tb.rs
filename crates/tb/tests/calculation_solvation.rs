//! Solvation assembly and concrete GFN2 calculation integration.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use tb::solvation::alpb::{AlpbInput, BornKernel};
use tb::solvation::cpcm::CpcmInput;
use tb::solvation::input::SolvationReferenceFamily;
use tb::solvation::{get_solvent_data, CdsInput, ShiftInput, SolutionState, SolvationInput};
use tb::xtb::{Gfn2, ScfOptions};

fn water() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, -0.73578586109551),
            Point3::new(1.44183152868459, 0.0, 0.36789293054775),
            Point3::new(-1.44183152868459, 0.0, 0.36789293054775),
        ],
    )
    .unwrap()
}

fn alpb_water() -> SolvationInput {
    let solvent = get_solvent_data("water").unwrap();
    SolvationInput::new(SolvationReferenceFamily::Gfn2)
        .with_alpb(
            AlpbInput::new(solvent.clone())
                .with_alpb(true)
                .with_kernel(BornKernel::P16),
        )
        .with_cds(CdsInput::new(solvent.clone()).with_alpb(true))
        .with_shift(
            ShiftInput::new(SolvationReferenceFamily::Gfn2, solvent)
                .with_alpb(true)
                .with_state(SolutionState::Reference),
        )
}

fn assert_matrix_close(lhs: &Array2<f64>, rhs: &Array2<f64>, tolerance: f64) {
    assert_eq!(lhs.dim(), rhs.dim());
    let max_error = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    assert!(max_error <= tolerance, "matrix error {max_error:e}");
}

#[test]
fn cpcm_input_builds_one_electrostatic_interaction() {
    let solvent = get_solvent_data("water").unwrap();
    let input =
        SolvationInput::new(SolvationReferenceFamily::Gfn2).with_cpcm(CpcmInput::new(solvent));
    let assembly = input.build_interactions().unwrap();
    assert_eq!(assembly.model_label, "C-PCM");
    assert_eq!(assembly.interactions.len(), 1);
}

#[test]
fn generalized_born_inputs_keep_the_requested_kernel_and_model() {
    for (alpb, kernel, label) in [
        (true, BornKernel::P16, "ALPB"),
        (false, BornKernel::Still, "GBSA"),
    ] {
        let solvent = get_solvent_data("water").unwrap();
        let input = SolvationInput::new(SolvationReferenceFamily::Gfn2)
            .with_alpb(AlpbInput::new(solvent).with_alpb(alpb).with_kernel(kernel));
        let assembly = input.build_interactions().unwrap();
        assert_eq!(assembly.model_label, label);
        assert_eq!(assembly.interactions.len(), 1);
    }
}

#[test]
fn alpb_solvent_assembly_retains_cds_and_reference_shift() {
    let assembly = alpb_water().build_interactions().unwrap();
    assert_eq!(assembly.model_label, "ALPB+CDS");
    assert_eq!(assembly.interactions.len(), 3);
}

#[test]
fn concrete_solvation_session_matches_explicit_interaction_assembly() {
    let input = alpb_water();
    let assembly = input.build_interactions().unwrap();
    let mut configured = Gfn2::default()
        .with_solvation(input)
        .prepare(water())
        .unwrap();
    let mut explicit = Gfn2::default().prepare(water()).unwrap();
    for interaction in assembly.interactions {
        explicit.add_interaction(interaction);
    }
    let options = ScfOptions::default();
    let configured_gradient = configured.gradient(&options).unwrap();
    let explicit_gradient = explicit.gradient(&options).unwrap();
    assert!(configured_gradient.energy.convergence.converged);
    assert!(explicit_gradient.energy.convergence.converged);
    assert!((configured_gradient.energy.total - explicit_gradient.energy.total).abs() <= 2.0e-8);
    assert_matrix_close(
        &configured_gradient.gradient,
        &explicit_gradient.gradient,
        1.0e-6,
    );
    assert_matrix_close(
        configured_gradient.stress.as_ref().unwrap(),
        explicit_gradient.stress.as_ref().unwrap(),
        1.0e-6,
    );

    let configured_solvation = configured_gradient.energy.solvation.as_ref().unwrap();
    let explicit_solvation = explicit_gradient.energy.solvation.as_ref().unwrap();
    assert_eq!(configured_solvation.model.as_deref(), Some("ALPB+CDS"));
    assert_eq!(configured_solvation.total, explicit_solvation.total);
    assert_eq!(
        configured_solvation.electrostatic,
        explicit_solvation.electrostatic
    );
    assert_eq!(configured_solvation.cds, explicit_solvation.cds);
    assert_eq!(configured_solvation.cm5, explicit_solvation.cm5);
    assert_eq!(configured_solvation.shift, explicit_solvation.shift);

    let configured_atoms = configured.atomic_energies(&options).unwrap();
    let explicit_atoms = explicit.atomic_energies(&options).unwrap();
    assert_eq!(configured_atoms.per_atom.len(), 3);
    assert_eq!(explicit_atoms.per_atom.len(), 3);
    for (left, right) in configured_atoms
        .per_atom
        .iter()
        .zip(&explicit_atoms.per_atom)
    {
        assert!((left - right).abs() <= 2.0e-8);
    }
}
