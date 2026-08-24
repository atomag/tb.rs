//! Mirror coverage for `ref/tblite/src/tblite/api/solvation.f90`.

#![cfg(feature = "api")]

use mctc::io::{Element, PeriodicBoundary, Structure};
use nalgebra::Point3;
use tb::api::{
    get_singlepoint_api, new_alpb_solvation_solvent_api, new_cpcm_solvation_epsilon_api,
    new_gb_solvation_epsilon_api, new_gfn2_calculator_api, push_back_api, BORN_KERNEL_P16,
    BORN_KERNEL_STILL, SOLUTION_STATE_REFERENCE, SOLVATION_ALPB_GFN2, SOLVATION_GB, SOLVATION_GBE,
};
use tb::method::XtbCalculator;
use tb::solvation::alpb::{AlpbInput, BornKernel};
use tb::solvation::{
    get_solvent_data, CdsInput, MethodFamily, ShiftInput, SolutionState, SolvationInput,
};
use tb::wavefunction::Wavefunction;
use tb::xtb::singlepoint::{xtb_singlepoint, AccuracySettings, AtomEnergyMode, SinglepointResult};

fn water() -> Structure {
    Structure {
        natoms: 3,
        elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        positions: vec![
            Point3::new(0.00000000000000, 0.00000000000000, -0.73578586109551),
            Point3::new(1.44183152868459, 0.00000000000000, 0.36789293054775),
            Point3::new(-1.44183152868459, 0.00000000000000, 0.36789293054775),
        ],
        lattice: None,
        periodic: PeriodicBoundary::None,
        charges: None,
        total_charge: 0.0,
        num_unpaired: 0,
    }
}

fn max_abs_diff(lhs: &[mctc::env::Real], rhs: &[mctc::env::Real]) -> mctc::env::Real {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, mctc::env::Real::max)
}

fn direct_gfn2_alpb_water_reference(structure: &Structure) -> SinglepointResult {
    let solvent = get_solvent_data("water").unwrap();
    let input = SolvationInput::new(MethodFamily::Gfn2)
        .with_alpb(
            AlpbInput::new(solvent.clone())
                .with_alpb(true)
                .with_kernel(BornKernel::P16),
        )
        .with_cds(CdsInput::new(solvent.clone()).with_alpb(true))
        .with_shift(
            ShiftInput::new(MethodFamily::Gfn2, solvent)
                .with_alpb(true)
                .with_state(SolutionState::Reference),
        );
    let calc = XtbCalculator::new_gfn2(structure)
        .unwrap()
        .with_solvation_input(input)
        .unwrap();
    let mut wfn = Wavefunction::new(calc.basis(), structure).unwrap();
    xtb_singlepoint(
        structure,
        &calc,
        &mut wfn,
        AccuracySettings {
            compute_gradient: true,
            atom_energy_mode: AtomEnergyMode::Atomwise,
            ..AccuracySettings::default()
        },
    )
    .unwrap()
}

#[test]
fn test_new_cpcm_solvation_epsilon_api() {
    let container = new_cpcm_solvation_epsilon_api(&water(), 78.36).unwrap();
    assert_eq!(container.solvation_model_label.as_deref(), Some("C-PCM"));
    assert_eq!(container.interaction_count(), 1);
}

#[test]
fn test_new_gb_solvation_epsilon_api() {
    let gbe =
        new_gb_solvation_epsilon_api(&water(), 78.36, SOLVATION_GBE, BORN_KERNEL_P16).unwrap();
    assert_eq!(gbe.solvation_model_label.as_deref(), Some("ALPB"));
    assert_eq!(gbe.interaction_count(), 1);

    let gb =
        new_gb_solvation_epsilon_api(&water(), 78.36, SOLVATION_GB, BORN_KERNEL_STILL).unwrap();
    assert_eq!(gb.solvation_model_label.as_deref(), Some("GBSA"));
    assert_eq!(gb.interaction_count(), 1);
}

#[test]
fn test_new_alpb_solvation_solvent_api() {
    let container = new_alpb_solvation_solvent_api(
        &water(),
        "water",
        SOLVATION_ALPB_GFN2,
        SOLUTION_STATE_REFERENCE,
    )
    .unwrap();

    assert_eq!(container.solvation_model_label.as_deref(), Some("ALPB+CDS"));
    assert_eq!(container.interaction_count(), 3);
}

#[test]
fn test_new_alpb_solvation_solvent_api_matches_direct_gfn2_runtime() {
    let mol = water();
    let direct = direct_gfn2_alpb_water_reference(&mol);

    let container = new_alpb_solvation_solvent_api(
        &mol,
        "water",
        SOLVATION_ALPB_GFN2,
        SOLUTION_STATE_REFERENCE,
    )
    .unwrap();
    let mut api_calc = new_gfn2_calculator_api(&mol).unwrap();
    api_calc.options.compute_gradient = true;
    push_back_api(&mut api_calc, container);
    let api = get_singlepoint_api(&mut api_calc, &mol).unwrap();

    assert!((api.result.energy - direct.energy).abs() <= 2.0e-8);
    assert_eq!(api.result.energies.len(), direct.energies.len());
    assert!(
        max_abs_diff(
            api.result.energies.as_slice().unwrap(),
            direct.energies.as_slice().unwrap()
        ) <= 2.0e-8
    );

    let api_gradient = api.result.gradient.as_ref().unwrap();
    let direct_gradient = direct.gradient.as_ref().unwrap();
    assert_eq!(api_gradient.dim(), direct_gradient.dim());
    assert!(
        max_abs_diff(
            api_gradient.as_slice().unwrap(),
            direct_gradient.as_slice().unwrap()
        ) <= 1.0e-6
    );

    let api_stress = api.result.stress.as_ref().unwrap();
    let direct_stress = direct.stress.as_ref().unwrap();
    assert_eq!(api_stress.dim(), direct_stress.dim());
    assert!(
        max_abs_diff(
            api_stress.as_slice().unwrap(),
            direct_stress.as_slice().unwrap()
        ) <= 1.0e-6
    );

    assert_eq!(
        api.result.solvation_model.as_deref(),
        direct.solvation_model.as_deref()
    );
    assert_eq!(api.result.solvation_energy, direct.solvation_energy);
    assert_eq!(
        api.result.solvation_energy_elec,
        direct.solvation_energy_elec
    );
    assert_eq!(api.result.solvation_energy_cds, direct.solvation_energy_cds);
    assert_eq!(api.result.solvation_energy_cm5, direct.solvation_energy_cm5);
    assert_eq!(
        api.result.solvation_energy_shift,
        direct.solvation_energy_shift
    );
}
