//! Mirror coverage for `ref/tblite/src/tblite/api/solvation.f90`.

use mctc::io::{Element, PeriodicBoundary, Structure};
use nalgebra::Point3;
use tblite::api::{
    new_alpb_solvation_solvent_api, new_cpcm_solvation_epsilon_api, new_gb_solvation_epsilon_api,
    BORN_KERNEL_P16, BORN_KERNEL_STILL, SOLUTION_STATE_REFERENCE, SOLVATION_ALPB_GFN2,
    SOLVATION_GB, SOLVATION_GBE,
};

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
