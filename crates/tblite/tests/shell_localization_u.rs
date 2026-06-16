use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::basis::BasisSet;
use tblite::container::{ContainerCache, InteractionRole, InteractionType};
use tblite::context::Context;
use tblite::localization::{
    parse_shell_localization_u_comment, ShellLocalizationU, ShellLocalizationUTerm,
    SHELL_LOCALIZATION_U_EV_PER_HARTREE,
};
use tblite::scf::potential::ScfPotentialScratch;
use tblite::wavefunction::Wavefunction;

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.8, 0.0, 0.0),
            Point3::new(-0.4, 1.7, 0.0),
        ],
    )
    .unwrap()
}

#[test]
fn shell_localization_u_comment_parser_splits_roles_and_ev_units() {
    let input = parse_shell_localization_u_comment(
        "NaCoO2 tb.u.hamiltonian=Co:d:0.50eV:0.764:0.05,Ni:p:0.01 tb.u.stabilizer=Co:d:0.05:0.7:0.02",
    )
    .unwrap();

    assert_eq!(input.hamiltonian.len(), 2);
    assert_eq!(input.stabilizer.len(), 1);
    assert_eq!(input.hamiltonian[0].atomic_number, 27);
    assert_eq!(input.hamiltonian[0].angular, 2);
    assert!((input.hamiltonian[0].u - 0.50 / SHELL_LOCALIZATION_U_EV_PER_HARTREE).abs() < 1.0e-14);
    assert_eq!(input.hamiltonian[0].target_charge, 0.764);
    assert_eq!(input.hamiltonian[0].width, Some(0.05));
    assert_eq!(input.stabilizer[0].target_charge, 0.7);
}

#[test]
fn shell_localization_u_energy_and_potential_are_consistent() {
    let structure = water_structure();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let term = ShellLocalizationUTerm::new(8, 1, 0.2, 0.1).unwrap();
    let interaction = ShellLocalizationU::new(&structure, &basis, vec![term]).unwrap();
    assert_eq!(interaction.active_shell_count(), 1);
    assert_eq!(interaction.role(), InteractionRole::Hamiltonian);

    let active_shell = interaction.active_shell_indices()[0];
    let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
    wfn.qsh[0][active_shell] = 0.25;

    let ctx = Context::default();
    let mut cache = ContainerCache::default();
    let energy = interaction
        .get_energy(&ctx, &structure, &mut cache, &wfn)
        .unwrap();
    assert!((energy - 0.5 * 0.2 * 0.15_f64.powi(2)).abs() < 1.0e-14);

    let mut potential = ScfPotentialScratch::new(&structure, &basis, 2);
    interaction
        .get_potential(&ctx, &structure, &mut cache, &wfn, &mut potential)
        .unwrap();
    assert!((potential.vsh[[active_shell, 0]] - 0.2 * 0.15).abs() < 1.0e-14);
    assert_eq!(potential.vsh[[active_shell, 1]], 0.0);
}
