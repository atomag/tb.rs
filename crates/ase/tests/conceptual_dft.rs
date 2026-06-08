use ase::{
    ConceptualDft, CondensedFukui, OrbitalComposition, OrbitalCompositionMethod,
    OrbitalWeightedFukui,
};
use mctc::env::Real;
use ndarray::{array, Array1, Array2};
use tblite::wavefunction::Wavefunction;

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn global_conceptual_dft_descriptors_follow_finite_difference_definitions() -> ase::Result<()> {
    let descriptors = ConceptualDft::from_energies(-10.0, -9.5, -10.2)?;

    assert_close(descriptors.ionization_potential_ev, 0.5, 1.0e-12);
    assert_close(descriptors.electron_affinity_ev, 0.2, 1.0e-12);
    assert_close(descriptors.electronegativity_ev, 0.35, 1.0e-12);
    assert_close(descriptors.chemical_potential_ev, -0.35, 1.0e-12);
    assert_close(descriptors.chemical_hardness_ev, 0.3, 1.0e-12);
    assert_close(descriptors.softness_ev_inv, 1.0 / 0.3, 1.0e-12);
    assert_close(
        descriptors.electrophilicity_ev,
        0.35 * 0.35 / (2.0 * 0.3),
        1.0e-12,
    );
    Ok(())
}

#[test]
fn condensed_fukui_uses_charge_differences_for_nucleophilic_and_electrophilic_attack(
) -> ase::Result<()> {
    let fukui = CondensedFukui::from_charges(&[0.0, 0.0], &[0.7, 0.3], &[-0.2, -0.8])?;

    assert_close(fukui.f_plus[0], 0.2, 1.0e-12);
    assert_close(fukui.f_plus[1], 0.8, 1.0e-12);
    assert_close(fukui.f_minus[0], 0.7, 1.0e-12);
    assert_close(fukui.f_minus[1], 0.3, 1.0e-12);
    assert_close(fukui.dual_descriptor[0], -0.5, 1.0e-12);
    assert_close(fukui.dual_descriptor[1], 0.5, 1.0e-12);
    Ok(())
}

#[test]
fn orbital_weighted_fukui_uses_homo_and_lumo_atom_composition() -> ase::Result<()> {
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.coeff = vec![array![[1.0, 0.0], [0.0, 1.0]]];
    wfn.emo = vec![Array1::from_vec(vec![-0.5, 0.1])];
    wfn.focc = vec![Array1::from_vec(vec![2.0, 0.0])];
    wfn.ao_to_atom = vec![0, 1];
    wfn.ao_to_shell = vec![0, 1];
    wfn.shell_to_atom = vec![0, 1];
    let composition = OrbitalComposition::from_wavefunction_atoms(
        &wfn,
        &Array2::eye(2),
        OrbitalCompositionMethod::Mulliken,
    )?;

    let fukui = OrbitalWeightedFukui::from_homo_lumo(&composition, 0, 0, 0, 1)?;

    assert_close(fukui.f_minus[0], 1.0, 1.0e-12);
    assert_close(fukui.f_minus[1], 0.0, 1.0e-12);
    assert_close(fukui.f_plus[0], 0.0, 1.0e-12);
    assert_close(fukui.f_plus[1], 1.0, 1.0e-12);
    assert_close(fukui.dual_descriptor[0], -1.0, 1.0e-12);
    assert_close(fukui.dual_descriptor[1], 1.0, 1.0e-12);
    Ok(())
}
