use ase::{Atoms, ExcitationAnalysis, OrbitalComposition, OrbitalCompositionMethod};
use mctc::env::Real;
use ndarray::{array, Array1, Array2};
use tblite::properties::{ExcitationMethod, ExcitationSpectrum, ExcitedState, OrbitalTransition};
use tblite::wavefunction::Wavefunction;

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn localized_composition() -> ase::Result<(Atoms, OrbitalComposition)> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])?;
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
    Ok((atoms, composition))
}

#[test]
fn excitation_analysis_reports_bright_states_dominant_transitions_and_ct() -> ase::Result<()> {
    let (atoms, composition) = localized_composition()?;
    let spectrum = ExcitationSpectrum {
        method: ExcitationMethod::StdaXtb,
        states: vec![
            ExcitedState {
                energy_ev: 1.5,
                oscillator_strength: Some(0.0),
                transition_dipole_au: None,
                dominant_transitions: Vec::new(),
            },
            ExcitedState {
                energy_ev: 2.0,
                oscillator_strength: Some(0.3),
                transition_dipole_au: Some([1.0, 0.0, 0.0]),
                dominant_transitions: vec![OrbitalTransition {
                    spin: None,
                    occupied: 0,
                    virtual_orbital: 1,
                    weight: 0.8,
                }],
            },
        ],
    };

    let analysis = ExcitationAnalysis::from_spectrum(&spectrum, Some(&composition), Some(&atoms))?;

    assert_eq!(analysis.bright_states(0.01).len(), 1);
    let bright = &analysis.states()[1];
    assert_eq!(bright.dominant_transitions[0].occupied, 0);
    assert_eq!(bright.dominant_transitions[0].virtual_orbital, 1);
    assert_close(bright.hole_atom_weights.as_ref().unwrap()[0], 1.0, 1.0e-12);
    assert_close(
        bright.electron_atom_weights.as_ref().unwrap()[1],
        1.0,
        1.0e-12,
    );
    assert_close(bright.charge_transfer_amount.unwrap(), 1.0, 1.0e-12);
    assert_close(bright.charge_transfer_distance_bohr.unwrap(), 2.0, 1.0e-12);
    Ok(())
}
