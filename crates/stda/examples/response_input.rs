//! Standalone response from explicitly borrowed ground-state arrays.
use mctc::io::{Element, Structure};
use stda::{ResponseInput, StdaOrbitals, StdaSpinState};
use tb::properties::{ExcitationMethod, ExcitationRequest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Internal coordinates are in Bohr. xTB4sTDA has its own ground-state path.
    let molecule = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )?;
    let ground = stda::prepare_xtb_ground_state(&molecule)?;
    let StdaSpinState::Closed(orbitals) = ground.orbitals() else {
        return Err("example requires a restricted ground state".into());
    };
    let input = ResponseInput::new(
        ExcitationMethod::StdaXtb,
        ground.basis(),
        StdaSpinState::Closed(StdaOrbitals::borrowed(
            orbitals.coefficients(),
            orbitals.energies_hartree(),
            orbitals.occupations(),
        )),
        ground.electric_dipoles(),
    )?;
    let spectrum = input.spectrum(
        &molecule,
        ExcitationRequest {
            method: ExcitationMethod::StdaXtb,
            nstates: 3,
            include_transition_vectors: true,
        },
    )?;
    for (root, state) in spectrum.states.iter().enumerate() {
        println!(
            "root={} energy_ev={:.10} oscillator_strength={:?}",
            root + 1,
            state.energy_ev,
            state.oscillator_strength
        );
    }
    Ok(())
}
