use mctc::io::{Element, Structure};
use stda::{ResponseInput, StdaOrbitals, StdaSpinState};
use tb::properties::{
    ExcitationMethod as M, ExcitationRequest, TransitionResponseMethod as R,
    TransitionResponseRequest,
};
use tb::xtb::{Gfn2, Gxtb, ScfOptions};

fn water() -> Structure {
    Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 1.432336, 1.107152].into(),
            [0.0, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap()
}
fn spectrum(method: M) -> ExcitationRequest {
    ExcitationRequest {
        method,
        nstates: 3,
        include_transition_vectors: true,
    }
}
fn response(method: R, frequency: f64) -> TransitionResponseRequest {
    TransitionResponseRequest {
        method,
        nstates: 3,
        frequencies_ev: vec![0.0, frequency],
    }
}

#[test]
fn prepared_response_reuses_products_and_invalidates_replaced_owners() {
    // repeated spectrum sos and frequencies reuse prepared products
    {
        for open in [false, true] {
            let mut structure = water();
            if open {
                structure.total_charge = 1.0;
                structure.num_unpaired = 1;
            }
            let input = stda::prepare_xtb_ground_state(&structure).unwrap();
            let mut prepared = input.prepare(&structure).unwrap();
            let reference = input.spectrum(&structure, spectrum(M::StdaXtb)).unwrap();
            let first = prepared.spectrum(spectrum(M::StdaXtb)).unwrap();
            assert_eq!(first, reference);
            let mut owned = prepared.spectrum(spectrum(M::StdaXtb)).unwrap();
            owned.states[0].energy_ev += 10.0;
            assert_eq!(prepared.spectrum(spectrum(M::StdaXtb)).unwrap(), reference);
            let mut scratch = None;
            for iteration in 0..5 {
                let frequency = 0.3 + 0.03 * iteration as f64;
                let req = response(R::StdaXtbSos, frequency);
                assert_eq!(
                    prepared.transition_response(req.clone()).unwrap(),
                    input.transition_response(&structure, req).unwrap()
                );
                if !open {
                    let req = response(R::StdaXtbLinearResponse, frequency);
                    assert_eq!(
                        prepared.transition_response(req.clone()).unwrap(),
                        input.transition_response(&structure, req).unwrap()
                    );
                    let stats = prepared.stats();
                    if let Some((allocations, bytes)) = scratch {
                        assert_eq!(stats.scratch_allocations, allocations);
                        assert_eq!(stats.scratch_bytes, bytes);
                    } else {
                        scratch = Some((stats.scratch_allocations, stats.scratch_bytes));
                    }
                    assert_eq!(stats.inverse_builds, 1);
                    assert_eq!(stats.linear_builds, 1);
                } else {
                    assert!(prepared
                        .transition_response(response(R::StdaXtbLinearResponse, frequency))
                        .is_err());
                }
                assert_eq!(prepared.stats().overlap_builds, 1);
                assert_eq!(prepared.stats().lowdin_builds, 1);
                assert_eq!(prepared.stats().spectrum_builds, 1);
            }
            let stats = prepared.stats();
            assert!(prepared
                .transition_response(response(R::StdaXtbSos, f64::NAN))
                .is_err());
            assert!(prepared.spectrum(spectrum(M::StdaGxtb)).is_err());
            assert_eq!(prepared.stats(), stats);
        }
    }
    // state model basis and geometry replacements invalidate exact owners
    {
        let structure = water();
        let options = ScfOptions::default();
        let mut gxtb = Gxtb::default().prepare(structure.clone()).unwrap();
        assert!(gxtb.energy(&options).unwrap().convergence.converged);
        let original =
            stda::prepare_gxtb_response(&structure, gxtb.basis(), gxtb.state().unwrap().unwrap())
                .unwrap();
        let StdaSpinState::Closed(channel) = original.orbitals() else {
            panic!("closed water")
        };
        let mut energies = channel.energies_hartree().clone();
        for (energy, &occupation) in energies.iter_mut().zip(channel.occupations()) {
            if occupation < 1.0e-6 {
                *energy += 0.02;
            }
        }
        let changed_state = ResponseInput::new(
            M::StdaGxtb,
            original.basis(),
            StdaSpinState::Closed(StdaOrbitals::borrowed(
                channel.coefficients(),
                &energies,
                channel.occupations(),
            )),
            original.electric_dipoles(),
        )
        .unwrap();
        let changed_model = ResponseInput::new(
            M::StdaXtb,
            original.basis(),
            StdaSpinState::Closed(StdaOrbitals::borrowed(
                channel.coefficients(),
                &energies,
                channel.occupations(),
            )),
            original.electric_dipoles(),
        )
        .unwrap();
        let mut gfn2 = Gfn2::default().prepare(structure.clone()).unwrap();
        let energy = gfn2.energy(&options).unwrap();
        assert!(energy.convergence.converged);
        let changed_basis =
            stda::prepare_gfn2_response(&gfn2, energy.convergence, M::StdaXtb).unwrap();
        let mut moved = structure.clone();
        moved.positions[0].x += 0.05;
        let moved_input = stda::prepare_xtb_ground_state(&moved).unwrap();
        let mut prepared = original.prepare(&structure).unwrap();
        let initial = prepared.spectrum(spectrum(M::StdaGxtb)).unwrap();
        prepared
            .transition_response(response(R::StdaGxtbLinearResponse, 0.4))
            .unwrap();
        prepared.replace_input(&changed_state).unwrap();
        assert_eq!(prepared.stats().overlap_builds, 1);
        let changed = prepared.spectrum(spectrum(M::StdaGxtb)).unwrap();
        assert_ne!(changed.states[0].energy_ev, initial.states[0].energy_ev);
        assert_eq!(
            changed,
            changed_state
                .spectrum(&structure, spectrum(M::StdaGxtb))
                .unwrap()
        );
        prepared.replace_input(&changed_model).unwrap();
        assert_eq!(prepared.stats().overlap_builds, 1);
        assert_eq!(
            prepared.spectrum(spectrum(M::StdaXtb)).unwrap(),
            changed_model
                .spectrum(&structure, spectrum(M::StdaXtb))
                .unwrap()
        );
        prepared.replace_input(&changed_basis).unwrap();
        assert_eq!(prepared.stats().overlap_builds, 2);
        assert_eq!(
            prepared.spectrum(spectrum(M::StdaXtb)).unwrap(),
            changed_basis
                .spectrum(&structure, spectrum(M::StdaXtb))
                .unwrap()
        );
        let before_error = prepared.stats();
        let before_result = prepared.spectrum(spectrum(M::StdaXtb)).unwrap();
        let mut invalid = structure.clone();
        invalid.positions[0].x = f64::NAN;
        assert!(prepared.replace_geometry(&moved_input, &invalid).is_err());
        assert_eq!(prepared.stats(), before_error);
        assert_eq!(
            prepared.spectrum(spectrum(M::StdaXtb)).unwrap(),
            before_result
        );
        prepared.replace_geometry(&moved_input, &moved).unwrap();
        assert_eq!(prepared.stats().overlap_builds, 3);
        assert_eq!(prepared.stats().lowdin_builds, 3);
        assert_eq!(prepared.structure().positions, moved.positions);
        assert_eq!(
            prepared.spectrum(spectrum(M::StdaXtb)).unwrap(),
            moved_input.spectrum(&moved, spectrum(M::StdaXtb)).unwrap()
        );
    }
}

#[test]
fn gfn2_provider_is_explicit_convergence_checked_and_borrows_both_spin_layouts() {
    for (unpaired, spin_polarized) in [(0, false), (1, false), (1, true)] {
        let mut structure = water();
        structure.total_charge = unpaired as f64;
        structure.num_unpaired = unpaired;
        let method = if spin_polarized {
            Gfn2::default().with_spin_polarization()
        } else {
            Gfn2::default()
        };
        let mut calculation = method.prepare(structure.clone()).unwrap();
        let energy = calculation.energy(&ScfOptions::default()).unwrap();
        assert!(energy.convergence.converged);
        let state = calculation.state().unwrap();
        let mut unconverged = energy.convergence;
        unconverged.converged = false;
        assert!(stda::prepare_gfn2_response(&calculation, unconverged, M::StdaXtb).is_err());
        assert!(stda::prepare_gfn2_response(&calculation, energy.convergence, M::GxtbTda).is_err());
        for model in [M::StdaXtb, M::StdaGxtb] {
            let input =
                stda::prepare_gfn2_response(&calculation, energy.convergence, model).unwrap();
            match input.orbitals() {
                StdaSpinState::Closed(channel) => {
                    assert_eq!(channel.coefficients().as_ptr(), state.coeff[0].as_ptr())
                }
                StdaSpinState::Open { alpha, beta, .. } => {
                    assert_eq!(alpha.coefficients().as_ptr(), state.coeff[0].as_ptr());
                    assert_eq!(
                        beta.coefficients().as_ptr(),
                        state.coeff[usize::from(spin_polarized)].as_ptr()
                    );
                    assert_eq!(alpha.occupations().as_ptr(), state.focc[0].as_ptr());
                    assert_eq!(beta.occupations().as_ptr(), state.focc[1].as_ptr());
                }
            }
            let mut prepared = input.prepare(&structure).unwrap();
            assert_eq!(
                prepared.spectrum(spectrum(model)).unwrap(),
                input.spectrum(&structure, spectrum(model)).unwrap()
            );
        }
    }
}
