use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2, ShapeBuilder};
use stda::{ResponseInput, StdaBasis, StdaOrbitals, StdaSpinState};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, PropertyResult, TransitionResponseMethod,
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

fn request(method: ExcitationMethod) -> ExcitationRequest {
    ExcitationRequest {
        method,
        nstates: 3,
        include_transition_vectors: true,
    }
}

fn borrowed<'a>(ground: &'a ResponseInput<'_>) -> StdaSpinState<'a> {
    let borrow = |orbitals: &'a StdaOrbitals<'_>| {
        StdaOrbitals::borrowed(
            orbitals.coefficients(),
            orbitals.energies_hartree(),
            orbitals.occupations(),
        )
    };
    match ground.orbitals() {
        StdaSpinState::Closed(orbitals) => StdaSpinState::Closed(borrow(orbitals)),
        StdaSpinState::Open { alpha, beta, nuhf } => StdaSpinState::Open {
            alpha: borrow(alpha),
            beta: borrow(beta),
            nuhf: *nuhf,
        },
    }
}

#[test]
fn external_xtb_arrays_match_convenience_without_copies() {
    // independent xtb response matches convenience and preserves allocations
    {
        for unpaired in [0, 1] {
            let mut structure = water();
            structure.num_unpaired = unpaired;
            structure.total_charge = unpaired as f64;
            let ground = stda::prepare_xtb_ground_state(&structure).unwrap();
            let input = ResponseInput::new(
                ExcitationMethod::StdaXtb,
                ground.basis(),
                borrowed(&ground),
                ground.electric_dipoles(),
            )
            .unwrap();
            assert!(std::ptr::eq(input.basis(), ground.basis()));
            assert!(std::ptr::eq(
                input.electric_dipoles(),
                ground.electric_dipoles()
            ));
            let actual = input
                .spectrum(&structure, request(ExcitationMethod::StdaXtb))
                .unwrap();
            assert_eq!(
                PropertyResult::Excitations(actual),
                stda::compute_spectrum(&structure, request(ExcitationMethod::StdaXtb)).unwrap(),
            );
            let modes: &[TransitionResponseMethod] = if unpaired == 0 {
                &[
                    TransitionResponseMethod::StdaXtbSos,
                    TransitionResponseMethod::StdaXtbLinearResponse,
                ]
            } else {
                &[TransitionResponseMethod::StdaXtbSos]
            };
            for &method in modes {
                let req = TransitionResponseRequest {
                    method,
                    nstates: 3,
                    frequencies_ev: vec![0.0, 0.4],
                };
                let actual = input.transition_response(&structure, req.clone()).unwrap();
                assert_eq!(
                    PropertyResult::TransitionResponse(actual),
                    stda::compute_transition_response(&structure, req).unwrap()
                );
            }
            match (input.orbitals(), ground.orbitals()) {
                (StdaSpinState::Closed(a), StdaSpinState::Closed(b)) => assert_channel_borrow(a, b),
                (
                    StdaSpinState::Open {
                        alpha: a, beta: b, ..
                    },
                    StdaSpinState::Open {
                        alpha: c, beta: d, ..
                    },
                ) => {
                    assert_channel_borrow(a, c);
                    assert_channel_borrow(b, d);
                }
                _ => panic!("spin representation changed"),
            }
        }
    }
    // column major coefficients are borrowed without repacking
    {
        let structure = water();
        let ground = stda::prepare_xtb_ground_state(&structure).unwrap();
        let StdaSpinState::Closed(channel) = ground.orbitals() else {
            panic!("restricted water")
        };
        let n = ground.basis().nao();
        let column_major = Array2::from_shape_fn((n, n).f(), |index| channel.coefficients()[index]);
        assert!(!column_major.is_standard_layout());
        let input = ResponseInput::new(
            ExcitationMethod::StdaXtb,
            ground.basis(),
            StdaSpinState::Closed(StdaOrbitals::borrowed(
                &column_major,
                channel.energies_hartree(),
                channel.occupations(),
            )),
            ground.electric_dipoles(),
        )
        .unwrap();
        assert_eq!(
            input
                .spectrum(&structure, request(ExcitationMethod::StdaXtb))
                .unwrap(),
            ground
                .spectrum(&structure, request(ExcitationMethod::StdaXtb))
                .unwrap()
        );
        let StdaSpinState::Closed(borrowed) = input.orbitals() else {
            panic!("restricted input")
        };
        assert_eq!(borrowed.coefficients().as_ptr(), column_major.as_ptr());
    }
}

fn assert_channel_borrow(a: &StdaOrbitals<'_>, b: &StdaOrbitals<'_>) {
    assert_eq!(a.coefficients().as_ptr(), b.coefficients().as_ptr());
    assert_eq!(a.energies_hartree().as_ptr(), b.energies_hartree().as_ptr());
    assert_eq!(a.occupations().as_ptr(), b.occupations().as_ptr());
}

#[test]
fn gxtb_adapter_borrows_and_matches_session_spectrum_and_response() {
    let structure = water();
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let energy = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(energy.convergence.converged);
    let state = calculation.state().unwrap().unwrap();
    let original = state.clone();
    let input = stda::prepare_gxtb_response(&structure, calculation.basis(), state).unwrap();
    let StdaSpinState::Closed(channel) = input.orbitals() else {
        panic!("restricted water")
    };
    assert_eq!(channel.coefficients().as_ptr(), state.coeff[0].as_ptr());
    assert_eq!(channel.energies_hartree().as_ptr(), state.emo[0].as_ptr());
    assert_eq!(
        PropertyResult::Excitations(
            input
                .spectrum(&structure, request(ExcitationMethod::StdaGxtb))
                .unwrap()
        ),
        stda::compute_gxtb_spectrum(
            &calculation,
            energy.convergence,
            request(ExcitationMethod::StdaGxtb)
        )
        .unwrap(),
    );
    for method in [
        TransitionResponseMethod::StdaGxtbSos,
        TransitionResponseMethod::StdaGxtbLinearResponse,
    ] {
        let req = TransitionResponseRequest {
            method,
            nstates: 3,
            frequencies_ev: vec![0.0, 0.4],
        };
        assert_eq!(
            PropertyResult::TransitionResponse(
                input.transition_response(&structure, req.clone()).unwrap()
            ),
            stda::compute_gxtb_transition_response(&calculation, energy.convergence, req).unwrap(),
        );
    }
    assert_eq!(state.coeff, original.coeff);
    assert_eq!(state.emo, original.emo);
    assert_eq!(state.focc, original.focc);
    assert_eq!(state.density, original.density);
}

#[test]
fn validates_external_arrays_and_request_before_solving() {
    let structure = water();
    let ground = stda::prepare_xtb_ground_state(&structure).unwrap();
    let n = ground.basis().nao();
    let coefficients = Array2::eye(n);
    let energies = Array1::zeros(n);
    let occ = Array1::zeros(n);
    let short = Array1::zeros(n - 1);
    let invalid_occ = Array1::from_elem(n, 3.0);
    let nan_energies = Array1::from_elem(n, f64::NAN);
    let wrong_coefficients = Array2::zeros((n, n - 1));
    for (coeff, energy, occupation) in [
        (&coefficients, &short, &occ),
        (&wrong_coefficients, &energies, &occ),
        (&coefficients, &energies, &invalid_occ),
        (&coefficients, &nan_energies, &occ),
    ] {
        assert!(ResponseInput::new(
            ExcitationMethod::StdaXtb,
            ground.basis(),
            StdaSpinState::Closed(StdaOrbitals::borrowed(coeff, energy, occupation)),
            ground.electric_dipoles(),
        )
        .is_err());
    }
    let bad_dipoles = std::array::from_fn(|_| Array2::zeros((n, n - 1)));
    assert!(ResponseInput::new(
        ExcitationMethod::StdaXtb,
        ground.basis(),
        borrowed(&ground),
        &bad_dipoles
    )
    .is_err());
    let nan_dipoles = std::array::from_fn(|_| Array2::from_elem((n, n), f64::NAN));
    assert!(ResponseInput::new(
        ExcitationMethod::StdaXtb,
        ground.basis(),
        borrowed(&ground),
        &nan_dipoles
    )
    .is_err());
    let input = ResponseInput::new(
        ExcitationMethod::StdaXtb,
        ground.basis(),
        borrowed(&ground),
        ground.electric_dipoles(),
    )
    .unwrap();
    assert!(input
        .spectrum(&structure, request(ExcitationMethod::StdaGxtb))
        .is_err());
    let mut empty = request(ExcitationMethod::StdaXtb);
    empty.nstates = 0;
    assert!(input.spectrum(&structure, empty).is_err());
    for frequencies_ev in [vec![], vec![-1.0], vec![f64::NAN], vec![f64::INFINITY]] {
        assert!(input
            .transition_response(
                &structure,
                TransitionResponseRequest {
                    method: TransitionResponseMethod::StdaXtbSos,
                    nstates: 3,
                    frequencies_ev,
                }
            )
            .is_err());
    }
    let mut invalid_structure = structure.clone();
    invalid_structure.positions.pop();
    assert!(input
        .spectrum(&invalid_structure, request(ExcitationMethod::StdaXtb))
        .is_err());

    // Malformed AO maps and prepared inputs for different elements.
    let calculation = Gfn2::default().prepare(structure.clone()).unwrap();
    let mut bad = calculation.basis().clone();
    bad.nao -= 1;
    bad.ao2at.pop();
    bad.ao2sh.pop();
    assert!(StdaBasis::from_basis_set(&bad).is_err());
    let mut wrong = structure;
    wrong.elements[0] = Element::C;
    assert!(ground.prepare(&wrong).is_err());
}
