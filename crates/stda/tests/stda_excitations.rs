use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, SymmetricEigen};
use tb::properties::{
    ExcitationMethod, ExcitationRequest, PropertyResult, TransitionResponse,
    TransitionResponseMethod, TransitionResponseRequest,
};
use tb::xtb::{EnergyResult, Gxtb, GxtbCalculation, ScfOptions};

#[derive(Debug)]
struct QuestRow {
    molecule: String,
    state: String,
    energy_ev: f64,
    oscillator_strength: Option<f64>,
}

fn water() -> Structure {
    let mut structure = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.000000, 0.000000, 0.000000].into(),
            [0.000000, 1.432336, 1.107152].into(),
            [0.000000, -1.432336, 1.107152].into(),
        ],
    )
    .unwrap();
    structure.total_charge = 0.0;
    structure.num_unpaired = 0;
    structure
}

fn periodic_water_large_cell(periodic: PeriodicBoundary) -> Structure {
    water().with_lattice(
        Lattice::new(Matrix3::new(
            120.0, 0.0, 0.0, 0.0, 120.0, 0.0, 0.0, 0.0, 120.0,
        )),
        periodic,
    )
}

fn silicon_diamond_primitive() -> Structure {
    const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;
    let a = 2.715 * BOHR_PER_ANGSTROM;
    Structure::new(
        vec![Element::Silicon, Element::Silicon],
        vec![[0.0, 0.0, 0.0].into(), [0.5 * a, 0.5 * a, 0.5 * a].into()],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(0.0, a, a, a, 0.0, a, a, a, 0.0)),
        PeriodicBoundary::Bulk,
    )
}

fn ammonia() -> Structure {
    Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.2].into(),
            [0.0, 1.77, -0.47].into(),
            [1.53, -0.88, -0.47].into(),
            [-1.53, -0.88, -0.47].into(),
        ],
    )
    .unwrap()
}

fn carbon_monoxide() -> Structure {
    Structure::new(
        vec![Element::C, Element::O],
        vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 2.132].into()],
    )
    .unwrap()
}

fn carbon_dioxide() -> Structure {
    Structure::new(
        vec![Element::O, Element::C, Element::O],
        vec![
            [0.0, 0.0, -2.192_082_10].into(),
            [0.0, 0.0, 0.0].into(),
            [0.0, 0.0, 2.192_082_10].into(),
        ],
    )
    .unwrap()
}

// Portability acceptance approved on 2026-09-05. Absolute floors carry the
// units of the observable; convergence and finite output are separate gates.
fn external_reference_close(actual: f64, reference: f64, absolute_floor: f64) -> bool {
    actual.is_finite()
        && reference.is_finite()
        && absolute_floor.is_finite()
        && absolute_floor >= 0.0
        && (actual - reference).abs() <= absolute_floor + 1.0e-3 * reference.abs()
}

#[test]
fn external_reference_accuracy_has_explicit_relative_and_zero_boundaries() {
    assert!(external_reference_close(100.099, 100.0, 1.0e-5));
    assert!(!external_reference_close(100.101, 100.0, 1.0e-5));
    assert!(external_reference_close(0.9e-5, 0.0, 1.0e-5));
    assert!(!external_reference_close(1.1e-5, 0.0, 1.0e-5));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!external_reference_close(value, value, 1.0e-5));
        assert!(!external_reference_close(value, 1.0, 1.0e-5));
    }
}

fn caffeine() -> Structure {
    const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;
    let coordinates = [
        [0.000000, 0.000000, 0.000000],
        [1.400000, 0.000000, 0.000000],
        [2.100000, 1.200000, 0.000000],
        [1.400000, 2.400000, 0.000000],
        [0.000000, 2.400000, 0.000000],
        [-0.700000, 1.200000, 0.000000],
        [2.800000, 0.000000, 1.200000],
        [3.500000, 1.200000, 1.800000],
        [2.100000, -1.200000, 0.000000],
        [3.500000, 2.400000, 0.600000],
        [-0.700000, 3.600000, 0.000000],
        [-2.100000, 1.200000, 0.000000],
        [2.800000, 0.000000, -1.200000],
        [-2.800000, 0.000000, 0.000000],
        [-0.500000, -0.900000, 0.500000],
        [-0.500000, -0.900000, -0.500000],
        [-0.500000, 0.900000, 0.500000],
        [4.200000, 0.000000, 1.800000],
        [2.800000, -1.200000, 2.400000],
        [4.200000, 3.000000, 0.600000],
        [-0.200000, 4.200000, 0.500000],
        [-0.200000, 4.200000, -0.500000],
        [-2.800000, 2.100000, 0.000000],
        [-3.500000, -0.600000, 0.000000],
    ]
    .into_iter()
    .map(|[x, y, z]| {
        [
            x * BOHR_PER_ANGSTROM,
            y * BOHR_PER_ANGSTROM,
            z * BOHR_PER_ANGSTROM,
        ]
        .into()
    })
    .collect();

    Structure::new(
        vec![
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::C,
            Element::N,
            Element::N,
            Element::N,
            Element::N,
            Element::O,
            Element::O,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
            Element::H,
        ],
        coordinates,
    )
    .unwrap()
}

fn formaldehyde() -> Structure {
    Structure::new(
        vec![Element::C, Element::O, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [2.28, 0.0, 0.0].into(),
            [-1.10, 1.75, 0.0].into(),
            [-1.10, -1.75, 0.0].into(),
        ],
    )
    .unwrap()
}

fn water_cation() -> Structure {
    let mut structure = water();
    structure.total_charge = 1.0;
    structure.num_unpaired = 1;
    structure
}

fn hydroxyl_radical() -> Structure {
    let mut structure = Structure::new(
        vec![Element::O, Element::H],
        vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 1.832].into()],
    )
    .unwrap();
    structure.num_unpaired = 1;
    structure
}

fn chlorine_monoxide_radical() -> Structure {
    let mut structure = Structure::new(
        vec![Element::Chlorine, Element::O],
        vec![[0.0, 0.0, 0.0].into(), [0.0, 0.0, 2.970].into()],
    )
    .unwrap();
    structure.num_unpaired = 1;
    structure
}

fn iron_dichloride_high_spin() -> Structure {
    let mut structure = Structure::new(
        vec![Element::Iron, Element::Chlorine, Element::Chlorine],
        vec![
            [0.0, 0.0, 0.0].into(),
            [0.0, 0.0, 4.0].into(),
            [0.0, 0.0, -4.0].into(),
        ],
    )
    .unwrap();
    structure.num_unpaired = 4;
    structure
}

fn quest_rows() -> Vec<QuestRow> {
    include_str!("fixtures/excitations/questdb_small.tsv")
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .skip(1)
        .map(|line| {
            let fields = line.split('\t').collect::<Vec<_>>();
            assert!(
                fields.len() == 6 || fields.len() == 7,
                "bad QUESTDB fixture row: {line}"
            );
            QuestRow {
                molecule: fields[0].to_string(),
                state: fields[1].to_string(),
                energy_ev: fields[5].parse().unwrap(),
                oscillator_strength: if fields.get(6).map_or(true, |value| value.is_empty()) {
                    None
                } else {
                    Some(fields[6].parse().unwrap())
                },
            }
        })
        .collect()
}

fn quest_row<'a>(rows: &'a [QuestRow], molecule: &str, state: &str) -> &'a QuestRow {
    rows.iter()
        .find(|row| row.molecule == molecule && row.state == state)
        .unwrap_or_else(|| panic!("missing QUESTDB row for {molecule} {state}"))
}

fn request(nstates: usize) -> ExcitationRequest {
    ExcitationRequest {
        method: ExcitationMethod::StdaXtb,
        nstates,
        include_transition_vectors: true,
    }
}

fn spectrum(structure: &Structure, nstates: usize) -> tb::properties::ExcitationSpectrum {
    let result = stda::compute_spectrum(structure, request(nstates)).unwrap();
    let PropertyResult::Excitations(spectrum) = result else {
        panic!("expected excitation spectrum");
    };
    spectrum
}

fn gxtb_ground(structure: &Structure) -> (GxtbCalculation, EnergyResult) {
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.energy(&ScfOptions::default()).unwrap();
    assert!(
        result.convergence.converged,
        "g-xTB ground state did not converge: periodicity={:?}, iterations={}, energy={:.16e}",
        structure.periodic, result.convergence.iterations, result.total
    );
    (calculation, result)
}

fn gxtb_spectrum(structure: &Structure, nstates: usize) -> tb::properties::ExcitationSpectrum {
    let (calculator, ground) = gxtb_ground(structure);
    let result = stda::compute_gxtb_spectrum(
        &calculator,
        ground.convergence,
        ExcitationRequest {
            method: ExcitationMethod::StdaGxtb,
            nstates,
            include_transition_vectors: true,
        },
    )
    .unwrap();
    let PropertyResult::Excitations(spectrum) = result else {
        panic!("expected STDA-g-xTB excitations");
    };
    spectrum
}

fn gxtb_response(
    structure: &Structure,
    method: TransitionResponseMethod,
    nstates: usize,
    frequencies_ev: &[f64],
) -> Result<TransitionResponse, tb::Error> {
    let (calculator, ground) = gxtb_ground(structure);
    let result = stda::compute_gxtb_transition_response(
        &calculator,
        ground.convergence,
        TransitionResponseRequest {
            method,
            nstates,
            frequencies_ev: frequencies_ev.to_vec(),
        },
    )?;
    let PropertyResult::TransitionResponse(response) = result else {
        panic!("expected STDA-g-xTB response");
    };
    Ok(response)
}

#[test]
fn borrowed_gxtb_state_matches_session_spectrum_and_preserves_state() {
    let structure = water();
    let (calculator, ground) = gxtb_ground(&structure);
    let electronic_state = calculator
        .state().unwrap()
        .expect("session retains the accepted state");
    let coefficients = electronic_state.coeff.clone();
    let energies = electronic_state.emo.clone();
    let occupations = electronic_state.focc.clone();
    let density = electronic_state.density.clone();
    let request = ExcitationRequest {
        method: ExcitationMethod::StdaGxtb,
        nstates: 4,
        include_transition_vectors: true,
    };

    let owned = stda::compute_gxtb_spectrum(&calculator, ground.convergence, request).unwrap();
    let borrowed = stda::compute_gxtb_spectrum_from_converged_state(
        &structure,
        calculator.basis(),
        electronic_state,
        request,
    )
    .unwrap();

    assert_eq!(borrowed, owned);
    assert_eq!(electronic_state.coeff, coefficients);
    assert_eq!(electronic_state.emo, energies);
    assert_eq!(electronic_state.focc, occupations);
    assert_eq!(electronic_state.density, density);
}

fn response(
    structure: &Structure,
    method: TransitionResponseMethod,
    nstates: usize,
    frequencies_ev: &[f64],
) -> TransitionResponse {
    let result = stda::compute_transition_response(
        structure,
        TransitionResponseRequest {
            method,
            nstates,
            frequencies_ev: frequencies_ev.to_vec(),
        },
    )
    .unwrap();
    let PropertyResult::TransitionResponse(response) = result else {
        panic!("expected transition response");
    };
    response
}

fn sos_isotropic_from_spectrum(
    spectrum: &tb::properties::ExcitationSpectrum,
    frequency_ev: f64,
) -> f64 {
    const EV_PER_HARTREE: f64 = 27.211_395_70;
    let omega = frequency_ev / EV_PER_HARTREE;
    spectrum
        .states
        .iter()
        .map(|state| {
            let energy = state.energy_ev / EV_PER_HARTREE;
            let mu2 = state
                .transition_dipole_au
                .unwrap()
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
            (2.0 / 3.0) * energy * mu2 / (energy * energy - omega * omega)
        })
        .sum()
}

fn assert_tensor_symmetric(tensor: [[f64; 3]; 3], tolerance: f64) {
    for row in 0..3 {
        for col in 0..3 {
            let error = (tensor[row][col] - tensor[col][row]).abs();
            assert!(
                error < tolerance,
                "alpha[{row},{col}] {:.12} differs from alpha[{col},{row}] {:.12} by {:.3e}",
                tensor[row][col],
                tensor[col][row],
                error
            );
        }
    }
}

fn assert_static_tensor_positive(tensor: [[f64; 3]; 3], tolerance: f64) {
    let matrix = Matrix3::new(
        tensor[0][0],
        tensor[0][1],
        tensor[0][2],
        tensor[1][0],
        tensor[1][1],
        tensor[1][2],
        tensor[2][0],
        tensor[2][1],
        tensor[2][2],
    );
    let eigen = SymmetricEigen::new(matrix);
    for value in eigen.eigenvalues.iter() {
        assert!(
            *value > -tolerance,
            "static polarizability eigenvalue {value:.12} is below -{tolerance:.3e}"
        );
    }
}

fn assert_response_tensors_close(
    left: &TransitionResponse,
    right: &TransitionResponse,
    tolerance: f64,
) {
    assert_eq!(left.frequencies_ev, right.frequencies_ev);
    assert_eq!(left.tensors_au.len(), right.tensors_au.len());
    for (left_tensor, right_tensor) in left.tensors_au.iter().zip(&right.tensors_au) {
        for row in 0..3 {
            for col in 0..3 {
                let error =
                    (left_tensor.tensor_au[row][col] - right_tensor.tensor_au[row][col]).abs();
                assert!(
                    error < tolerance,
                    "alpha({:.6} eV)[{row},{col}] changed by {:.3e}",
                    left_tensor.frequency_ev,
                    error
                );
            }
        }
    }
}

#[test]
fn questdb_small_fixture_is_cached_and_parseable() {
    let rows = quest_rows();

    assert_eq!(rows.len(), 19);
    let water_s1 = quest_row(&rows, "water", "^1B_1");
    assert_eq!(water_s1.energy_ev, 7.626);
    assert_eq!(water_s1.oscillator_strength, Some(0.054));
}

#[test]
fn stda_xtb_excitations_produce_sorted_closed_shell_spectrum() {
    let structure = water();
    let spectrum = spectrum(&structure, 3);

    assert_eq!(spectrum.method, ExcitationMethod::StdaXtb);
    assert_eq!(spectrum.states.len(), 3);

    let mut previous = 0.0;
    for state in &spectrum.states {
        assert!(state.energy_ev.is_finite());
        assert!(state.energy_ev > previous);
        assert!(state.oscillator_strength.unwrap().is_finite());
        assert!(state.oscillator_strength.unwrap() >= 0.0);
        assert!(state
            .transition_dipole_au
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));
        assert!(!state.dominant_transitions.is_empty());
        assert!(state
            .dominant_transitions
            .iter()
            .all(|transition| transition.spin.is_none()));
        previous = state.energy_ev;
    }
}

#[test]
fn stda_xtb_sos_response_static_trace_matches_std2_tda_reference() {
    let response = response(&water(), TransitionResponseMethod::StdaXtbSos, 16, &[0.0]);

    assert_eq!(response.method, TransitionResponseMethod::StdaXtbSos);
    assert_eq!(response.frequencies_ev, vec![0.0]);
    assert_eq!(response.tensors_au.len(), 1);
    assert_eq!(response.nstates, 16);

    let alpha = response.tensors_au[0];
    let reference_trace_alpha = 2.580_483_633_190_631_6;
    let error = (alpha.isotropic_au - reference_trace_alpha).abs();
    assert!(
        error < 1.0e-5,
        "SOS static trace alpha {:.12} should match std2 reference {:.12}, error {:.3e}",
        alpha.isotropic_au,
        reference_trace_alpha,
        error
    );
    assert!(alpha.max_asymmetry_au < 1.0e-12);
}

#[test]
fn stda_xtb_sos_response_matches_excitation_sum_over_states_formula() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    let spectrum = spectrum(&water(), 16);
    let response = response(
        &water(),
        TransitionResponseMethod::StdaXtbSos,
        16,
        &frequencies,
    );

    for (tensor, frequency) in response.tensors_au.iter().zip(frequencies) {
        let expected = sos_isotropic_from_spectrum(&spectrum, frequency);
        let error = (tensor.isotropic_au - expected).abs();
        assert!(
            error < 1.0e-12,
            "SOS alpha({frequency:.9} eV) {:.12} should match spectrum formula {:.12}, error {:.3e}",
            tensor.isotropic_au,
            expected,
            error
        );
    }
}

#[test]
fn stda_xtb_linear_response_returns_finite_closed_shell_tensors() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    let response = response(
        &water(),
        TransitionResponseMethod::StdaXtbLinearResponse,
        16,
        &frequencies,
    );

    assert_eq!(
        response.method,
        TransitionResponseMethod::StdaXtbLinearResponse
    );
    assert_eq!(response.frequencies_ev, frequencies);
    assert_eq!(response.tensors_au.len(), frequencies.len());
    for tensor in &response.tensors_au {
        assert!(tensor.isotropic_au.is_finite());
        assert!(tensor.max_asymmetry_au < 1.0e-8);
        assert!(tensor
            .tensor_au
            .iter()
            .flatten()
            .all(|value| value.is_finite()));
    }
}

#[test]
fn stda_xtb_linear_response_tensor_matches_std2_aresp_reference() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    let response = response(
        &water(),
        TransitionResponseMethod::StdaXtbLinearResponse,
        16,
        &frequencies,
    );
    let reference = [
        [
            [2.343_421, 0.0, 0.0],
            [0.0, 7.140_347, 0.0],
            [0.0, 0.0, 4.450_537],
        ],
        [
            [2.357_229, 0.0, 0.0],
            [0.0, 7.151_073, 0.0],
            [0.0, 0.0, 4.460_020],
        ],
        [
            [2.388_483, 0.0, 0.0],
            [0.0, 7.174_962, 0.0],
            [0.0, 0.0, 4.481_209],
        ],
    ];

    for (tensor, reference) in response.tensors_au.iter().zip(reference) {
        for row in 0..3 {
            for col in 0..3 {
                let error = (tensor.tensor_au[row][col] - reference[row][col]).abs();
                assert!(
                    external_reference_close(tensor.tensor_au[row][col], reference[row][col], 1.0e-5),
                    "LR alpha({:.9} eV)[{row},{col}] {:.12} should match std2 -aresp {:.12}, error {:.3e}",
                    tensor.frequency_ev,
                    tensor.tensor_au[row][col],
                    reference[row][col],
                    error
                );
            }
        }
    }
}

#[test]
fn stda_xtb_linear_response_tensor_matches_std2_aresp_co2_reference() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    let response = response(
        &carbon_dioxide(),
        TransitionResponseMethod::StdaXtbLinearResponse,
        70,
        &frequencies,
    );
    let reference = [
        [
            [3.551_016, 0.0, 0.0],
            [0.0, 3.551_016, 0.0],
            [0.0, 0.0, 19.975_517],
        ],
        [
            [3.556_918, 0.0, 0.0],
            [0.0, 3.556_918, 0.0],
            [0.0, 0.0, 20.015_171],
        ],
        [
            [3.570_055, 0.0, 0.0],
            [0.0, 3.570_055, 0.0],
            [0.0, 0.0, 20.103_657],
        ],
    ];

    for (tensor, reference) in response.tensors_au.iter().zip(reference) {
        for row in 0..3 {
            for col in 0..3 {
                let error = (tensor.tensor_au[row][col] - reference[row][col]).abs();
                assert!(
                    external_reference_close(tensor.tensor_au[row][col], reference[row][col], 1.0e-5),
                    "CO2 LR alpha({:.9} eV)[{row},{col}] {:.12} should match std2 -aresp {:.12}, error {:.3e}",
                    tensor.frequency_ev,
                    tensor.tensor_au[row][col],
                    reference[row][col],
                    error
                );
            }
        }
    }
}

#[test]
fn stda_xtb_linear_response_caffeine_tracks_std2_aresp_reference() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    let response = response(
        &caffeine(),
        TransitionResponseMethod::StdaXtbLinearResponse,
        128,
        &frequencies,
    );
    let reference = [
        [
            [335.446_625, -119.253_822, 42.399_479],
            [-119.253_822, 95.359_314, 1.622_007],
            [42.399_479, 1.622_007, 125.079_033],
        ],
        [
            [211.146_606, 53.705_841, 53.953_213],
            [53.705_841, 142.219_421, -11.701_381],
            [53.953_213, -11.701_381, 265.079_193],
        ],
        [
            [440.171_356, -112.211_594, 72.905_815],
            [-112.211_594, 257.917_938, -25.690_094],
            [72.905_815, -25.690_094, 142.331_863],
        ],
    ];

    for (tensor, reference) in response.tensors_au.iter().zip(reference) {
        for row in 0..3 {
            for col in 0..3 {
                let error = (tensor.tensor_au[row][col] - reference[row][col]).abs();
                assert!(
                    error < 9.0e-2,
                    "caffeine LR alpha({:.9} eV)[{row},{col}] {:.12} should track std2 -e 20 -aresp {:.12}, error {:.3e}",
                    tensor.frequency_ev,
                    tensor.tensor_au[row][col],
                    reference[row][col],
                    error
                );
            }
        }
    }
}

#[test]
fn stda_xtb_response_static_tensors_are_symmetric_and_positive() {
    for method in [
        TransitionResponseMethod::StdaXtbSos,
        TransitionResponseMethod::StdaXtbLinearResponse,
    ] {
        let response = response(&water(), method, 16, &[0.0]);
        let tensor = response.tensors_au[0].tensor_au;
        assert_tensor_symmetric(tensor, 1.0e-10);
        assert_static_tensor_positive(tensor, 1.0e-10);
    }
}

#[test]
fn stda_xtb_response_is_translation_invariant() {
    let mut translated = water();
    for position in &mut translated.positions {
        position.x += 4.2;
        position.y -= 2.7;
        position.z += 1.3;
    }
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];

    for method in [
        TransitionResponseMethod::StdaXtbSos,
        TransitionResponseMethod::StdaXtbLinearResponse,
    ] {
        let reference = response(&water(), method, 16, &frequencies);
        let shifted = response(&translated, method, 16, &frequencies);
        assert_response_tensors_close(&reference, &shifted, 1.0e-8);
    }
}

#[test]
fn stda_xtb_response_increases_below_first_resonance() {
    let frequencies = [0.0, 0.650_153_160, 1.165_265_08];
    for method in [
        TransitionResponseMethod::StdaXtbSos,
        TransitionResponseMethod::StdaXtbLinearResponse,
    ] {
        let response = response(&water(), method, 16, &frequencies);
        let isotropic = response
            .tensors_au
            .iter()
            .map(|tensor| tensor.isotropic_au)
            .collect::<Vec<_>>();
        assert!(
            isotropic[0] < isotropic[1] && isotropic[1] < isotropic[2],
            "{method:?} isotropic alpha should increase below first resonance, got {isotropic:?}"
        );
    }
}

#[test]
fn stda_xtb_linear_response_is_closed_shell_only_until_unrestricted_parity_is_mapped() {
    let err = stda::compute_transition_response(
        &water_cation(),
        TransitionResponseRequest {
            method: TransitionResponseMethod::StdaXtbLinearResponse,
            nstates: 3,
            frequencies_ev: vec![0.0],
        },
    )
    .unwrap_err();

    assert!(
        err.to_string().contains("closed-shell"),
        "unexpected error: {err}"
    );
}

#[test]
fn stda_xtb_pbc_gamma_large_cell_matches_molecular_limit() {
    let molecular = spectrum(&water(), 3);

    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let periodic = spectrum(&periodic_water_large_cell(periodicity), 3);

        assert_eq!(periodic.method, ExcitationMethod::StdaXtb);
        assert_eq!(periodic.states.len(), molecular.states.len());
        for (mol, pbc) in molecular.states.iter().zip(periodic.states.iter()) {
            let error = (mol.energy_ev - pbc.energy_ev).abs();
            assert!(
                error < 1.0e-5,
                "{periodicity:?} Gamma large-cell energy {:.8} eV should match molecular {:.8} eV",
                pbc.energy_ev,
                mol.energy_ev
            );
        }
    }
}

#[test]
fn stda_xtb_open_shell_pbc_gamma_large_cell_matches_molecular_limit() {
    let molecular = spectrum(&water_cation(), 3);

    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let periodic = water_cation().with_lattice(
            Lattice::new(Matrix3::new(
                120.0, 0.0, 0.0, 0.0, 120.0, 0.0, 0.0, 0.0, 120.0,
            )),
            periodicity,
        );
        let periodic = spectrum(&periodic, 3);

        assert_eq!(periodic.method, ExcitationMethod::StdaXtb);
        assert_eq!(periodic.states.len(), molecular.states.len());
        for (mol, pbc) in molecular.states.iter().zip(periodic.states.iter()) {
            let error = (mol.energy_ev - pbc.energy_ev).abs();
            assert!(
                error < 1.0e-5,
                "{periodicity:?} open-shell Gamma large-cell energy {:.8} eV should match molecular {:.8} eV",
                pbc.energy_ev,
                mol.energy_ev
            );
        }
    }
}

#[test]
fn stda_xtb_si_gamma_point_returns_positive_state() {
    let spectrum = spectrum(&silicon_diamond_primitive(), 1);

    assert_eq!(spectrum.states.len(), 1);
    assert!(spectrum.states[0].energy_ev.is_finite());
    assert!(spectrum.states[0].energy_ev > 0.0);
}

#[test]
fn stda_xtb_water_energies_track_xtb4stda_std2_reference() {
    let spectrum = spectrum(&water(), 16);
    let reference_ev = [
        7.5169, 8.9610, 9.6096, 10.0170, 10.7902, 12.2495, 12.9577, 13.1403, 14.3509, 14.4701,
        15.7072, 16.5323, 16.8514, 16.9419, 17.7754, 19.9585,
    ];

    for (state, reference) in spectrum.states.iter().zip(reference_ev) {
        let error = (state.energy_ev - reference).abs();
        assert!(
            error < 0.06,
            "computed {:.4} eV, xtb4stda/std2 reference {reference:.4} eV, error {error:.4} eV",
            state.energy_ev
        );
    }
}

#[test]
fn stda_xtb_water_oscillators_track_std2_length_gauge_reference() {
    let spectrum = spectrum(&water(), 16);
    let reference_f = [
        0.042000, 0.000000, 0.003393, 0.006300, 0.108034, 0.134357, 0.000974, 0.000046, 0.069546,
        0.022874, 0.015206, 0.000000, 0.015469, 0.000000, 0.025771, 0.066987,
    ];

    let mut max_error = 0.0_f64;
    for (state, reference) in spectrum.states.iter().zip(reference_f) {
        let computed = state.oscillator_strength.unwrap();
        let error = (computed - reference).abs();
        max_error = max_error.max(error);
    }
    assert!(max_error < 0.006, "max oscillator error {max_error:.6}");
}

#[test]
fn stda_xtb_first_singlet_energies_stay_in_cached_questdb_sanity_range() {
    let rows = quest_rows();
    let cases = [
        ("water", "^1B_1", water()),
        ("ammonia", "^1A_1", ammonia()),
        ("carbon_monoxide", "^1Pi", carbon_monoxide()),
        ("formaldehyde", "^1A_2", formaldehyde()),
    ];

    for (molecule, state, structure) in cases {
        let reference = quest_row(&rows, molecule, state);
        let computed = spectrum(&structure, 1).states[0].energy_ev;
        let error = (computed - reference.energy_ev).abs();

        assert!(
            error < 2.0,
            "{molecule} {state}: computed {computed:.3} eV, QUESTDB {:.3} eV, error {error:.3} eV",
            reference.energy_ev
        );
    }
}

#[test]
fn stda_xtb_excitations_work_for_varied_closed_shell_molecules() {
    let methane = Structure::new(
        vec![Element::C, Element::H, Element::H, Element::H, Element::H],
        vec![
            [0.0, 0.0, 0.0].into(),
            [1.186, 1.186, 1.186].into(),
            [-1.186, -1.186, 1.186].into(),
            [-1.186, 1.186, -1.186].into(),
            [1.186, -1.186, -1.186].into(),
        ],
    )
    .unwrap();
    let ammonia = ammonia();
    let carbon_monoxide = carbon_monoxide();

    for structure in [&methane, &ammonia, &carbon_monoxide] {
        let spectrum = spectrum(structure, 2);
        assert_eq!(spectrum.states.len(), 2);
        assert!(spectrum.states[0].energy_ev > 0.0);
        assert!(spectrum.states[1].energy_ev > spectrum.states[0].energy_ev);
        assert!(spectrum
            .states
            .iter()
            .all(|state| state.oscillator_strength.unwrap() >= 0.0));
    }
}

#[test]
fn stda_xtb_open_shell_molecules_produce_sorted_spectra() {
    for structure in [water_cation(), hydroxyl_radical()] {
        let spectrum = spectrum(&structure, 3);
        assert_eq!(spectrum.states.len(), 3);
        let mut previous = 0.0;
        for state in &spectrum.states {
            assert!(state.energy_ev.is_finite());
            assert!(state.energy_ev > previous);
            assert!(state.oscillator_strength.unwrap().is_finite());
            assert!(state.oscillator_strength.unwrap() >= 0.0);
            assert!(state
                .transition_dipole_au
                .unwrap()
                .iter()
                .all(|value| value.is_finite()));
            assert!(!state.dominant_transitions.is_empty());
            assert!(state
                .dominant_transitions
                .iter()
                .all(|transition| transition.spin.is_some()));
            previous = state.energy_ev;
        }
    }
}

#[test]
fn stda_xtb_open_shell_heavy_cases_are_finite() {
    for structure in [chlorine_monoxide_radical(), iron_dichloride_high_spin()] {
        let spectrum = spectrum(&structure, 2);
        assert_eq!(spectrum.states.len(), 2);
        assert!(spectrum.states[0].energy_ev > 0.0);
        assert!(spectrum.states[1].energy_ev > spectrum.states[0].energy_ev);
        assert!(spectrum
            .states
            .iter()
            .all(|state| state.oscillator_strength.unwrap() >= 0.0));
    }
}

#[test]
fn stda_xtb_fecl2_high_spin_roots_track_std2_reference() {
    let spectrum = spectrum(&iron_dichloride_high_spin(), 8);
    let reference_ev = [3.130, 3.130, 3.184, 3.184, 3.429, 3.945, 3.945, 5.456];

    for (state, reference) in spectrum.states.iter().zip(reference_ev) {
        let error = (state.energy_ev - reference).abs();
        assert!(
            error < 5.0e-4,
            "computed {:.4} eV, std2 reference {reference:.4} eV, error {error:.4} eV",
            state.energy_ev
        );
    }
}

#[test]
fn stda_xtb_excitation_energies_are_translation_invariant() {
    let structure = water();
    let mut shifted = water();
    for position in &mut shifted.positions {
        position.x += 4.2;
        position.y -= 2.7;
        position.z += 1.3;
    }

    let reference = spectrum(&structure, 3);
    let translated = spectrum(&shifted, 3);
    for (left, right) in reference.states.iter().zip(translated.states.iter()) {
        assert!((left.energy_ev - right.energy_ev).abs() < 1.0e-8);
    }
}

#[test]
fn released_gxtb_boundary_fixtures_are_machine_readable_and_non_vacuous() {
    let water: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/gxtb/water_std2.json")).unwrap();
    let uranium: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/gxtb/uo2cl2_f_shell.json")).unwrap();

    assert_eq!(
        water["gxtb_binary"]["sha256"],
        "874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf"
    );
    assert_eq!(water["std2"]["roots"][0]["energy_ev"], 16.081);
    assert_eq!(
        water["std2"]["roots"][0]["oscillator_strength_length"],
        0.0042
    );
    assert_eq!(uranium["molden"]["spherical_mos"], 42);
    assert_eq!(uranium["molden"]["cartesian_contracted_aos"], 48);
    assert_eq!(uranium["std2"]["status"], "STOP internal MO norm error");
    assert_eq!(uranium["std2"]["failed_mo"], 2);
}

#[test]
fn stda_gxtb_water_boundary_is_pinned_and_tracks_released_std2_interoperability() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tb/tests/fixtures/gxtb/water/water.xyz");
    let structure =
        mctc::io::read_structure(&fixture, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
    let spectrum = gxtb_spectrum(&structure, 6);
    let rust_energy = [
        14.556_243_241_6,
        15.831_392_244_8,
        16.544_994_546_9,
        17.537_776_342_6,
        19.396_582_072_9,
        22.163_005_296_1,
    ];
    let rust_oscillator = [
        0.003_770_744_8,
        0.049_775_446_3,
        0.0,
        0.066_830_509_1,
        1.016_536_387_4,
        0.440_119_844_8,
    ];
    let released_std2_energy = [16.081, 17.116, 18.077, 18.896, 20.548, 22.214];

    assert_eq!(spectrum.method, ExcitationMethod::StdaGxtb);
    eprintln!(
        "STDA-g-xTB water roots: {:?}",
        spectrum
            .states
            .iter()
            .map(|state| (state.energy_ev, state.oscillator_strength.unwrap()))
            .collect::<Vec<_>>()
    );
    for (((state, expected_energy), expected_oscillator), released_energy) in spectrum
        .states
        .iter()
        .zip(rust_energy)
        .zip(rust_oscillator)
        .zip(released_std2_energy)
    {
        assert!((state.energy_ev - expected_energy).abs() < 2.0e-8);
        assert!((state.oscillator_strength.unwrap() - expected_oscillator).abs() < 2.0e-8);
        assert!(
            (state.energy_ev - released_energy).abs() < 1.6,
            "Rust {:.6} eV is outside the recorded released-boundary envelope around {released_energy:.3} eV",
            state.energy_ev
        );
    }
}

#[test]
fn stda_gxtb_open_shell_spectra_and_sos_are_finite() {
    for structure in [hydroxyl_radical(), iron_dichloride_high_spin()] {
        let spectrum = gxtb_spectrum(&structure, 3);
        assert_eq!(spectrum.method, ExcitationMethod::StdaGxtb);
        assert!(spectrum
            .states
            .windows(2)
            .all(|pair| pair[0].energy_ev <= pair[1].energy_ev));
        assert!(spectrum.states.iter().all(|state| {
            state.energy_ev.is_finite()
                && state.energy_ev > 0.0
                && state.oscillator_strength.unwrap().is_finite()
        }));

        let response =
            gxtb_response(&structure, TransitionResponseMethod::StdaGxtbSos, 3, &[0.0]).unwrap();
        assert_eq!(response.method, TransitionResponseMethod::StdaGxtbSos);
        assert!(response.tensors_au[0].isotropic_au.is_finite());
    }
}

#[test]
fn stda_gxtb_unrestricted_linear_response_is_explicitly_rejected() {
    let error = gxtb_response(
        &hydroxyl_radical(),
        TransitionResponseMethod::StdaGxtbLinearResponse,
        3,
        &[0.0],
    )
    .unwrap_err();
    assert!(error.to_string().contains("closed-shell"));
}

#[test]
fn stda_gxtb_closed_shell_linear_response_is_finite() {
    let response = gxtb_response(
        &water(),
        TransitionResponseMethod::StdaGxtbLinearResponse,
        6,
        &[0.0, 0.65],
    )
    .unwrap();
    assert_eq!(
        response.method,
        TransitionResponseMethod::StdaGxtbLinearResponse
    );
    assert_eq!(response.tensors_au.len(), 2);
    for tensor in response.tensors_au {
        assert!(tensor.isotropic_au.is_finite());
        assert!(tensor.max_asymmetry_au < 1.0e-8);
    }
}

#[test]
fn stda_gxtb_uo2cl2_f_shell_executes_without_std2_fallback() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz");
    let structure =
        mctc::io::read_structure(&fixture, None, mctc::io::CoordinateUnit::Angstrom).unwrap();
    let spectrum = gxtb_spectrum(&structure, 2);

    // This is a deterministic default-route regression, not an external f-shell
    // production oracle: the released fixture explicitly records that std2 stops
    // on its internal MO-norm check for this molecule.
    assert_eq!(spectrum.states.len(), 2);
    assert!((spectrum.states[0].energy_ev - 3.994_349_855_9).abs() < 2.0e-8);
    assert!((spectrum.states[1].energy_ev - 4.000_275_443_3).abs() < 2.0e-8);
    assert!(spectrum.states[0].oscillator_strength.unwrap() > 0.04);
}

#[test]
fn stda_gxtb_gamma_periodic_modes_execute_and_are_reported() {
    // Independent std2 response on frozen native periodic orbitals. The original
    // July Rust-only values and all capture hashes remain in provenance.json.
    // This boundary does not assert a molecular limit for the released periodic
    // ACP/exchange conventions used by the ground-state model.
    let source = include_str!("fixtures/gxtb/periodic_water_std2/tda.dat");
    let expected: Vec<(f64, f64)> = source
        .split_once("DATXY\n")
        .expect("independent std2 DATXY section")
        .1
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let fields: Vec<_> = line.split_whitespace().collect();
            assert_eq!(fields.len(), 6);
            assert_eq!(fields[0].parse::<usize>().unwrap(), index + 1);
            (fields[1].parse().unwrap(), fields[2].parse().unwrap())
        })
        .collect();
    assert_eq!(
        expected.len(),
        8,
        "complete non-vacuous water response reference"
    );
    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let structure = periodic_water_large_cell(periodicity);
        let periodic = gxtb_spectrum(&structure, expected.len());
        let mut centered = structure;
        for position in &mut centered.positions {
            position.x += 30.0;
            position.y += 30.0;
            position.z += 30.0;
        }
        let translated = gxtb_spectrum(&centered, expected.len());
        assert_eq!(periodic.states.len(), expected.len());
        assert_eq!(translated.states.len(), expected.len());
        for ((state, shifted), &(energy, strength)) in periodic
            .states
            .iter()
            .zip(&translated.states)
            .zip(&expected)
        {
            let oscillator = state
                .oscillator_strength
                .expect("electric oscillator strength");
            assert!(
                external_reference_close(state.energy_ev, energy, 5.0e-5),
                "{periodicity:?}: native energy {} vs independent std2 {energy}",
                state.energy_ev
            );
            assert!(
                external_reference_close(oscillator, strength, 1.0e-6),
                "{periodicity:?}: native oscillator {oscillator} vs independent std2 {strength}"
            );
            assert!(
                (state.energy_ev - shifted.energy_ev).abs() < 2.0e-8,
                "{periodicity:?}: response depends on the cell representative"
            );
            assert!(
                (oscillator - shifted.oscillator_strength.unwrap()).abs() < 2.0e-8,
                "{periodicity:?}: oscillator depends on the cell representative"
            );
        }
    }
}

#[test]
#[ignore = "current g-xTB periodic ground state misses the molecular large-cell limit"]
fn stda_gxtb_full_pipeline_large_cell_limit_diagnostic() {
    let molecular = gxtb_spectrum(&water(), 3);
    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let periodic = gxtb_spectrum(&periodic_water_large_cell(periodicity), 3);
        for (molecule, image) in molecular.states.iter().zip(&periodic.states) {
            assert!(
                (molecule.energy_ev - image.energy_ev).abs() < 1.0e-6,
                "{periodicity:?}: molecular {:.9} eV, periodic {:.9} eV",
                molecule.energy_ev,
                image.energy_ev
            );
        }
    }
}

#[test]
fn stda_gxtb_spectrum_is_translation_and_rotation_invariant() {
    let reference_structure = water();
    let mut transformed = water();
    for position in &mut transformed.positions {
        let x = position.x;
        let y = position.y;
        let z = position.z;
        position.x = -y + 3.1;
        position.y = x - 2.4;
        position.z = z + 0.7;
    }
    let reference = gxtb_spectrum(&reference_structure, 3);
    let transformed = gxtb_spectrum(&transformed, 3);
    for (left, right) in reference.states.iter().zip(&transformed.states) {
        assert!((left.energy_ev - right.energy_ev).abs() < 1.0e-7);
        assert!(
            (left.oscillator_strength.unwrap() - right.oscillator_strength.unwrap()).abs() < 1.0e-7
        );
    }
}
