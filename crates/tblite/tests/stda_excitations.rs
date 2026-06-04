use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use tblite::calculator::Calculator;
use tblite::properties::{
    ExcitationMethod, ExcitationRequest, PropertyCapabilities, PropertyRequest, PropertyResult,
};
use tblite::xtb::XtbCalculator;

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

fn request(nstates: usize) -> PropertyRequest {
    PropertyRequest::Excitations(ExcitationRequest {
        method: ExcitationMethod::StdaXtb,
        nstates,
        include_transition_vectors: true,
    })
}

fn spectrum(structure: &Structure, nstates: usize) -> tblite::properties::ExcitationSpectrum {
    let calculator = XtbCalculator::new_gfn2(structure).unwrap();
    let result = calculator
        .compute_property(structure, request(nstates))
        .unwrap();
    let PropertyResult::Excitations(spectrum) = result else {
        panic!("expected excitation spectrum");
    };
    spectrum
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
    let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
    let capabilities = calculator.capabilities();
    assert_eq!(
        capabilities,
        PropertyCapabilities {
            atomic_d4_reference_polarizability: true,
            finite_field_molecular_polarizability: true,
            excitations: true,
        }
    );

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
            error < 0.16,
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
