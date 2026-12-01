use std::fs;
use std::path::{Path, PathBuf};

use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use ndarray::Array2;
use tb::solvation::alpb::BornKernel;
use tb::solvation::born::RadiusSource;
use tb::solvation::{
    AlpbModel, AlpbParameters, CdsInput, ElectrostaticInput, MethodFamily, ShiftInput,
    SolvationInput, Solvent,
};
use tb::xtb::{
    AtomicEnergyResult, EnergyResult, Gfn2, Gfn2Calculation, GradientResult, ScfOptions,
};

struct SolvationObservation {
    derivatives: GradientResult,
    atoms: AtomicEnergyResult,
}

const SOLVATION_PARITY_ACCURACY: Real = 1.0e-3;

#[derive(Debug, serde::Deserialize)]
struct FortranResultFixture {
    version: String,
    energy: Real,
    energies: Vec<Real>,
    gradient: Vec<Real>,
    virial: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct SolvationParityFixture {
    name: String,
    input_path: String,
    method: String,
    charge: i32,
    unpaired: usize,
    #[serde(default)]
    accuracy: Option<Real>,
    solvation_kind: String,
    born_kernel: Option<String>,
    solvent: String,
    solution_state: String,
    include_cds: bool,
    include_shift: bool,
    include_cm5: bool,
    vacuum: FortranResultFixture,
    electrostatic_only: Option<FortranResultFixture>,
    full: FortranResultFixture,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/solvation")
}

fn fixture_paths() -> Vec<PathBuf> {
    let mut entries: Vec<_> = fs::read_dir(fixture_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();
    entries
}

fn fixture_paths_for_kind(kind: &str) -> Vec<PathBuf> {
    fixture_paths()
        .into_iter()
        .filter(|path| load_fixture(path).solvation_kind == kind)
        .collect()
}

fn load_fixture(path: &Path) -> SolvationParityFixture {
    let payload = fs::read_to_string(path).unwrap();
    serde_json::from_str(&payload).unwrap()
}

fn solvent_from_cli_token(name: &str) -> Solvent {
    tb::solvation::get_solvent_data(name).unwrap_or_else(|_| {
        let epsilon = name
            .parse::<Real>()
            .unwrap_or_else(|_| panic!("unknown fixture solvent token: {name}"));
        Solvent::new("numeric", epsilon, 1.0, 0.0, 298.15, 0.0, 0.0, 0.0)
    })
}

fn method_family(name: &str) -> MethodFamily {
    MethodFamily::from_method_name(name).expect("known fixture method")
}

fn solution_state(name: &str) -> tb::solvation::SolutionState {
    match name {
        "gsolv" => tb::solvation::SolutionState::GSolv,
        "bar1mol" => tb::solvation::SolutionState::Bar1Mol,
        "reference" => tb::solvation::SolutionState::Reference,
        other => panic!("unknown solution state: {other}"),
    }
}

fn born_kernel(name: &str) -> BornKernel {
    match name {
        "p16" => BornKernel::P16,
        "still" => BornKernel::Still,
        other => panic!("unknown Born kernel: {other}"),
    }
}

fn fixture_born_kernel(fixture: &SolvationParityFixture) -> Option<BornKernel> {
    fixture.born_kernel.as_deref().map(born_kernel).or_else(|| {
        match fixture.solvation_kind.as_str() {
            "alpb" => Some(BornKernel::Still),
            "gbsa" => Some(BornKernel::P16),
            _ => None,
        }
    })
}

fn load_structure_from_fixture(fixture: &SolvationParityFixture) -> Structure {
    let mut structure = read_structure(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../")
            .join(&fixture.input_path),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    structure.total_charge = fixture.charge as Real;
    structure.num_unpaired = fixture.unpaired;
    structure
}

fn new_calc_for_method(structure: &Structure, method: &str) -> Gfn2Calculation {
    match method {
        "gfn2" => Gfn2::default().prepare(structure.clone()).unwrap(),
        other => panic!("unsupported maintained fixture method: {other}"),
    }
}

fn build_calc(
    structure: &Structure,
    fixture: &SolvationParityFixture,
    full: bool,
) -> Gfn2Calculation {
    if !full || is_nonparametrized_alpb_gbsa_fixture(fixture) {
        if let Some(calc) = build_nonparametrized_electrostatic_calc(structure, fixture) {
            return calc;
        }
    }

    let method = method_family(&fixture.method);
    let solvent = solvent_from_cli_token(&fixture.solvent);
    let mut input = SolvationInput::new(method).with_cm5(fixture.include_cm5);

    match fixture.solvation_kind.as_str() {
        "alpb" => {
            let electrostatic = fixture_born_kernel(fixture)
                .map(|kernel| ElectrostaticInput::alpb(solvent.clone()).with_born_kernel(kernel))
                .unwrap_or_else(|| ElectrostaticInput::alpb(solvent.clone()));
            input = input.with_electrostatic(electrostatic);
        }
        "gbsa" => {
            let electrostatic = fixture_born_kernel(fixture)
                .map(|kernel| ElectrostaticInput::gbsa(solvent.clone()).with_born_kernel(kernel))
                .unwrap_or_else(|| ElectrostaticInput::gbsa(solvent.clone()));
            input = input.with_electrostatic(electrostatic);
        }
        "cpcm" => {
            input = input.with_electrostatic(ElectrostaticInput::cpcm(solvent.clone()));
        }
        other => panic!("unsupported solvation kind: {other}"),
    }

    if full && fixture.include_cds {
        let cds =
            CdsInput::new(solvent.clone()).with_alpb(fixture.solvation_kind.as_str() != "gbsa");
        input = input.with_cds(cds);
    }
    if full && fixture.include_shift {
        let shift =
            ShiftInput::new(method, solvent).with_alpb(fixture.solvation_kind.as_str() != "gbsa");
        input = input.with_shift(shift.with_state(solution_state(&fixture.solution_state)));
    }

    assert_eq!(fixture.method, "gfn2");
    Gfn2::default()
        .with_solvation(input)
        .prepare(structure.clone())
        .unwrap()
}

fn build_nonparametrized_electrostatic_model(
    fixture: &SolvationParityFixture,
) -> Option<AlpbModel> {
    let solvent = solvent_from_cli_token(&fixture.solvent);
    let mut params = AlpbParameters::new(solvent);
    params.radius_source = RadiusSource::Cosmo;
    params.born_scaling = 1.0;
    params.born_offset = 0.0;
    params.descreening = None;

    match fixture.solvation_kind.as_str() {
        "alpb" => {
            params.kernel = BornKernel::Still;
            params.use_alpb_correction = true;
            Some(AlpbModel::with_parameters(params))
        }
        "gbsa" => {
            params.kernel = BornKernel::P16;
            params.use_alpb_correction = false;
            Some(AlpbModel::with_parameters(params))
        }
        "cpcm" => None,
        other => panic!("unsupported solvation kind: {other}"),
    }
}

fn is_nonparametrized_alpb_gbsa_fixture(fixture: &SolvationParityFixture) -> bool {
    matches!(fixture.solvation_kind.as_str(), "alpb" | "gbsa")
        && !fixture.include_cds
        && !fixture.include_shift
        && !fixture.include_cm5
}

fn build_nonparametrized_electrostatic_calc(
    structure: &Structure,
    fixture: &SolvationParityFixture,
) -> Option<Gfn2Calculation> {
    let model = build_nonparametrized_electrostatic_model(fixture)?;
    let mut calculation = new_calc_for_method(structure, fixture.method.as_str());
    calculation.add_interaction(Box::new(model));
    Some(calculation)
}

fn run_calc_with_gradient(
    mut calculation: Gfn2Calculation,
    accuracy_factor: Real,
) -> tb::error::Result<SolvationObservation> {
    let options = ScfOptions {
        energy_tolerance: 1.0e-6 * accuracy_factor,
        density_tolerance: 2.0e-5 * accuracy_factor,
        integral_cutoff: accuracy_factor,
        ..ScfOptions::default()
    };
    let derivatives = calculation.gradient(&options)?;
    // Both reference observations start from the same cold electronic state.
    // A warm restart can advance beyond the captured convergence stopping point.
    calculation.reset_state();
    let atoms = calculation.atomic_energies(&options)?;
    Ok(SolvationObservation { derivatives, atoms })
}

fn fixture_accuracy(fixture: &SolvationParityFixture) -> Real {
    fixture.accuracy.unwrap_or(SOLVATION_PARITY_ACCURACY)
}

fn reshape_gradient(flat: &[Real], natoms: usize) -> Array2<Real> {
    Array2::from_shape_vec((natoms, 3), flat.to_vec()).unwrap()
}

fn reshape_virial(flat: &[Real]) -> Array2<Real> {
    Array2::from_shape_vec((3, 3), flat.to_vec()).unwrap()
}

fn max_abs_diff(lhs: &Array2<Real>, rhs: &Array2<Real>) -> Real {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(l, r)| (l - r).abs())
        .fold(0.0, Real::max)
}

fn max_abs_diff_slice(lhs: &[Real], rhs: &[Real]) -> Real {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(l, r)| (l - r).abs())
        .fold(0.0, Real::max)
}

fn assert_per_atom_energy_parity(
    fixture_name: &str,
    stage: &str,
    actual: &[Real],
    expected: &[Real],
    tol: Real,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{fixture_name} {stage} per-atom energy length mismatch"
    );
    assert!(
        max_abs_diff_slice(actual, expected) <= tol,
        "{fixture_name} {stage} per-atom energy mismatch: max_abs_diff={}",
        max_abs_diff_slice(actual, expected)
    );
}

fn assert_cpcm_runtime_metadata(
    fixture: &SolvationParityFixture,
    vacuum: &EnergyResult,
    full: &EnergyResult,
) {
    let solvation = full.solvation.as_ref().expect("CPCM solvation report");
    assert_eq!(
        solvation.model.as_deref(),
        Some("C-PCM"),
        "{} CPCM fixture should report the C-PCM model name",
        fixture.name
    );
    assert!(
        solvation.total.is_some_and(|value| value.is_finite()),
        "{} CPCM fixture should report a finite total solvation energy",
        fixture.name
    );
    assert!(
        solvation
            .electrostatic
            .is_some_and(|value| value.is_finite() && value.abs() > 1.0e-8),
        "{} CPCM fixture should report a non-trivial electrostatic contribution",
        fixture.name
    );
    assert_eq!(
        solvation.cds,
        Some(0.0),
        "{} CPCM fixture should not report a CDS contribution",
        fixture.name
    );
    assert_eq!(
        solvation.cm5,
        Some(0.0),
        "{} CPCM fixture should not report a CM5 contribution",
        fixture.name
    );
    assert_eq!(
        solvation.shift,
        Some(0.0),
        "{} CPCM fixture should not report a shift contribution",
        fixture.name
    );

    let runtime_delta = full.total - vacuum.total;
    let fixture_delta = fixture.full.energy - fixture.vacuum.energy;
    assert!(
        runtime_delta.abs() > 1.0e-8,
        "{} CPCM runtime energy shift should be non-zero",
        fixture.name
    );
    assert!(
        fixture_delta.abs() > 1.0e-8,
        "{} CPCM fixture energy shift should be non-zero",
        fixture.name
    );
    assert!(
        runtime_delta * fixture_delta > 0.0,
        "{} CPCM runtime and fixture energy shifts should have the same sign",
        fixture.name
    );
}

fn validate_fixture_result_shape(
    fixture_name: &str,
    stage: &str,
    natoms: usize,
    result: &FortranResultFixture,
) {
    assert!(
        !result.version.is_empty(),
        "{fixture_name} {stage} fixture must include a generator version"
    );
    assert!(
        result.energy.is_finite(),
        "{fixture_name} {stage} fixture energy must be finite"
    );
    assert_eq!(
        result.energies.len(),
        natoms,
        "{fixture_name} {stage} fixture per-atom energy array must match natoms"
    );
    assert_eq!(
        result.gradient.len(),
        3 * natoms,
        "{fixture_name} {stage} fixture gradient must have 3*natoms entries"
    );
    assert_eq!(
        result.virial.len(),
        9,
        "{fixture_name} {stage} fixture virial must have 9 entries"
    );
    assert!(
        result.energies.iter().all(|value| value.is_finite()),
        "{fixture_name} {stage} fixture per-atom energies must be finite"
    );
    assert!(
        result.gradient.iter().all(|value| value.is_finite()),
        "{fixture_name} {stage} fixture gradient values must be finite"
    );
    assert!(
        result.virial.iter().all(|value| value.is_finite()),
        "{fixture_name} {stage} fixture virial values must be finite"
    );
}

#[test]
fn test_solvation_parity_fixture_metadata_is_consistent() {
    let paths = fixture_paths();
    assert!(
        !paths.is_empty(),
        "no checked-in solvation parity fixtures found"
    );

    let mut seen_names = std::collections::BTreeSet::new();
    for path in paths {
        let fixture = load_fixture(&path);
        let structure = load_structure_from_fixture(&fixture);

        assert!(
            seen_names.insert(fixture.name.clone()),
            "duplicate fixture name detected: {}",
            fixture.name
        );
        assert!(
            fixture.method == "gfn2",
            "{} fixture method must be the maintained gfn2 method",
            fixture.name
        );
        assert!(
            matches!(fixture.solvation_kind.as_str(), "alpb" | "gbsa" | "cpcm"),
            "{} fixture solvation kind must be alpb, gbsa, or cpcm",
            fixture.name
        );
        assert!(
            solvent_from_cli_token(&fixture.solvent).epsilon.is_finite(),
            "{} fixture solvent must resolve through Rust solvent data",
            fixture.name
        );
        assert!(
            method_family(&fixture.method) == MethodFamily::Gfn2,
            "{} fixture method must map to the maintained GFN2 solvation family",
            fixture.name
        );

        validate_fixture_result_shape(&fixture.name, "vacuum", structure.natoms, &fixture.vacuum);
        if let Some(electro) = &fixture.electrostatic_only {
            validate_fixture_result_shape(
                &fixture.name,
                "electrostatic_only",
                structure.natoms,
                electro,
            );
        }
        validate_fixture_result_shape(&fixture.name, "full", structure.natoms, &fixture.full);

        match fixture.solvation_kind.as_str() {
            "cpcm" => {
                assert!(
                    fixture.electrostatic_only.is_none(),
                    "{} cpcm fixtures should not include a separate electrostatic-only snapshot",
                    fixture.name
                );
                assert!(
                    !fixture.include_cds && !fixture.include_shift && !fixture.include_cm5,
                    "{} cpcm fixtures should stay electrostatic-only in the full snapshot",
                    fixture.name
                );
            }
            "alpb" | "gbsa" => assert!(
                fixture.electrostatic_only.is_some(),
                "{} {} fixture should include electrostatic-only snapshot",
                fixture.name,
                fixture.solvation_kind
            ),
            _ => unreachable!(),
        }
    }

    for upstream_name in [
        "01e-gfn2xtb-solv",
        "02e-gfn2xtb-solv",
        "03e-gfn2xtb-solv",
        "04e-gfn2xtb-solv",
        "05e-gfn2xtb-solv",
    ] {
        assert!(
            seen_names.contains(upstream_name),
            "expected translated upstream GFN2 solvation CLI fixture {upstream_name}"
        );
    }

    for amplifier_name in [
        "h4_square_gfn2_alpb_water_reference",
        "i2_gfn2_gbsa_water_reference",
        "kmno4_gfn2_gbsa_water_reference",
        "lacl3_gfn2_cpcm_water",
        "luf3_gfn2_cpcm_water",
        "xef2_gfn2_cpcm_water",
    ] {
        assert!(
            seen_names.contains(amplifier_name),
            "expected hard solvation parity amplifier fixture {amplifier_name}"
        );
    }
}

#[test]
fn test_electrostatic_only_builders_match_fortran_gbe_gb_defaults() {
    let alpb_fixture = SolvationParityFixture {
        name: "alpb-electro".to_string(),
        input_path: "tests/parity_systems/NH4_plus.xyz".to_string(),
        method: "gfn2".to_string(),
        charge: 1,
        unpaired: 0,
        accuracy: None,
        solvation_kind: "alpb".to_string(),
        born_kernel: Some("still".to_string()),
        solvent: "water".to_string(),
        solution_state: "reference".to_string(),
        include_cds: true,
        include_shift: true,
        include_cm5: true,
        vacuum: FortranResultFixture {
            version: String::new(),
            energy: 0.0,
            energies: Vec::new(),
            gradient: Vec::new(),
            virial: Vec::new(),
        },
        electrostatic_only: None,
        full: FortranResultFixture {
            version: String::new(),
            energy: 0.0,
            energies: Vec::new(),
            gradient: Vec::new(),
            virial: Vec::new(),
        },
    };
    let gbsa_fixture = SolvationParityFixture {
        name: "gbsa-electro".to_string(),
        input_path: "tests/parity_systems/NO3_minus.xyz".to_string(),
        method: "gfn2".to_string(),
        charge: -1,
        unpaired: 0,
        accuracy: None,
        solvation_kind: "gbsa".to_string(),
        born_kernel: Some("p16".to_string()),
        solvent: "water".to_string(),
        solution_state: "reference".to_string(),
        include_cds: true,
        include_shift: true,
        include_cm5: true,
        vacuum: FortranResultFixture {
            version: String::new(),
            energy: 0.0,
            energies: Vec::new(),
            gradient: Vec::new(),
            virial: Vec::new(),
        },
        electrostatic_only: None,
        full: FortranResultFixture {
            version: String::new(),
            energy: 0.0,
            energies: Vec::new(),
            gradient: Vec::new(),
            virial: Vec::new(),
        },
    };

    let alpb_model = build_nonparametrized_electrostatic_model(&alpb_fixture).unwrap();
    assert_eq!(alpb_model.kernel, BornKernel::Still);
    assert!(alpb_model.parameters.use_alpb_correction);
    assert_eq!(alpb_model.parameters.radius_source, RadiusSource::Cosmo);
    assert!((alpb_model.parameters.born_scaling - 1.0).abs() < 1.0e-12);
    assert!((alpb_model.parameters.born_offset - 0.0).abs() < 1.0e-12);
    assert!(alpb_model.parameters.descreening.is_none());
    assert_eq!(
        alpb_model.born_parameters.radius_source,
        RadiusSource::Cosmo
    );
    assert!(alpb_model.born_parameters.descreening.is_none());

    let gbsa_model = build_nonparametrized_electrostatic_model(&gbsa_fixture).unwrap();
    assert_eq!(gbsa_model.kernel, BornKernel::P16);
    assert!(!gbsa_model.parameters.use_alpb_correction);
    assert_eq!(gbsa_model.parameters.radius_source, RadiusSource::Cosmo);
    assert!((gbsa_model.parameters.born_scaling - 1.0).abs() < 1.0e-12);
    assert!((gbsa_model.parameters.born_offset - 0.0).abs() < 1.0e-12);
    assert!(gbsa_model.parameters.descreening.is_none());
    assert_eq!(
        gbsa_model.born_parameters.radius_source,
        RadiusSource::Cosmo
    );
    assert!(gbsa_model.born_parameters.descreening.is_none());
}

#[test]
fn test_cpcm_fixture_coverage_includes_gfn2_neutral_charged_and_open_shell_cases() {
    let fixtures: Vec<_> = fixture_paths_for_kind("cpcm")
        .into_iter()
        .map(|path| load_fixture(&path))
        .collect();
    assert!(
        !fixtures.is_empty(),
        "no checked-in cpcm parity fixtures found"
    );

    let gfn2_fixtures: Vec<_> = fixtures
        .iter()
        .filter(|fixture| fixture.method == "gfn2")
        .collect();
    assert!(
        gfn2_fixtures.len() >= 4,
        "expected at least four GFN2 CPCM fixtures covering neutral, charged, and open-shell cases"
    );
    assert!(
        gfn2_fixtures.iter().any(|fixture| fixture.charge == 0),
        "expected at least one neutral GFN2 CPCM fixture"
    );
    assert!(
        gfn2_fixtures.iter().any(|fixture| fixture.charge > 0),
        "expected at least one cationic GFN2 CPCM fixture"
    );
    assert!(
        gfn2_fixtures.iter().any(|fixture| fixture.charge < 0),
        "expected at least one anionic GFN2 CPCM fixture"
    );
    assert!(
        gfn2_fixtures.iter().any(|fixture| fixture.unpaired > 0),
        "expected at least one open-shell GFN2 CPCM fixture"
    );
}

#[test]
fn test_solvation_parity_fixtures_load_and_execute() {
    let paths = fixture_paths();
    assert!(
        !paths.is_empty(),
        "no checked-in solvation parity fixtures found"
    );
    for path in paths {
        let fixture = load_fixture(&path);
        let structure = load_structure_from_fixture(&fixture);
        let accuracy = fixture_accuracy(&fixture);
        let vacuum_calc = new_calc_for_method(&structure, fixture.method.as_str());
        let vacuum = run_calc_with_gradient(vacuum_calc, accuracy).unwrap();
        assert!(
            vacuum.derivatives.energy.total.is_finite(),
            "{} vacuum energy must be finite",
            fixture.name
        );
        if fixture.electrostatic_only.is_some() {
            let electro =
                run_calc_with_gradient(build_calc(&structure, &fixture, false), accuracy).unwrap();
            assert!(
                electro.derivatives.energy.total.is_finite(),
                "{} electrostatic-only energy must be finite",
                fixture.name
            );
        }
        let full =
            run_calc_with_gradient(build_calc(&structure, &fixture, true), accuracy).unwrap();
        assert!(
            full.derivatives.energy.total.is_finite(),
            "{} full energy must be finite",
            fixture.name
        );
        assert!(
            full.derivatives.gradient.iter().all(|v| v.is_finite()),
            "{} full gradient must be finite",
            fixture.name
        );
        if fixture.solvation_kind == "cpcm" {
            assert_cpcm_runtime_metadata(
                &fixture,
                &vacuum.derivatives.energy,
                &full.derivatives.energy,
            );
        }
    }
}

#[test]
fn test_cpcm_fortran_parity_against_checked_in_fixtures() {
    const ENERGY_TOL: Real = 2.0e-8;
    const GRAD_TOL: Real = 1.0e-6;
    const VIRIAL_TOL: Real = 1.0e-6;
    let paths = fixture_paths_for_kind("cpcm");
    assert!(
        !paths.is_empty(),
        "no checked-in cpcm parity fixtures found"
    );
    for path in paths {
        let fixture = load_fixture(&path);
        let structure = load_structure_from_fixture(&fixture);
        let accuracy = fixture_accuracy(&fixture);
        let vacuum = run_calc_with_gradient(
            new_calc_for_method(&structure, fixture.method.as_str()),
            accuracy,
        )
        .unwrap();
        let vacuum_stress = vacuum.derivatives.stress.as_ref().unwrap();
        let expected_vacuum_stress = reshape_virial(&fixture.vacuum.virial);
        assert!(
            (vacuum.derivatives.energy.total - fixture.vacuum.energy).abs() <= ENERGY_TOL,
            "{} vacuum energy mismatch: got {}, expected {}",
            fixture.name,
            vacuum.derivatives.energy.total,
            fixture.vacuum.energy
        );
        assert!(
            max_abs_diff(vacuum_stress, &expected_vacuum_stress) <= VIRIAL_TOL,
            "{} vacuum virial mismatch",
            fixture.name
        );
        let full =
            run_calc_with_gradient(build_calc(&structure, &fixture, true), accuracy).unwrap();
        let full_stress = full.derivatives.stress.as_ref().unwrap();
        let expected_grad = reshape_gradient(&fixture.full.gradient, structure.natoms);
        let expected_stress = reshape_virial(&fixture.full.virial);
        assert!(
            (full.derivatives.energy.total - fixture.full.energy).abs() <= ENERGY_TOL,
            "{} full energy mismatch",
            fixture.name
        );
        assert!(
            max_abs_diff(&full.derivatives.gradient, &expected_grad) <= GRAD_TOL,
            "{} full gradient mismatch",
            fixture.name
        );
        assert!(
            max_abs_diff(full_stress, &expected_stress) <= VIRIAL_TOL,
            "{} full virial mismatch",
            fixture.name
        );
        assert_cpcm_runtime_metadata(
            &fixture,
            &vacuum.derivatives.energy,
            &full.derivatives.energy,
        );
    }
}

#[test]
fn test_solvation_fortran_parity_against_checked_in_fixtures() {
    const ENERGY_TOL: Real = 2.0e-8;
    const PER_ATOM_ENERGY_TOL: Real = 2.0e-8;
    const GRAD_TOL: Real = 1.0e-6;
    const VIRIAL_TOL: Real = 1.0e-6;
    for path in fixture_paths() {
        let fixture = load_fixture(&path);
        let structure = load_structure_from_fixture(&fixture);
        let accuracy = fixture_accuracy(&fixture);
        let vacuum = run_calc_with_gradient(
            new_calc_for_method(&structure, fixture.method.as_str()),
            accuracy,
        )
        .unwrap();
        let vacuum_stress = vacuum.derivatives.stress.as_ref().unwrap();
        let expected_vacuum_stress = reshape_virial(&fixture.vacuum.virial);
        assert!(
            (vacuum.derivatives.energy.total - fixture.vacuum.energy).abs() <= ENERGY_TOL,
            "{} vacuum energy mismatch: got {}, expected {}",
            fixture.name,
            vacuum.derivatives.energy.total,
            fixture.vacuum.energy
        );
        assert_per_atom_energy_parity(
            &fixture.name,
            "vacuum",
            vacuum.atoms.per_atom.as_slice().unwrap(),
            &fixture.vacuum.energies,
            PER_ATOM_ENERGY_TOL,
        );
        assert!(
            max_abs_diff(vacuum_stress, &expected_vacuum_stress) <= VIRIAL_TOL,
            "{} vacuum virial mismatch",
            fixture.name
        );
        if let Some(expected) = &fixture.electrostatic_only {
            let electro =
                run_calc_with_gradient(build_calc(&structure, &fixture, false), accuracy).unwrap();
            let stress = electro.derivatives.stress.as_ref().unwrap();
            let expected_grad = reshape_gradient(&expected.gradient, structure.natoms);
            let expected_stress = reshape_virial(&expected.virial);
            assert!(
                (electro.derivatives.energy.total - expected.energy).abs() <= ENERGY_TOL,
                "{} electrostatic energy mismatch: got {}, expected {}, diff {}",
                fixture.name,
                electro.derivatives.energy.total,
                expected.energy,
                electro.derivatives.energy.total - expected.energy
            );
            assert_per_atom_energy_parity(
                &fixture.name,
                "electrostatic",
                electro.atoms.per_atom.as_slice().unwrap(),
                &expected.energies,
                PER_ATOM_ENERGY_TOL,
            );
            assert!(
                max_abs_diff(&electro.derivatives.gradient, &expected_grad) <= GRAD_TOL,
                "{} electrostatic gradient mismatch",
                fixture.name
            );
            assert!(
                max_abs_diff(stress, &expected_stress) <= VIRIAL_TOL,
                "{} electrostatic virial mismatch",
                fixture.name
            );
        }
        let full =
            run_calc_with_gradient(build_calc(&structure, &fixture, true), accuracy).unwrap();
        let full_stress = full.derivatives.stress.as_ref().unwrap();
        let expected_grad = reshape_gradient(&fixture.full.gradient, structure.natoms);
        let expected_stress = reshape_virial(&fixture.full.virial);
        assert!(
            (full.derivatives.energy.total - fixture.full.energy).abs() <= ENERGY_TOL,
            "{} full energy mismatch: got {}, expected {}, diff {}, solvation={:?}",
            fixture.name,
            full.derivatives.energy.total,
            fixture.full.energy,
            full.derivatives.energy.total - fixture.full.energy,
            full.derivatives.energy.solvation
        );
        assert_per_atom_energy_parity(
            &fixture.name,
            "full",
            full.atoms.per_atom.as_slice().unwrap(),
            &fixture.full.energies,
            PER_ATOM_ENERGY_TOL,
        );
        assert!(
            max_abs_diff(&full.derivatives.gradient, &expected_grad) <= GRAD_TOL,
            "{} full gradient mismatch",
            fixture.name
        );
        assert!(
            max_abs_diff(full_stress, &expected_stress) <= VIRIAL_TOL,
            "{} full virial mismatch",
            fixture.name
        );
    }
}
