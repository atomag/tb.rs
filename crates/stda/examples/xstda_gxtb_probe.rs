use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mctc::io::{read_structure, CoordinateUnit};
use tb::calculator::{Calculator, SinglePointResult};
use tb::properties::{ExcitationMethod, ExcitationRequest, ExcitationSpectrum, PropertyResult};
use tb::xtb::calculator::XtbCalculator;

const EV_NM: f64 = 1_239.841_984_332_002_6;
const BRIGHT_THRESHOLD: f64 = 0.01;
const NSTATES: usize = 8;
const REPETITIONS: usize = 3;

#[derive(Clone, Copy)]
struct Case {
    id: &'static str,
    name: &'static str,
    experimental_nm: f64,
}

#[derive(Clone, Copy)]
struct BrightResult {
    energy_ev: f64,
    oscillator: f64,
}

#[derive(Default)]
struct Aggregate {
    signed_errors: Vec<f64>,
}

impl Aggregate {
    fn push(&mut self, signed_error: f64) {
        self.signed_errors.push(signed_error);
    }

    fn mae(&self) -> f64 {
        self.signed_errors
            .iter()
            .map(|value| value.abs())
            .sum::<f64>()
            / self.signed_errors.len() as f64
    }

    fn bias(&self) -> f64 {
        self.signed_errors.iter().sum::<f64>() / self.signed_errors.len() as f64
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cases = [
        Case {
            id: "C01",
            name: "naphthalene",
            experimental_nm: 275.0,
        },
        Case {
            id: "C03",
            name: "tetracene",
            experimental_nm: 475.0,
        },
        Case {
            id: "H01",
            name: "coumarin",
            experimental_nm: 275.0,
        },
    ];
    let mut legacy_errors = Aggregate::default();
    let mut xstda_errors = Aggregate::default();
    let mut ratios = Vec::new();

    println!(
        "probe nstates={NSTATES} bright_threshold={BRIGHT_THRESHOLD:.3} repetitions={REPETITIONS}"
    );
    for case in cases {
        let path = structure_path(&root, case.id);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|error| panic!("{} structure: {error}", case.id));
        let calculator = XtbCalculator::gxtb(&structure)
            .unwrap_or_else(|error| panic!("{} calculator: {error}", case.id));
        let scf_started = Instant::now();
        let ground = calculator
            .single_point(&structure, None)
            .unwrap_or_else(|error| panic!("{} ground state: {error}", case.id));
        assert!(
            ground.converged,
            "{} ground state did not converge",
            case.id
        );
        let scf_time = scf_started.elapsed();

        // Warm both paths before measuring. Both consume the same immutable
        // accepted g-xTB state; no method fallback or retry is performed.
        response(&structure, &calculator, &ground, ExcitationMethod::StdaGxtb)
            .unwrap_or_else(|error| panic!("{} legacy warm response: {error}", case.id));
        response(
            &structure,
            &calculator,
            &ground,
            ExcitationMethod::XsTdaGxtb,
        )
        .unwrap_or_else(|error| panic!("{} XsTDA warm response: {error}", case.id));

        let mut legacy_times = Vec::with_capacity(REPETITIONS);
        let mut xstda_times = Vec::with_capacity(REPETITIONS);
        let mut legacy_spectrum = None;
        let mut xstda_spectrum = None;
        for _ in 0..REPETITIONS {
            let started = Instant::now();
            let result = response(&structure, &calculator, &ground, ExcitationMethod::StdaGxtb);
            legacy_times.push(started.elapsed());
            legacy_spectrum =
                Some(result.unwrap_or_else(|error| panic!("{} legacy response: {error}", case.id)));

            let started = Instant::now();
            let result = response(
                &structure,
                &calculator,
                &ground,
                ExcitationMethod::XsTdaGxtb,
            );
            xstda_times.push(started.elapsed());
            xstda_spectrum =
                Some(result.unwrap_or_else(|error| panic!("{} XsTDA response: {error}", case.id)));
        }

        let experimental_ev = EV_NM / case.experimental_nm;
        println!(
            "case={} name={} experiment_nm={:.3} experiment_ev={:.6} scf_s={:.6}",
            case.id,
            case.name,
            case.experimental_nm,
            experimental_ev,
            scf_time.as_secs_f64(),
        );
        report_method(
            case,
            "legacy",
            legacy_spectrum
                .as_ref()
                .expect("legacy repetitions are nonzero"),
            experimental_ev,
            median(&mut legacy_times),
            &mut legacy_errors,
        );
        report_method(
            case,
            "xstda",
            xstda_spectrum
                .as_ref()
                .expect("XsTDA repetitions are nonzero"),
            experimental_ev,
            median(&mut xstda_times),
            &mut xstda_errors,
        );
        let legacy_median = median(&mut legacy_times);
        let xstda_median = median(&mut xstda_times);
        let ratio = xstda_median.as_secs_f64() / legacy_median.as_secs_f64();
        ratios.push(ratio);
        println!("case={} response_ratio={ratio:.6}", case.id);
    }

    if !legacy_errors.signed_errors.is_empty() {
        println!(
            "aggregate method=legacy count={} mae_ev={:.6} bias_ev={:.6}",
            legacy_errors.signed_errors.len(),
            legacy_errors.mae(),
            legacy_errors.bias(),
        );
    }
    if !xstda_errors.signed_errors.is_empty() {
        println!(
            "aggregate method=xstda count={} mae_ev={:.6} bias_ev={:.6}",
            xstda_errors.signed_errors.len(),
            xstda_errors.mae(),
            xstda_errors.bias(),
        );
    }
    if !ratios.is_empty() {
        ratios.sort_by(f64::total_cmp);
        let ratio_median = ratios[ratios.len() / 2];
        println!(
            "aggregate response_ratio_median={ratio_median:.6} gate_2x={}",
            if ratio_median <= 2.0 { "PASS" } else { "FAIL" }
        );
    }
}

fn structure_path(root: &Path, id: &str) -> PathBuf {
    root.join("validation/stda_gxtb_color/structures")
        .join(format!("{id}.xyz"))
}

fn response(
    structure: &mctc::io::Structure,
    calculator: &XtbCalculator,
    ground: &SinglePointResult,
    method: ExcitationMethod,
) -> tb::error::Result<ExcitationSpectrum> {
    let request = ExcitationRequest {
        method,
        nstates: NSTATES,
        include_transition_vectors: false,
    };
    let result = match method {
        ExcitationMethod::StdaGxtb => {
            stda::compute_gxtb_spectrum(structure, calculator, ground, request)
        }
        ExcitationMethod::XsTdaGxtb => {
            stda::compute_gxtb_xstda_spectrum(structure, calculator, ground, request)
        }
        _ => unreachable!("probe owns only the two compared response methods"),
    }?;
    let PropertyResult::Excitations(spectrum) = result else {
        return Err(tb::error::Error::InvalidInput(
            "probe expected an excitation spectrum".to_string(),
        ));
    };
    Ok(spectrum)
}

#[allow(clippy::too_many_arguments)]
fn report_method(
    case: Case,
    label: &str,
    spectrum: &ExcitationSpectrum,
    experimental_ev: f64,
    response_time: Duration,
    aggregate: &mut Aggregate,
) {
    let bright = spectrum
        .states
        .iter()
        .find_map(|state| {
            let oscillator = state.oscillator_strength?;
            (oscillator >= BRIGHT_THRESHOLD).then_some(BrightResult {
                energy_ev: state.energy_ev,
                oscillator,
            })
        })
        .unwrap_or_else(|| panic!("{} {label}: no bright state in fixed root range", case.id));
    let signed_error = bright.energy_ev - experimental_ev;
    aggregate.push(signed_error);
    println!(
        "case={} method={} energy_ev={:.6} wavelength_nm={:.6} oscillator={:.8} signed_error_ev={:.6} abs_error_ev={:.6} response_median_s={:.6}",
        case.id,
        label,
        bright.energy_ev,
        EV_NM / bright.energy_ev,
        bright.oscillator,
        signed_error,
        signed_error.abs(),
        response_time.as_secs_f64(),
    );
}

fn median(values: &mut [Duration]) -> Duration {
    values.sort();
    values[values.len() / 2]
}
