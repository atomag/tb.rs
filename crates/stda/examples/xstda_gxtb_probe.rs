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

struct MethodMeasurement {
    spectrum: ExcitationSpectrum,
    median: Duration,
    stages: Option<stda::XsTdaGxtbTimings>,
}

#[derive(Default)]
struct StageSamples {
    ground_import: Vec<Duration>,
    cartesian_lowdin: Vec<Duration>,
    selection: Vec<Duration>,
    density_integrals: Vec<Duration>,
    matrix_assembly: Vec<Duration>,
    solve_report: Vec<Duration>,
}

impl StageSamples {
    fn push(&mut self, timings: stda::XsTdaGxtbTimings) {
        self.ground_import.push(timings.ground_import);
        self.cartesian_lowdin.push(timings.cartesian_lowdin);
        self.selection.push(timings.selection);
        self.density_integrals.push(timings.density_integrals);
        self.matrix_assembly.push(timings.matrix_assembly);
        self.solve_report.push(timings.solve_report);
    }

    fn medians(&mut self) -> stda::XsTdaGxtbTimings {
        stda::XsTdaGxtbTimings {
            ground_import: median(&mut self.ground_import),
            cartesian_lowdin: median(&mut self.cartesian_lowdin),
            selection: median(&mut self.selection),
            density_integrals: median(&mut self.density_integrals),
            matrix_assembly: median(&mut self.matrix_assembly),
            solve_report: median(&mut self.solve_report),
        }
    }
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
    let mut failed_cases = 0usize;

    println!(
        "probe nstates={NSTATES} bright_threshold={BRIGHT_THRESHOLD:.3} repetitions={REPETITIONS}"
    );
    for case in cases {
        let path = structure_path(&root, case.id);
        let structure = match read_structure(&path, None, CoordinateUnit::Angstrom) {
            Ok(structure) => structure,
            Err(error) => {
                failed_cases += 1;
                println!("case={} status=FAIL stage=structure error={error}", case.id);
                continue;
            }
        };
        let calculator = match XtbCalculator::gxtb(&structure) {
            Ok(calculator) => calculator,
            Err(error) => {
                failed_cases += 1;
                println!(
                    "case={} status=FAIL stage=calculator error={error}",
                    case.id
                );
                continue;
            }
        };
        let scf_started = Instant::now();
        let ground = match calculator.single_point(&structure, None) {
            Ok(ground) if ground.converged => ground,
            Ok(_) => {
                failed_cases += 1;
                println!(
                    "case={} status=FAIL stage=ground_state error=not_converged",
                    case.id
                );
                continue;
            }
            Err(error) => {
                failed_cases += 1;
                println!(
                    "case={} status=FAIL stage=ground_state error={error}",
                    case.id
                );
                continue;
            }
        };
        let scf_time = scf_started.elapsed();
        let Some(occupation) = ground.wfn.logical_occupation(0) else {
            failed_cases += 1;
            println!(
                "case={} status=FAIL stage=occupation error=missing_restricted_occupations",
                case.id
            );
            continue;
        };
        let occupation_deviation = occupation
            .iter()
            .map(|&value| value.abs().min((2.0 - value).abs()))
            .fold(0.0_f64, f64::max);
        let experimental_ev = EV_NM / case.experimental_nm;

        println!(
            "case={} name={} experiment_nm={:.3} experiment_ev={:.6} occupation_integer_max_deviation={:.3e} scf_s={:.6}",
            case.id,
            case.name,
            case.experimental_nm,
            experimental_ev,
            occupation_deviation,
            scf_time.as_secs_f64(),
        );

        let legacy = measure_legacy(&structure, &calculator, &ground);
        let xstda = measure_xstda(&structure, &calculator, &ground);
        let mut case_failed = false;

        let legacy = match legacy {
            Ok(measurement) => {
                if let Err(error) = report_method(
                    case,
                    "legacy",
                    &measurement,
                    experimental_ev,
                    &mut legacy_errors,
                ) {
                    case_failed = true;
                    println!(
                        "case={} method=legacy status=FAIL stage=report error={error}",
                        case.id
                    );
                }
                Some(measurement)
            }
            Err(error) => {
                case_failed = true;
                println!(
                    "case={} method=legacy status=FAIL stage=response error={error}",
                    case.id
                );
                None
            }
        };
        let xstda = match xstda {
            Ok(measurement) => {
                if let Err(error) = report_method(
                    case,
                    "xstda",
                    &measurement,
                    experimental_ev,
                    &mut xstda_errors,
                ) {
                    case_failed = true;
                    println!(
                        "case={} method=xstda status=FAIL stage=report error={error}",
                        case.id
                    );
                }
                Some(measurement)
            }
            Err(error) => {
                case_failed = true;
                println!(
                    "case={} method=xstda status=FAIL stage=response error={error}",
                    case.id
                );
                None
            }
        };

        if let (Some(legacy), Some(xstda)) = (&legacy, &xstda) {
            let ratio = xstda.median.as_secs_f64() / legacy.median.as_secs_f64();
            ratios.push(ratio);
            println!("case={} response_ratio={ratio:.6}", case.id);
        }
        if case_failed {
            failed_cases += 1;
        } else {
            println!("case={} status=PASS", case.id);
        }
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
    println!("aggregate failed_cases={failed_cases}");
}

fn structure_path(root: &Path, id: &str) -> PathBuf {
    root.join("validation/stda_gxtb_color/structures")
        .join(format!("{id}.xyz"))
}

fn request(method: ExcitationMethod) -> ExcitationRequest {
    ExcitationRequest {
        method,
        nstates: NSTATES,
        include_transition_vectors: false,
    }
}

fn measure_legacy(
    structure: &mctc::io::Structure,
    calculator: &XtbCalculator,
    ground: &SinglePointResult,
) -> Result<MethodMeasurement, String> {
    response(
        structure,
        calculator,
        ground,
        request(ExcitationMethod::StdaGxtb),
    )
    .map_err(|error| format!("warm: {error}"))?;

    let mut times = Vec::with_capacity(REPETITIONS);
    let mut spectrum = None;
    for repetition in 0..REPETITIONS {
        let started = Instant::now();
        let current = response(
            structure,
            calculator,
            ground,
            request(ExcitationMethod::StdaGxtb),
        )
        .map_err(|error| format!("repetition {}: {error}", repetition + 1))?;
        times.push(started.elapsed());
        spectrum = Some(current);
    }

    Ok(MethodMeasurement {
        spectrum: spectrum.ok_or_else(|| "no measured repetition".to_string())?,
        median: median(&mut times),
        stages: None,
    })
}

fn measure_xstda(
    structure: &mctc::io::Structure,
    calculator: &XtbCalculator,
    ground: &SinglePointResult,
) -> Result<MethodMeasurement, String> {
    profiled_xstda_response(structure, calculator, ground)
        .map_err(|error| format!("warm: {error}"))?;

    let mut times = Vec::with_capacity(REPETITIONS);
    let mut stages = StageSamples::default();
    let mut spectrum = None;
    for repetition in 0..REPETITIONS {
        let started = Instant::now();
        let (current, timings) = profiled_xstda_response(structure, calculator, ground)
            .map_err(|error| format!("repetition {}: {error}", repetition + 1))?;
        times.push(started.elapsed());
        stages.push(timings);
        spectrum = Some(current);
    }

    Ok(MethodMeasurement {
        spectrum: spectrum.ok_or_else(|| "no measured repetition".to_string())?,
        median: median(&mut times),
        stages: Some(stages.medians()),
    })
}

fn response(
    structure: &mctc::io::Structure,
    calculator: &XtbCalculator,
    ground: &SinglePointResult,
    request: ExcitationRequest,
) -> tb::error::Result<ExcitationSpectrum> {
    let result = stda::compute_gxtb_spectrum(structure, calculator, ground, request)?;
    excitation_spectrum(result)
}

fn profiled_xstda_response(
    structure: &mctc::io::Structure,
    calculator: &XtbCalculator,
    ground: &SinglePointResult,
) -> tb::error::Result<(ExcitationSpectrum, stda::XsTdaGxtbTimings)> {
    let (result, timings) = stda::compute_gxtb_xstda_spectrum_profiled(
        structure,
        calculator,
        ground,
        request(ExcitationMethod::XsTdaGxtb),
    )?;
    Ok((excitation_spectrum(result)?, timings))
}

fn excitation_spectrum(result: PropertyResult) -> tb::error::Result<ExcitationSpectrum> {
    let PropertyResult::Excitations(spectrum) = result else {
        return Err(tb::error::Error::InvalidInput(
            "probe expected an excitation spectrum".to_string(),
        ));
    };
    Ok(spectrum)
}

fn report_method(
    case: Case,
    label: &str,
    measurement: &MethodMeasurement,
    experimental_ev: f64,
    aggregate: &mut Aggregate,
) -> Result<(), String> {
    let bright = measurement
        .spectrum
        .states
        .iter()
        .find_map(|state| {
            let oscillator = state.oscillator_strength?;
            (oscillator >= BRIGHT_THRESHOLD).then_some(BrightResult {
                energy_ev: state.energy_ev,
                oscillator,
            })
        })
        .ok_or_else(|| "no bright state in fixed root range".to_string())?;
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
        measurement.median.as_secs_f64(),
    );
    if let Some(stages) = measurement.stages {
        println!(
            "case={} method={} stage_ground_import_s={:.6} stage_cartesian_lowdin_s={:.6} stage_selection_s={:.6} stage_density_integrals_s={:.6} stage_matrix_assembly_s={:.6} stage_solve_report_s={:.6}",
            case.id,
            label,
            stages.ground_import.as_secs_f64(),
            stages.cartesian_lowdin.as_secs_f64(),
            stages.selection.as_secs_f64(),
            stages.density_integrals.as_secs_f64(),
            stages.matrix_assembly.as_secs_f64(),
            stages.solve_report.as_secs_f64(),
        );
    }
    Ok(())
}

fn median(values: &mut [Duration]) -> Duration {
    values.sort();
    values[values.len() / 2]
}
