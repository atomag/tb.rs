//! Canonical fixed-geometry interaction-energy panel; CPU, fresh preparation.
//! Usage: wgxtb_accuracy_panel [PANEL_JSON] [native|legacy|core|pair|native,pair] [CASE_ID]
//! The default panel is small-panel.json and the default method is native.
//! One CASE_ID per process gives the caller a clear independent timeout boundary.
use mctc::{Element, Structure};
use nalgebra::Point3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use tb::xtb::wgxtb::pair_completion::PairCompletedWgxtb;
use tb::xtb::{ConvergenceReport, ElectronicTemperature, Gxtb, ScfOptions, WgxtbModel};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;
const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;
const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;

#[derive(Deserialize)]
struct MoleculeSpec {
    elements: Vec<String>,
    positions_angstrom: Vec<[f64; 3]>,
    total_charge: i32,
    num_unpaired: usize,
}

#[derive(Deserialize)]
struct PanelCase {
    id: String,
    dataset: String,
    split: String,
    name: String,
    periodic: bool,
    #[serde(default)]
    requires_excited_atomic_state: bool,
    reference_kcal_mol: f64,
    reference_original: Value,
    geometry_source: String,
    dimer: MoleculeSpec,
    monomers: [MoleculeSpec; 2],
}

#[derive(Deserialize)]
struct Panel {
    schema_version: usize,
    coordinate_unit: String,
    reference_energy_unit: String,
    cases: Vec<PanelCase>,
}

struct Evaluation {
    energy_hartree: f64,
    api_converged: bool,
    certificate: Value,
    components: Value,
}

#[derive(Default)]
struct Statistics {
    attempted: usize,
    succeeded: usize,
    absolute_error_sum: f64,
    compute_seconds: f64,
}

fn options() -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    }
}

fn structure(spec: &MoleculeSpec) -> Outcome<Structure> {
    if spec.elements.is_empty() || spec.elements.len() != spec.positions_angstrom.len() {
        return Err("elements and coordinates must have equal nonzero length".into());
    }
    if spec
        .positions_angstrom
        .iter()
        .flatten()
        .any(|x| !x.is_finite())
    {
        return Err("coordinates must be finite".into());
    }
    let elements = spec
        .elements
        .iter()
        .map(|symbol| Element::from_symbol(symbol))
        .collect::<Result<Vec<_>, _>>()?;
    let electrons = elements
        .iter()
        .map(|e| i64::from(e.atomic_number()))
        .sum::<i64>()
        - i64::from(spec.total_charge);
    if electrons < spec.num_unpaired as i64 || (electrons - spec.num_unpaired as i64) % 2 != 0 {
        return Err("charge and unpaired-electron count are inconsistent".into());
    }
    let positions = spec
        .positions_angstrom
        .iter()
        .map(|r| {
            Point3::new(
                r[0] * ANGSTROM_TO_BOHR,
                r[1] * ANGSTROM_TO_BOHR,
                r[2] * ANGSTROM_TO_BOHR,
            )
        })
        .collect();
    let mut result = Structure::new(elements, positions)?;
    result.total_charge = f64::from(spec.total_charge);
    result.num_unpaired = spec.num_unpaired;
    Ok(result)
}

fn report(report: ConvergenceReport) -> Value {
    json!({
        "converged": report.converged,
        "iterations": report.iterations,
        "trah_steps": report.trah_steps,
        "trah_accepted_steps": report.trah_accepted_steps
    })
}

fn evaluate(method: &str, spec: &MoleculeSpec, opts: &ScfOptions) -> Outcome<Evaluation> {
    let s = structure(spec)?;
    match method {
        "native" => {
            let model = if spec.num_unpaired > 0 {
                Gxtb::default().with_spin_polarization()
            } else {
                Gxtb::default()
            };
            let mut calc = model.prepare(s)?;
            let energy = calc.energy(opts)?;
            let nspin = calc.state()?.map(|state| state.nspin);
            Ok(Evaluation {
                energy_hartree: energy.total,
                api_converged: energy.convergence.converged,
                certificate: json!({
                    "scope": "native SCF stopping report",
                    "api_reported_convergence": report(energy.convergence),
                    "native_nspin": nspin,
                    "orbital_residual": null
                }),
                components: json!({"native_energy_hartree": energy.total}),
            })
        }
        "legacy" | "core" => {
            let core = method == "core";
            let mut model = WgxtbModel::new()
                .with_grid_level(0)
                .with_radial_scales(vec![1.0])
                .with_orbital_convergence(1e-5, 40);
            if core {
                model = model.with_core_only();
            }
            if spec.num_unpaired > 0 {
                model = model.with_spin_polarization();
            }
            let mut calc = model.prepare(s)?;
            let energy = calc.energy(opts)?;
            let nspin = calc.native_state()?.map(|state| state.nspin);
            let diagnostics = *calc
                .convergence_diagnostics()
                .ok_or("missing measured wgxtb convergence diagnostics")?;
            Ok(Evaluation {
                energy_hartree: energy.total,
                api_converged: energy.convergence.converged,
                certificate: json!({
                    "scope": if core { "native SCF and full P/Q core stationarity; no CC" } else { "native SCF and measured external-Q core stationarity at returned coordinates" },
                    "api_reported_convergence": report(energy.convergence),
                    "native_nspin": nspin,
                    "native_converged": diagnostics.native_converged,
                    "native_iterations": diagnostics.native_iterations,
                    "orbital_residual": if core { diagnostics.full_core_gradient_norm } else { diagnostics.external_core_gradient_norm },
                    "retained_core_residual": diagnostics.retained_core_gradient_norm,
                    "full_core_residual": diagnostics.full_core_gradient_norm,
                    "full_core_stationary": diagnostics.full_core_stationary(),
                    "post_cc_gradient_included": diagnostics.post_cc_gradient_included,
                    "cc_postprocessing_enabled": !core,
                    "external_orbital_certificate_qualified": true,
                    "actual_orbital_iterations": diagnostics.external_iterations,
                    "requested_orbital_tolerance": 1e-5,
                    "orbital_max_iterations": 40
                }),
                components: json!({
                    "native_energy_hartree": energy.pre_scf,
                    "applied_increment_hartree": energy.electronic
                }),
            })
        }
        "pair" | "screened" => {
            let energy = if method == "screened" {
                PairCompletedWgxtb::screened_energy(s, opts)?
            } else {
                PairCompletedWgxtb::energy(s, opts)?
            };
            Ok(Evaluation {
                energy_hartree: energy.energy_hartree,
                api_converged: energy.native_converged,
                certificate: json!({
                    "scope": "native SCF plus explicit second-order external pair correction",
                    "native_converged": energy.native_converged,
                    "native_iterations": energy.native_iterations,
                    "minimum_external_gap_hartree": energy.minimum_external_gap_hartree,
                    "retained_static_screening": energy.retained_screening,
                    "largest_polarization_eigenvalue": energy.largest_polarization_eigenvalue,
                    "retained_screening_transitions": energy.retained_screening_transitions,
                    "external_orbital_solver": "none",
                    "coupled_cluster_iterations": 0,
                    "orbital_residual": null
                }),
                components: json!({
                    "native_energy_hartree": energy.native_energy_hartree,
                    "external_correlation_hartree": energy.external_correlation_hartree,
                    "full_correlation_hartree": energy.full_correlation_hartree,
                    "retained_correlation_hartree": energy.retained_correlation_hartree,
                    "native_dispersion_hartree": energy.native_dispersion_hartree,
                    "gaussian_dimension": energy.gaussian_dimension,
                    "auxiliary_dimension": energy.auxiliary_dimension,
                    "external_pairs": energy.external_pairs,
                    "metric_error": energy.metric_error
                }),
            })
        }
        _ => {
            Err(format!("unknown method {method}; choose native, legacy, core, pair, or screened").into())
        }
    }
}

fn run_case(case: &PanelCase, method: &str, opts: &ScfOptions) -> (Option<f64>, f64) {
    let started = Instant::now();
    let mut energies = Vec::with_capacity(3);
    let mut compute_seconds = 0.0;
    let mut successful = !case.periodic && !case.requires_excited_atomic_state;
    for (component, spec) in [
        ("dimer", &case.dimer),
        ("monomer_a", &case.monomers[0]),
        ("monomer_b", &case.monomers[1]),
    ] {
        let component_started = Instant::now();
        let result = if case.periodic || case.requires_excited_atomic_state {
            Err(
                "periodic and excited-atomic-state fixtures require a separately qualified runner"
                    .into(),
            )
        } else {
            evaluate(method, spec, opts)
        };
        let elapsed = component_started.elapsed().as_secs_f64();
        compute_seconds += elapsed;
        let mut row = json!({
            "kind": "component", "case_id": case.id, "dataset": case.dataset,
            "split": case.split, "method": method, "component": component,
            "natoms": spec.elements.len(), "total_charge": spec.total_charge,
            "num_unpaired": spec.num_unpaired, "multiplicity": spec.num_unpaired + 1,
            "elapsed_seconds": elapsed, "timing_scope": "fresh structure, model preparation, energy",
            "energy_hartree": null, "success": false
        });
        match result {
            Ok(value) => {
                let usable = value.api_converged && value.energy_hartree.is_finite();
                successful &= usable;
                energies.push(value.energy_hartree);
                row["success"] = json!(usable);
                row["energy_hartree"] = json!(value.energy_hartree);
                row["certificate"] = value.certificate;
                row["energy_components"] = value.components;
                if !usable {
                    row["error"] = json!("nonconverged API result or nonfinite energy");
                }
            }
            Err(error) => {
                successful = false;
                row["error"] = json!(error.to_string());
            }
        }
        println!("{row}");
    }
    let interaction = if successful && energies.len() == 3 {
        Some((energies[0] - energies[1] - energies[2]) * HARTREE_TO_KCAL_MOL)
    } else {
        None
    };
    let error = interaction.map(|value| value - case.reference_kcal_mol);
    println!(
        "{}",
        json!({
            "kind": "interaction", "case_id": case.id, "name": case.name,
            "dataset": case.dataset, "split": case.split, "method": method,
            "success": interaction.is_some(), "interaction_kcal_mol": interaction,
            "reference_kcal_mol": case.reference_kcal_mol,
            "signed_error_kcal_mol": error, "absolute_error_kcal_mol": error.map(f64::abs),
            "compute_seconds": compute_seconds, "case_wall_seconds": started.elapsed().as_secs_f64(),
            "reference_provenance": case.reference_original, "geometry_source": case.geometry_source,
            "candidate_basis_convention": "each fresh dimer/monomer uses its normal molecular basis; no ghosts",
            "geometry_convention": "canonical frozen fragments; no optimization",
            "legacy_certificate_qualified": true,
            "certificate_scope": if method == "core" { "native SCF plus full P/Q core residual; no CC" } else { "native SCF plus any optimized external-Q core; post-CC stationarity excluded" }
        })
    );
    (error.map(f64::abs), compute_seconds)
}

fn run() -> Outcome<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() > 3 || args.first().is_some_and(|x| x == "--help" || x == "-h") {
        return Err(
            "usage: wgxtb_accuracy_panel [PANEL_JSON] [native|legacy|core|pair|comma-list] [CASE_ID]"
                .into(),
        );
    }
    let panel_path = args.first().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/wgxtb-reference-panel-20261109/small-panel.json")
    });
    let methods: Vec<&str> = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("native")
        .split(',')
        .collect();
    if methods.is_empty()
        || methods
            .iter()
            .any(|m| !matches!(*m, "native" | "legacy" | "core" | "pair" | "screened"))
    {
        return Err(
            "methods must be native, legacy, core, pair, screened, or a comma-separated list".into(),
        );
    }
    let selected_id = args.get(2);
    let bytes = std::fs::read(&panel_path)?;
    let panel: Panel = serde_json::from_slice(&bytes)?;
    if panel.schema_version != 1
        || panel.coordinate_unit != "angstrom"
        || panel.reference_energy_unit != "kcal/mol"
    {
        return Err("unsupported panel schema or units".into());
    }
    let selected: Vec<&PanelCase> = panel
        .cases
        .iter()
        .filter(|case| selected_id.is_none_or(|id| id == &case.id))
        .collect();
    if selected.is_empty() {
        return Err("case selection is empty".into());
    }
    let opts = options();
    println!(
        "{}",
        json!({
            "kind": "run_metadata", "schema_version": 1, "panel_path": panel_path,
            "case_selection": selected_id, "methods": methods, "backend": "CPU",
            "energy_threshold_hartree": opts.energy_tolerance,
            "density_threshold": opts.density_tolerance, "temperature_kelvin": 0.0,
            "native_max_iterations": opts.max_iter, "legacy_grid_level": 0,
            "legacy_radial_scales": [1.0], "hartree_to_kcal_mol": HARTREE_TO_KCAL_MOL,
            "angstrom_to_bohr": ANGSTROM_TO_BOHR
        })
    );
    let mut groups: BTreeMap<(String, String, String), Statistics> = BTreeMap::new();
    let mut failures = 0;
    for case in selected {
        if !case.reference_kcal_mol.is_finite() {
            return Err(format!("nonfinite reference for {}", case.id).into());
        }
        for method in &methods {
            let (error, seconds) = run_case(case, method, &opts);
            let key = (
                (*method).to_owned(),
                case.dataset.clone(),
                case.split.clone(),
            );
            let stats = groups.entry(key).or_default();
            stats.attempted += 1;
            stats.compute_seconds += seconds;
            if let Some(error) = error {
                stats.succeeded += 1;
                stats.absolute_error_sum += error;
            } else {
                failures += 1;
            }
        }
    }
    for ((method, dataset, split), stats) in groups {
        let complete = stats.succeeded == stats.attempted;
        println!(
            "{}",
            json!({
                "kind": "summary", "method": method, "dataset": dataset, "split": split,
                "attempted": stats.attempted, "succeeded": stats.succeeded,
                "failed": stats.attempted - stats.succeeded,
                "mae_kcal_mol": complete.then_some(stats.absolute_error_sum / stats.attempted as f64),
                "compute_seconds": stats.compute_seconds,
                "convergence_certificate": if method == "legacy" {
                    "measured native SCF and constrained-Q core; post-CC stationarity excluded"
                } else {
                    "native stopping checks; pair diagnostics in component records"
                }
            })
        );
    }
    if failures > 0 {
        return Err(format!(
            "{failures} case/method evaluations failed; no complete-group MAE reported"
        )
        .into());
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        println!(
            "{}",
            json!({"kind": "runner_error", "error": error.to_string()})
        );
        std::process::exit(1);
    }
}
