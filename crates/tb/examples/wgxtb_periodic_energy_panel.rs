//! One fixed periodic C32 frame per process; no optimization or force evaluation.
//! Usage: wgxtb_periodic_energy_panel [PANEL_JSON] [native|legacy|metric] [FRAME_ID]
//! The outer run_panel.py enforces the 55-second process limit.
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{path::PathBuf, time::Instant};
use tb::xtb::{ConvergenceReport, ElectronicTemperature, Gxtb, ScfOptions, WgxtbModel};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;
const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;
// Fixed for every published C32 frame: Rd = 0.22 Lmin, Rc = 0.45 Lmin.
// Lmin = 3.56074511 angstrom; these pilot radii are not converged.
const GAMMA_RD_BOHR: f64 = 1.480_343_272_650_101_6;
const GAMMA_RC_BOHR: f64 = 3.027_974_875_875_208;

#[derive(Deserialize)]
struct Frame {
    id: String,
    source_frame_1based: usize,
    elements: Vec<String>,
    positions_angstrom: Vec<[f64; 3]>,
    lattice_vectors_angstrom: [[f64; 3]; 3],
    periodic: [bool; 3],
    total_charge: i32,
    num_unpaired: usize,
    reference_energy_ev: f64,
    reference_quantization_ev: f64,
    source_geometry_sha256: String,
}

#[derive(Deserialize)]
struct Panel {
    schema_version: usize,
    coordinate_unit: String,
    energy_unit: String,
    atoms_per_cell: usize,
    anchor_frame_id: String,
    frames: Vec<Frame>,
}

fn structure(frame: &Frame) -> Outcome<Structure> {
    if frame.elements.len() != 32
        || frame.positions_angstrom.len() != 32
        || frame.elements.iter().any(|s| s != "C")
        || frame.periodic != [true; 3]
        || frame.total_charge != 0
        || frame.num_unpaired != 0
    {
        return Err("this panel requires neutral restricted periodic C32".into());
    }
    if frame
        .positions_angstrom
        .iter()
        .flatten()
        .chain(frame.lattice_vectors_angstrom.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite lattice or coordinates".into());
    }
    let lattice = Matrix3::from_columns(
        &frame
            .lattice_vectors_angstrom
            .map(|r| Vector3::new(r[0], r[1], r[2]) * ANGSTROM_TO_BOHR),
    );
    if !lattice.determinant().is_finite() || lattice.determinant() <= 0.0 {
        return Err("lattice must have finite positive volume".into());
    }
    let carbon = Element::from_symbol("C")?;
    let positions = frame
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
    let mut structure = Structure::new(vec![carbon; 32], positions)?
        .with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
    structure.total_charge = 0.0;
    structure.num_unpaired = 0;
    Ok(structure)
}

fn report(convergence: ConvergenceReport) -> Value {
    json!({
        "converged": convergence.converged,
        "iterations": convergence.iterations,
        "trah_steps": convergence.trah_steps,
        "trah_accepted_steps": convergence.trah_accepted_steps
    })
}

fn evaluate(frame: &Frame, method: &str, options: &ScfOptions) -> Outcome<(f64, bool, Value)> {
    let structure = structure(frame)?;
    match method {
        "native" => {
            let mut calculation = Gxtb::default()
                .with_gamma_exchange_truncation(GAMMA_RD_BOHR, GAMMA_RC_BOHR)?
                .prepare(structure)?;
            let energy = calculation.energy(options)?;
            Ok((
                energy.total,
                energy.convergence.converged,
                json!({
                    "scope": "native SCF stopping report",
                    "api_reported_convergence": report(energy.convergence),
                    "orbital_residual": null,
                    "sampling": "Gamma only with fixed exchange radii; unconverged pilot"
                }),
            ))
        }
        "legacy" | "metric" => {
            let model = WgxtbModel::new()
                .with_gamma_exchange_truncation(GAMMA_RD_BOHR, GAMMA_RC_BOHR)?
                .with_grid_level(0)
                .with_radial_scales(vec![1.0])
                .with_orbital_convergence(1e-5, 40);
            let model = if method == "metric" {
                model.with_physical_cc_metric()
            } else {
                model
            };
            let mut calculation = model.prepare(structure)?;
            let energy = calculation.energy(options)?;
            let diagnostics = *calculation
                .convergence_diagnostics()
                .ok_or("missing measured wgxtb convergence diagnostics")?;
            Ok((
                energy.total,
                energy.convergence.converged,
                json!({
                    "scope": "native SCF and measured external-Q core stationarity at returned coordinates",
                    "physical_cc_metric_enabled": method == "metric",
                    "metric_experimental": method == "metric",
                    "external_orbital_certificate_qualified": true,
                    "api_reported_convergence": report(energy.convergence),
                    "native_converged": diagnostics.native_converged,
                    "native_iterations": diagnostics.native_iterations,
                    "orbital_residual": diagnostics.external_core_gradient_norm,
                    "retained_core_residual": diagnostics.retained_core_gradient_norm,
                    "full_core_residual": diagnostics.full_core_gradient_norm,
                    "full_core_stationary": diagnostics.full_core_stationary(),
                    "post_cc_gradient_included": diagnostics.post_cc_gradient_included,
                    "actual_orbital_iterations": diagnostics.external_iterations,
                    "requested_orbital_tolerance": 1e-5,
                    "orbital_max_iterations": 40,
                    "sampling": if method == "metric" {
                        "experimental physical CC metric at Gamma with fixed exchange radii; unconverged pilot"
                    } else {
                        "legacy Gamma implementation with fixed exchange radii; unconverged pilot"
                    },
                    "periodic_external_integrals_qualified": false
                }),
            ))
        }
        _ => Err("method must be native, legacy, or metric".into()),
    }
}

fn run() -> Outcome<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() > 3 || args.first().is_some_and(|s| s == "--help" || s == "-h") {
        return Err(
            "usage: wgxtb_periodic_energy_panel [PANEL_JSON] [native|legacy|metric] [FRAME_ID]"
                .into(),
        );
    }
    let panel_path = args.first().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/wgxtb-reference-panel-20261109/periodic/panel.json")
    });
    let method = args.get(1).map(String::as_str).unwrap_or("native");
    if !matches!(method, "native" | "legacy" | "metric") {
        return Err("method must be native, legacy, or metric".into());
    }
    let bytes = std::fs::read(&panel_path)?;
    let panel: Panel = serde_json::from_slice(&bytes)?;
    if panel.schema_version != 1
        || panel.coordinate_unit != "angstrom"
        || panel.energy_unit != "eV/cell"
        || panel.atoms_per_cell != 32
    {
        return Err("unsupported periodic panel schema or units".into());
    }
    let frame_id = args
        .get(2)
        .map(String::as_str)
        .unwrap_or(&panel.anchor_frame_id);
    let mut matches = panel.frames.iter().filter(|frame| frame.id == frame_id);
    let frame = matches.next().ok_or("frame selection is empty")?;
    if matches.next().is_some()
        || !frame.reference_energy_ev.is_finite()
        || frame.reference_quantization_ev != 0.001
    {
        return Err("ambiguous frame or invalid reference metadata".into());
    }
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    println!(
        "{}",
        json!({
            "kind": "run_metadata", "schema_version": 1, "panel_path": panel_path,
            "frame_id": frame.id, "method": method, "backend": "CPU",
            "physical_cc_metric_enabled": method == "metric",
            "metric_experimental": method == "metric",
            "energy_threshold_hartree": options.energy_tolerance,
            "density_threshold": options.density_tolerance, "temperature_kelvin": 0.0,
            "native_max_iterations": options.max_iter,
            "native_sampling": "Gamma only with fixed exchange radii; unconverged pilot",
            "gamma_rd_bohr": GAMMA_RD_BOHR, "gamma_rc_bohr": GAMMA_RC_BOHR,
            "gamma_radii_origin": "fixed Rd=0.22 Lmin, Rc=0.45 Lmin; source C32 Lmin=3.56074511 angstrom",
            "gamma_exchange_radii_converged": false, "gamma_supercell_converged": false,
            "legacy_grid_level": 0, "legacy_radial_scales": [1.0],
            "hartree_to_ev": HARTREE_TO_EV, "angstrom_to_bohr": ANGSTROM_TO_BOHR,
            "geometry_convention": "exact published cell and coordinates; no optimization",
            "state_provenance": "neutral restricted C32 is an explicit physical-state inference; source has no charge/spin keys",
            "reference_label": "published approximate finite-basis/finite-size corrected CCSD(T); no CBS claim",
            "force_columns": "source DFT forces; never evaluated or scored here",
            "absolute_energy_comparison": "invalid across methods; compare same-cell frame differences",
            "outer_timeout_seconds": 55.0
        })
    );
    let started = Instant::now();
    let result = evaluate(frame, method, &options);
    let elapsed = started.elapsed().as_secs_f64();
    let mut row = json!({
        "kind": "frame", "frame_id": frame.id, "source_frame_1based": frame.source_frame_1based,
        "method": method, "natoms": 32, "periodic": frame.periodic,
        "total_charge": 0, "num_unpaired": 0, "elapsed_seconds": elapsed,
        "timing_scope": "fresh structure, model preparation, energy",
        "source_geometry_sha256": frame.source_geometry_sha256,
        "reference_energy_ev_per_cell": frame.reference_energy_ev,
        "reference_quantization_ev_per_cell": frame.reference_quantization_ev,
        "energy_hartree": null, "energy_ev_per_cell": null, "success": false,
        "legacy_certificate_qualified": true,
        "certificate_scope": "native SCF plus optimized external-Q core; post-CC stationarity excluded",
        "metric_experimental": method == "metric"
    });
    let success = match result {
        Ok((energy, converged, certificate)) => {
            let success = converged && energy.is_finite();
            row["energy_hartree"] = json!(energy);
            row["energy_ev_per_cell"] = json!(energy * HARTREE_TO_EV);
            row["certificate"] = certificate;
            row["success"] = json!(success);
            if !success {
                row["error"] = json!("nonconverged API result or nonfinite energy");
            }
            success
        }
        Err(error) => {
            row["error"] = json!(error.to_string());
            false
        }
    };
    println!("{row}");
    if !success {
        return Err(format!("{method} frame {frame_id} failed").into());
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
