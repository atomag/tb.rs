//! Opt-in CPU Gamma phase populations, separate from the active voltage harness.
//!
//! Phase setup matches gxtb_voltage_diagnostic.rs as read at SHA
//! ebbfe26099c7e3ed8a63b408cfd2d3b93fdea3e2f5ea698c9d2fc880c34170e2.
//! All energies here are diagnostic values of the selected electronic root;
//! population checks alone do not qualify a phase, an SCF minimum, or a voltage.

use mctc::io::{read_poscar, CoordinateUnit};
use serde_json::{json, Value};
use std::{fs::File, path::PathBuf};
use tb::xtb::gxtb::{GxtbCpuRootSearch, GxtbPeriodicSampling};
use tb::xtb::{Gxtb, ScfOptions};

#[path = "support/gxtb_lowdin_population.rs"]
mod lowdin_population;

fn prepare_phase(name: &str, mesh: [usize; 3]) -> Result<GxtbCpuRootSearch, String> {
    if !matches!(name, "liBcc" | "graphite" | "lic6" | "lic12") {
        return Err(format!("unknown battery phase {name}"));
    }
    if !mesh.iter().all(|&repeat| repeat > 0 && repeat <= 4) {
        return Err("each Gamma replication must be between one and four".into());
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    let file = File::open(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let structure = read_poscar(file, CoordinateUnit::Angstrom)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let copies: usize = mesh.iter().product();
    let unpaired = if matches!(name, "lic6" | "lic12") && copies % 2 == 1 {
        1
    } else {
        0
    };
    let grid = GxtbPeriodicSampling::new(&structure, mesh, unpaired, 256)
        .map_err(|error| format!("Gamma sampling: {error}"))?;
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .map_err(|error| format!("D4 configuration: {error}"))?;
    grid.prepare(method, options)
        .map_err(|error| format!("phase preparation: {error}"))
}

fn phase_report(name: &str, mesh: [usize; 3]) -> Value {
    let mut search = match prepare_phase(name, mesh) {
        Ok(search) => search,
        Err(error) => {
            return json!({
                "phase":name,"mesh":mesh,"qualified":false,
                "stage":"preparation","error":error,
                "lowdin_report":{"available":false,"status":"unavailable"}
            })
        }
    };
    let initial_error = search
        .qualify_with_polish(250)
        .err()
        .map(|error| error.to_string());
    // Keep the failed primary attempt even when a later thermal candidate succeeds.
    let initial_attempt = json!({
        "qualification_error":initial_error,
        "result":search.result().map(|result| format!("{result:?}")),
        "certificate":search.certificate().map(|certificate| format!("{certificate:?}")),
        "work":format!("{:?}",search.work())
    });
    let mut thermal_recovery = None;
    if initial_error.is_some() && matches!(name, "lic6" | "lic12") {
        // The public thermal owner includes real zero-temperature cooling and
        // independent target-state qualification within its shared 250-cycle cap.
        // It never admits a warm free energy as a zero-temperature result.
        thermal_recovery = Some(match search.try_thermal_candidate(0.001, 128, 250) {
            Ok(report) => json!({
                "api_succeeded":true,"report":format!("{report:?}"),
                "target_root_qualified":search.certificate().is_some()
            }),
            Err(error) => json!({"api_succeeded":false,"error":error.to_string()}),
        });
    }
    let calc = search.calculation();
    let (population_report, state_metadata) = match (calc.state(), calc.overlap()) {
        (Ok(Some(state)), Ok(overlap)) => (
            lowdin_population::report(calc.structure(), state, overlap),
            json!({
                "available":true,"nspin":state.nspin,
                "electronic_temperature_hartree":state.kt,
                "target_electrons":state.nocc,"raw_alpha_beta_electrons":state.nel,
                "raw_occupation_sums":state.focc.iter().map(|occupation|occupation.sum()).collect::<Vec<_>>()
            }),
        ),
        (Ok(None), _) => (
            json!({"available":false,"status":"unavailable","error":"no electronic state"}),
            json!({"available":false}),
        ),
        (Err(error), _) | (_, Err(error)) => (
            json!({"available":false,"status":"unavailable","error":error.to_string()}),
            json!({"available":false,"error":error.to_string()}),
        ),
    };
    let qualified = search.certificate().is_some() && search.result().is_some();
    let copies: usize = mesh.iter().product();
    json!({
        "phase":name,"mesh":mesh,"copies":copies,"natom":calc.structure().natoms,
        "fixture_relative_path":format!("tests/fixtures/gxtb/battery_derivatives/{name}.poscar"),
        "qualified":qualified,
        "total_energy_hartree_per_supercell":search.result().map(|result|result.total),
        "total_energy_hartree_per_input_cell":search.result().map(|result|result.total / copies as f64),
        "electronic_root_certificate":search.certificate().map(|certificate|format!("{certificate:?}")),
        "qualification_error":search.qualification_error(),
        "initial_attempt":initial_attempt,
        "thermal_recovery":thermal_recovery,
        "root_work":format!("{:?}",search.work()),
        "state":state_metadata,
        "lowdin_report":population_report,
        "physical_stability_certified":false,
        "structure_relaxed":false,
        "voltage_accepted":false
    })
}

#[test]
#[ignore = "explicit CPU phase population probe; no physical stability or voltage acceptance"]
fn lowdin_phase_population_diagnostic() {
    let name = std::env::var("GXTB_VOLT_PHASE").unwrap_or_else(|_| "graphite".into());
    let mesh_text = std::env::var("GXTB_VOLT_MESH").unwrap_or_else(|_| "1,1,1".into());
    let mesh = mesh_text
        .split(',')
        .map(|value| value.parse::<usize>().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .and_then(|values| {
            <Vec<usize> as TryInto<[usize; 3]>>::try_into(values)
                .map_err(|_| "Gamma mesh needs exactly three repetitions".to_string())
        });
    let report = match mesh {
        Ok(mesh) => phase_report(&name, mesh),
        Err(error) => json!({
            "phase":name,"mesh_text":mesh_text,"qualified":false,
            "stage":"input","error":error,
            "lowdin_report":{"available":false,"status":"unavailable"}
        }),
    };
    // Emit the full record before either assertion, including failed attempts and
    // the final available density. A missing root cannot become a passing skip.
    println!("LOWDIN_PHASE {report}");
    assert!(
        report["qualified"] == true
            && report["electronic_root_certificate"].is_string()
            && report["total_energy_hartree_per_supercell"]
                .as_f64()
                .is_some_and(f64::is_finite),
        "qualified CPU root is missing; see LOWDIN_PHASE evidence"
    );
    assert!(
        report["lowdin_report"]["available"] == true
            && report["lowdin_report"]["status"] == "available",
        "Lowdin numerical diagnostic failed; see LOWDIN_PHASE evidence"
    );
}
