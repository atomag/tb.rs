//! Reproducible caffeine lifecycle benchmark; every failed convergence is fatal.
//! Run: cargo run -p stda --release --offline --features tb/webgpu,tb/runtime-diagnostics
//! --example caffeine_lifecycle -- cpu 1 3
//! Policies: cpu, hybrid-cpu, hybrid, overlap, pipeline, resident, xtb. Counts: 1, 2, 4, 8. Coordinates remain in Bohr.
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;
use stda::ResponseInput;
use tb::properties::{
    ExcitationMethod, ExcitationRequest, TransitionResponseMethod, TransitionResponseRequest,
};
use tb::xtb::gxtb;

use tb::xtb::{Gxtb, GxtbCalculation, ScfOptions, StateReuse};
use tb::WebGpuTelemetrySnapshot;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

fn caffeine_cluster(copies: usize) -> Result<Structure> {
    if ![1, 2, 4, 8].contains(&copies) {
        return Err("copies must be 1, 2, 4, or 8".into());
    }
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz");
    let source_sha256 = format!("{:x}", Sha256::digest(std::fs::read(&source)?));
    if source_sha256 != "9f5af636831bdc58cae3057cf82e98266e135800d56c09e1f0aee370ed2cdc88" {
        return Err("caffeine fixture checksum changed; establish a new paired baseline".into());
    }
    let monomer = read_structure(&source, None, CoordinateUnit::Angstrom)?;
    if monomer.natoms != 24 || monomer.total_charge != 0.0 || monomer.num_unpaired != 0 {
        return Err("unexpected caffeine monomer topology or charge/spin".into());
    }
    let mut elements = Vec::with_capacity(copies * monomer.natoms);
    let mut positions: Vec<nalgebra::Point3<f64>> = Vec::with_capacity(copies * monomer.natoms);
    let mut translations = Vec::with_capacity(copies);
    for copy in 0..copies {
        let shift = [
            10.0 * ((copy / 2) % 2) as f64,
            8.0 * (copy % 2) as f64,
            7.0 * (copy / 4) as f64 + (copy % 2) as f64,
        ];
        translations.push(shift);
        elements.extend_from_slice(&monomer.elements);
        positions.extend(monomer.positions.iter().map(|p| {
            nalgebra::Point3::new(
                p.x + shift[0] * BOHR_PER_ANGSTROM,
                p.y + shift[1] * BOHR_PER_ANGSTROM,
                p.z + shift[2] * BOHR_PER_ANGSTROM,
            )
        }));
    }
    let cluster = Structure::new(elements, positions)?;
    let mut minimum = f64::INFINITY;
    for i in 0..cluster.natoms {
        for j in 0..i {
            if i / 24 != j / 24 {
                minimum = minimum.min((cluster.positions[i] - cluster.positions[j]).norm());
            }
        }
    }
    if copies > 1 && minimum < 1.8 * BOHR_PER_ANGSTROM {
        return Err("cluster has an intermonomer contact shorter than 1.8 Angstrom".into());
    }
    println!(
        "{}",
        json!({"record":"fixture", "source":"bench_data/caffeine.xyz",
        "source_sha256":source_sha256,
        "copies":copies, "natoms":cluster.natoms, "translations_angstrom":translations,
        "minimum_intermonomer_distance_angstrom":if minimum.is_finite() { Some(minimum / BOHR_PER_ANGSTROM) } else { None },
        "charge":0, "unpaired":0, "geometry_status":"constructed benchmark cluster"})
    );
    Ok(cluster)
}

fn gpu_value(snapshot: Option<WebGpuTelemetrySnapshot>) -> Value {
    snapshot.map_or(Value::Null, |t| json!({
        "device_requests":t.device_requests,"device_initialization_ms":t.device_initialization_ns as f64 * 1e-6,
        "pipeline_compilations":t.pipeline_compilations,"buffer_allocations":t.buffer_allocations,
        "buffer_bytes":t.buffer_bytes,"initialization_bytes":t.initialization_bytes,
        "upload_calls":t.upload_calls,"upload_bytes":t.upload_bytes,
        "host_write_bytes":t.initialization_bytes.saturating_add(t.upload_bytes),
        "readback_calls":t.readback_calls,"readback_bytes":t.readback_bytes,
        "submissions":t.submissions,"hard_waits":t.hard_waits,
        "staging_allocations":t.staging_allocations,"staging_reuses":t.staging_reuses
    }))
}

fn energy(
    session: &mut GxtbCalculation,
    options: &ScfOptions,
    phase: &str,
    repetition: usize,
    before: WebGpuTelemetrySnapshot,
    started: Instant,
) -> Result<()> {
    let result = session.energy(options)?;
    let wall_ms = started.elapsed().as_secs_f64() * 1e3;
    if !result.convergence.converged || !result.total.is_finite() {
        return Err(format!(
            "{phase}: unconverged/nonfinite SCF after {} cycles",
            result.convergence.iterations
        )
        .into());
    }
    println!(
        "{}",
        json!({"record":"energy", "phase":phase,"repetition":repetition,
        "wall_ms":wall_ms,"energy_hartree":result.total,"iterations":result.convergence.iterations,
        "converged":true,"gpu":gpu_value(session.gpu_telemetry().map(|t| t.delta_since(before)))})
    );
    Ok(())
}

fn responses(
    structure: &Structure,
    input: &ResponseInput<'_>,
    method: ExcitationMethod,
    repeats: usize,
    nstates: usize,
) -> Result<()> {
    let preparation_started = Instant::now();
    let mut prepared = input.prepare(structure)?;
    println!(
        "{}",
        json!({"record":"preparation", "phase":"response_geometry",
        "wall_ms":preparation_started.elapsed().as_secs_f64() * 1e3})
    );
    for repetition in 0..repeats {
        let started = Instant::now();
        let spectrum = prepared.spectrum(ExcitationRequest {
            method,
            nstates,
            include_transition_vectors: true,
        })?;
        let wall_ms = started.elapsed().as_secs_f64() * 1e3;
        if spectrum.states.len() != nstates
            || spectrum.states.iter().any(|s| {
                !s.energy_ev.is_finite() || s.oscillator_strength.is_none_or(|v| !v.is_finite())
            })
        {
            return Err("invalid excitation spectrum".into());
        }
        println!(
            "{}",
            json!({"record":"response","phase":"spectrum","repetition":repetition,
            "wall_ms":wall_ms,"energies_ev":spectrum.states.iter().map(|s|s.energy_ev).collect::<Vec<_>>(),
            "oscillator_strengths":spectrum.states.iter().map(|s|s.oscillator_strength).collect::<Vec<_>>()})
        );
        for (label, response_method) in match method {
            ExcitationMethod::StdaXtb => [
                ("sos", TransitionResponseMethod::StdaXtbSos),
                ("linear", TransitionResponseMethod::StdaXtbLinearResponse),
            ],
            _ => [
                ("sos", TransitionResponseMethod::StdaGxtbSos),
                ("linear", TransitionResponseMethod::StdaGxtbLinearResponse),
            ],
        } {
            // Change a nonzero frequency between calls to exercise matrix preparation reuse.
            let frequencies_ev = vec![0.0, 0.65 + 0.01 * (repetition % 2) as f64, 1.16];
            let started = Instant::now();
            let response = prepared.transition_response(TransitionResponseRequest {
                method: response_method,
                nstates,
                frequencies_ev,
            })?;
            let wall_ms = started.elapsed().as_secs_f64() * 1e3;
            if response
                .tensors_au
                .iter()
                .flat_map(|t| t.tensor_au.iter().flatten())
                .any(|v| !v.is_finite())
            {
                return Err("nonfinite response tensor".into());
            }
            println!(
                "{}",
                json!({"record":"response","phase":label,"repetition":repetition,
                "wall_ms":wall_ms,"frequencies_ev":response.frequencies_ev,
                "tensors_au":response.tensors_au.iter().map(|t|t.tensor_au).collect::<Vec<_>>()})
            );
        }
        let stats = prepared.stats();
        println!(
            "{}",
            json!({"record":"response_work", "repetition":repetition,
            "overlap_builds":stats.overlap_builds,"lowdin_builds":stats.lowdin_builds,
            "spectrum_builds":stats.spectrum_builds,"linear_builds":stats.linear_builds,
            "inverse_builds":stats.inverse_builds,"factorizations":stats.factorizations,
            "scratch_allocations":stats.scratch_allocations,"scratch_bytes":stats.scratch_bytes,
            "packed_matrix_bytes":stats.packed_matrix_bytes})
        );
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: caffeine_lifecycle <cpu|hybrid-cpu|hybrid|overlap|pipeline|resident|xtb> <1|2|4|8> <repeats>".into());
    }
    let policy = args[1].as_str();
    if ![
        "cpu",
        "hybrid-cpu",
        "hybrid",
        "overlap",
        "pipeline",
        "resident",
        "xtb",
    ]
    .contains(&policy)
    {
        return Err("unknown policy".into());
    }
    let copies = args[2].parse::<usize>()?;
    let repeats = args[3].parse::<usize>()?;
    if repeats == 0 {
        return Err("repeats must be positive".into());
    }
    let structure = caffeine_cluster(copies)?;
    let nstates = 8 * copies;
    println!(
        "{}",
        json!({"record":"protocol","policy":policy,"repeats":repeats,"nstates":nstates,
        "response_storage":"one geometry, one spectrum, one linear active space; reusable factor/pivot/RHS", "restart_restore_in_timer":false,
        "gpu_boundary":"API payloads and explicit app buffers; private driver/wgpu storage excluded",
        "rss_boundary":"external process peak RSS; includes all phases"})
    );
    if policy == "xtb" {
        let started = Instant::now();
        let input = stda::prepare_xtb_ground_state(&structure)?;
        println!(
            "{}",
            json!({"record":"preparation","phase":"xtb4stda_ground","wall_ms":started.elapsed().as_secs_f64()*1e3,
            "nao":input.basis().nao()})
        );
        return responses(
            &structure,
            &input,
            ExcitationMethod::StdaXtb,
            repeats,
            nstates,
        );
    }
    let execution = match policy {
        "hybrid-cpu" => gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::CpuF64,
            scf: gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired,
        },
        "hybrid" => gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired,
        },
        "overlap" => gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32FusedHybridOverlapRequired,
        },
        "pipeline" => gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired,
        },
        "resident" => gxtb::scf::ExecutionPolicy::resident_webgpu_required(),
        _ => gxtb::scf::ExecutionPolicy::default(),
    };
    let method = Gxtb::default().with_execution(execution);
    let options = ScfOptions {
        eigensolver: tb::scf::ScfEigensolver::Sygvd,
        ..Default::default()
    };
    let started = Instant::now();
    let mut session = method.clone().prepare(structure.clone())?;
    energy(
        &mut session,
        &options,
        "first_session",
        0,
        Default::default(),
        started,
    )?;
    let frozen = session.state()?.ok_or("missing converged state")?.clone();
    for repetition in 0..repeats {
        let started = Instant::now();
        let mut fresh = method.clone().prepare(structure.clone())?;
        energy(
            &mut fresh,
            &options,
            "fresh_session",
            repetition,
            Default::default(),
            started,
        )?;
    }
    for repetition in 0..repeats {
        let before = session.gpu_telemetry().unwrap_or_default();
        let started = Instant::now();
        session.reset_state();
        energy(
            &mut session,
            &options,
            "cold_state",
            repetition,
            before,
            started,
        )?;
    }
    for repetition in 0..repeats {
        session.replace_state(frozen.clone())?;
        let before = session.gpu_telemetry().unwrap_or_default();
        energy(
            &mut session,
            &options,
            "fixed_restart",
            repetition,
            before,
            Instant::now(),
        )?;
    }
    let started = Instant::now();
    let input = stda::prepare_gxtb_response(
        session.structure(),
        session.basis(),
        session.state()?.ok_or("missing state")?,
    )?;
    println!(
        "{}",
        json!({"record":"preparation","phase":"gxtb_response_input","wall_ms":started.elapsed().as_secs_f64()*1e3,
        "nao":input.basis().nao()})
    );
    responses(
        session.structure(),
        &input,
        ExcitationMethod::StdaGxtb,
        repeats,
        nstates,
    )?;
    drop(input);
    for repetition in 0..repeats {
        let mut next = structure.clone();
        next.positions[0].x += 0.002 * (repetition + 1) as f64;
        let before = session.gpu_telemetry().unwrap_or_default();
        let started = Instant::now();
        session.replace_structure(next, StateReuse::Preserve)?;
        energy(
            &mut session,
            &options,
            "geometry_update",
            repetition,
            before,
            started,
        )?;
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_ladder_preserves_topology_and_deterministic_geometry() {
        let monomer = caffeine_cluster(1).unwrap();
        for copies in [1, 2, 4, 8] {
            let cluster = caffeine_cluster(copies).unwrap();
            assert_eq!(cluster, caffeine_cluster(copies).unwrap());
            assert_eq!(cluster.natoms, 24 * copies);
            for copy in 0..copies {
                assert_eq!(
                    &cluster.elements[copy * 24..(copy + 1) * 24],
                    &monomer.elements
                );
                let origin = cluster.positions[copy * 24];
                for atom in 1..24 {
                    let delta = (cluster.positions[copy * 24 + atom] - origin)
                        - (monomer.positions[atom] - monomer.positions[0]);
                    assert!(delta.norm() < 1.0e-13);
                }
            }
        }
        for copies in [0, 3, 16] {
            assert!(caffeine_cluster(copies).is_err());
        }
    }
}
