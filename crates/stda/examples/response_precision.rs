//! Diagnose ground-state precision propagation into a borrowed response boundary.
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;
use tb::properties::{
    ExcitationMethod, ExcitationRequest, TransitionResponseMethod, TransitionResponseRequest,
};
use tb::xtb::gxtb;

use tb::xtb::{Gxtb, ScfOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

fn caffeine_cluster(copies: usize) -> Result<Structure> {
    if ![1, 2, 4, 8].contains(&copies) {
        return Err("caffeine copies must be 1, 2, 4, or 8".into());
    }
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz");
    let source_sha256 = format!("{:x}", Sha256::digest(std::fs::read(&source)?));
    if source_sha256 != "9f5af636831bdc58cae3057cf82e98266e135800d56c09e1f0aee370ed2cdc88" {
        return Err("caffeine fixture checksum changed".into());
    }
    let monomer = read_structure(&source, None, CoordinateUnit::Angstrom)?;
    let mut elements = Vec::with_capacity(copies * monomer.natoms);
    let mut positions = Vec::with_capacity(copies * monomer.natoms);
    for copy in 0..copies {
        let shift = [
            10.0 * ((copy / 2) % 2) as f64,
            8.0 * (copy % 2) as f64,
            7.0 * (copy / 4) as f64 + (copy % 2) as f64,
        ];
        elements.extend_from_slice(&monomer.elements);
        positions.extend(monomer.positions.iter().map(|p| {
            nalgebra::Point3::new(
                p.x + shift[0] * BOHR_PER_ANGSTROM,
                p.y + shift[1] * BOHR_PER_ANGSTROM,
                p.z + shift[2] * BOHR_PER_ANGSTROM,
            )
        }));
    }
    Ok(Structure::new(elements, positions)?)
}

fn target_structure(target: &str) -> Result<Structure> {
    if let Some(copies) = target.strip_prefix("caffeine:") {
        caffeine_cluster(copies.parse()?)
    } else {
        Ok(read_structure(
            Path::new(target),
            None,
            CoordinateUnit::Angstrom,
        )?)
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if !(3..=5).contains(&args.len()) {
        return Err(
            "usage: response_precision <structure.xyz|caffeine:N> <roots> [default|tight] [policy]"
                .into(),
        );
    }
    let structure = target_structure(&args[1])?;
    let nstates: usize = args[2].parse()?;
    if nstates == 0 {
        return Err("roots must be positive".into());
    }
    let accuracy_filter = args.get(3).map(String::as_str);
    let policy_filter = args.get(4).map(String::as_str);
    for (accuracy, energy_threshold, density_threshold) in
        [("default", 1.0e-6, 2.0e-5), ("tight", 1.0e-10, 2.0e-7)]
    {
        if accuracy_filter.is_some_and(|requested| requested != accuracy) {
            continue;
        }
        for (policy, one_electron, scf) in [
            ("cpu", gxtb::scf::OneElectronPolicy::CpuF64, gxtb::scf::IterationPolicy::CpuF64),
            (
                "gpu",
                gxtb::scf::OneElectronPolicy::WebGpuF32Required,
                gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired,
            ),
            (
                "cpu_h0_gpu_scf",
                gxtb::scf::OneElectronPolicy::CpuF64,
                gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired,
            ),
            ("gpu_h0_cpu_scf", gxtb::scf::OneElectronPolicy::WebGpuF32Required, gxtb::scf::IterationPolicy::CpuF64),
        ] {
            if policy_filter.is_some_and(|requested| requested != policy) {
                continue;
            }
            let mut session = Gxtb::default()
                .with_execution(gxtb::scf::ExecutionPolicy { one_electron, scf })
                .prepare(structure.clone())?;
            let options = ScfOptions {
                eigensolver: tb::scf::ScfEigensolver::Sygvd,
                energy_threshold,
                density_threshold,
                ..Default::default()
            };
            let energy = session.energy(&options)?;
            if !energy.convergence.converged {
                println!(
                    "{}",
                    json!({"policy":policy,"accuracy":accuracy,"converged":false,
                    "iterations":energy.convergence.iterations})
                );
                continue;
            }
            // Match the lifecycle benchmark's explicitly restored restart boundary.
            let restart = session.state()?.ok_or("missing accepted state")?.clone();
            session.replace_state(restart)?;
            let energy = session.energy(&options)?;
            if !energy.convergence.converged {
                return Err("restart failed convergence".into());
            }
            let state = session.state()?.ok_or("missing accepted state")?;
            let input = stda::prepare_gxtb_response(&structure, session.basis(), state)?;
            let mut prepared = input.prepare(&structure)?;
            let spectrum = prepared.spectrum(ExcitationRequest {
                method: ExcitationMethod::StdaGxtb,
                nstates,
                include_transition_vectors: true,
            })?;
            let mut responses = Vec::new();
            for method in [
                TransitionResponseMethod::StdaGxtbSos,
                TransitionResponseMethod::StdaGxtbLinearResponse,
            ] {
                let response = prepared.transition_response(TransitionResponseRequest {
                    method,
                    nstates,
                    frequencies_ev: vec![0.0, 0.65, 1.16],
                })?;
                responses.push(json!({"method":format!("{method:?}"),
                    "tensors":response.tensors_au.iter().map(|t|t.tensor_au).collect::<Vec<_>>()}));
            }
            println!(
                "{}",
                json!({"policy":policy,"accuracy":accuracy,"converged":true,
                "energy_hartree":energy.total,"iterations":energy.convergence.iterations,
                "orbital_energies":state.emo[0].to_vec(),
                "coefficients":state.coeff[0].iter().copied().collect::<Vec<_>>(),
                "energies_ev":spectrum.states.iter().map(|s|s.energy_ev).collect::<Vec<_>>(),
                "oscillator_strengths":spectrum.states.iter().map(|s|s.oscillator_strength).collect::<Vec<_>>(),
                "responses":responses})
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}
