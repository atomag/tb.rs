//! Separate optical spectra from SCF and linear-response benchmark costs.
//! Coordinates are read in Angstrom; emitted energies and wavelengths use eV and nm.
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::json;
use std::path::Path;
use std::time::Instant;
use tb::properties::{ExcitationMethod, ExcitationRequest};
use tb::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy};
use tb::xtb::{Gxtb, ScfOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn emit_spectrum(
    structure: &Structure,
    input: &stda::ResponseInput<'_>,
    method: ExcitationMethod,
    nstates: usize,
    policy: &str,
    ground_ms: f64,
) -> Result<()> {
    let started = Instant::now();
    let mut prepared = input.prepare(structure)?;
    let preparation_ms = started.elapsed().as_secs_f64() * 1.0e3;
    let started = Instant::now();
    let spectrum = prepared.spectrum(ExcitationRequest {
        method,
        nstates,
        include_transition_vectors: false,
    })?;
    let spectrum_ms = started.elapsed().as_secs_f64() * 1.0e3;
    if spectrum.states.len() != nstates
        || spectrum.states.iter().any(|state| {
            !state.energy_ev.is_finite()
                || state.energy_ev <= 0.0
                || state.oscillator_strength.is_none_or(|f| !f.is_finite() || f < 0.0)
        })
    {
        return Err("spectrum contains missing or invalid states".into());
    }
    println!(
        "{}",
        json!({"policy":policy,"method":format!("{method:?}"),"natoms":structure.natoms,
            "ground_ms":ground_ms,"preparation_ms":preparation_ms,"spectrum_ms":spectrum_ms,
            "states":spectrum.states.iter().enumerate().map(|(index,state)| json!({
                "state":index+1,"energy_ev":state.energy_ev,
                "wavelength_nm":1239.841_984_332_002_6/state.energy_ev,
                "oscillator_strength":state.oscillator_strength,
                "transition_dipole_au":state.transition_dipole_au
            })).collect::<Vec<_>>()})
    );
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: absorption_spectrum <structure.xyz> <xtb|cpu|pipeline> <states>".into());
    }
    let policy = args[2].as_str();
    if !["xtb", "cpu", "pipeline"].contains(&policy) {
        return Err("unknown ground-state policy".into());
    }
    let nstates: usize = args[3].parse()?;
    if nstates == 0 {
        return Err("states must be positive".into());
    }
    let structure = read_structure(Path::new(&args[1]), None, CoordinateUnit::Angstrom)?;
    let started = Instant::now();
    if policy == "xtb" {
        let input = stda::prepare_xtb_ground_state(&structure)?;
        emit_spectrum(&structure, &input, ExcitationMethod::StdaXtb, nstates, policy,
            started.elapsed().as_secs_f64() * 1.0e3)
    } else {
        let execution = if policy == "cpu" {
            GxtbExecutionPolicy {
                one_electron: ScfGxtbOneElectronPolicy::CpuF64,
                scf: ScfGxtbScfPolicy::CpuF64,
            }
        } else {
            GxtbExecutionPolicy {
                one_electron: ScfGxtbOneElectronPolicy::WebGpuF32Required,
                scf: ScfGxtbScfPolicy::WebGpuF32GenerationPipelineRequired,
            }
        };
        let mut calculation = Gxtb::default().with_execution(execution).prepare(structure.clone())?;
        let energy = calculation.energy(&ScfOptions {
            eigensolver: tb::scf::ScfEigensolver::Sygvd,
            ..Default::default()
        })?;
        if !energy.convergence.converged || !energy.total.is_finite() {
            return Err("ground state did not converge to a finite energy".into());
        }
        let state = calculation.state()?.ok_or("missing accepted electronic state")?;
        let input = stda::prepare_gxtb_response(&structure, calculation.basis(), state)?;
        emit_spectrum(&structure, &input, ExcitationMethod::StdaGxtb, nstates, policy,
            started.elapsed().as_secs_f64() * 1.0e3)
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}
