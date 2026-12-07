//! End-to-end acceptance probe for the memory-layout phases.
//! Run each immutable build in reversed A/B process order; compilation is excluded.
use anyhow::{bail, Context, Result};
use mctc::io::{read_structure, CoordinateUnit};
use std::{io::{self, Write}, path::Path, time::Instant};
use tb::xtb::gxtb;

use tb::{
    ScfOptions,
    xtb::{Gfn2, Gxtb, XtbCalculation, XtbModel},
};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if !(8..=9).contains(&args.len()) {
        bail!(
            "usage: {} METHOD INPUT CHARGE UNPAIRED energy|gradient fresh|warm REPS|serve [KT_HARTREE]",
            args[0]
        );
    }
    let mut structure = read_structure(Path::new(&args[2]), None, CoordinateUnit::Angstrom)?;
    structure.total_charge = args[3].parse().context("charge")?;
    structure.num_unpaired = args[4].parse().context("unpaired")?;
    let derivative = match args[5].as_str() {
        "energy" => false,
        "gradient" => true,
        _ => bail!("invalid operation"),
    };
    let fresh = match args[6].as_str() {
        "fresh" => true,
        "warm" => false,
        _ => bail!("invalid session mode"),
    };
    let serve = args[7] == "serve";
    let reps: usize = if serve { usize::MAX } else { args[7].parse().context("repetitions")? };
    if reps == 0 {
        bail!("repetitions must be positive");
    }
    let model = match args[1].as_str() {
        "gfn2" => XtbModel::Gfn2(Gfn2::default()),
        "gfn2-spin" => XtbModel::Gfn2(Gfn2::default().with_spin_polarization()),
        "gxtb-cpu" => XtbModel::Gxtb(
            Gxtb::default().with_execution(gxtb::scf::ExecutionPolicy::cpu_reference()),
        ),
        "gxtb-gpu" => XtbModel::Gxtb(Gxtb::default().with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())),
        _ => bail!("invalid method"),
    };
    let electronic_temperature = args
        .get(8)
        .map(|value| value.parse::<f64>().context("electronic temperature"))
        .transpose()?
        .map(tb::xtb::ElectronicTemperature::explicit)
        .transpose()?
        .unwrap_or_default();
    let options = ScfOptions {
        max_iter: 400,
        electronic_temperature,
        ..ScfOptions::default()
    };
    let mut calculation: Option<XtbCalculation> = None;
    let mut request = String::new();
    for rep in 0..reps {
        // Requests sit outside the measured interval and keep both A/B sessions warm.
        if serve {
            request.clear();
            if io::stdin().read_line(&mut request)? == 0 || request.trim() == "quit" {
                break;
            }
            if request.trim() != "run" {
                bail!("serve expects run or quit");
            }
        }
        if fresh {
            calculation = None;
        }
        let started = Instant::now();
        if calculation.is_none() {
            calculation = Some(model.clone().prepare(structure.clone())?);
        }
        let calc = calculation.as_mut().unwrap();
        calc.reset_state();
        let gpu_before = match calc {
            XtbCalculation::Gxtb(calculation) => calculation.gpu_telemetry(),
            _ => None,
        };
        let (energy, gradient, stress) = if derivative {
            let result = calc.gradient(&options)?;
            (
                result.energy,
                result.gradient.iter().copied().collect::<Vec<_>>(),
                result.stress.map(|a| a.iter().copied().collect::<Vec<_>>()),
            )
        } else {
            (calc.energy(&options)?, Vec::new(), None)
        };
        let elapsed = started.elapsed().as_secs_f64();
        let gpu_telemetry = match calc {
            XtbCalculation::Gxtb(calculation) => calculation.gpu_telemetry().map(|snapshot| {
                let delta = snapshot.delta_since(gpu_before.unwrap_or_default());
                serde_json::json!({
                    "device_requests": delta.device_requests,
                    "pipeline_compilations": delta.pipeline_compilations,
                    "buffer_allocations": delta.buffer_allocations,
                    "buffer_bytes": delta.buffer_bytes,
                    "dispatches": delta.dispatches,
                    "submissions": delta.submissions,
                    "hard_waits": delta.hard_waits,
                    "upload_calls": delta.upload_calls,
                    "upload_bytes": delta.upload_bytes,
                    "readback_calls": delta.readback_calls,
                    "readback_bytes": delta.readback_bytes,
                    "encode_ns": delta.encode_ns,
                    "wait_ns": delta.wait_ns,
                    "decode_ns": delta.decode_ns,
                })
            }),
            _ => None,
        };
        if !energy.total.is_finite()
            || !energy.convergence.converged
            || gradient.iter().any(|x| !x.is_finite())
        {
            bail!("invalid/unconverged result: {energy:?}");
        }
        // All required numerical output is retained; no density readback is induced.
        println!(
            "{}",
            serde_json::json!({"phase_probe":"e2e", "method":args[1], "operation":args[5],
            "mode":args[6], "kt_hartree":args.get(8), "repetition":rep, "n":calc.basis().nao(), "nat":structure.natoms,
            "wall_s":elapsed, "energy":energy.total, "iterations":energy.convergence.iterations,
            "converged":energy.convergence.converged, "gradient":gradient, "stress":stress,
            "gpu_telemetry":gpu_telemetry})
        );
        io::stdout().flush()?;
    }
    Ok(())
}
