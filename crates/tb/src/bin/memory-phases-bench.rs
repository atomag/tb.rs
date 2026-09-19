//! End-to-end acceptance probe for the memory-layout phases.
//! Run each immutable build in reversed A/B process order; compilation is excluded.
use anyhow::{bail, Context, Result};
use mctc::io::{read_structure, CoordinateUnit};
use std::{path::Path, time::Instant};
use tb::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy};
use tb::{
    xtb::{Gfn2, Gxtb, XtbCalculation, XtbModel},
    ScfOptions,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 8 {
        bail!(
            "usage: {} METHOD INPUT CHARGE UNPAIRED energy|gradient fresh|warm REPS",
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
    let reps: usize = args[7].parse().context("repetitions")?;
    if reps == 0 {
        bail!("repetitions must be positive");
    }
    let model = match args[1].as_str() {
        "gfn2" => XtbModel::Gfn2(Gfn2::default()),
        "gfn2-spin" => XtbModel::Gfn2(Gfn2::default().with_spin_polarization()),
        "gxtb-cpu" => {
            XtbModel::Gxtb(Gxtb::default().with_execution(GxtbExecutionPolicy::cpu_reference()))
        }
        "gxtb-gpu" => XtbModel::Gxtb(Gxtb::default().with_execution(GxtbExecutionPolicy {
            one_electron: ScfGxtbOneElectronPolicy::WebGpuF32Required,
            scf: ScfGxtbScfPolicy::WebGpuF32ResidentScfRequired,
        })),
        _ => bail!("invalid method"),
    };
    let options = ScfOptions {
        max_iterations: 400,
        ..ScfOptions::default()
    };
    let mut calculation: Option<XtbCalculation> = None;
    for rep in 0..reps {
        if fresh {
            calculation = None;
        }
        let started = Instant::now();
        if calculation.is_none() {
            calculation = Some(model.clone().prepare(structure.clone())?);
        }
        let calc = calculation.as_mut().unwrap();
        calc.reset_state();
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
            "mode":args[6], "repetition":rep, "n":calc.basis().nao(), "nat":structure.natoms,
            "wall_s":elapsed, "energy":energy.total, "iterations":energy.convergence.iterations,
            "converged":energy.convergence.converged, "gradient":gradient, "stress":stress})
        );
    }
    Ok(())
}
