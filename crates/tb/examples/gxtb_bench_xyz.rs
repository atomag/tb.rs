//! Time g-xTB energy + gradient for an xyz file.
//! usage: gxtb_bench_xyz INPUT.xyz CHARGE REPS [UNPAIRED]
//! GXTB_BENCH_DUMP=path writes the gradient-call energy and gradient.
//! GXTB_BENCH_GRAD_ONLY skips the energy call; GXTB_BENCH_LOOSE loosens SCF convergence.
//! GXTB_BENCH_GPU=1 (build with `--features webgpu`) runs the resident GPU SCF on the adapter
//! named by TB_WGPU_PCI (PCI bus id), or the default adapter.
use std::time::Instant;

use mctc::io::{read_structure, CoordinateUnit};
use tb::xtb::singlepoint::ScfOptions;
use tb::xtb::Gxtb;

fn method(energy_only: bool) -> anyhow::Result<Gxtb> {
    let method = Gxtb::default();
    if std::env::var_os("GXTB_BENCH_GPU").is_none() {
        return Ok(method);
    }
    #[cfg(feature = "webgpu")]
    {
        use tb::xtb::gxtb::{scf, ResponseLevel};
        let adapter = match std::env::var("TB_WGPU_PCI") {
            Ok(id) => scf::AdapterSelector::PciBusId(id),
            Err(_) => scf::AdapterSelector::Default,
        };
        let level = if energy_only { ResponseLevel::Energy } else { ResponseLevel::Gradient };
        Ok(method
            .with_adapter(adapter)
            .with_execution(scf::ExecutionPolicy::resident_webgpu_required())
            .with_response_level(level))
    }
    #[cfg(not(feature = "webgpu"))]
    {
        let _ = energy_only;
        anyhow::bail!("GXTB_BENCH_GPU needs --features webgpu")
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut s = read_structure(std::path::Path::new(&args[1]), None, CoordinateUnit::Angstrom)?;
    s.total_charge = args[2].parse()?;
    if let Some(unpaired) = args.get(4) {
        s.num_unpaired = unpaired.parse()?;
    }
    let reps: usize = args[3].parse()?;
    let natoms = s.positions.len();
    let grad_only = std::env::var_os("GXTB_BENCH_GRAD_ONLY").is_some();
    let options = if std::env::var_os("GXTB_BENCH_LOOSE").is_some() {
        ScfOptions { energy_tolerance: 1e-4, density_tolerance: 1e-2, ..ScfOptions::default() }
    } else {
        ScfOptions::default()
    };
    for rep in 0..reps {
        let (e_total, it_e, te) = if grad_only {
            (0.0, 0, 0.0)
        } else {
            let t0 = Instant::now();
            let mut calc = method(true)?.prepare(s.clone())?;
            let e = calc.energy(&options)?;
            (e.total, e.convergence.iterations, t0.elapsed().as_secs_f64())
        };
        let t1 = Instant::now();
        let mut calc = method(false)?.prepare(s.clone())?;
        let tp = t1.elapsed().as_secs_f64();
        let g = calc.gradient(&options)?;
        let tg = t1.elapsed().as_secs_f64();
        anyhow::ensure!(g.energy.convergence.converged, "gradient SCF did not converge");
        let nao = calc.nao();
        #[cfg(feature = "webgpu")]
        if std::env::var_os("GXTB_BENCH_TELEMETRY").is_some() {
            eprintln!("{:?}", calc.gpu_telemetry());
        }
        if let Ok(path) = std::env::var("GXTB_BENCH_DUMP") {
            let mut text = format!("{:.12}\n", g.energy.total);
            for row in g.gradient.rows() {
                text += &format!("{:.12e} {:.12e} {:.12e}\n", row[0], row[1], row[2]);
            }
            std::fs::write(path, text)?;
        }
        let gmax = g.gradient.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        println!(
            "{{\"rep\":{rep},\"nao\":{nao},\"natoms\":{natoms},\"prepare_s\":{tp:.9},\"energy_s\":{te:.9},\"grad_s\":{tg:.9},\"E\":{:.10},\"E_grad\":{:.10},\"gmax\":{gmax:.3e},\"it_e\":{},\"it_g\":{}}}",
            e_total, g.energy.total, it_e, g.energy.convergence.iterations
        );
    }
    Ok(())
}
