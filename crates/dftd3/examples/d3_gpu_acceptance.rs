//! Explicit hardware acceptance: CPU f64 versus the complete resident f32 D3 graph.
use dftd3::{
    D3Cutoff, D3Dispersion, D3Parameters,
    webgpu::{GpuD3, GpuD3Context},
};
use mctc::io::{CoordinateUnit, read_xyz};
use std::{
    fs::File,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

fn metrics(gpu: &[f32], cpu: &[f64]) -> (f64, f64, f64) {
    assert_eq!(gpu.len(), cpu.len());
    let (mut sq, mut norm, mut maxerr, mut maxref) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &c) in gpu.iter().zip(cpu) {
        assert!(g.is_finite() && c.is_finite());
        let e = (f64::from(g) - c).abs();
        sq += e * e;
        norm += c * c;
        maxerr = maxerr.max(e);
        maxref = maxref.max(c.abs());
    }
    (
        sq.sqrt() / norm.sqrt().max(1e-30),
        maxerr / maxref.max(1e-30),
        maxerr,
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let inputs = root.join("benchmarks/d3-rust-delivery-20260909/inputs");
    let selection = std::env::args().nth(1);
    let context = pollster::block_on(GpuD3Context::request())?;
    println!("ADAPTER {:?}", context.adapter_info());
    println!(
        "case,atoms,cpu_E,gpu_E,E_rel,g_L2_rel,g_Linf_rel,g_abs,sigma_rel,sigma_abs,cn_rel,bj_rel,atm_rel,resident_wall_ms,persistent_bytes"
    );
    let mut tested = 0;
    for name in [
        "caffeine.xyz",
        "caffeine4_dense.xyz",
        "caffeine8_dense.xyz",
        "caffeine12_dense.xyz",
        "tio2_1x1x2_cluster.xyz",
        "tio2_2x2x2_cluster.xyz",
        "tio2_3x3x2_cluster.xyz",
        "tio2_4x4x2_cluster.xyz",
    ] {
        if selection.as_deref().is_some_and(|s| s != name) {
            continue;
        }
        tested += 1;
        let mol = read_xyz(File::open(inputs.join(name))?, CoordinateUnit::Angstrom)?;
        let cut = D3Cutoff::new(40.0, 60.0, 40.0);
        let cpu = D3Dispersion::pbe_bj(&mol)?
            .with_cutoff(cut)?
            .with_num_threads(1)?;
        let expected = cpu.energy_atomwise_gradient_sigma(&mol)?;
        let reference_cn = cpu.coordination_numbers(&mol)?;
        let decomposition = cpu.pairwise_energies(&mol)?;
        let gpu = GpuD3::new(Arc::clone(&context), &mol, D3Parameters::PBE_BJ, cut)?;
        gpu.submit();
        let actual = gpu.readback()?;
        let e = (f64::from(actual.energy) - expected.0).abs() / expected.0.abs();
        let g = metrics(
            actual.gradient.as_flattened(),
            expected.2.as_slice().unwrap(),
        );
        let sigma = metrics(actual.sigma.as_flattened(), expected.3.as_slice().unwrap());
        let cn = metrics(
            &actual.coordination_numbers,
            reference_cn.as_slice().unwrap(),
        );
        let bj = (f64::from(actual.two_body_energy) - decomposition.0.sum()).abs()
            / decomposition.0.sum().abs();
        let atm = (f64::from(actual.three_body_energy) - decomposition.1.sum()).abs()
            / decomposition.1.sum().abs();
        assert!(
            e < 1e-3
                && g.0 < 1e-3
                && g.1 < 1e-3
                && sigma.0 < 1e-3
                && sigma.1 < 1e-3
                && cn.0 < 1e-3
                && bj < 1e-3
                && atm < 1e-3,
            "parity failure {name}: E={e:e} grad={g:?} sigma={sigma:?} CN={cn:?} BJ={bj:e} ATM={atm:e}"
        );
        // Ten queue-ordered evaluations, zero transfers between graph executions.
        let start = Instant::now();
        let mut encoder = context.device().create_command_encoder(&Default::default());
        for _ in 0..10 {
            gpu.encode(&mut encoder);
        }
        let submission = context.queue().submit([encoder.finish()]);
        context.device().poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(8)),
        })?;
        let wall = start.elapsed().as_secs_f64() * 100.0;
        let repeated = gpu.readback()?;
        assert_eq!(actual.energy, repeated.energy);
        assert_eq!(actual.gradient, repeated.gradient);
        println!(
            "{name},{},{:.12e},{:.12e},{e:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{bj:.6e},{atm:.6e},{wall:.6},{}",
            mol.natoms,
            expected.0,
            actual.energy,
            g.0,
            g.1,
            g.2,
            sigma.0,
            sigma.2,
            cn.0,
            gpu.allocated_bytes()
        );
    }
    if tested == 0 {
        return Err("no matching acceptance fixture".into());
    }
    println!("ACCEPTED {tested} fixtures");
    Ok(())
}
