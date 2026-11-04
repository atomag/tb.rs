//! Opt-in, single-process-per-case revgxtb performance and numerical evidence.
#![cfg(feature = "webgpu")]
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::{Value, json};
use std::time::Instant;
use tb::xtb::{Gxtb, RevGxtb, RevGxtbSpace, ScfOptions};

#[path = "revgxtb_webgpu/resident.rs"]
mod fixtures;

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}
fn max_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}
fn run_case(name: &str, level: usize, gpu: bool) -> Value {
    let start = Instant::now();
    let t = Instant::now();
    let opts = options();
    let mut native = Gxtb::default().prepare(fixtures::molecule(name)).unwrap();
    assert!(native.energy(&opts).unwrap().convergence.converged);
    let state = native.state().unwrap().unwrap();
    let native_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let space = RevGxtbSpace::from_native(&native, &[1.0], level).unwrap();
    let space_ms = t.elapsed().as_secs_f64() * 1e3;
    let n = space.physical.dimension();
    let grids = space.physical.grid_points();
    let t = Instant::now();
    let space = if gpu {
        space.with_webgpu().unwrap()
    } else {
        space
    };
    let upload_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let model = RevGxtb::prepare_from_space(&native, &opts, state, &space).unwrap();
    let model_ms = t.elapsed().as_secs_f64() * 1e3;
    let initial = vec![0.0; model.dimension()];
    let t = Instant::now();
    let (x, result, iterations, control_bytes) = if gpu {
        let (x, r, it, report) = model.minimize_resident_webgpu(&initial, 1e-5, 80).unwrap();
        assert_eq!(report.terminal_materializations, 1);
        (x, r, it, report.control_readback_bytes)
    } else {
        let (x, r, it) = model.minimize(&initial, None, 1e-5, 80).unwrap();
        (x, r, it, 0)
    };
    let solve_ms = t.elapsed().as_secs_f64() * 1e3;
    let total_ms = start.elapsed().as_secs_f64() * 1e3;
    assert!(result.energy_hartree.is_finite());
    assert!(
        result
            .density
            .iter()
            .chain(&result.gradient)
            .chain(&x)
            .all(|v| v.is_finite())
    );
    json!({"native_ms":native_ms,"space_ms":space_ms,"upload_ms":upload_ms,
        "model_ms":model_ms,"solve_ms":solve_ms,"total_ms":total_ms,
        "energy":result.energy_hartree,"density":result.density.iter().copied().collect::<Vec<_>>(),
        "gradient":result.gradient,"coordinates":x,"iterations":iterations,
        "control_bytes":control_bytes,"nao":n,"grids":grids})
}

#[test]
#[ignore = "serial release timing; run each backend in its own process under time -l"]
fn measure_revgxtb_case() {
    let name = std::env::var("TB_REV_CASE").unwrap_or_else(|_| "C3H8".into());
    let level = std::env::var("TB_REV_GRID")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .unwrap();
    let gpu = std::env::var("TB_REV_GPU").as_deref() == Ok("1");
    let repeats: usize = std::env::var("TB_REV_REPEAT")
        .unwrap_or_else(|_| "5".into())
        .parse()
        .unwrap();
    assert!(repeats > 0);
    let cold = run_case(&name, level, gpu);
    let warm: Vec<_> = (0..repeats).map(|_| run_case(&name, level, gpu)).collect();
    let mut medians = serde_json::Map::new();
    for key in [
        "native_ms",
        "space_ms",
        "upload_ms",
        "model_ms",
        "solve_ms",
        "total_ms",
    ] {
        let mut times: Vec<_> = warm.iter().map(|r| r[key].as_f64().unwrap()).collect();
        times.sort_by(f64::total_cmp);
        medians.insert(key.into(), json!(times[times.len() / 2]));
    }
    let evidence =
        json!({"case":name,"grid":level,"gpu":gpu,"cold":cold,"warm":warm,"medians":medians});
    let output = std::env::var("TB_REV_OUTPUT").expect("set TB_REV_OUTPUT to an evidence path");
    std::fs::write(&output, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    eprintln!(
        "REV_PERF case={name} grid={level} gpu={gpu} medians={}",
        evidence["medians"]
    );
}
