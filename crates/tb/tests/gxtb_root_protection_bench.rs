//! Opt-in paired CPU timings; no correctness gate is replaced by timing.

#[test]
#[ignore = "CPU owner phase timings with the same ROOT_BENCH controls"]
fn cpu_root_phase_timing() {
    let mode = std::env::var("ROOT_BENCH_MODE").unwrap();
    assert!(matches!(mode.as_str(), "direct" | "protected"));
    let structure = read_poscar(
        File::open(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/gxtb/battery_derivatives/liBcc.poscar"),
        )
        .unwrap(),
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut rows = Vec::new();
    for _ in 0..9 {
        let start = Instant::now();
        let (prep, solve, drop_time, energy, cycles) = if mode == "direct" {
            let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
            let prep = start.elapsed().as_secs_f64();
            let t = Instant::now();
            let value = calc.energy(&options).unwrap();
            let solve = t.elapsed().as_secs_f64();
            assert!(value.convergence.converged);
            let t = Instant::now();
            drop(calc);
            let drop_time = t.elapsed().as_secs_f64();
            (
                prep,
                solve,
                drop_time,
                value.total,
                value.convergence.iterations,
            )
        } else {
            let mut calc =
                GxtbCpuRootSearch::new(Gxtb::default(), structure.clone(), options.clone())
                    .unwrap();
            let prep = start.elapsed().as_secs_f64();
            let t = Instant::now();
            let decision = calc.recover_if_needed(250).unwrap();
            let solve = t.elapsed().as_secs_f64();
            assert_eq!(decision.decision, CpuRootDecision::PrimaryPreserved);
            let value = calc.result().unwrap();
            let energy = value.total;
            let cycles = value.convergence.iterations;
            let t = Instant::now();
            drop(calc);
            let drop_time = t.elapsed().as_secs_f64();
            (prep, solve, drop_time, energy, cycles)
        };
        rows.push(serde_json::json!({"prepare_seconds":prep,"solve_seconds":solve,"drop_seconds":drop_time,"energy":energy,"cycles":cycles}));
    }
    let report = serde_json::json!({"mode":mode,"measurements":rows,"calculation_bytes":std::mem::size_of::<tb::xtb::gxtb::GxtbCalculation>(),"owner_bytes":std::mem::size_of::<GxtbCpuRootSearch>(),"options_bytes":std::mem::size_of::<ScfOptions>()});
    std::fs::write(
        std::env::var("ROOT_BENCH_OUTPUT").unwrap(),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    println!("{report}");
}
use mctc::io::{read_poscar, read_structure, CoordinateUnit};
use std::{fs::File, path::PathBuf, time::Instant};
use tb::xtb::gxtb::{CpuRootDecision, GxtbCpuRootSearch};
use tb::xtb::{Gxtb, ScfOptions};

#[test]
#[ignore = "Paired CPU timing; ROOT_BENCH_CASE/MODE/OUTPUT/REPEATS are explicit"]
fn cpu_protected_root_timing() {
    let case = std::env::var("ROOT_BENCH_CASE").unwrap();
    let mode = std::env::var("ROOT_BENCH_MODE").unwrap();
    assert!(matches!(mode.as_str(), "direct" | "protected"));
    let repeats: usize = std::env::var("ROOT_BENCH_REPEATS")
        .unwrap_or("7".into())
        .parse()
        .unwrap();
    assert!((1..=9).contains(&repeats));
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let structure = if case == "caffeine" {
        read_structure(
            &root.join("../../crates/stda/tests/fixtures/optical/caffeine.xyz"),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap()
    } else {
        read_poscar(
            File::open(
                root.join("tests/fixtures/gxtb/battery_derivatives")
                    .join(format!("{case}.poscar")),
            )
            .unwrap(),
            CoordinateUnit::Angstrom,
        )
        .unwrap()
    };
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut samples = Vec::new();
    for _ in 0..repeats {
        let started = Instant::now();
        let (energy, cycles) = if mode == "direct" {
            let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
            let result = calc.energy(&options).unwrap();
            assert!(result.convergence.converged);
            std::hint::black_box((result.total, result.convergence.iterations))
        } else {
            let mut calc =
                GxtbCpuRootSearch::new(Gxtb::default(), structure.clone(), options.clone())
                    .unwrap();
            let result = calc.recover_if_needed(250).unwrap();
            assert_eq!(result.decision, CpuRootDecision::PrimaryPreserved);
            assert_eq!(calc.work().candidate_preparations, 0);
            assert_eq!(calc.work().physical_fock_checks, 0);
            assert_eq!(calc.work().restart_cycles, 0);
            let result = calc.result().unwrap();
            std::hint::black_box((result.total, result.convergence.iterations))
        };
        samples.push(serde_json::json!({"seconds":started.elapsed().as_secs_f64(),"energy":energy,"cycles":cycles}));
    }
    let report = serde_json::json!({"case":case,"mode":mode,"measurements":samples});
    std::fs::write(
        std::env::var("ROOT_BENCH_OUTPUT").unwrap(),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    println!("{report}");
}
