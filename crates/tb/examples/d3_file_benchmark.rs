use std::env;
use std::fs::File;
use std::hint::black_box;
use std::time::Instant;

use dispersion::d3::{D3Cutoff, D3Dispersion, D3Parameters};
use mctc::io::{CoordinateUnit, Structure, read_xyz};

#[derive(Clone, Copy)]
enum Mode {
    Energy,
    Gradient,
}

impl Mode {
    fn parse(value: &str) -> Self {
        match value {
            "energy" => Self::Energy,
            "gradient" => Self::Gradient,
            _ => panic!("mode must be 'energy' or 'gradient'"),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Gradient => "gradient",
        }
    }
}

fn evaluate(d3: &D3Dispersion, structure: &Structure, mode: Mode) -> (f64, f64, f64, f64) {
    match mode {
        Mode::Energy => {
            let energy = d3.energy(structure).expect("evaluate D3 energy");
            (energy, 0.0, 0.0, energy)
        }
        Mode::Gradient => {
            let (energy, gradient, sigma) = d3
                .energy_gradient_sigma(structure)
                .expect("evaluate D3 energy, gradient, and sigma");
            let gradient_l2_sq = gradient.iter().map(|value| value * value).sum();
            let sigma_l2_sq = sigma.iter().map(|value| value * value).sum();
            let sink = energy + gradient[[0, 0]] + sigma[[0, 0]];
            (energy, gradient_l2_sq, sigma_l2_sq, sink)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(
        args.len() >= 6,
        "usage: d3_file_benchmark xyz mode iterations samples warmups"
    );
    let file = File::open(&args[1]).expect("open XYZ input");
    let structure = read_xyz(file, CoordinateUnit::Angstrom).expect("read XYZ input");
    let mode = Mode::parse(&args[2]);
    let iterations: usize = args[3].parse().expect("iterations");
    let samples: usize = args[4].parse().expect("samples");
    let warmups: usize = args[5].parse().expect("warmups");
    assert!(
        iterations > 0 && samples > 0,
        "iterations and samples must be positive"
    );

    let d3 = D3Dispersion::new(D3Parameters::PBE_BJ, &structure)
        .expect("construct D3 model")
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .expect("set simple-dftd3 default cutoffs");

    let reference = evaluate(&d3, &structure, mode);
    let mut sink = 0.0;
    for _ in 0..warmups {
        sink += black_box(evaluate(black_box(&d3), black_box(&structure), mode).3);
    }

    let mut sample_ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let started = Instant::now();
        for _ in 0..iterations {
            sink += black_box(evaluate(black_box(&d3), black_box(&structure), mode).3);
        }
        sample_ns.push(started.elapsed().as_secs_f64() * 1.0e9 / iterations as f64);
    }
    black_box(sink);
    sample_ns.sort_by(f64::total_cmp);

    println!(
        "rust,{},{},{},{},{},{:.6},{:.6},{:.6},{:.17e},{:.17e},{:.17e}",
        mode.name(),
        structure.natoms,
        iterations,
        samples,
        warmups,
        sample_ns[sample_ns.len() / 2],
        sample_ns[0],
        sample_ns[sample_ns.len() - 1],
        reference.0,
        reference.1,
        reference.2,
    );
}
