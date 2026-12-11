use std::env;
use std::hint::black_box;
use std::time::Instant;

use dispersion::d3::{D3Dispersion, D3Parameters};
use mctc::io::{Element, Structure};
use nalgebra::Point3;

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

struct ResultSummary {
    energy: f64,
    gradient_checksum: f64,
    sigma_checksum: f64,
    sink_value: f64,
}

fn argument(index: usize, name: &str) -> usize {
    env::args()
        .nth(index)
        .unwrap_or_else(|| panic!("missing {name}"))
        .parse()
        .unwrap_or_else(|_| panic!("invalid {name}"))
}

fn benchmark_structure(natoms: usize) -> Structure {
    assert!(natoms > 0, "natoms must be positive");
    let species = [
        Element::Carbon,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Hydrogen,
    ];
    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    for atom in 0..natoms {
        let column = (atom % 4) as f64;
        let row = ((atom / 4) % 4) as f64;
        let layer = (atom / 16) as f64;
        let x = 3.2 * column + 0.17 * row + 0.07 * layer + 0.031 * (atom % 3) as f64;
        let y = 3.0 * row + 0.11 * column + 0.13 * layer + 0.029 * (atom % 5) as f64;
        let z = 3.4 * layer + 0.19 * column + 0.07 * row + 0.023 * (atom % 7) as f64;
        elements.push(species[atom % species.len()]);
        positions.push(Point3::new(x, y, z));
    }
    Structure::new(elements, positions).expect("construct deterministic D3 benchmark structure")
}

fn evaluate(d3: &D3Dispersion, structure: &Structure, mode: Mode) -> ResultSummary {
    match mode {
        Mode::Energy => {
            let energy = d3.energy(structure).expect("evaluate D3 energy");
            ResultSummary {
                energy,
                gradient_checksum: 0.0,
                sigma_checksum: 0.0,
                sink_value: energy,
            }
        }
        Mode::Gradient => {
            let (energy, gradient, sigma) = d3
                .energy_gradient_sigma(structure)
                .expect("evaluate D3 energy, gradient, and sigma");
            let gradient_checksum = gradient
                .iter()
                .enumerate()
                .map(|(index, value)| (index + 1) as f64 * value)
                .sum();
            let sigma_checksum = (0..3)
                .flat_map(|row| (0..3).map(move |column| (row, column)))
                .enumerate()
                .map(|(index, (row, column))| (index + 1) as f64 * sigma[[row, column]])
                .sum();
            ResultSummary {
                energy,
                gradient_checksum,
                sigma_checksum,
                sink_value: energy + gradient[[0, 0]] + sigma[[0, 0]],
            }
        }
    }
}

fn main() {
    let natoms = argument(1, "natoms");
    let mode = Mode::parse(
        &env::args()
            .nth(2)
            .expect("missing mode: energy or gradient"),
    );
    let iterations = argument(3, "iterations");
    let samples = argument(4, "samples");
    let warmups = argument(5, "warmups");
    let dump = env::args().nth(6).as_deref() == Some("dump");
    assert!(
        iterations > 0 && samples > 0,
        "iterations and samples must be positive"
    );

    let structure = benchmark_structure(natoms);
    let d3 = D3Dispersion::new(D3Parameters::PBE_BJ, &structure)
        .expect("construct independent DFT-D3(BJ) model");

    let reference = evaluate(&d3, &structure, mode);
    let mut warmup_sink = 0.0;
    for _ in 0..warmups {
        warmup_sink += evaluate(black_box(&d3), black_box(&structure), mode).sink_value;
    }
    black_box(warmup_sink);

    let mut sample_ns = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let started = Instant::now();
        for _ in 0..iterations {
            sink += evaluate(black_box(&d3), black_box(&structure), mode).sink_value;
        }
        let elapsed_ns = started.elapsed().as_secs_f64() * 1.0e9;
        sample_ns.push(elapsed_ns / iterations as f64);
    }
    black_box(sink);
    sample_ns.sort_by(f64::total_cmp);
    let median_ns = sample_ns[sample_ns.len() / 2];
    let min_ns = sample_ns[0];
    let max_ns = sample_ns[sample_ns.len() - 1];

    println!(
        "rust,{},{},{},{},{:.6},{:.6},{:.6},{:.17e},{:.17e},{:.17e},{:.17e}",
        mode.name(),
        natoms,
        iterations,
        samples,
        median_ns,
        min_ns,
        max_ns,
        reference.energy,
        reference.gradient_checksum,
        reference.sigma_checksum,
        sink,
    );

    if dump {
        let (_, gradient, sigma) = d3
            .energy_gradient_sigma(&structure)
            .expect("evaluate full D3 parity output");
        for (index, value) in gradient.iter().enumerate() {
            println!("gradient,{index},{value:.17e}");
        }
        let mut index = 0;
        for row in 0..3 {
            for column in 0..3 {
                println!("sigma,{index},{:.17e}", sigma[[row, column]]);
                index += 1;
            }
        }
    }
}
