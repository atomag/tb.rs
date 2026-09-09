use std::{env, fs, hint::black_box, time::Instant};

use dftd3::{D3CsoParameters, D3Cutoff, D3DampingParameters, D3Dispersion, D3ZParameters};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;

enum Mode {
    Energy,
    Gradient,
}

impl Mode {
    fn parse(value: &str) -> Self {
        match value {
            "energy" => Self::Energy,
            "gradient" => Self::Gradient,
            _ => panic!("mode must be energy or gradient"),
        }
    }

    const fn name(&self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Gradient => "gradient",
        }
    }
}

fn read_input(path: &str) -> (Structure, D3Cutoff) {
    let text = fs::read_to_string(path).expect("read benchmark input");
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|value| value.parse().expect("numeric benchmark input"))
        .collect();
    assert!(values.len() >= 14, "benchmark input header is incomplete");
    let natoms = values[0] as usize;
    let periodic = values[1] as usize;
    assert_eq!(values[0], natoms as f64);
    assert!(periodic <= 1);
    assert_eq!(values.len(), 14 + 4 * natoms);
    assert!(values.iter().all(|value| value.is_finite()));

    let cutoff = D3Cutoff::new(values[2], values[3], values[4]);
    let lattice = Matrix3::from_column_slice(&values[5..14]);
    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    for atom in 0..natoms {
        let offset = 14 + 4 * atom;
        let z = values[offset] as u8;
        assert_eq!(values[offset], f64::from(z));
        elements.push(Element::from_atomic_number(z).expect("supported benchmark element"));
        positions.push([values[offset + 1], values[offset + 2], values[offset + 3]].into());
    }
    let structure = Structure::new(elements, positions).expect("benchmark structure");
    let structure = if periodic == 1 {
        structure.with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk)
    } else {
        structure
    };
    (structure, cutoff)
}

fn damping(scheme: &str) -> D3DampingParameters {
    match scheme {
        "cso" => D3DampingParameters::Cso(D3CsoParameters::new(1.0, 0.24, 2.5, 0.0, 6.25)),
        "z" => D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, 1.0, 200_770.0)),
        _ => panic!("scheme must be cso or z"),
    }
}

fn evaluate(d3: &D3Dispersion, structure: &Structure, mode: &Mode) -> (f64, f64, f64, f64) {
    match mode {
        Mode::Energy => {
            let energy = d3.energy(structure).expect("D3 energy");
            (energy, 0.0, 0.0, energy)
        }
        Mode::Gradient => {
            let (energy, gradient, sigma) = d3
                .energy_gradient_sigma(structure)
                .expect("D3 energy gradient sigma");
            let gradient_l2_sq = gradient.iter().map(|value| value * value).sum();
            let sigma_l2_sq = sigma.iter().map(|value| value * value).sum();
            let sink = energy + gradient[[0, 0]] + sigma[[0, 0]];
            (energy, gradient_l2_sq, sigma_l2_sq, sink)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert_eq!(
        args.len(),
        8,
        "usage: input.bench cso|z energy|gradient threads iterations samples warmups"
    );
    let (structure, cutoff) = read_input(&args[1]);
    let scheme = args[2].as_str();
    let mode = Mode::parse(&args[3]);
    let threads: usize = args[4].parse().expect("threads");
    let iterations: usize = args[5].parse().expect("iterations");
    let samples: usize = args[6].parse().expect("samples");
    let warmups: usize = args[7].parse().expect("warmups");
    assert!(threads > 0 && iterations > 0 && samples > 0);

    let d3 = D3Dispersion::new_with_damping(damping(scheme), &structure)
        .expect("construct D3")
        .with_cutoff(cutoff)
        .expect("set cutoffs")
        .with_num_threads(threads)
        .expect("set thread count");
    let reference = evaluate(&d3, &structure, &mode);

    let mut sink = 0.0;
    let warmup_ms: u64 =
        env::var("D3_BENCH_WARMUP_MS").map_or(0, |s| s.parse().expect("warmup milliseconds"));
    let warm_start = Instant::now();
    let mut actual_warmups = 0;
    while actual_warmups < warmups || warm_start.elapsed().as_millis() < u128::from(warmup_ms) {
        sink += black_box(evaluate(black_box(&d3), black_box(&structure), &mode).3);
        actual_warmups += 1;
    }
    let warmups = actual_warmups;
    let mut sample_ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..iterations {
            sink += black_box(evaluate(black_box(&d3), black_box(&structure), &mode).3);
        }
        sample_ns.push(start.elapsed().as_secs_f64() * 1.0e9 / iterations as f64);
    }
    black_box(sink);
    print!("SAMPLES_NS");
    for sample in &sample_ns {
        print!(" {sample:.6}");
    }
    println!();
    sample_ns.sort_by(f64::total_cmp);
    let periodic = (structure.periodic != PeriodicBoundary::None) as usize;
    println!(
        "rust,{scheme},{},{},{periodic},{threads},{iterations},{samples},{warmups},{:.6},{:.6},{:.6},{:.17e},{:.17e},{:.17e},{:.17e}",
        mode.name(),
        structure.natoms,
        sample_ns[sample_ns.len() / 2],
        sample_ns[0],
        sample_ns[sample_ns.len() - 1],
        reference.0,
        reference.1,
        reference.2,
        sink,
    );
}
