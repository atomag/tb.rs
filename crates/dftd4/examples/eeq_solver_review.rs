//! Diagnostic-only EEQ solver comparison. No production algorithm is selected here.
//! Example: cargo run --release -p dftd4 --example eeq_solver_review -- 256 512
use dftd4::{charges::Eeq2019State, Element, Point3, Structure};
use std::{hint::black_box, time::Instant};

fn fixture(n: usize) -> Structure {
    let elements = [Element::Carbon, Element::Oxygen, Element::Nitrogen, Element::Hydrogen];
    let mut s = Structure::new(
        (0..n).map(|i| elements[i % 4]).collect(),
        (0..n).map(|i| Point3::new(
            3.1 * (i % 8) as f64,
            3.3 * ((i / 8) % 8) as f64,
            3.7 * (i / 64) as f64,
        )).collect(),
    ).expect("valid molecular fixture");
    s.total_charge = 0.2;
    s
}

fn measure(
    s: &Structure,
    f: fn(&Structure, f64) -> Option<Eeq2019State>,
    rounds: usize,
) -> Option<(f64, Vec<f64>, f64)> {
    let mut samples = Vec::with_capacity(rounds);
    let mut charges = Vec::new();
    let mut response_ms = 0.0;
    let potential: Vec<f64> = (0..s.natoms).map(|i| 0.004 * ((i % 7) as f64 - 3.0)).collect();
    for _ in 0..rounds {
        let t = Instant::now();
        let state = black_box(f(black_box(s), s.total_charge)?);
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        charges = state.charges().to_vec();
        let t = Instant::now();
        let response = state.contract_response(black_box(&potential))?;
        response_ms = t.elapsed().as_secs_f64() * 1000.0;
        black_box((response.gradient.len(), response.virial[(0, 0)]));
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Some((samples[rounds / 2], charges, response_ms))
}

fn main() {
    let mut sizes = std::env::args().skip(1).map(|s| s.parse::<usize>().expect("atom count"))
        .collect::<Vec<_>>();
    if sizes.is_empty() { sizes.extend([64, 256, 512, 1025, 1536]); }
    for n in sizes {
        let s = fixture(n);
        let runs = if n > 1025 { 3 } else { 5 };
        let lu = measure(&s, Eeq2019State::new, runs).expect("LU reference");
        let ch = measure(&s, Eeq2019State::new_cholesky, runs);
        let cg = measure(&s, Eeq2019State::new_projected, runs);
        print!("EEQ_SOLVER n={n} lu_ms={:.6} lu_response_ms={:.6}",
            lu.0, lu.2);
        for (label, alt) in [("ch", ch), ("cg", cg)] {
            if let Some((cost, q, resp)) = alt {
                let error = q.iter().zip(&lu.1).map(|(a,b)| (a-b).abs()).fold(0.0f64, f64::max);
                print!(" {label}_ms={cost:.6} {label}_response_ms={resp:.6} {label}_qerr={error:.4e}");
            } else { print!(" {label}=FAILED"); }
        }
        println!();
    }
}
