#!/usr/bin/env python3
"""
Benchmark for multipole integral computation
Reports time and RSS memory usage
"""

import subprocess
import time
import sys

# Create a simple Rust benchmark program
BENCH_CODE = '''
use std::time::Instant;
use tblite::basis::type::BasisSet;
use tblite::integral::multipole::{compute_multipole_fused};
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn main() {
    // Caffeine-like structure
    let elements = vec![
        Element::Carbon, Element::Carbon, Element::Carbon, Element::Carbon,
        Element::Carbon, Element::Carbon, Element::Carbon, Element::Carbon,
        Element::Nitrogen, Element::Nitrogen, Element::Nitrogen, Element::Nitrogen,
        Element::Oxygen, Element::Oxygen,
        Element::Hydrogen, Element::Hydrogen, Element::Hydrogen, Element::Hydrogen,
        Element::Hydrogen, Element::Hydrogen, Element::Hydrogen, Element::Hydrogen,
        Element::Hydrogen, Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new( 0.000,  0.000,  0.000),
        Point3::new( 1.400,  0.000,  0.000),
        Point3::new( 2.100,  1.200,  0.000),
        Point3::new( 1.400,  2.400,  0.000),
        Point3::new( 0.000,  2.400,  0.000),
        Point3::new(-0.700,  1.200,  0.000),
        Point3::new( 2.800,  0.000,  1.200),
        Point3::new( 3.500,  1.200,  1.800),
        Point3::new( 2.100, -1.200,  0.000),
        Point3::new( 3.500,  2.400,  0.600),
        Point3::new(-0.700,  3.600,  0.000),
        Point3::new(-2.100,  1.200,  0.000),
        Point3::new( 2.800,  0.000, -1.200),
        Point3::new(-2.800,  0.000,  0.000),
        Point3::new(-0.500, -0.900,  0.500),
        Point3::new(-0.500, -0.900, -0.500),
        Point3::new(-0.500,  0.900,  0.500),
        Point3::new( 4.200,  0.000,  1.800),
        Point3::new( 2.800, -1.200,  2.400),
        Point3::new( 4.200,  3.000,  0.600),
        Point3::new(-0.200,  4.200,  0.500),
        Point3::new(-0.200,  4.200, -0.500),
        Point3::new(-2.800,  2.100,  0.000),
        Point3::new(-3.500, -0.600,  0.000),
    ];

    let structure = Structure::new(elements, positions).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    println!("Atoms: {}, AOs: {}", structure.natoms, basis.nao());

    // Warmup
    let _ = compute_multipole_fused(&basis, &structure, None).unwrap();

    // Benchmark
    let iterations = 100;
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = compute_multipole_fused(&basis, &structure, None).unwrap();
    }
    let elapsed = start.elapsed();

    let avg_time_ms = elapsed.as_secs_f64() * 1000.0 / iterations as f64;
    println!("Avg time per iteration: {:.3} ms", avg_time_ms);
}
'''

# Write the benchmark file
with open('/Users/boyu/code/ctb.rs/crates/tblite/examples/bench_multipole.rs', 'w') as f:
    f.write(BENCH_CODE)

print("Running benchmark...")
print("=" * 60)

# Run the benchmark
result = subprocess.run(
    ['cargo', 'run', '--package', 'tblite', '--example', 'bench_multipole', '--release'],
    cwd='/Users/boyu/code/ctb.rs',
    capture_output=True,
    text=True
)

print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)

print("=" * 60)
