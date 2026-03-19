//! Benchmark for D4 SCC Iteration Caching
//!
//! Benchmarks the performance improvement from caching D4 state
//! during SCC iterations (get_energy + get_potential + get_gradient sequence).

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;
use std::time::Duration;
use tblite::container::ContainerCache;
use tblite::context::Context;
use tblite::disp::d4::D4Dispersion;
use tblite::disp::r#type::DispersionType;
use tblite::wavefunction::Wavefunction;

/// Create a water molecule structure (3 atoms)
fn water_structure() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create an ethanol structure (9 atoms)
fn ethanol_structure() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Carbon,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.0000, 0.0000, 0.0000),
        Point3::new(1.5400, 0.0000, 0.0000),
        Point3::new(2.1000, 1.2400, 0.0000),
        Point3::new(-0.3600, -0.8900, 0.5200),
        Point3::new(-0.3600, 0.8900, 0.5200),
        Point3::new(0.0000, 0.0000, -1.0600),
        Point3::new(1.8900, -0.5200, 0.8900),
        Point3::new(1.8900, -0.5200, -0.8900),
        Point3::new(1.7000, 2.0700, 0.2600),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create a caffeine structure (24 atoms)
fn caffeine_structure() -> Structure {
    let elements = vec![
        Element::Carbon,   // 1
        Element::Nitrogen, // 2
        Element::Carbon,   // 3
        Element::Nitrogen, // 4
        Element::Carbon,   // 5
        Element::Carbon,   // 6
        Element::Oxygen,   // 7
        Element::Nitrogen, // 8
        Element::Carbon,   // 9
        Element::Oxygen,   // 10
        Element::Nitrogen, // 11
        Element::Carbon,   // 12
        Element::Carbon,   // 13
        Element::Carbon,   // 14
        Element::Hydrogen, // 15
        Element::Hydrogen, // 16
        Element::Hydrogen, // 17
        Element::Hydrogen, // 18
        Element::Hydrogen, // 19
        Element::Hydrogen, // 20
        Element::Hydrogen, // 21
        Element::Hydrogen, // 22
        Element::Hydrogen, // 23
        Element::Hydrogen, // 24
    ];

    let positions = vec![
        Point3::new(1.073, 0.064, -0.075),   // C1
        Point3::new(2.332, 0.064, 0.034),    // N2
        Point3::new(2.977, 1.254, 0.065),    // C3
        Point3::new(2.285, 2.421, 0.003),    // N4
        Point3::new(0.939, 2.166, -0.092),   // C5
        Point3::new(0.066, 3.248, -0.162),   // C6
        Point3::new(-1.195, 3.039, -0.248),  // O7
        Point3::new(0.515, 4.545, -0.138),   // N8
        Point3::new(1.816, 4.852, -0.050),   // C9
        Point3::new(2.421, 6.007, -0.017),   // O10
        Point3::new(2.508, 3.658, 0.032),    // N11
        Point3::new(3.854, 3.966, 0.121),    // C12
        Point3::new(4.459, 5.161, 0.154),    // C13
        Point3::new(-0.665, 0.937, -0.142),  // C14
        Point3::new(-0.403, -0.312, -0.126), // H15
        Point3::new(2.893, -0.831, 0.056),   // H16
        Point3::new(4.066, 1.247, 0.138),    // H17
        Point3::new(2.748, 3.396, 0.023),    // H18
        Point3::new(-0.199, 5.358, -0.191),  // H19
        Point3::new(4.396, 3.078, 0.164),    // H20
        Point3::new(5.544, 5.161, 0.225),    // H21
        Point3::new(4.103, 5.683, -0.739),   // H22
        Point3::new(4.103, 5.683, 1.047),    // H23
        Point3::new(-1.741, 0.914, -0.211),  // H24
    ];

    Structure::new(elements, positions).unwrap()
}

/// Simulate an SCC iteration: get_energy + get_potential + get_gradient
fn scc_iteration(
    d4: &D4Dispersion,
    ctx: &Context,
    structure: &Structure,
    cache: &mut ContainerCache,
    wf: &Wavefunction,
) {
    // These three calls should use the cached state after the first call
    let _energy = d4.get_energy(ctx, structure, cache, wf).unwrap();
    let _potential = d4.get_potential(ctx, structure, cache, wf).unwrap();
    let (_gradient, _sigma) = d4.get_gradient_sigma(ctx, structure, cache, wf).unwrap();
}

/// Benchmark D4 SCC iteration caching
fn benchmark_d4_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("d4_scc_iteration");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);

    // Test different molecule sizes
    let molecules = vec![
        ("water", water_structure()),
        ("ethanol", ethanol_structure()),
        ("caffeine", caffeine_structure()),
    ];

    let ctx = Context::default();

    for (name, structure) in molecules {
        let nat = structure.natoms;
        println!("\n{}: {} atoms", name, nat);

        // Create wavefunction with test charges (all zeros for simplicity)
        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::zeros(nat)];

        // Benchmark: Full SCC iteration with caching
        // (simulates what happens during SCF: energy + potential + gradient)
        group.bench_with_input(
            BenchmarkId::new("scc_iteration_cached", name),
            &(&structure, &wf),
            |b, (structure, wf)| {
                let d4 = D4Dispersion::from_gfn2(structure);
                let mut cache = ContainerCache::new();
                d4.update(structure, &mut cache).unwrap();

                b.iter(|| {
                    // Simulate one SCC iteration with the same wavefunction
                    // After the first iteration, subsequent calls use cached state
                    scc_iteration(
                        black_box(&d4),
                        black_box(&ctx),
                        black_box(structure),
                        black_box(&mut cache),
                        black_box(wf),
                    )
                })
            },
        );

        // Benchmark: Energy only (lightest weight)
        group.bench_with_input(
            BenchmarkId::new("get_energy", name),
            &(&structure, &wf),
            |b, (structure, wf)| {
                let d4 = D4Dispersion::from_gfn2(structure);
                let mut cache = ContainerCache::new();
                d4.update(structure, &mut cache).unwrap();

                b.iter(|| {
                    let _energy = d4
                        .get_energy(
                            black_box(&ctx),
                            black_box(structure),
                            black_box(&mut cache),
                            black_box(wf),
                        )
                        .unwrap();
                })
            },
        );

        // Benchmark: Potential only (uses cached gwvec if available)
        group.bench_with_input(
            BenchmarkId::new("get_potential", name),
            &(&structure, &wf),
            |b, (structure, wf)| {
                let d4 = D4Dispersion::from_gfn2(structure);
                let mut cache = ContainerCache::new();
                d4.update(structure, &mut cache).unwrap();

                b.iter(|| {
                    let _potential = d4
                        .get_potential(
                            black_box(&ctx),
                            black_box(structure),
                            black_box(&mut cache),
                            black_box(wf),
                        )
                        .unwrap();
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, benchmark_d4_cache);
criterion_main!(benches);
