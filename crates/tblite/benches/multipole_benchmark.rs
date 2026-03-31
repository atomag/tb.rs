//! Benchmark for multipole integral computation
//!
//! Compares fused vs separate implementations

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use std::time::Duration;
use tblite::basis::r#type::BasisSet;
use tblite::integral::multipole::compute_multipole_fused;

/// Create a water molecule structure
fn water_structure() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

/// Create an ethanol structure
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

/// Create a caffeine-like structure (24 atoms)
fn caffeine_structure() -> Structure {
    let elements = vec![
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Carbon,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = vec![
        Point3::new(0.000, 0.000, 0.000),
        Point3::new(1.400, 0.000, 0.000),
        Point3::new(2.100, 1.200, 0.000),
        Point3::new(1.400, 2.400, 0.000),
        Point3::new(0.000, 2.400, 0.000),
        Point3::new(-0.700, 1.200, 0.000),
        Point3::new(2.800, 0.000, 1.200),
        Point3::new(3.500, 1.200, 1.800),
        Point3::new(2.100, -1.200, 0.000),
        Point3::new(3.500, 2.400, 0.600),
        Point3::new(-0.700, 3.600, 0.000),
        Point3::new(-2.100, 1.200, 0.000),
        Point3::new(2.800, 0.000, -1.200),
        Point3::new(-2.800, 0.000, 0.000),
        Point3::new(-0.500, -0.900, 0.500),
        Point3::new(-0.500, -0.900, -0.500),
        Point3::new(-0.500, 0.900, 0.500),
        Point3::new(4.200, 0.000, 1.800),
        Point3::new(2.800, -1.200, 2.400),
        Point3::new(4.200, 3.000, 0.600),
        Point3::new(-0.200, 4.200, 0.500),
        Point3::new(-0.200, 4.200, -0.500),
        Point3::new(-2.800, 2.100, 0.000),
        Point3::new(-3.500, -0.600, 0.000),
    ];
    Structure::new(elements, positions).unwrap()
}

fn benchmark_multipole(c: &mut Criterion) {
    let mut group = c.benchmark_group("multipole_integrals");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);

    // Test different molecule sizes
    let molecules = vec![
        ("water", water_structure()),
        ("ethanol", ethanol_structure()),
        ("caffeine", caffeine_structure()),
    ];

    for (name, structure) in molecules {
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        println!("\n{}: {} atoms, {} AOs", name, structure.natoms, nao);

        // Benchmark fused implementation
        group.bench_with_input(
            BenchmarkId::new("fused", name),
            &(&basis, &structure),
            |b, (basis, structure)| {
                b.iter(|| compute_multipole_fused(black_box(basis), black_box(structure), None))
            },
        );
    }

    group.finish();
}

criterion_group!(benches, benchmark_multipole);
criterion_main!(benches);
