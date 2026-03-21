//! Benchmark for Fock potential application
//!
//! Compares single vs pair potential application performance

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use tblite::basis::r#type::BasisSet;
use tblite::scf::iterator::{
    apply_prepared_density_dependent_potential, apply_prepared_density_dependent_potential_kernel,
    apply_prepared_density_dependent_potential_pair,
};
use tblite::scf::Potential;

fn legacy_three_pass_kernel(
    fock: &mut Array2<f64>,
    scale: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let nao = basis.nao();

    for mu in 0..nao {
        for nu in 0..nao {
            let base =
                overlap[[mu, nu]] * 0.5 * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
            fock[[mu, nu]] -= scale * base;
        }
    }

    if let Some(dip) = dipole_integrals {
        for mu in 0..nao {
            let mu_at = basis.ao2at[mu];
            for nu in 0..nao {
                let nu_at = basis.ao2at[nu];
                let mut shift = 0.0;
                for ic in 0..3 {
                    shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                        + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                }
                fock[[mu, nu]] -= scale * shift;
            }
        }
    }

    if let Some(quad) = quadrupole_integrals {
        for mu in 0..nao {
            let mu_at = basis.ao2at[mu];
            for nu in 0..nao {
                let nu_at = basis.ao2at[nu];
                let mut shift = 0.0;
                for ic in 0..6 {
                    shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                        + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                }
                fock[[mu, nu]] -= scale * shift;
            }
        }
    }
}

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

fn setup_benchmark_data(
    structure: &Structure,
) -> (
    BasisSet,
    Array2<f64>,
    Potential,
    [Array2<f64>; 3],
    [Array2<f64>; 6],
) {
    let basis = BasisSet::new_gfn2(structure).unwrap();
    let nao = basis.nao();

    // Create overlap matrix
    let mut overlap = Array2::zeros((nao, nao));
    overlap.diag_mut().fill(1.0);
    for i in 0..nao {
        for j in 0..i {
            let val = 0.1 / (1.0 + (i as f64 - j as f64).abs());
            overlap[[i, j]] = val;
            overlap[[j, i]] = val;
        }
    }

    // Create potential
    let mut pot = Potential::new(structure, &basis, 2, false);
    for i in 0..nao {
        pot.vao[[i, 0]] = (i as f64 * 0.01).sin();
        pot.vao[[i, 1]] = (i as f64 * 0.02).cos();
    }
    for ic in 0..3 {
        for iat in 0..structure.natoms {
            pot.vdp[[ic, iat, 0]] = ((ic + iat) as f64 * 0.01).sin();
            pot.vdp[[ic, iat, 1]] = ((ic + iat) as f64 * 0.02).cos();
        }
    }
    for ic in 0..6 {
        for iat in 0..structure.natoms {
            pot.vqp[[ic, iat, 0]] = ((ic + iat) as f64 * 0.015).sin();
            pot.vqp[[ic, iat, 1]] = ((ic + iat) as f64 * 0.025).cos();
        }
    }

    // Create dipole integrals
    let mut dip = [
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
    ];
    for i in 0..nao {
        for j in 0..nao {
            let val = 0.05 / (1.0 + (i as f64 - j as f64).abs());
            dip[0][[i, j]] = val;
            dip[1][[i, j]] = val * 0.5;
            dip[2][[i, j]] = val * 0.25;
        }
    }

    // Create quadrupole integrals
    let mut quad = [
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
        Array2::zeros((nao, nao)),
    ];
    for i in 0..nao {
        for j in 0..nao {
            let val = 0.02 / (1.0 + (i as f64 - j as f64).abs());
            for k in 0..6 {
                quad[k][[i, j]] = val * (1.0 + k as f64 * 0.1);
            }
        }
    }

    (basis, overlap, pot, dip, quad)
}

fn benchmark_fock_potential(c: &mut Criterion) {
    let mut group = c.benchmark_group("fock_potential");

    let molecules = vec![
        ("water", water_structure()),
        ("ethanol", ethanol_structure()),
        ("caffeine", caffeine_structure()),
    ];

    for (name, structure) in molecules {
        let (basis, overlap, pot, dip, quad) = setup_benchmark_data(&structure);
        let nao = basis.nao();

        println!("\n{}: {} atoms, {} AOs", name, structure.natoms, nao);

        group.bench_with_input(
            BenchmarkId::new("legacy_three_pass", name),
            &(&basis, &overlap, &pot, &dip, &quad),
            |b, (basis, overlap, pot, dip, quad)| {
                b.iter(|| {
                    let mut fock = Array2::zeros((nao, nao));
                    legacy_three_pass_kernel(
                        black_box(&mut fock),
                        1.0,
                        black_box(overlap),
                        black_box(pot),
                        black_box(basis),
                        0,
                        black_box(Some(dip)),
                        black_box(Some(quad)),
                    );
                    fock
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("fused_single_call", name),
            &(&basis, &overlap, &pot, &dip, &quad),
            |b, (basis, overlap, pot, dip, quad)| {
                b.iter(|| {
                    let mut fock = Array2::zeros((nao, nao));
                    apply_prepared_density_dependent_potential_kernel(
                        Some(black_box(&mut fock)),
                        1.0,
                        None::<&mut Array2<f64>>,
                        0.0,
                        black_box(overlap),
                        black_box(pot),
                        black_box(basis),
                        0,
                        black_box(Some(dip)),
                        black_box(Some(quad)),
                    );
                    fock
                })
            },
        );

        // Benchmark single application (two separate calls for spin up/down)
        group.bench_with_input(
            BenchmarkId::new("separate_calls", name),
            &(&basis, &overlap, &pot, &dip, &quad),
            |b, (basis, overlap, pot, dip, quad)| {
                b.iter(|| {
                    let mut up = Array2::zeros((nao, nao));
                    let mut dn = Array2::zeros((nao, nao));
                    apply_prepared_density_dependent_potential(
                        black_box(&mut up),
                        black_box(overlap),
                        black_box(pot),
                        black_box(basis),
                        0,
                        1.0,
                        black_box(Some(dip)),
                        black_box(Some(quad)),
                    );
                    apply_prepared_density_dependent_potential(
                        black_box(&mut dn),
                        black_box(overlap),
                        black_box(pot),
                        black_box(basis),
                        0,
                        1.0,
                        black_box(Some(dip)),
                        black_box(Some(quad)),
                    );
                    (up, dn)
                })
            },
        );

        // Benchmark pair application
        group.bench_with_input(
            BenchmarkId::new("pair_call", name),
            &(&basis, &overlap, &pot, &dip, &quad),
            |b, (basis, overlap, pot, dip, quad)| {
                b.iter(|| {
                    let mut up = Array2::zeros((nao, nao));
                    let mut dn = Array2::zeros((nao, nao));
                    apply_prepared_density_dependent_potential_pair(
                        black_box(&mut up),
                        1.0,
                        black_box(&mut dn),
                        1.0,
                        black_box(overlap),
                        black_box(pot),
                        black_box(basis),
                        0,
                        black_box(Some(dip)),
                        black_box(Some(quad)),
                    );
                    (up, dn)
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, benchmark_fock_potential);
criterion_main!(benches);
