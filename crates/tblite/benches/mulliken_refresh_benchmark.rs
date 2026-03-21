//! Benchmark the legacy three-pass Mulliken refresh shape against the fused shape.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::{Array1, Array2};
use std::time::Duration;
use tblite::basis::r#type::BasisSet;

use mctc::io::{Element, Structure};
use nalgebra::Point3;

struct RefreshInputs {
    density: Vec<Array2<f64>>,
    overlap: Array2<f64>,
    dipole: [Array2<f64>; 3],
    quadrupole: [Array2<f64>; 6],
    ao_to_shell: Vec<usize>,
    ao_to_atom: Vec<usize>,
    shell_to_atom: Vec<usize>,
    n0sh: Vec<f64>,
    nat: usize,
}

struct RefreshState {
    qsh: Vec<Array1<f64>>,
    qat: Vec<Array1<f64>>,
    dpat: Vec<Array2<f64>>,
    qpat: Vec<Array2<f64>>,
}

fn water_structure() -> Structure {
    let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.96, 0.0, 0.0),
        Point3::new(-0.24, 0.93, 0.0),
    ];
    Structure::new(elements, positions).unwrap()
}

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

fn build_inputs(structure: &Structure) -> RefreshInputs {
    let basis = BasisSet::new_gfn2(structure).unwrap();
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = structure.natoms;
    let scale = (nao.max(1)) as f64;
    let overlap = Array2::from_shape_fn((nao, nao), |(i, j)| {
        if i == j {
            1.0 + ((i + 1) as f64) / scale
        } else {
            ((i * 11 + j * 7 + 3) as f64) / (13.0 * scale)
        }
    });
    let dipole = std::array::from_fn(|comp| {
        Array2::from_shape_fn((nao, nao), |(i, j)| {
            ((comp + 1 + i * 5 + j * 3) as f64) / (17.0 * scale)
        })
    });
    let quadrupole = std::array::from_fn(|comp| {
        Array2::from_shape_fn((nao, nao), |(i, j)| {
            ((comp + 1 + i * 7 + j * 2) as f64) / (19.0 * scale)
        })
    });
    let density = vec![
        Array2::from_shape_fn((nao, nao), |(i, j)| {
            ((i * 7 + j * 5 + 1) as f64) / (23.0 * scale)
        }),
        Array2::from_shape_fn((nao, nao), |(i, j)| {
            ((i * 3 + j * 11 + 2) as f64) / (29.0 * scale)
        }),
    ];

    RefreshInputs {
        density,
        overlap,
        dipole,
        quadrupole,
        ao_to_shell: basis.ao2sh.clone(),
        ao_to_atom: basis.ao2at.clone(),
        shell_to_atom: basis.sh2at.clone(),
        n0sh: vec![1.0; nsh],
        nat,
    }
}

fn build_state(inputs: &RefreshInputs) -> RefreshState {
    let nspin = inputs.density.len();
    let nsh = inputs.n0sh.len();
    RefreshState {
        qsh: vec![Array1::zeros(nsh); nspin],
        qat: vec![Array1::zeros(inputs.nat); nspin],
        dpat: vec![Array2::zeros((3, inputs.nat)); nspin],
        qpat: vec![Array2::zeros((6, inputs.nat)); nspin],
    }
}

fn zero_state(state: &mut RefreshState) {
    for q in &mut state.qsh {
        q.fill(0.0);
    }
    for q in &mut state.qat {
        q.fill(0.0);
    }
    for d in &mut state.dpat {
        d.fill(0.0);
    }
    for q in &mut state.qpat {
        q.fill(0.0);
    }
}

fn collapse_shell_charge_channels(qsh: &mut [Array1<f64>]) {
    if qsh.len() >= 2 {
        let len = qsh[0].len().min(qsh[1].len());
        for ish in 0..len {
            let alpha = qsh[0][ish];
            let beta = qsh[1][ish];
            qsh[0][ish] = alpha + beta;
            qsh[1][ish] = alpha - beta;
        }
    }
}

fn add_reference_shell_charges(qsh: &mut [Array1<f64>], n0sh: &[f64]) {
    if let Some(total) = qsh.first_mut() {
        let len = total.len().min(n0sh.len());
        for ish in 0..len {
            total[ish] += n0sh[ish];
        }
    }
}

fn accumulate_atomic_charges(
    qsh: &[Array1<f64>],
    qat: &mut [Array1<f64>],
    shell_to_atom: &[usize],
) {
    let nspin = qsh.len().min(qat.len());
    for ispin in 0..nspin {
        let len = qsh[ispin].len().min(shell_to_atom.len());
        for ish in 0..len {
            let iat = shell_to_atom[ish];
            if iat < qat[ispin].len() {
                qat[ispin][iat] += qsh[ispin][ish];
            }
        }
    }
}

fn collapse_atomic_tensor_pair(charge: &mut Array2<f64>, magnet: &mut Array2<f64>) {
    let ncomp = charge.nrows().min(magnet.nrows());
    let nat = charge.ncols().min(magnet.ncols());
    for ic in 0..ncomp {
        for iat in 0..nat {
            let alpha = charge[[ic, iat]];
            let beta = magnet[[ic, iat]];
            charge[[ic, iat]] = alpha + beta;
            magnet[[ic, iat]] = alpha - beta;
        }
    }
}

fn legacy_refresh(inputs: &RefreshInputs, state: &mut RefreshState) {
    zero_state(state);

    for (ispin, density) in inputs.density.iter().enumerate() {
        let nao = density.nrows();
        let max_ao = nao.min(inputs.ao_to_shell.len());
        for ao in 0..max_ao {
            let mut ao_pop = 0.0;
            for nu in 0..nao {
                ao_pop += density[[ao, nu]] * inputs.overlap[[nu, ao]];
            }
            let ish = inputs.ao_to_shell[ao];
            state.qsh[ispin][ish] -= ao_pop;
        }
    }
    collapse_shell_charge_channels(&mut state.qsh);
    add_reference_shell_charges(&mut state.qsh, &inputs.n0sh);
    accumulate_atomic_charges(&state.qsh, &mut state.qat, &inputs.shell_to_atom);

    const INTERNAL_TO_FORTRAN: [usize; 6] = [0, 1, 3, 2, 4, 5];
    for (ispin, density) in inputs.density.iter().enumerate() {
        let nao = density.nrows();
        let max_mu = nao.min(inputs.ao_to_atom.len());
        for mu in 0..max_mu {
            let iat = inputs.ao_to_atom[mu];
            for nu in 0..nao {
                let p = density[[nu, mu]];
                for ic in 0..3 {
                    state.dpat[ispin][[ic, iat]] -= p * inputs.dipole[ic][[nu, mu]];
                }
                for ic_internal in 0..6 {
                    let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                    state.qpat[ispin][[ic_fortran, iat]] -=
                        p * inputs.quadrupole[ic_internal][[nu, mu]];
                }
            }
        }
    }

    if state.dpat.len() >= 2 {
        let (first, rest) = state.dpat.split_at_mut(1);
        collapse_atomic_tensor_pair(&mut first[0], &mut rest[0]);
    }
    if state.qpat.len() >= 2 {
        let (first, rest) = state.qpat.split_at_mut(1);
        collapse_atomic_tensor_pair(&mut first[0], &mut rest[0]);
    }
}

fn fused_refresh(inputs: &RefreshInputs, state: &mut RefreshState) {
    zero_state(state);

    const INTERNAL_TO_FORTRAN: [usize; 6] = [0, 1, 3, 2, 4, 5];
    for (ispin, density) in inputs.density.iter().enumerate() {
        let nao = density.nrows();
        let charge_limit = nao.min(inputs.ao_to_shell.len());
        let atom_limit = nao.min(inputs.ao_to_atom.len());
        let common_limit = charge_limit.min(atom_limit);

        for mu in 0..common_limit {
            let ish = inputs.ao_to_shell[mu];
            let iat = inputs.ao_to_atom[mu];
            let mut charge_acc = 0.0;
            let mut dipole_acc = [0.0; 3];
            let mut quadrupole_acc = [0.0; 6];
            for nu in 0..nao {
                charge_acc += density[[mu, nu]] * inputs.overlap[[nu, mu]];
                let p = density[[nu, mu]];
                for ic in 0..3 {
                    dipole_acc[ic] += p * inputs.dipole[ic][[nu, mu]];
                }
                for ic_internal in 0..6 {
                    quadrupole_acc[ic_internal] += p * inputs.quadrupole[ic_internal][[nu, mu]];
                }
            }
            state.qsh[ispin][ish] -= charge_acc;
            for ic in 0..3 {
                state.dpat[ispin][[ic, iat]] -= dipole_acc[ic];
            }
            for ic_internal in 0..6 {
                let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                state.qpat[ispin][[ic_fortran, iat]] -= quadrupole_acc[ic_internal];
            }
        }

        for mu in common_limit..charge_limit {
            let ish = inputs.ao_to_shell[mu];
            let mut charge_acc = 0.0;
            for nu in 0..nao {
                charge_acc += density[[mu, nu]] * inputs.overlap[[nu, mu]];
            }
            state.qsh[ispin][ish] -= charge_acc;
        }

        for mu in common_limit..atom_limit {
            let iat = inputs.ao_to_atom[mu];
            let mut dipole_acc = [0.0; 3];
            let mut quadrupole_acc = [0.0; 6];
            for nu in 0..nao {
                let p = density[[nu, mu]];
                for ic in 0..3 {
                    dipole_acc[ic] += p * inputs.dipole[ic][[nu, mu]];
                }
                for ic_internal in 0..6 {
                    quadrupole_acc[ic_internal] += p * inputs.quadrupole[ic_internal][[nu, mu]];
                }
            }
            for ic in 0..3 {
                state.dpat[ispin][[ic, iat]] -= dipole_acc[ic];
            }
            for ic_internal in 0..6 {
                let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                state.qpat[ispin][[ic_fortran, iat]] -= quadrupole_acc[ic_internal];
            }
        }
    }

    collapse_shell_charge_channels(&mut state.qsh);
    add_reference_shell_charges(&mut state.qsh, &inputs.n0sh);
    accumulate_atomic_charges(&state.qsh, &mut state.qat, &inputs.shell_to_atom);

    if state.dpat.len() >= 2 {
        let (first, rest) = state.dpat.split_at_mut(1);
        collapse_atomic_tensor_pair(&mut first[0], &mut rest[0]);
    }
    if state.qpat.len() >= 2 {
        let (first, rest) = state.qpat.split_at_mut(1);
        collapse_atomic_tensor_pair(&mut first[0], &mut rest[0]);
    }
}

fn assert_state_close(left: &RefreshState, right: &RefreshState, tol: f64) {
    for (lhs, rhs) in left.qsh.iter().zip(&right.qsh) {
        assert_eq!(lhs.len(), rhs.len());
        for i in 0..lhs.len() {
            assert!(
                (lhs[i] - rhs[i]).abs() <= tol,
                "qsh mismatch at {}: {} vs {}",
                i,
                lhs[i],
                rhs[i]
            );
        }
    }
    for (lhs, rhs) in left.qat.iter().zip(&right.qat) {
        assert_eq!(lhs.len(), rhs.len());
        for i in 0..lhs.len() {
            assert!(
                (lhs[i] - rhs[i]).abs() <= tol,
                "qat mismatch at {}: {} vs {}",
                i,
                lhs[i],
                rhs[i]
            );
        }
    }
    for (lhs, rhs) in left.dpat.iter().zip(&right.dpat) {
        assert_eq!(lhs.dim(), rhs.dim());
        for row in 0..lhs.nrows() {
            for col in 0..lhs.ncols() {
                assert!(
                    (lhs[[row, col]] - rhs[[row, col]]).abs() <= tol,
                    "dpat mismatch at ({}, {}): {} vs {}",
                    row,
                    col,
                    lhs[[row, col]],
                    rhs[[row, col]]
                );
            }
        }
    }
    for (lhs, rhs) in left.qpat.iter().zip(&right.qpat) {
        assert_eq!(lhs.dim(), rhs.dim());
        for row in 0..lhs.nrows() {
            for col in 0..lhs.ncols() {
                assert!(
                    (lhs[[row, col]] - rhs[[row, col]]).abs() <= tol,
                    "qpat mismatch at ({}, {}): {} vs {}",
                    row,
                    col,
                    lhs[[row, col]],
                    rhs[[row, col]]
                );
            }
        }
    }
}

fn benchmark_mulliken_refresh(c: &mut Criterion) {
    let mut group = c.benchmark_group("mulliken_refresh");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(40);

    let molecules = vec![
        ("water", water_structure()),
        ("ethanol", ethanol_structure()),
        ("caffeine", caffeine_structure()),
    ];

    for (name, structure) in molecules {
        let inputs = build_inputs(&structure);
        let mut legacy_state = build_state(&inputs);
        let mut fused_state = build_state(&inputs);

        legacy_refresh(&inputs, &mut legacy_state);
        fused_refresh(&inputs, &mut fused_state);
        assert_state_close(&legacy_state, &fused_state, 1.0e-12);

        group.bench_with_input(BenchmarkId::new("legacy", name), &inputs, |b, inputs| {
            let mut state = build_state(inputs);
            b.iter(|| legacy_refresh(black_box(inputs), black_box(&mut state)));
        });

        group.bench_with_input(BenchmarkId::new("fused", name), &inputs, |b, inputs| {
            let mut state = build_state(inputs);
            b.iter(|| fused_refresh(black_box(inputs), black_box(&mut state)));
        });
    }

    group.finish();
}

criterion_group!(benches, benchmark_mulliken_refresh);
criterion_main!(benches);
