//! Independent CPU-f64 Mulliken checks for Li/C Gamma cells.
//!
//! Reference: ref/tblite/src/tblite/wavefunction/mulliken.f90,
//! get_mulliken_shell_charges. Raw Li/C shell occupations are pinned to
//! src_tblite_xtb_gxtb.f90.o in ref/xtb-gxtb/gxtb_x64/lib/libxtb.a
//! (ps_reference_occ; the generated table records extraction provenance).
//! These fixed, fractional PSD densities are operator fixtures, not SCF roots.

use mctc::io::{CoordinateUnit, Element, Structure, read_poscar};
use ndarray::{Array1, Array2};
use std::{fs::File, path::PathBuf};
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{GxtbPeriodicSampling, Model};

fn phase_structure(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn pinned_reference(element: Element) -> [f64; 2] {
    match element {
        Element::Lithium => [0.38996458732472999, 0.61003541262673999],
        Element::C => [1.03539398945965, 2.96460601049032],
        _ => panic!("Li/C fixture received another element"),
    }
}

// Independent scalar Cholesky/back-substitution. C = L^(-T), S = L L^T.
// The occupied densities therefore have known particle counts in the S metric.
fn metric_coefficients(overlap: &Array2<f64>) -> Array2<f64> {
    let n = overlap.nrows();
    assert_eq!(overlap.ncols(), n);
    let mut lower = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut value = overlap[[i, j]];
            for k in 0..j {
                value -= lower[[i, k]] * lower[[j, k]];
            }
            if i == j {
                assert!(
                    value.is_finite() && value > 0.0,
                    "non-SPD S pivot {i}: {value}"
                );
                lower[[i, j]] = value.sqrt();
            } else {
                lower[[i, j]] = value / lower[[j, j]];
            }
        }
    }
    let mut coeff = Array2::<f64>::zeros((n, n));
    for col in 0..n {
        for row in (0..n).rev() {
            let mut value = if row == col { 1.0 } else { 0.0 };
            for k in row + 1..n {
                value -= lower[[k, row]] * coeff[[k, col]];
            }
            coeff[[row, col]] = value / lower[[row, row]];
        }
    }
    // Mix AO-supported metric orbitals, including different element/shell blocks.
    for left in 0..n.saturating_sub(1) {
        let right = (left + n / 2 + 1) % n;
        if right == left {
            continue;
        }
        let (s, c) = (0.23 + 0.013 * (left % 7) as f64).sin_cos();
        for row in 0..n {
            let a = coeff[[row, left]];
            let b = coeff[[row, right]];
            coeff[[row, left]] = c * a + s * b;
            coeff[[row, right]] = c * b - s * a;
        }
    }
    let identity = coeff.t().dot(overlap).dot(&coeff);
    for ((row, col), value) in identity.indexed_iter() {
        assert_close(*value, if row == col { 1.0 } else { 0.0 }, 2e-11, "C^T S C");
    }
    coeff
}

fn occupations(n: usize, electrons: f64, phase: f64) -> Array1<f64> {
    let weights = Array1::from_shape_fn(n, |i| 1.0 + 0.3 * (0.73 * i as f64 + phase).sin());
    let scale = electrons / weights.sum();
    let result = weights * scale;
    assert!(result.iter().all(|&f| f > 0.0 && f < 1.0));
    assert_close(result.sum(), electrons, 2e-12, "occupation particle count");
    result
}

fn scalar_density(coeff: &Array2<f64>, occupations: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn(coeff.dim(), |(mu, nu)| {
        (0..occupations.len())
            .map(|orb| occupations[orb] * coeff[[mu, orb]] * coeff[[nu, orb]])
            .sum()
    })
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, error={:.3e}",
        (actual - expected).abs()
    );
}

// Full dense scalar contraction, independent of production sparse-span traversal.
fn scalar_shell_channels(wfn: &ElectronicState, overlap: &Array2<f64>) -> Vec<Array1<f64>> {
    let mut populations = vec![Array1::<f64>::zeros(wfn.n0sh.len()); wfn.density.len()];
    for (spin, density) in wfn.density.iter().enumerate() {
        for mu in 0..overlap.nrows() {
            let shell = wfn.ao_to_shell[mu];
            for nu in 0..overlap.ncols() {
                populations[spin][shell] += density[[mu, nu]] * overlap[[nu, mu]];
            }
        }
    }
    let mut result = vec![Array1::from_vec(wfn.n0sh.clone()) - &populations[0]];
    if populations.len() == 2 {
        result[0] -= &populations[1];
        result.push(&populations[1] - &populations[0]);
    }
    result
}

fn assert_population_channels(wfn: &ElectronicState, overlap: &Array2<f64>) {
    let expected = scalar_shell_channels(wfn, overlap);
    for spin in 0..wfn.nspin {
        let mut atomic = vec![0.0; wfn.n0at.len()];
        for shell in 0..wfn.n0sh.len() {
            assert_close(
                wfn.qsh[spin][shell],
                expected[spin][shell],
                2e-11,
                "shell charge",
            );
            atomic[wfn.shell_to_atom[shell]] += expected[spin][shell];
        }
        for (atom, charge) in atomic.iter().enumerate() {
            assert_close(wfn.qat[spin][atom], *charge, 3e-11, "atomic charge");
        }
        assert_close(
            wfn.qat[spin].sum(),
            expected[spin].sum(),
            5e-11,
            "shell-to-atom sum",
        );
    }
    let electrons: f64 = wfn
        .density
        .iter()
        .map(|p| {
            (0..overlap.nrows())
                .map(|mu| {
                    (0..overlap.ncols())
                        .map(|nu| p[[mu, nu]] * overlap[[nu, mu]])
                        .sum::<f64>()
                })
                .sum::<f64>()
        })
        .sum();
    assert_close(electrons, wfn.nocc, 1e-8, "Tr(P S) particle count");
    assert_close(
        wfn.qat[0].sum(),
        wfn.n0sh.iter().sum::<f64>() - electrons,
        5e-10,
        "net charge conservation",
    );
}

fn check_phase(name: &str, mesh: [usize; 3]) {
    let copies: usize = mesh.iter().product();
    let unpaired = usize::from(name == "lic6" && copies % 2 == 1);
    let grid = GxtbPeriodicSampling::new(&phase_structure(name), mesh, unpaired, 64).unwrap();
    let structure = grid.supercell();
    let model = Model::from_gxtb_tables(structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
        .unwrap();
    let basis = &prepared.acp_basis;
    let overlap = &prepared.scf_integrals.overlap;
    let coeff = metric_coefficients(overlap);
    let electrons: f64 = structure
        .elements
        .iter()
        .map(|&e| pinned_reference(e).iter().sum::<f64>())
        .sum();
    let alpha = occupations(basis.nao(), (electrons + unpaired as f64) * 0.5, 0.2);
    let beta = occupations(basis.nao(), (electrons - unpaired as f64) * 0.5, 1.7);
    let density_alpha = scalar_density(&coeff, &alpha);
    let density_beta = scalar_density(&coeff, &beta);
    let total = &density_alpha + &density_beta;
    let mut restricted = model
        .fixed_density_wavefunction_from_density_channels(
            structure,
            basis,
            &prepared.scf_integrals,
            &[total.clone()],
        )
        .unwrap();
    let mut unrestricted = model
        .fixed_density_wavefunction_from_density_channels(
            structure,
            basis,
            &prepared.scf_integrals,
            &[density_alpha.clone(), density_beta.clone()],
        )
        .unwrap();

    for atom in 0..structure.natoms {
        let reference = pinned_reference(structure.elements[atom]);
        assert_eq!(basis.nsh_at[atom], reference.len());
        for (local, &n0) in reference.iter().enumerate() {
            assert_close(
                restricted.n0sh[basis.ish_at[atom] + local],
                n0,
                1e-14,
                "reference shell occupation",
            );
        }
        assert_close(
            restricted.n0at[atom],
            reference.iter().sum(),
            1e-14,
            "reference atom occupation",
        );
    }
    assert_population_channels(&restricted, overlap);
    assert_population_channels(&unrestricted, overlap);
    assert_close(
        unrestricted.qsh[1].sum(),
        -(unpaired as f64),
        5e-10,
        "magnetization sign",
    );
    assert!(unrestricted.qsh[1].iter().any(|value| value.abs() > 1e-3));
    assert!(restricted.qsh[0].iter().any(|value| value.abs() > 0.1));
    for shell in 0..basis.nsh() {
        assert_close(
            restricted.qsh[0][shell],
            unrestricted.qsh[0][shell],
            2e-11,
            "restricted/UHF total",
        );
    }

    // Exercise actual density construction and the separate dense charge refresh.
    restricted.coeff[0].assign(&coeff);
    restricted.focc = vec![alpha.clone(), beta.clone()];
    restricted.update_density();
    unrestricted.coeff[0].assign(&coeff);
    unrestricted.coeff[1].assign(&coeff);
    unrestricted.focc = vec![alpha, beta];
    unrestricted.update_density();
    for ((mu, nu), &expected) in total.indexed_iter() {
        assert_close(
            restricted.density[0][[mu, nu]],
            expected,
            2e-11,
            "restricted P alpha+beta",
        );
        assert_close(
            unrestricted.density[0][[mu, nu]],
            density_alpha[[mu, nu]],
            2e-11,
            "alpha P",
        );
        assert_close(
            unrestricted.density[1][[mu, nu]],
            density_beta[[mu, nu]],
            2e-11,
            "beta P",
        );
    }
    restricted.compute_charges(overlap);
    unrestricted.compute_charges(overlap);
    assert_population_channels(&restricted, overlap);
    assert_population_channels(&unrestricted, overlap);
    println!(
        "POPULATION_DENSITY phase={name} mesh={mesh:?} nao={} electrons={electrons:.12} passed",
        basis.nao()
    );
}

#[test]
fn gxtb_li_c_population_density_consistency() {
    // Odd copies are open-shell; even copies cover the closed-shell branch.
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        check_phase("lic6", mesh);
    }
}
