//! Opt-in benchmark-scale acceptance against the retained scalar source translation.
//! No external executable is launched. Fixed released-binary oracles remain in oracle.rs.
use super::*;
use mctc::io::{read_xyz, CoordinateUnit};
use std::{fs::File, path::Path};

fn scalar_reference(d3: &D3Dispersion, mol: &Structure) -> D3Evaluation {
    let cn = ncoord::coordination_numbers(
        mol,
        &ORIGIN_TRANSLATIONS,
        d3.cutoff.coordination,
        &d3.model.covalent_radii,
    );
    let c6 = d3.model.atomic_c6_with_derivatives(&cn);
    let mut energies = Array1::zeros(mol.natoms);
    let mut dedcn = vec![0.0; mol.natoms];
    let mut gradient = Array2::zeros((mol.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    two_body::add_two_body_derivatives(
        d3.damping,
        mol,
        &ORIGIN_TRANSLATIONS,
        d3.cutoff.two_body,
        &d3.model,
        &c6,
        energies.as_slice_mut().unwrap(),
        &mut dedcn,
        &mut gradient,
        &mut sigma,
    );
    atm::add_three_body_derivatives(
        d3.damping.s9(),
        d3.damping.alp(),
        d3.damping.atm_cartesian_multiplicity(),
        mol,
        &ORIGIN_TRANSLATIONS,
        d3.cutoff.three_body,
        &d3.model,
        &c6,
        energies.as_slice_mut().unwrap(),
        &mut dedcn,
        &mut gradient,
        &mut sigma,
    );
    ncoord::add_coordination_number_derivatives(
        mol,
        &ORIGIN_TRANSLATIONS,
        d3.cutoff.coordination,
        &d3.model.covalent_radii,
        &dedcn,
        &mut gradient,
        &mut sigma,
    );
    D3Evaluation {
        energies,
        gradient,
        sigma,
    }
}

fn max_error(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| {
            assert!(
                a.is_finite() && e.is_finite(),
                "nonfinite component: {a}, {e}"
            );
            (a - e).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "benchmark-scale componentwise and finite-difference acceptance"]
fn benchmark_fixtures_componentwise_and_finite_difference() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for filename in [
        "bench_data/caffeine.xyz",
        "bench_data/caffeine4_dense.xyz",
        "bench_data/caffeine8_dense.xyz",
        "bench_data/caffeine12_dense.xyz",
        "target/d3-rust-fortran-bench/inputs/tio2_1x1x2_cluster.xyz",
        "target/d3-rust-fortran-bench/inputs/tio2_2x2x2_cluster.xyz",
        "target/d3-rust-fortran-bench/inputs/tio2_3x3x2_cluster.xyz",
        "target/d3-rust-fortran-bench/inputs/tio2_4x4x2_cluster.xyz",
    ] {
        let mol = read_xyz(
            File::open(root.join(filename)).expect("benchmark fixture"),
            CoordinateUnit::Angstrom,
        )
        .unwrap();
        let serial = D3Dispersion::pbe_bj(&mol)
            .unwrap()
            .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
            .unwrap()
            .with_num_threads(1)
            .unwrap();
        let expected = scalar_reference(&serial, &mol);
        assert!(expected.energies.sum().abs() > 1e-8);
        assert!(expected.gradient.iter().any(|v| v.abs() > 1e-10));
        let baseline = serial.energy_atomwise_gradient_sigma(&mol).unwrap();
        let mut maxima = [0.0_f64; 4];
        for threads in [1, 2, 4, 8] {
            let model = serial.clone().with_num_threads(threads).unwrap();
            let actual = model.energy_atomwise_gradient_sigma(&mol).unwrap();
            assert_eq!(
                actual, baseline,
                "thread-dependent result: {filename}, {threads}"
            );
            let errors = [
                (actual.0 - expected.energies.sum()).abs(),
                max_error(
                    actual.1.as_slice().unwrap(),
                    expected.energies.as_slice().unwrap(),
                ),
                max_error(
                    actual.2.as_slice().unwrap(),
                    expected.gradient.as_slice().unwrap(),
                ),
                max_error(
                    actual.3.as_slice().unwrap(),
                    expected.sigma.as_slice().unwrap(),
                ),
            ];
            for i in 0..4 {
                maxima[i] = maxima[i].max(errors[i]);
            }
            assert!(
                errors[0] < 2e-12 && errors[1] < 5e-13 && errors[2] < 5e-13 && errors[3] < 1e-11,
                "component mismatch {filename}: {errors:?}"
            );
            assert!((model.energy(&mol).unwrap() - actual.0).abs() < 2e-12);
        }
        // Every Cartesian component on the two smallest physical fixtures;
        // selected components at the first, middle and last atoms on larger ones.
        let atoms: Vec<usize> = if mol.natoms <= 24 {
            (0..mol.natoms).collect()
        } else {
            vec![0, mol.natoms / 2, mol.natoms - 1]
        };
        let parallel = serial.clone().with_num_threads(8).unwrap();
        let h = 1e-5;
        let mut max_fd = 0.0_f64;
        for atom in atoms {
            for c in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                plus.positions[atom][c] += h;
                minus.positions[atom][c] -= h;
                let fd = (parallel.energy(&plus).unwrap() - parallel.energy(&minus).unwrap())
                    / (2.0 * h);
                max_fd = max_fd.max((fd - baseline.2[[atom, c]]).abs());
            }
        }
        assert!(max_fd < 3e-9, "finite difference {filename}: {max_fd:e}");
        let mut max_sigma_fd = 0.0_f64;
        for r in 0..3 {
            for c in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                for a in 0..mol.natoms {
                    plus.positions[a][r] += h * mol.positions[a][c];
                    minus.positions[a][r] -= h * mol.positions[a][c];
                }
                let fd = (parallel.energy(&plus).unwrap() - parallel.energy(&minus).unwrap())
                    / (2.0 * h);
                max_sigma_fd = max_sigma_fd.max((fd - baseline.3[[r, c]]).abs());
            }
        }
        assert!(
            max_sigma_fd < 3e-8,
            "virial finite difference {filename}: {max_sigma_fd:e}"
        );
        assert_eq!(
            parallel.energy_atomwise_gradient_sigma(&mol).unwrap(),
            baseline,
            "original geometry was not restored"
        );
        println!(
            "ACCEPT {filename} atoms={} errors_E_atom_grad_sigma={maxima:?} grad_fd={max_fd:e} sigma_fd={max_sigma_fd:e}",
            mol.natoms
        );
    }
}
