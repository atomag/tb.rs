//! Opt-in timing of the original source-translation stages, retained for baseline diagnostics.
//! The public molecular ATM path uses the optimized kernel; this test intentionally
//! calls the original reference traversal. Never part of the default correctness gate.
use super::*;
use mctc::io::{read_xyz, CoordinateUnit};
use std::{fs::File, hint::black_box, time::Instant};

#[test]
#[ignore = "opt-in performance diagnostic"]
fn reference_stage_profile() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for path in [
        "bench_data/caffeine12_dense.xyz",
        "target/d3-rust-fortran-bench/inputs/tio2_4x4x2_cluster.xyz",
    ] {
        let mol = read_xyz(
            File::open(root.join(path)).unwrap(),
            CoordinateUnit::Angstrom,
        )
        .unwrap();
        let d3 = D3Dispersion::pbe_bj(&mol)
            .unwrap()
            .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
            .unwrap();
        for derivatives in [false, true] {
            let mut times = [0.0; 5];
            for _ in 0..8 {
                let t = Instant::now();
                let cn = ncoord::coordination_numbers(
                    &mol,
                    &ORIGIN_TRANSLATIONS,
                    40.0,
                    &d3.model.covalent_radii,
                );
                times[0] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let c6 = if derivatives {
                    d3.model.atomic_c6_with_derivatives(&cn)
                } else {
                    model::AtomicC6 {
                        values: d3.model.atomic_c6_values(&cn),
                        derivatives: vec![],
                    }
                };
                times[1] += t.elapsed().as_secs_f64();
                let mut energies = vec![0.0; mol.natoms];
                let mut dedcn = vec![0.0; mol.natoms];
                let mut grad = Array2::zeros((mol.natoms, 3));
                let mut sigma = Array2::zeros((3, 3));
                let t = Instant::now();
                if derivatives {
                    two_body::add_two_body_derivatives(
                        d3.damping,
                        &mol,
                        &ORIGIN_TRANSLATIONS,
                        60.0,
                        &d3.model,
                        &c6,
                        &mut energies,
                        &mut dedcn,
                        &mut grad,
                        &mut sigma,
                    );
                } else {
                    two_body::add_two_body_energy(
                        d3.damping,
                        &mol,
                        &ORIGIN_TRANSLATIONS,
                        60.0,
                        &d3.model,
                        &c6.values,
                        &mut energies,
                    );
                }
                times[2] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                if derivatives {
                    atm::add_three_body_derivatives(
                        d3.damping.s9(),
                        d3.damping.alp(),
                        d3.damping.atm_cartesian_multiplicity(),
                        &mol,
                        &ORIGIN_TRANSLATIONS,
                        40.0,
                        &d3.model,
                        &c6,
                        &mut energies,
                        &mut dedcn,
                        &mut grad,
                        &mut sigma,
                    );
                } else {
                    atm::add_three_body_energy(
                        d3.damping.s9(),
                        d3.damping.alp(),
                        &mol,
                        &ORIGIN_TRANSLATIONS,
                        40.0,
                        &d3.model,
                        &c6.values,
                        &mut energies,
                    );
                }
                times[3] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                if derivatives {
                    ncoord::add_coordination_number_derivatives(
                        &mol,
                        &ORIGIN_TRANSLATIONS,
                        40.0,
                        &d3.model.covalent_radii,
                        &dedcn,
                        &mut grad,
                        &mut sigma,
                    );
                }
                times[4] += t.elapsed().as_secs_f64();
                black_box((energies, grad, sigma));
            }
            println!(
                "PROFILE {path} derivatives={derivatives} mean_ms cn,c6,bj,atm,cn_deriv {:?}",
                times.map(|v| v * 1000.0 / 8.0)
            );
        }
    }
}
