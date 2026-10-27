//! Opt-in new-geometry cost accounting for native AO response preparation.
//! Accuracy tests live in revgxtb_native_response.rs. This test measures the
//! current high-cost 1+4m density-Fock construction, not a full external-AO SCF.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;
use tb::xtb::revgxtb::NativeOrbitalResponse;
use tb::xtb::{Gxtb, ScfOptions};

fn structure(water: bool) -> Structure {
    if water {
        Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                Point3::new(0.1, 0.2, 0.3),
                Point3::new(1.5, 0.1, 0.9),
                Point3::new(-0.4, 1.6, -0.1),
            ],
        )
        .unwrap()
    } else {
        Structure::new(
            vec![Element::Lithium, Element::H],
            vec![Point3::origin(), Point3::new(0.1, 0.2, 3.1)],
        )
        .unwrap()
    }
}

#[test]
#[ignore = "explicit fresh-geometry ABBA timings, without external parent DFT or speed claims"]
fn fresh_native_response_cost() {
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let mut records = Vec::new();
    for (name, water) in [("LiH", false), ("water", true)] {
        for trial in 0..8 {
            let modes = if trial % 2 == 0 {
                ["baseline", "response"]
            } else {
                ["response", "baseline"]
            };
            for variant in modes {
                let start = Instant::now();
                let mut calc = Gxtb::default().prepare(structure(water)).unwrap();
                let prep = start.elapsed().as_secs_f64();
                let tick = Instant::now();
                let energy = calc.energy(&options).unwrap();
                assert!(energy.convergence.converged);
                black_box(energy.total);
                let scf = tick.elapsed().as_secs_f64();
                let tick = Instant::now();
                let mut response_modes = 0;
                let mut fock_evaluations = 0;
                if variant == "response" {
                    let state = calc.state().unwrap().unwrap();
                    let modes = NativeOrbitalResponse::all_modes(state).unwrap();
                    response_modes = modes.len();
                    let response = NativeOrbitalResponse::prepare(
                        &calc,
                        &options,
                        state,
                        modes,
                        None,
                        Default::default(),
                    )
                    .unwrap();
                    fock_evaluations = response.numerics().fock_evaluations;
                    black_box(response.hessian());
                }
                let response_s = tick.elapsed().as_secs_f64();
                records.push(json!({
                    "system":name,"trial":trial,"variant":variant,
                    "nao":calc.basis().nao(),"response_modes":response_modes,
                    "fock_evaluations":fock_evaluations,
                    "prepare_s":prep,"scf_s":scf,"response_s":response_s,
                    "total_s":start.elapsed().as_secs_f64(),
                    "scf_cycles":energy.convergence.iterations,
                    "energy_Ha":energy.total,
                    "fresh_geometry":true,"single_native_scf":true,
                    "external_ao_kernel":false,
                }));
            }
        }
    }
    println!(
        "REV_NATIVE_RESPONSE_ABBA {}",
        json!({
            "scope":"LiH/water CPU-f64 fresh geometries; measured whole prep+SCF+Hessian",
            "records":records,
            "physics":"unchanged native g-xTB, one anchor plus 4m Fock actions",
            "performance_acceptance":false
        })
    );
}
