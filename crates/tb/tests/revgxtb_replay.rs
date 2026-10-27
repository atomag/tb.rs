//! Real-data tests for prepared revgxtb algebra; no voltage admission.
use serde_json::{Value, json};
use std::{hint::black_box, path::PathBuf, time::Instant};
use tb::xtb::revgxtb::{RevGxtbResponse, metal::FermiResponse};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/revgxtb")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn vector(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn response(v: &Value) -> RevGxtbResponse {
    RevGxtbResponse::new(
        v["anchor_Ha"].as_f64().unwrap(),
        vector(&v["gradient"]),
        vector(&v["hessian"]),
    )
    .unwrap()
}
fn fermi(v: &Value) -> FermiResponse {
    let energies: Vec<_> = v["energies"]
        .as_array()
        .unwrap()
        .iter()
        .map(vector)
        .collect();
    FermiResponse::new(
        &energies,
        &vector(&v["weights"]),
        v["electrons"].as_f64().unwrap(),
        v["kt_Ha"].as_f64().unwrap(),
        v["multiplicity"].as_u64().unwrap() as usize,
    )
    .unwrap()
}

#[test]
fn target_response_tensor_matches_independent_python() {
    let cases = fixture("molecular-response.json");
    let mut max_energy = 0.0_f64;
    let mut max_gradient = 0.0_f64;
    let mut max_coordinates = 0.0_f64;
    for row in cases.as_array().unwrap() {
        let model = response(row);
        let min = model.minimum().unwrap();
        let expected = vector(&row["minimum_coordinates"]);
        let difference =
            (min.relaxation_hartree - row["minimum_relaxation_Ha"].as_f64().unwrap()).abs();
        max_energy = max_energy.max(difference);
        assert!(difference < 2e-12);
        for (a, b) in min.coordinates.iter().zip(expected) {
            max_coordinates = max_coordinates.max((a - b).abs());
        }
        let x = vector(&row["probe"]);
        let mut gradient = vec![0.0; x.len()];
        let en = model.energy_gradient(&x, &mut gradient).unwrap();
        assert!((en - row["probe_energy_Ha"].as_f64().unwrap()).abs() < 1e-11);
        for (a, b) in gradient.iter().zip(vector(&row["probe_gradient"])) {
            max_gradient = max_gradient.max((a - b).abs());
        }
    }
    assert!(max_coordinates < 2e-11 && max_gradient < 2e-12);
    println!(
        "REV_REPLAY {}",
        json!({"molecular_cases":cases.as_array().unwrap().len(),
        "max_energy_error_Ha":max_energy,"max_coordinate_error":max_coordinates,"max_gradient_error":max_gradient})
    );
}

#[test]
fn bcc_lithium_fermi_response_matches_independent_finite_difference() {
    let row = fixture("li-bcc-fermi.json");
    let model = fermi(&row);
    let re = vector(&row["input_real"]);
    let im = vector(&row["input_imag"]);
    let mut dr = vec![0.0; re.len()];
    let mut di = vec![0.0; re.len()];
    let r = model.apply(&re, &im, &mut dr, &mut di).unwrap();
    let mut error = 0.0_f64;
    for (a, b) in dr.iter().zip(vector(&row["expected_real"])) {
        error = error.max((a - b).abs());
    }
    for (a, b) in di.iter().zip(vector(&row["expected_imag"])) {
        error = error.max((a - b).abs());
    }
    assert!(error < 2e-8, "real-band Fermi response mismatch {error:e}");
    assert!(r.electron_number_response.abs() < 1e-12);
    assert!(
        (r.chemical_potential_shift_hartree - row["expected_dmu"].as_f64().unwrap()).abs() < 1e-9
    );
    assert!((model.chemical_potential() - row["mu_Ha"].as_f64().unwrap()).abs() < 1e-11);
    assert!(r.quadratic_free_energy_hartree < 0.0);
    println!(
        "REV_METAL_REPLAY {}",
        json!({"kpoints":row["energies"].as_array().unwrap().len(),
        "matrix_elements":re.len(),"source_functional":row["functional_of_source"],
        "density_response_max_error":error,"number_response":r.electron_number_response,
        "dmu_Ha":r.chemical_potential_shift_hartree,"quadratic_free_energy_Ha":r.quadratic_free_energy_hartree,
        "voltage_validation":false})
    );
}

#[test]
#[ignore = "opt-in prepared-kernel timings; excludes reference operator generation and SCF"]
fn prepared_revgxtb_kernel_cost() {
    let rows = fixture("molecular-response.json");
    let rows = rows.as_array().unwrap();
    let row = rows
        .iter()
        .find(|r| r["system"] == "Li_benzene_2p2")
        .unwrap();
    let model = response(row);
    let x = vector(&row["probe"]);
    let mut g = vec![0.0; x.len()];
    let bands = fixture("li-bcc-fermi.json");
    let metal = fermi(&bands);
    let re = vector(&bands["input_real"]);
    let im = vector(&bands["input_imag"]);
    let mut dr = vec![0.0; re.len()];
    let mut di = vec![0.0; re.len()];
    let mut records = Vec::new();
    for trial in 0..6 {
        for kind in if trial % 2 == 0 { [0, 1] } else { [1, 0] } {
            let evaluations = if kind == 0 { 200_000 } else { 2_000 };
            let start = Instant::now();
            for _ in 0..evaluations {
                if kind == 0 {
                    black_box(
                        model
                            .energy_gradient(black_box(&x), black_box(&mut g))
                            .unwrap(),
                    );
                } else {
                    black_box(
                        metal
                            .apply(
                                black_box(&re),
                                black_box(&im),
                                black_box(&mut dr),
                                black_box(&mut di),
                            )
                            .unwrap(),
                    );
                }
            }
            records.push(json!({"trial":trial,"kernel":if kind==0 {"rank6_energy_gradient"}else{"27k_fermi_response"},
                "evaluations":evaluations,"ns_per_evaluation":start.elapsed().as_secs_f64()*1e9/evaluations as f64}));
        }
    }
    println!(
        "REV_KERNEL_COST {}",
        json!({"records":records,"allocation_in_evaluation":false,
        "scope":"warm prepared tensors only; operator preparation, SCF, and nuclear response excluded"})
    );
}
