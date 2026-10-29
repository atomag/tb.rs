//! Isolated full-SCF probes for the physical acceptance report.
//! The runner compares these measurements against fixed tolerances.

use super::*;
use crate::xtb::{GradientResult, Gxtb, StateReuse};
use serde_json::{json, Value};

fn number(name: &str, default: f64) -> f64 {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

fn report(
    calculation: &crate::xtb::gxtb::GxtbCalculation,
    result: &GradientResult,
    units: f64,
) -> Value {
    let state = calculation.state().unwrap().unwrap();
    let mut gap = f64::INFINITY;
    for spin in 0..state.nspin {
        let occupation = state.logical_occupation(spin).unwrap();
        // Only occupation boundaries require frontier eigenvalues. Omitted empty tails may be zero-filled.
        for i in 1..occupation.len() {
            if occupation[i - 1] - occupation[i] > 1e-8 {
                gap = gap.min(state.emo[spin][i] - state.emo[spin][i - 1]);
            }
        }
    }
    let sigma = result.deformation_derivative.as_ref().unwrap();
    let volume = calculation.structure().lattice.as_ref().unwrap().volume;
    let pressure = -(sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]]) / (3.0 * volume);
    json!({
        "energy_per_formula_ha":result.energy.total/units,
        "pressure_ha_bohr3":pressure,
        "max_gradient_ha_bohr":max_abs(&result.gradient),
        "sigma_per_formula_ha":sigma.iter().map(|x|x/units).collect::<Vec<_>>(),
        "cl_gradient_x_ha_bohr":(1..calculation.structure().natoms).step_by(2).map(|i|result.gradient[[i,0]]).sum::<f64>()/units,
        "gap_ha":gap,"iterations":result.energy.convergence.iterations,
        "converged":result.energy.convergence.converged,
    })
}

/// One probe per process keeps its memory, timing, and source provenance separate.
#[test]
#[ignore = "Physical Gamma probe; the external acceptance runner applies convergence and stability gates"]
fn gamma_truncated_bulk_probe() {
    let repeats = number("CTB_GAMMA_REPEATS", 2.0) as usize;
    let rd = number("CTB_GAMMA_RD", 6.0);
    let rc = number("CTB_GAMMA_RC", 8.0);
    let a = number("CTB_GAMMA_A", 8.5);
    let mode = std::env::var("CTB_GAMMA_MODE").unwrap_or_else(|_| "base".into());
    let mut controls = options();
    controls.execution.range_i_enabled =
        std::env::var("CTB_GAMMA_FULL_SPECTRUM").as_deref() != Ok("1");
    let seed_a = number("CTB_GAMMA_RESTART_A", a);
    let units = repeats.pow(3) as f64;
    let radii = Truncation::new(rd, rc).unwrap();
    let method = Gxtb::default()
        .with_gamma_exchange_truncation(rd, rc)
        .unwrap();
    let seed_geometry = cscl(seed_a, repeats);
    let base = cscl(a, repeats);
    let started = std::time::Instant::now();
    let mut calculation = method.prepare(seed_geometry.clone()).unwrap();
    if let Ok(path) = std::env::var("CTB_GAMMA_RESTART_IN") {
        let state =
            crate::electronic::load_wavefunction(&path, calculation.basis(), &seed_geometry)
                .unwrap();
        calculation.replace_state(state).unwrap();
    }
    if seed_a != a {
        calculation
            .replace_structure(base.clone(), StateReuse::Preserve)
            .unwrap();
    }
    let mut output = json!({"mode":mode,"repeats":repeats,"atoms":base.natoms,
        "ao_count":calculation.basis().nao(),"rd_bohr":rd,"rc_bohr":rc,"a_bohr":a,
        "seed_a_bohr":seed_a,"spin":0,"k_points":1,"temperature_ha":0.0,
        "index_range_eigensolver":controls.execution.range_i_enabled});
    if mode == "base" {
        let result = calculation.gradient(&controls).unwrap();
        assert!(result.energy.convergence.converged);
        output["base"] = report(&calculation, &result, units);
        let bounds = diagnostics::response_bounds(
            &base,
            calculation.basis(),
            radii,
            calculation.overlap().unwrap().view(),
            &calculation.state().unwrap().unwrap().density,
        )
        .unwrap();
        output["radial_bounds"] = json!({"energy_change_per_formula_ha":bounds.energy_change/units,
            "energy_bound_per_formula_ha":bounds.energy_bound/units,
            "max_atom_gradient_bound_ha_bohr":bounds.atom_gradient_bounds.iter().copied().fold(0.0_f64,f64::max),
            "deformation_bound_per_formula_ha":bounds.deformation_bound/units,
            "curvature_bound_per_formula_ha":bounds.strain_curvature_bound/units,
            "largest_energy_change_distance_bohr":bounds.largest_energy_change_distance});
        if let Ok(path) = std::env::var("CTB_GAMMA_RESTART_OUT") {
            crate::electronic::save_wavefunction(
                &path,
                calculation.state().unwrap().unwrap(),
                &base,
                calculation.basis(),
            )
            .unwrap();
        }
    } else {
        assert!(matches!(
            mode.as_str(),
            "xy" | "tetragonal" | "bulk" | "optical"
        ));
        let h = number("CTB_GAMMA_STEP", 1e-3);
        assert!(h.is_finite() && h > 0.0);
        let mut points = Vec::new();
        let mut derivatives = Vec::new();
        for t in [h, -h] {
            let geometry = if mode == "optical" {
                let mut s = base.clone();
                for atom in (1..s.natoms).step_by(2) {
                    s.positions[atom].x += t;
                }
                s
            } else {
                let f = match mode.as_str() {
                    "xy" => Matrix3::new(
                        t.cosh(),
                        t.sinh(),
                        0.0,
                        t.sinh(),
                        t.cosh(),
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ),
                    "tetragonal" => Matrix3::from_diagonal(&Vector3::new(t.exp(), (-t).exp(), 1.0)),
                    "bulk" => Matrix3::identity() * t.exp(),
                    _ => unreachable!(),
                };
                if mode != "bulk" {
                    assert!((f.determinant() - 1.0).abs() < 1e-13);
                }
                deformed(&base, f)
            };
            calculation
                .replace_structure(geometry, StateReuse::Preserve)
                .unwrap();
            let result = calculation.gradient(&controls).unwrap();
            assert!(result.energy.convergence.converged);
            let sigma = result.deformation_derivative.as_ref().unwrap();
            let derivative = match mode.as_str() {
                "xy" => (sigma[[0, 1]] + sigma[[1, 0]]) / units,
                "tetragonal" => (sigma[[0, 0]] - sigma[[1, 1]]) / units,
                "bulk" => (sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]]) / units,
                "optical" => {
                    (1..base.natoms)
                        .step_by(2)
                        .map(|i| result.gradient[[i, 0]])
                        .sum::<f64>()
                        / units
                }
                _ => unreachable!(),
            };
            derivatives.push(derivative);
            let mut point = report(&calculation, &result, units);
            point["step"] = json!(t);
            point["derivative_per_formula"] = json!(derivative);
            points.push(point);
        }
        output["step"] = json!(h);
        output["curvature_per_formula"] = json!((derivatives[0] - derivatives[1]) / (2.0 * h));
        output["derivative_even_part"] = json!(0.5 * (derivatives[0] + derivatives[1]));
        output["points"] = json!(points);
    }
    output["wall_seconds"] = json!(started.elapsed().as_secs_f64());
    if let Ok(path) = std::env::var("CTB_GAMMA_REPORT") {
        std::fs::write(path, serde_json::to_string_pretty(&output).unwrap() + "\n").unwrap();
    }
    println!("GAMMA_BULK_PROBE {output}");
}

/// Independent scalar energies check bulk curvature without unused force products.
#[test]
#[ignore = "One bounded Gamma energy point for the bulk finite-difference audit"]
fn gamma_truncated_bulk_energy_probe() {
    let repeats = number("CTB_GAMMA_REPEATS", 2.0) as usize;
    let rd = number("CTB_GAMMA_RD", 6.0);
    let rc = number("CTB_GAMMA_RC", 8.0);
    let a = number("CTB_GAMMA_A", 8.5);
    let strain = number("CTB_GAMMA_STRAIN", 0.0);
    assert!(strain.is_finite());
    let base = cscl(a, repeats);
    let geometry = deformed(&base, Matrix3::identity() * strain.exp());
    let seed = std::env::var("CTB_GAMMA_RESTART_IN").ok();
    let method = Gxtb::default()
        .with_gamma_exchange_truncation(rd, rc)
        .unwrap()
        .with_response_level(crate::xtb::gxtb::ResponseLevel::Energy);
    let prepared_geometry = if seed.is_some() { base.clone() } else { geometry.clone() };
    let mut calculation = method.prepare(prepared_geometry).unwrap();
    if let Some(path) = seed {
        let state = crate::electronic::load_wavefunction(path, calculation.basis(), &base).unwrap();
        calculation.replace_state(state).unwrap();
        if strain != 0.0 {
            calculation.replace_structure(geometry, StateReuse::Preserve).unwrap();
        }
    }
    let mut controls = options();
    controls.execution.range_i_enabled = false;
    let result = calculation.energy(&controls).unwrap();
    assert!(result.convergence.converged);
    let output = json!({"mode":"bulk_energy_point","repeats":repeats,
        "atoms":calculation.structure().natoms,"ao_count":calculation.basis().nao(),
        "rd_bohr":rd,"rc_bohr":rc,"a_bohr":a,"strain":strain,
        "spin":0,"k_points":1,"temperature_ha":0.0,"index_range_eigensolver":false,
        "energy_threshold_ha":controls.energy_threshold,"density_threshold":controls.density_threshold,
        "energy_per_formula_ha":result.total/(repeats.pow(3) as f64),
        "converged":result.convergence.converged,"iterations":result.convergence.iterations});
    let path = std::env::var("CTB_GAMMA_REPORT").unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&output).unwrap()+"\n").unwrap();
    println!("GAMMA_BULK_ENERGY_PROBE {output}");
}
