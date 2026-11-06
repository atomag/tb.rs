//! Opt-in, non-production ablations of the NH3 reflection/curvature failures.
//! Default scalar coefficients, grids and tolerances are never changed here.
use super::*;
use mctc::io::{Element, Structure};
use std::collections::BTreeMap;

fn ammonia(height: f64) -> Structure {
    let radius = 1.8;
    let y = 3.0_f64.sqrt() * radius * 0.5;
    Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![
            [0., 0., height].into(),
            [radius, 0., 0.].into(),
            [-radius / 2., y, 0.].into(),
            [-radius / 2., -y, 0.].into(),
        ],
    )
    .unwrap()
}

fn key(atom: usize, point: [f64; 3], reflect: bool) -> (usize, i64, i64, i64) {
    let sign = if reflect { -1. } else { 1. };
    (
        atom,
        (point[0] * 1e9).round() as i64,
        (point[1] * 1e9).round() as i64,
        (sign * point[2] * 1e9).round() as i64,
    )
}

#[test]
#[ignore = "opt-in VV10 grid reflection diagnosis; run one mode/grid serially"]
fn nh3_vv10_grid_failure_localization() {
    let mode = std::env::var("CTB_VV10_DIAGNOSTIC_MODE").unwrap_or_else(|_| "grid".into());
    let level = std::env::var("CTB_VV10_DIAGNOSTIC_LEVEL")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()
        .unwrap();
    assert!(matches!(mode.as_str(), "grid" | "production" | "indexed" | "off" | "full" | "nested"));
    let heights = [0.0, 0.01, -0.01, 0.02, -0.02, 0.6, -0.6];
    if mode == "grid" {
        for h in [0.01, 0.02, 0.6] {
            let plus = MolecularGrid::build(&ammonia(h), level, true).unwrap();
            let minus = MolecularGrid::build(&ammonia(-h), level, true).unwrap();
            let build = |grid: &MolecularGrid, reflect: bool, stride: usize| {
                let mut map = BTreeMap::new();
                for (i, point) in grid.coords.iter().enumerate() {
                    if i % stride == 0 {
                        map.insert(
                            key(grid.atom_indices[i], *point, reflect),
                            grid.weights[i] * stride as f64,
                        );
                    }
                }
                map
            };
            let measure = |stride| {
                let a = build(&plus, true, stride);
                let b = build(&minus, false, stride);
                let missing = a.keys().filter(|k| !b.contains_key(k)).count()
                    + b.keys().filter(|k| !a.contains_key(k)).count();
                let max_weight = a
                    .iter()
                    .filter_map(|(key, w)| b.get(key).map(|v| (v - w).abs()))
                    .fold(0.0_f64, f64::max);
                serde_json::json!({"plus_points":a.len(),"minus_points":b.len(),"unmatched_reflected_points":missing,"max_matched_weight_error":max_weight})
            };
            println!(
                "VV10_DIAG {}",
                serde_json::json!({"mode":mode,"level":level,"height":h,"full_grid":measure(1),"stride_six":measure(6)})
            );
        }
        let local_points = |h: f64, stride: usize| {
            let structure = ammonia(h);
            let grid = MolecularGrid::build(&structure, level, true).unwrap();
            grid.coords
                .iter()
                .enumerate()
                .filter_map(|(i, &point)| {
                    if i % stride != 0 {
                        return None;
                    }
                    let atom = grid.atom_indices[i];
                    let centre = structure.positions[atom];
                    let local = [
                        point[0] - centre.x,
                        point[1] - centre.y,
                        point[2] - centre.z,
                    ];
                    Some((key(atom, local, false), grid.weights[i] * stride as f64))
                })
                .collect::<BTreeMap<_, _>>()
        };
        for (from, to) in [(0.0, 0.01), (0.01, 0.02)] {
            let measure = |stride| {
                let before = local_points(from, stride);
                let after = local_points(to, stride);
                let removed = before
                    .iter()
                    .filter(|(k, _)| !after.contains_key(k))
                    .collect::<Vec<_>>();
                let added = after
                    .iter()
                    .filter(|(k, _)| !before.contains_key(k))
                    .collect::<Vec<_>>();
                serde_json::json!({"removed":removed.len(),"added":added.len(),
                    "max_removed_weight":removed.iter().map(|(_, w)| **w).fold(0.0_f64, f64::max),
                    "max_added_weight":added.iter().map(|(_, w)| **w).fold(0.0_f64, f64::max)})
            };
            println!(
                "VV10_DIAG {}",
                serde_json::json!({"mode":"local_membership_change", "level":level,
                "from_height":from,"to_height":to,"full_grid":measure(1),"stride_six":measure(6)})
            );
        }
        return;
    }
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-10,
        max_iterations: 250,
        electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.),
        ..Default::default()
    };
    let mut energies = Vec::with_capacity(heights.len());
    for height in heights {
        let started = std::time::Instant::now();
        let mut native = crate::xtb::Gxtb::default()
            .prepare(ammonia(height))
            .unwrap();
        let energy = native.energy(&options).unwrap();
        assert!(energy.convergence.converged);
        let state = native.state().unwrap().unwrap();
        let mut space = Wb97mVExternalSpace::from_native(&native, &[1.], level).unwrap();
        if mode != "production" {
            let selected = if mode == "full" {
                (0..space.physical.grid.coords.len()).collect::<Vec<_>>()
            } else if mode == "nested" {
                space.physical.grid.nlc_indices.clone()
            } else if mode == "indexed" {
                // Recreate the legacy positive-weight pruning before list striding.
                space.physical.grid.weights.iter().enumerate()
                    .filter_map(|(i, &w)| (w >= 1e-10).then_some(i))
                    .step_by(6).collect()
            } else {
                Vec::new()
            };
            let coords = selected
                .iter()
                .map(|&i| space.physical.grid.coords[i])
                .collect::<Vec<_>>();
            let weights = if mode == "nested" {
                space.physical.grid.nlc_weights.clone()
            } else {
                let scale = if mode == "indexed" { 6.0 } else { 1.0 };
                selected.iter().map(|&i| scale * space.physical.grid.weights[i]).collect::<Vec<_>>()
            };
            space.physical.vv10_plan = Vv10Plan::new(&coords).unwrap();
            space.physical.vv10_indices = selected;
            space.physical.vv10_weights = weights;
        }
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space).unwrap();
        let (x, corrected, iterations) = model
            .minimize(&vec![0.; model.dimension()], None, 1e-7, 120)
            .unwrap();
        let point = model.closed_shell_response_point(&x).unwrap();
        point.require_orbital_stationarity(1e-7).unwrap();
        energies.push(corrected.energy_hartree);
        println!(
            "VV10_DIAG {}",
            serde_json::json!({"mode":mode,"level":level,"height":height,
            "native_energy":energy.total,"bare_energy":point.variational_energy_hartree,
            "correction_energy":point.correction_energy_hartree,"total_energy":corrected.energy_hartree,
            "grid_points":space.physical.grid_points(),"vv10_points":space.physical.vv10_indices.len(),
            "orbital_residual":point.orbital_residual_norm,"iterations":iterations,
            "active_external":point.active_space.external_virtual,"selection_margin":point.external_selection_margin,
            "elapsed_seconds":started.elapsed().as_secs_f64()})
        );
    }
    let mirror = [(1, 2), (3, 4), (5, 6)]
        .iter()
        .map(|&(i, j)| (energies[i] - energies[j]).abs())
        .fold(0.0_f64, f64::max);
    let curvature =
        |i, j, step: f64| (energies[i] + energies[j] - 2.0 * energies[0]) / step.powi(2);
    let coarse = curvature(3, 4, 0.02);
    let fine = curvature(1, 2, 0.01);
    let step_error = (fine - coarse).abs();
    println!(
        "VV10_DIAG {}",
        serde_json::json!({"mode":"gate_summary","ablation":mode,"level":level,
        "max_mirror_error":mirror,"curvature_001":fine,"curvature_002":coarse,"curvature_step_error":step_error})
    );
    if mode != "grid" && mode != "indexed" {
        assert!(mirror <= 1e-8, "reflection gate failed: {mirror:e}");
        assert!(
            step_error <= 1e-3,
            "curvature step gate failed: {step_error:e}"
        );
    }
}

#[test]
#[ignore = "opt-in full versus nested angular quadrature accuracy; run serially"]
fn vv10_nested_angular_accuracy() {
    let level = std::env::var("CTB_VV10_DIAGNOSTIC_LEVEL")
        .unwrap_or_else(|_| "1".into()).parse::<usize>().unwrap();
    let water = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![[0., 0., 0.].into(), [0., 1.43, 1.107].into(), [0., -1.43, 1.107].into()],
    ).unwrap();
    let a = 2.05 / 3.0_f64.sqrt();
    let methane = Structure::new(
        vec![Element::C, Element::H, Element::H, Element::H, Element::H],
        vec![[0., 0., 0.].into(), [a, a, a].into(), [a, -a, -a].into(),
             [-a, a, -a].into(), [-a, -a, a].into()],
    ).unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-12, density_threshold: 1e-10, max_iterations: 250,
        electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.),
        ..Default::default()
    };
    for (name, structure) in [("NH3", ammonia(0.6)), ("H2O", water), ("CH4", methane)] {
        let mut native = crate::xtb::Gxtb::default().prepare(structure).unwrap();
        assert!(native.energy(&options).unwrap().convergence.converged);
        let state = native.state().unwrap().unwrap();
        let full = Wb97mVExternalSpace::from_native(&native, &[1.], level).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &full).unwrap();
        let retained = model.prepare_retained(&vec![0.; model.retained_dimension()]).unwrap();
        let n0 = model.native_coeff.nrows();
        let nq = model.frame.ncols() - n0;
        let q: Vec<_> = (0..model.external_dimension()).map(|i| 0.01 * ((i + 1) as f64).sin()).collect();
        let cayley = bipartite_cayley_occ(model.nocc, nq, &q).unwrap();
        let relaxed = &retained.ref_occ * &cayley.u11 + model.frame.columns(n0, nq) * &cayley.u21;
        let mut nested = full.physical.clone();
        nested.vv10_indices = nested.grid.nlc_indices.clone();
        nested.vv10_weights = nested.grid.nlc_weights.clone();
        nested.vv10_plan = Vv10Plan::new(&nested.vv10_indices.iter()
            .map(|&i| nested.grid.coords[i]).collect::<Vec<_>>()).unwrap();
        let mut energies = [[0.; 2]; 2];
        let mut max_fock_error = 0.0_f64;
        for (k, occupied) in [&retained.ref_occ, &relaxed].into_iter().enumerate() {
            let dm = density(occupied, model.nocc);
            let (e_full, f_full) = full.physical.energy_fock(&dm).unwrap();
            let (e_nested, f_nested) = nested.energy_fock(&dm).unwrap();
            energies[0][k] = e_full;
            energies[1][k] = e_nested;
            max_fock_error = max_fock_error.max(f_full.iter().zip(f_nested.iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max));
        }
        let bias = energies[1][0] - energies[0][0];
        let delta_bias = (energies[1][1] - energies[1][0]) - (energies[0][1] - energies[0][0]);
        assert!(bias.is_finite() && delta_bias.is_finite() && max_fock_error.is_finite());
        println!("VV10_ACCURACY {}", serde_json::json!({
            "molecule":name, "level":level, "full_points":full.physical.vv10_indices.len(),
            "nested_points":nested.vv10_indices.len(), "parent_energy_bias_hartree":bias,
            "matched_delta_bias_hartree":delta_bias, "max_fock_bias_hartree":max_fock_error,
            "full_parent_reference_energy":energies[0][0],
            "full_parent_perturbed_energy":energies[0][1]
        }));
    }
}
