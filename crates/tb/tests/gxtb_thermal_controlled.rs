//! Opt-in scientific controls, not a physical-stability acceptance test.
//! Run the ignored case with GXTBTB_PHASE and GXTBTB_OUTPUT set.
//! Geometry/energy/gradient units are Bohr/Hartree/Hartree per Bohr.
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use nalgebra::DMatrix;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tb::electronic::ElectronicState;
use tb::xtb::optimization::OptimizationSettings;
use tb::xtb::{GradientResult, Gxtb, ScfOptions};

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-9,
        max_iterations: 250,
        integral_cutoff: std::env::var("GXTBTB_INTEGRAL_CUTOFF")
            .ok()
            .map(|x| x.parse().unwrap())
            .unwrap_or(1e-10),
        initial_magnetic_moments: (std::env::var("GXTBTB_LIC6_AFM_SEED").ok().as_deref()
            == Some("1"))
        .then(|| vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        ..ScfOptions::default()
    }
}
fn cutoff_policy() -> (tb::disp::d4::RealspaceCutoff, [f64; 2]) {
    let read = |name: &str, default: f64| {
        std::env::var(name)
            .ok()
            .map(|x| x.parse().unwrap())
            .unwrap_or(default)
    };
    (
        tb::disp::d4::RealspaceCutoff {
            cn: 30.0,
            disp2: read("GXTBTB_D4_PAIR_RADIUS", 50.0),
            disp3: read("GXTBTB_D4_ATM_RADIUS", 25.0),
        },
        [
            read("GXTBTB_D4_PAIR_WIDTH", 0.0),
            read("GXTBTB_D4_ATM_WIDTH", 0.0),
        ],
    )
}
fn method() -> Gxtb {
    let (cutoff, widths) = cutoff_policy();
    Gxtb::default()
        .with_dispersion_cutoff(cutoff, widths)
        .unwrap()
}
fn policy_json() -> Value {
    let (cutoff, widths) = cutoff_policy();
    json!({"cn_radius_bohr":cutoff.cn,"pair_radius_bohr":cutoff.disp2,"atm_radius_bohr":cutoff.disp3,"pair_atm_widths_bohr":widths,"effective_pair_atm_widths_bohr":[widths[0].min(cutoff.disp2),widths[1].min(cutoff.disp3)]})
}
fn checksum(path: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}
fn save(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap() + "\n").unwrap();
}
fn geometry(s: &Structure) -> Value {
    json!({"natoms":s.natoms,"elements":s.elements.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>(),
        "positions_bohr":s.positions.iter().map(|p|vec![p.x,p.y,p.z]).collect::<Vec<_>>(),
        "lattice_vectors_columns_bohr":(0..3).map(|j|(0..3).map(|i|s.lattice.as_ref().unwrap().vectors[(i,j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "volume_bohr3":s.lattice.as_ref().unwrap().vectors.determinant().abs(),
        "total_charge":s.total_charge,"num_unpaired":s.num_unpaired})
}
fn observation(r: &GradientResult) -> Value {
    json!({"energy_hartree":r.energy.total,"pre_scf_hartree":r.energy.pre_scf,"electronic_hartree":r.energy.electronic,"converged":r.energy.convergence.converged,
        "scf_iterations":r.energy.convergence.iterations,"trah_steps":r.energy.convergence.trah_steps,
        "gradient_hartree_per_bohr":r.gradient.iter().copied().collect::<Vec<_>>(),
        "gradient_max":r.gradient.iter().fold(0.0_f64,|a,b|a.max(b.abs())),
        "stress_hartree_per_bohr3":r.stress.as_ref().map(|x|x.iter().copied().collect::<Vec<_>>())})
}
fn evaluate(
    s: &Structure,
    state: Option<&ElectronicState>,
) -> Result<(GradientResult, ElectronicState), String> {
    let mut calc = method().prepare(s.clone()).map_err(|e| e.to_string())?;
    if let Some(state) = state {
        calc.replace_state(state.clone())
            .map_err(|e| e.to_string())?;
    }
    let result = calc.gradient(&options()).map_err(|e| e.to_string())?;
    if !result.energy.convergence.converged {
        return Err(format!(
            "SCF unconverged after {} cycles",
            result.energy.convergence.iterations
        ));
    }
    if !result.energy.total.is_finite()
        || result.gradient.iter().any(|x| !x.is_finite())
        || result
            .stress
            .as_ref()
            .is_none_or(|a| a.iter().any(|x| !x.is_finite()))
        || result
            .deformation_derivative
            .as_ref()
            .is_none_or(|a| a.iter().any(|x| !x.is_finite()))
    {
        return Err("nonfinite or missing energy/gradient/cell derivative".into());
    }
    let state = calc
        .state()
        .map_err(|e| e.to_string())?
        .ok_or("missing converged state")?
        .clone();
    Ok((result, state))
}
fn frozen_one_electron(s: &Structure, state: &ElectronicState) -> Result<Value, String> {
    let s = s.central_cell_canonicalized().map_err(|e| e.to_string())?;
    let model = tb::xtb::gxtb::Model::from_gxtb_tables(&s).map_err(|e| e.to_string())?;
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&s, s.total_charge)
        .map_err(|e| e.to_string())?;
    let e = prepared
        .one_electron
        .energy(state.density[0].view())
        .map_err(|e| e.to_string())?;
    let overlap = prepared
        .scf_integrals
        .overlap
        .iter()
        .zip(state.density[0].iter())
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let aes_owner = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&s, &prepared.state)
        .map_err(|e| e.to_string())?;
    let aes = aes_owner
        .energy(
            &s,
            state.qat[0].as_slice().unwrap(),
            &state.dpat[0],
            &state.qpat[0],
        )
        .map_err(|e| e.to_string())?;
    let mut tb_owner = model
        .shell_tb_runtime_from_pre_scf_state(&s, &prepared.acp_basis, &prepared.state)
        .map_err(|e| e.to_string())?;
    let tb = tb_owner
        .energy(&prepared.acp_basis, state)
        .map_err(|e| e.to_string())?;
    let (cutoff, widths) = cutoff_policy();
    let dispersion = tb::disp::d4::D4Dispersion::from_gxtb(&s)
        .with_cutoff(cutoff)
        .unwrap()
        .with_cutoff_widths(widths)
        .unwrap();
    let d4 = dispersion
        .d4srev_source_state_from_charge(
            &s,
            &mut tb::container::ContainerCache::new(),
            &state.qat[0],
        )
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"density_channel":0,"eht":e.e_eht,"h1":e.e_h1_anisotropy,"acp":e.e_acp,"total":e.total,
        "aes":aes,"tb":tb.total,"d4_pair":d4.two_body_energy,"d4_atm":d4.atm_energy,"overlap_density_trace":overlap,"h0_intcut":prepared.h0_basis.intcut,"normal_intcut":prepared.acp_basis.intcut,
        "h0_realspace_cutoff":prepared.h0_basis.realspace_cutoff(None),"normal_realspace_cutoff":prepared.acp_basis.realspace_cutoff(None)}),
    )
}
fn repeated_x(s: &Structure, repeat: usize) -> Structure {
    assert!(repeat > 0);
    let mut out = s.clone();
    let shift = s.lattice.as_ref().unwrap().vectors.column(0).into_owned();
    out.positions.clear();
    out.elements.clear();
    for k in 0..repeat {
        for atom in 0..s.natoms {
            out.positions.push(s.positions[atom] + shift * (k as f64));
            out.elements.push(s.elements[atom]);
        }
    }
    out.natoms = s.natoms * repeat;
    out.charges = None;
    out.total_charge = s.total_charge * (repeat as f64);
    out.num_unpaired = s.num_unpaired * repeat;
    let mut vectors = s.lattice.as_ref().unwrap().vectors;
    for row in 0..3 {
        vectors[(row, 0)] *= repeat as f64;
    }
    out.lattice = Some(Lattice::new(vectors));
    out
}
fn summarize_hessian(h: &DMatrix<f64>, nat: usize) -> Value {
    let n = 3 * nat;
    let asym = (0..n)
        .flat_map(|i| (0..n).map(move |j| (h[(i, j)] - h[(j, i)]).abs()))
        .fold(0.0_f64, f64::max);
    let translation = (0..n)
        .flat_map(|i| {
            (0..3).map(move |axis| (0..nat).map(|a| h[(i, 3 * a + axis)]).sum::<f64>().abs())
        })
        .fold(0.0_f64, f64::max);
    let sym = (h + h.transpose()) * 0.5;
    let mut eig = sym.symmetric_eigen().eigenvalues.as_slice().to_vec();
    eig.sort_by(f64::total_cmp);
    json!({"hessian_hartree_per_bohr2_row_major":(0..n).map(|i|(0..n).map(|j|h[(i,j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "raw_asymmetry_max":asym,"raw_translation_row_sum_max":translation,
        "symmetrized_unmassweighted_eigenvalues":eig,"acoustic_sum_rule_applied":false,
        "interpretation":"Gamma-cell curvature diagnostic only; eigenvalues are not phonon frequencies; no force-cell or Brillouin-zone convergence asserted"})
}
fn run(path: &Path, report: &mut Value) -> Result<(), String> {
    let name = std::env::var("GXTBTB_PHASE").unwrap_or_else(|_| "liBcc".into());
    assert!(["liBcc", "graphite", "lic12", "lic6"].contains(&name.as_str()));
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture = root
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    let input = read_poscar(
        fs::File::open(&fixture).map_err(|e| e.to_string())?,
        CoordinateUnit::Angstrom,
    )
    .map_err(|e| e.to_string())?;
    report["phase"] = json!(name);
    report["fixture_sha256"] = json!(checksum(&fixture));
    report["input"] = geometry(&input);
    let (first, _) = evaluate(&input, None)?;
    report["initial"] = observation(&first);
    save(path, report);
    let settings = OptimizationSettings {
        max_cycles: 100,
        optimize_cell: true,
        force_rms_tolerance: 5e-6,
        force_max_tolerance: 1e-5,
        cell_rms_tolerance: 5e-6,
        cell_max_tolerance: 1e-5,
        accuracy: options(),
        ..OptimizationSettings::default()
    };
    let mut calc = method().prepare(input).map_err(|e| e.to_string())?;
    let opt = calc
        .optimize(&settings)
        .map_err(|e| format!("relaxation failed: {e}"))?;
    report["relaxation"] = json!({"converged":opt.converged,"cycles":opt.cycles,"evaluations":opt.evaluations,
        "force_max":opt.metrics.force_max,"force_rms":opt.metrics.force_rms,
        "scaled_cell_gradient_max":opt.metrics.cell_gradient_max,"scaled_cell_gradient_rms":opt.metrics.cell_gradient_rms,
        "result":observation(&opt.final_result),"geometry":geometry(&opt.structure),
        "trace":opt.trace.iter().map(|x|json!({"step":x.step,"evaluations":x.evaluations,"energy":x.value,"gradient_norm":x.gradient_norm,"alpha":x.alpha,"max_displacement":x.max_displacement})).collect::<Vec<_>>()});
    save(path, report);
    let strict_geometry_ok = opt.converged
        && opt.metrics.force_rms <= settings.force_rms_tolerance
        && opt.metrics.force_max <= settings.force_max_tolerance
        && opt.metrics.cell_gradient_rms <= settings.cell_rms_tolerance
        && opt.metrics.cell_gradient_max <= settings.cell_max_tolerance;
    report["relaxation"]["strict_metrics_pass"] = json!(strict_geometry_ok);
    save(path, report);
    if !strict_geometry_ok {
        return Err(
            "geometry thresholds not reached; finite-displacement admission stopped".into(),
        );
    }
    let (cold, _) = evaluate(&opt.structure, None)?;
    let ediff = (cold.energy.total - opt.final_result.energy.total).abs();
    let gdiff = cold
        .gradient
        .iter()
        .zip(opt.final_result.gradient.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let sdiff = cold
        .deformation_derivative
        .as_ref()
        .unwrap()
        .iter()
        .zip(
            opt.final_result
                .deformation_derivative
                .as_ref()
                .unwrap()
                .iter(),
        )
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    report["cold_restart_control"] = json!({"result":observation(&cold),"energy_delta":ediff,"gradient_max_delta":gdiff,"deformation_derivative_max_delta_hartree":sdiff});
    save(path, report);
    if ediff > 1e-7 || gdiff > 1e-5 || sdiff > 1e-5 {
        return Err(
            "cold post-relaxation SCF selected a different state; displacement admission stopped"
                .into(),
        );
    }
    if std::env::var("GXTBTB_RELAX_ONLY").ok().as_deref() == Some("1") {
        report["relax_only"] = json!(true);
        return Ok(());
    }
    let repeat = std::env::var("GXTBTB_REPEAT_X")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    let structure = repeated_x(&opt.structure, repeat);
    let (center, state) = evaluate(&structure, None)?;
    report["force_cell"] = json!({"repeat":[repeat,1,1],"geometry":geometry(&structure),"center":observation(&center),
        "energy_per_input_cell_minus_input_hartree":center.energy.total/(repeat as f64)-cold.energy.total,
        "sampling_caution":"Supercell Gamma changes electronic sampling; repeated-cell identity is measured, not presumed. Only atomic-force stationarity is gated here; cell-stress convergence at the changed sampling is not asserted."});
    save(path, report);
    if center.gradient.iter().any(|g| g.abs() > 1e-5) {
        return Err("repeated cell is not force relaxed under its cold SCF state".into());
    }
    report["stencils"] = json!([]);
    let n = 3 * structure.natoms;
    let mut previous: Option<DMatrix<f64>> = None;
    for step in [0.002, 0.001] {
        let mut h = DMatrix::zeros(n, n);
        let mut samples = Vec::new();
        let mut force_energy_error = 0.0_f64;
        for col in 0..n {
            let mut pair = Vec::new();
            for sign in [-1.0, 1.0] {
                let mut moved = structure.clone();
                moved.positions[col / 3][col % 3] += sign * step;
                let (r, _) = evaluate(&moved, Some(&state))
                    .map_err(|e| format!("stencil h={step} column={col} sign={sign}: {e}"))?;
                pair.push(r);
            }
            for row in 0..n {
                h[(row, col)] = (pair[1].gradient[[row / 3, row % 3]]
                    - pair[0].gradient[[row / 3, row % 3]])
                    / (2.0 * step);
            }
            let fd = (pair[1].energy.total - pair[0].energy.total) / (2.0 * step);
            force_energy_error =
                force_energy_error.max((fd - center.gradient[[col / 3, col % 3]]).abs());
            let energy_curvature = (pair[1].energy.total - 2.0 * center.energy.total
                + pair[0].energy.total)
                / (step * step);
            samples.push(json!({"column":col,"minus":observation(&pair[0]),"plus":observation(&pair[1]),"energy_fd_gradient":fd,
                "energy_fd_curvature_hartree_per_bohr2":energy_curvature,
                "force_fd_curvature_hartree_per_bohr2":h[(col,col)],
                "energy_force_curvature_delta":energy_curvature-h[(col,col)]}));
        }
        let mut summary = summarize_hessian(&h, structure.natoms);
        summary["step_bohr"] = json!(step);
        summary["force_energy_gradient_error_max"] = json!(force_energy_error);
        summary["samples"] = json!(samples);
        if let Some(prior) = previous {
            summary["previous_stencil_hessian_max_delta"] =
                json!((&h - prior).iter().map(|x| x.abs()).fold(0.0_f64, f64::max));
        }
        previous = Some(h);
        report["stencils"].as_array_mut().unwrap().push(summary);
        save(path, report);
    }
    Ok(())
}
#[test]
#[ignore = "opt-in scientific run: set GXTBTB_PHASE and GXTBTB_OUTPUT; inspect its scientific outcome"]
fn controlled_native_fixture() {
    let path =
        PathBuf::from(std::env::var("GXTBTB_OUTPUT").expect("explicit output path required"));
    let start = Instant::now();
    let binary = std::env::current_exe().unwrap();
    let compiled_source_sha = format!(
        "{:x}",
        Sha256::digest(include_bytes!("gxtb_thermal_controlled.rs"))
    );
    let mut report = json!({"schema":1,"model":"g-xTB","dispersion_cutoff_policy":policy_json(),"backend":"native CPU f64","sampling":"input-cell/supercell Gamma only; Li input is a two-atom conventional bcc cell",
        "energy_threshold_hartree":1e-11,"density_threshold":1e-9,"max_scf_iterations":250,"integral_cutoff":options().integral_cutoff,"explicit_initial_magnetic_moments":options().initial_magnetic_moments,"electronic_temperature":"method default 0 K",
        "state_policy":"optimizer uses accepted-state continuation; cold post-relaxation branch check; each displacement is fresh geometry with cloned center state, never chained displaced states",
        "binary_path":binary,"binary_sha256":checksum(&binary),"runner_source_sha256":compiled_source_sha,"physical_thermal_admitted":false});
    save(&path, &report);
    match run(&path, &mut report) {
        Ok(()) => {
            report["scientific_outcome"] = json!(
                "requested controls completed; inspect convergence and curvature before admission"
            )
        }
        Err(e) => report["scientific_outcome"] = json!({"blocked":e}),
    }
    report["elapsed_seconds"] = json!(start.elapsed().as_secs_f64());
    save(&path, &report);
    println!("{}",serde_json::to_string(&json!({"report":path,"outcome":report["scientific_outcome"],"elapsed_seconds":report["elapsed_seconds"]})).unwrap());
}
#[test]
fn hessian_diagnostics_do_not_hide_negative_curvature() {
    let h = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![-2.0, 0.0, 3.0]));
    let r = summarize_hessian(&h, 1);
    assert_eq!(
        r["symmetrized_unmassweighted_eigenvalues"],
        json!([-2.0, 0.0, 3.0])
    );
    assert_eq!(r["acoustic_sum_rule_applied"], false);
}
#[test]
#[ignore = "opt-in derivative localization at a saved experimental geometry"]
fn stalled_geometry_derivative_control() {
    let input_path = PathBuf::from(std::env::var("GXTBTB_SAVED_REPORT").unwrap());
    let output_path = PathBuf::from(std::env::var("GXTBTB_OUTPUT").unwrap());
    let saved: Value = serde_json::from_slice(&fs::read(&input_path).unwrap()).unwrap();
    let phase = saved["phase"].as_str().unwrap();
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{phase}.poscar"));
    let mut structure =
        read_poscar(fs::File::open(fixture).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let geom = &saved["relaxation"]["geometry"];
    for atom in 0..structure.natoms {
        for axis in 0..3 {
            structure.positions[atom][axis] = geom["positions_bohr"][atom][axis].as_f64().unwrap();
        }
    }
    let mut vectors = nalgebra::Matrix3::zeros();
    for col in 0..3 {
        for row in 0..3 {
            vectors[(row, col)] = geom["lattice_vectors_columns_bohr"][col][row]
                .as_f64()
                .unwrap();
        }
    }
    structure.lattice = Some(Lattice::new(vectors));
    let binary = std::env::current_exe().unwrap();
    let mut report = json!({"phase":phase,"source_report":input_path,"source_report_sha256":checksum(&input_path),
        "source_energy_comparison":"Historical saved-result comparison only; changed source or cutoff policy can change the scalar, so this delta alone is not a same-producer SCF-branch test",
        "binary_path":binary,"binary_sha256":checksum(&binary),
        "runner_source_sha256":format!("{:x}",Sha256::digest(include_bytes!("gxtb_thermal_controlled.rs"))),
        "geometry":geometry(&structure),"physical_thermal_admitted":false,"dispersion_cutoff_policy":policy_json(),
        "state_policy":"cold center; each displaced/strained geometry receives the identical cloned center electronic state",
        "energy_threshold_hartree":1e-11,"density_threshold":1e-9,"max_scf_iterations":250,"integral_cutoff":options().integral_cutoff,"explicit_initial_magnetic_moments":options().initial_magnetic_moments});
    save(&output_path, &report);
    let outcome = (|| -> Result<(), String> {
        let (center, state) = evaluate(&structure, None)?;
        report["cold_center"] = observation(&center);
        let fixed_ledger = std::env::var("GXTBTB_FIXED_LEDGER").ok().as_deref() == Some("1");
        if fixed_ledger {
            report["frozen_center"] = frozen_one_electron(&structure, &state)?;
        }
        report["cold_minus_optimizer_energy_hartree"] = json!(
            center.energy.total
                - saved["relaxation"]["result"]["energy_hartree"]
                    .as_f64()
                    .unwrap()
        );
        if std::env::var("GXTBTB_POLICY_CENTER_ONLY").ok().as_deref() == Some("1") {
            report["operation"] =
                json!("center-only cutoff-convergence comparison, no geometry optimization");
            return Ok(());
        }
        report["force_controls"] = json!([]);
        report["strain_controls"] = json!([]);
        save(&output_path, &report);
        let mut columns: Vec<usize> = (0..3 * structure.natoms).collect();
        columns.sort_by(|a, b| {
            center.gradient[[b / 3, b % 3]]
                .abs()
                .total_cmp(&center.gradient[[a / 3, a % 3]].abs())
        });
        let ladder = std::env::var("GXTBTB_STRAIN_LADDER_ONLY").ok().as_deref() == Some("1");
        for col in columns.into_iter().take(if ladder { 0 } else { 3 }) {
            for h in [0.001, 0.0005] {
                let mut energies = Vec::new();
                for sign in [-1.0, 1.0] {
                    let mut shifted = structure.clone();
                    shifted.positions[col / 3][col % 3] += sign * h;
                    let (r, _) = evaluate(&shifted, Some(&state))
                        .map_err(|e| format!("force col={col} h={h} sign={sign}: {e}"))?;
                    energies.push(r.energy.total);
                }
                let fd = (energies[1] - energies[0]) / (2.0 * h);
                let analytic = center.gradient[[col / 3, col % 3]];
                report["force_controls"].as_array_mut().unwrap().push(json!({"column":col,"h_bohr":h,"fd":fd,"analytic":analytic,"error":(fd-analytic).abs()}));
                save(&output_path, &report);
            }
        }
        let mut directions = vec![nalgebra::Matrix3::identity()];
        for row in 0..3 {
            for col in row..3 {
                let mut d = nalgebra::Matrix3::zeros();
                if row == col {
                    d[(row, col)] = 1.0;
                } else {
                    d[(row, col)] = 0.5;
                    d[(col, row)] = 0.5;
                }
                directions.push(d);
            }
        }
        let sigma = center.deformation_derivative.as_ref().unwrap();
        if ladder {
            directions.truncate(1);
        }
        let steps = if ladder {
            vec![2.5e-5, 1.25e-5, 6.25e-6, 3.125e-6, 1.5625e-6, 7.8125e-7]
        } else {
            vec![1.25e-5, 6.25e-6]
        };
        for (direction, d) in directions.iter().enumerate() {
            let analytic: f64 = (0..3)
                .flat_map(|i| (0..3).map(move |j| sigma[[i, j]] * d[(i, j)]))
                .sum();
            for &h in &steps {
                let mut energies = Vec::new();
                let mut points = Vec::new();
                for sign in [-1.0, 1.0] {
                    let f = nalgebra::Matrix3::identity() + d * (sign * h);
                    let mut shifted = structure.clone();
                    for position in &mut shifted.positions {
                        position.coords = f * position.coords;
                    }
                    shifted.lattice = Some(Lattice::new(f * vectors));
                    let (r, displaced_state) = evaluate(&shifted, Some(&state)).map_err(|e| {
                        format!("strain direction={direction} h={h} sign={sign}: {e}")
                    })?;
                    let qdelta = state.qsh[0]
                        .iter()
                        .zip(displaced_state.qsh[0].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    let frozen = if fixed_ledger {
                        frozen_one_electron(&shifted, &state)?
                    } else {
                        Value::Null
                    };
                    points.push(json!({"sign":sign,"qsh_max_delta":qdelta,"result":observation(&r),"energy_minus_linear":r.energy.total-center.energy.total-sign*h*analytic,"frozen_one_electron":frozen}));
                    energies.push(r.energy.total);
                }
                let fd = (energies[1] - energies[0]) / (2.0 * h);
                report["strain_controls"].as_array_mut().unwrap().push(json!({"direction":direction,"h":h,"fd":fd,"analytic":analytic,"error":(fd-analytic).abs(),"points":points}));
                save(&output_path, &report);
            }
        }
        Ok(())
    })();
    report["outcome"] = match outcome {
        Ok(()) => json!("completed; inspect raw errors"),
        Err(e) => json!({"blocked":e}),
    };
    save(&output_path, &report);
    println!(
        "{}",
        json!({"output":output_path,"outcome":report["outcome"]})
    );
}
#[test]
fn repetition_rebuilds_reciprocal_and_volume() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/liBcc.poscar");
    let s = read_poscar(fs::File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let r = repeated_x(&s, 2);
    let a = s.lattice.as_ref().unwrap();
    let b = r.lattice.as_ref().unwrap();
    assert_eq!(r.natoms, 2 * s.natoms);
    assert!((b.volume - 2.0 * a.volume).abs() < 1e-10);
    assert!((b.reciprocal.column(0) - a.reciprocal.column(0) * 0.5).norm() < 1e-12);
    assert!((b.reciprocal.column(1) - a.reciprocal.column(1)).norm() < 1e-12);
}
