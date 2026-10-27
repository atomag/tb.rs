//! Opt-in CPU-f64 endmember admission. No phonons or voltage are produced.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use nalgebra::Matrix3;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tb::electronic::ElectronicState;
use tb::xtb::optimization::OptimizationSettings;
use tb::xtb::{GradientResult, Gxtb, ScfOptions};

fn sha(path: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}
fn envnum(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(default)
}
fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-9,
        max_iterations: 250,
        ..ScfOptions::default()
    }
}
fn policy() -> (tb::disp::d4::RealspaceCutoff, [f64; 2]) {
    (
        tb::disp::d4::RealspaceCutoff {
            cn: 30.0,
            disp2: envnum("ENDMEMBER_PAIR_RADIUS", 50.0),
            disp3: envnum("ENDMEMBER_ATM_RADIUS", 25.0),
        },
        [
            envnum("ENDMEMBER_PAIR_WIDTH", 5.0),
            envnum("ENDMEMBER_ATM_WIDTH", 5.0),
        ],
    )
}
fn method() -> Gxtb {
    let (c, w) = policy();
    Gxtb::default().with_dispersion_cutoff(c, w).unwrap()
}
fn save(path: &Path, report: &Value) {
    fs::write(path, serde_json::to_string_pretty(report).unwrap() + "\n").unwrap();
}
fn geom(s: &Structure) -> Value {
    json!({"natoms":s.natoms,"elements":s.elements.iter().map(|e|format!("{e:?}")).collect::<Vec<_>>(),
        "positions_bohr":s.positions.iter().map(|p|vec![p.x,p.y,p.z]).collect::<Vec<_>>(),
        "lattice_vectors_columns_bohr":(0..3).map(|j|(0..3).map(|i|s.lattice.as_ref().unwrap().vectors[(i,j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "volume_bohr3":s.lattice.as_ref().unwrap().volume,
        "total_charge":s.total_charge,"num_unpaired":s.num_unpaired})
}
fn state_json(s: &ElectronicState) -> Value {
    let mut h = Sha256::new();
    for d in &s.density {
        for x in d {
            h.update(x.to_le_bytes());
        }
    }
    json!({"kt_hartree":s.kt,"nocc":s.nocc,"nuhf":s.nuhf,"nspin":s.nspin,
        "electron_counts":s.nel,"occupations":s.focc.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),
        "orbital_energies_hartree":s.emo.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),
        "atomic_charges":s.qat.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),
        "density_sha256":format!("{:x}",h.finalize())})
}
fn obs(r: &GradientResult) -> Value {
    json!({"energy_hartree":r.energy.total,"pre_scf_hartree":r.energy.pre_scf,
        "electronic_hartree":r.energy.electronic,"converged":r.energy.convergence.converged,
        "scf_iterations":r.energy.convergence.iterations,"trah_steps":r.energy.convergence.trah_steps,
        "gradient":r.gradient.iter().copied().collect::<Vec<_>>(),
        "gradient_max":r.gradient.iter().fold(0f64,|a,b|a.max(b.abs())),
        "stress_hartree_per_bohr3":r.stress.as_ref().map(|a|a.iter().copied().collect::<Vec<_>>()),
        "deformation_derivative_hartree":r.deformation_derivative.as_ref().map(|a|a.iter().copied().collect::<Vec<_>>())})
}
fn eval(
    s: &Structure,
    state: Option<&ElectronicState>,
) -> Result<(GradientResult, ElectronicState), String> {
    let mut c = method().prepare(s.clone()).map_err(|e| e.to_string())?;
    if let Some(st) = state {
        c.replace_state(st.clone()).map_err(|e| e.to_string())?;
    }
    let r = c.gradient(&options()).map_err(|e| e.to_string())?;
    let st = c
        .state()
        .map_err(|e| e.to_string())?
        .ok_or("no state")?
        .clone();
    state_validity(s, &st).map_err(|e| format!("{e}; state={}", state_json(&st)))?;
    Ok((r, st))
}
fn state_validity(s: &Structure, st: &ElectronicState) -> Result<(), String> {
    let expected = s
        .elements
        .iter()
        .map(|e| match format!("{e:?}").as_str() {
            "Lithium" => 1.0,
            "Carbon" => 4.0,
            _ => f64::NAN,
        })
        .sum::<f64>()
        - s.total_charge;
    let nao = st.density.first().map(|m| m.nrows()).unwrap_or(0);
    let arrays_ok = nao > 0
        && st.density.len() == st.nspin
        && st.coeff.len() == st.nspin
        && st.emo.len() == st.nspin
        && st.qat.len() == st.nspin
        && st.focc.len() == 2
        && st
            .density
            .iter()
            .chain(&st.coeff)
            .all(|m| m.nrows() == nao && m.ncols() == nao && m.iter().all(|x| x.is_finite()))
        && st
            .emo
            .iter()
            .chain(&st.focc)
            .all(|v| v.len() == nao && v.iter().all(|x| x.is_finite()))
        && st
            .qat
            .iter()
            .all(|v| v.len() == s.natoms && v.iter().all(|x| x.is_finite()));
    if !arrays_ok
        || !expected.is_finite()
        || !st.nocc.is_finite()
        || (st.nocc - expected).abs() > 1e-6
        || st.nel.len() != 2
        || st.nel.iter().any(|x| !x.is_finite())
        || (st.nel.iter().sum::<f64>() - expected).abs() > 1e-6
        || (st.focc.iter().flat_map(|v| v.iter()).sum::<f64>() - expected).abs() > 1e-6
        || st.nspin != 1
        || st.kt != 0.0
        || st.nuhf != 0.0
    {
        return Err(format!(
            "state identity/count/finiteness invalid; expected {expected} electrons"
        ));
    }
    Ok(())
}
fn accepted(r: &GradientResult) -> Result<(), String> {
    if !r.energy.convergence.converged {
        return Err(format!(
            "SCF unconverged after {} cycles",
            r.energy.convergence.iterations
        ));
    }
    if !r.energy.total.is_finite()
        || r.gradient.iter().any(|x| !x.is_finite())
        || r.deformation_derivative
            .as_ref()
            .is_none_or(|a| a.iter().any(|x| !x.is_finite()))
    {
        return Err("nonfinite or missing response".into());
    }
    Ok(())
}
fn repeat(s: &Structure, axis: usize, n: usize) -> Structure {
    assert!(axis < 3 && n > 0);
    let mut r = s.clone();
    let v = s
        .lattice
        .as_ref()
        .unwrap()
        .vectors
        .column(axis)
        .into_owned();
    r.positions.clear();
    r.elements.clear();
    for k in 0..n {
        for a in 0..s.natoms {
            r.positions.push(s.positions[a] + v * k as f64);
            r.elements.push(s.elements[a]);
        }
    }
    r.natoms = s.natoms * n;
    r.charges = None;
    r.total_charge = s.total_charge * n as f64;
    r.num_unpaired = s.num_unpaired * n;
    let mut v = s.lattice.as_ref().unwrap().vectors;
    v.column_mut(axis).scale_mut(n as f64);
    r.lattice = Some(Lattice::new(v));
    r
}
fn maxdelta(a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) -> f64 {
    let a = a.collect::<Vec<_>>();
    let b = b.collect::<Vec<_>>();
    if a.len() != b.len() || a.iter().chain(&b).any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    a.into_iter()
        .zip(b)
        .fold(0f64, |v, (x, y)| v.max((x - y).abs()))
}
fn comparison(
    a: &GradientResult,
    b: &GradientResult,
    sa: &ElectronicState,
    sb: &ElectronicState,
) -> Value {
    json!({"identity_matches":sa.nspin==sb.nspin && sa.kt==sb.kt && sa.nuhf==sb.nuhf && (sa.nocc-sb.nocc).abs()<1e-6 && maxdelta(sa.nel.iter().copied(),sb.nel.iter().copied())<=1e-6 && sa.focc.iter().map(|v|v.len()).eq(sb.focc.iter().map(|v|v.len())) && sa.qat.iter().map(|v|v.len()).eq(sb.qat.iter().map(|v|v.len())),
        "energy_delta_hartree":(a.energy.total-b.energy.total).abs(),
        "gradient_max_delta":maxdelta(a.gradient.iter().copied(),b.gradient.iter().copied()),
        "strain_max_delta":maxdelta(a.deformation_derivative.as_ref().unwrap().iter().copied(),b.deformation_derivative.as_ref().unwrap().iter().copied()),
        "occupation_max_delta":maxdelta(sa.focc.iter().flat_map(|v|v.iter().copied()),sb.focc.iter().flat_map(|v|v.iter().copied())),
        "charge_max_delta":maxdelta(sa.qat.iter().flat_map(|v|v.iter().copied()),sb.qat.iter().flat_map(|v|v.iter().copied()))})
}
fn branch_gate(v: &Value) -> Result<(), String> {
    if v["identity_matches"] != true
        || v["charge_max_delta"].as_f64().unwrap_or(f64::INFINITY) > 1e-6
        || v["energy_delta_hartree"].as_f64().unwrap_or(f64::INFINITY) > 1e-7
        || v["gradient_max_delta"].as_f64().unwrap_or(f64::INFINITY) > 1e-5
        || v["strain_max_delta"].as_f64().unwrap_or(f64::INFINITY) > 1e-5
        || v["occupation_max_delta"].as_f64().unwrap_or(f64::INFINITY) > 1e-8
    {
        Err("fresh/restart branch discrepancy".into())
    } else {
        Ok(())
    }
}
fn stationarity(v: &GradientResult, s: &Structure) -> Result<Value, String> {
    accepted(v)?;
    let rms = (v.gradient.iter().map(|x| x * x).sum::<f64>() / (3 * s.natoms) as f64).sqrt();
    let max = (0..s.natoms)
        .map(|a| {
            (0..3)
                .map(|j| v.gradient[[a, j]].powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0f64, f64::max);
    let d = v.deformation_derivative.as_ref().unwrap();
    let cm = d
        .iter()
        .map(|x| x.abs() / s.natoms as f64)
        .fold(0f64, f64::max);
    let cr = (d.iter().map(|x| (x / s.natoms as f64).powi(2)).sum::<f64>() / 9.0).sqrt();
    Ok(
        json!({"force_rms":rms,"force_max":max,"current_frame_strain_per_atom_max":cm,"current_frame_strain_per_atom_rms":cr,
        "pass":rms<=5e-6 && max<=1e-5 && cm<=1e-5 && cr<=5e-6}),
    )
}
fn run(path: &Path, r: &mut Value) -> Result<(), String> {
    let phase = std::env::var("ENDMEMBER_PHASE").unwrap();
    assert!(["liBcc", "graphite", "lic6"].contains(&phase.as_str()));
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{phase}.poscar"));
    let base = read_poscar(fs::File::open(&p).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let n = std::env::var("ENDMEMBER_INPUT_REPEAT")
        .unwrap_or_else(|_| {
            if phase == "lic6" {
                "2".into()
            } else {
                "1".into()
            }
        })
        .parse::<usize>()
        .map_err(|_| "repeat must be an integer")?;
    let axis = std::env::var("ENDMEMBER_REPEAT_AXIS")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()
        .map_err(|_| "axis must be an integer")?;
    if n == 0 || axis > 2 || (phase == "lic6" && n % 2 != 0) {
        return Err("positive repetition, axis 0..2, and even LiC6 formula count required".into());
    }
    let mut s = repeat(&base, axis, n);
    if let Ok(saved) = std::env::var("ENDMEMBER_SAVED_REPORT") {
        let p = Path::new(&saved);
        let old: Value = serde_json::from_slice(&fs::read(p).unwrap()).unwrap();
        if old["phase"] != phase || old["input_repeat"] != json!({"axis":axis,"n":n}) {
            return Err("saved phase/repeat identity mismatch".into());
        }
        let g = &old["final_geometry"];
        assert_eq!(g["natoms"].as_u64().unwrap() as usize, s.natoms);
        if g["elements"] != geom(&s)["elements"]
            || g["total_charge"].as_f64() != Some(s.total_charge)
            || g["num_unpaired"].as_u64() != Some(s.num_unpaired as u64)
        {
            return Err("saved geometry composition mismatch".into());
        }
        let mut v = Matrix3::zeros();
        for a in 0..s.natoms {
            for j in 0..3 {
                s.positions[a][j] = g["positions_bohr"][a][j].as_f64().unwrap();
            }
        }
        for j in 0..3 {
            for i in 0..3 {
                v[(i, j)] = g["lattice_vectors_columns_bohr"][j][i].as_f64().unwrap();
            }
        }
        s.lattice = Some(Lattice::new(v));
        r["saved_geometry_source"] = json!({"path":p,"sha256":sha(p)});
    }
    r["phase"] = json!(phase);
    r["fixture_sha256"] = json!(sha(&p));
    r["input_repeat"] = json!({"axis":axis,"n":n});
    r["input_geometry"] = geom(&s);
    r["final_geometry"] = geom(&s);
    save(path, r);
    let (first, initial_state) = eval(&s, None)?;
    r["initial"] = obs(&first);
    r["initial_state"] = state_json(&initial_state);
    save(path, r);
    accepted(&first)?;
    let (restart, restart_state) = eval(&s, Some(&initial_state))?;
    r["initial_restart"] = obs(&restart);
    r["initial_restart_state"] = state_json(&restart_state);
    save(path, r);
    accepted(&restart)?;
    r["initial_restart"] = obs(&restart);
    r["initial_restart_comparison"] = comparison(&first, &restart, &initial_state, &restart_state);
    save(path, r);
    branch_gate(&r["initial_restart_comparison"])?;
    let stage = std::env::var("ENDMEMBER_STAGE").unwrap_or_else(|_| "relax".into());
    if stage == "center" {
        return Ok(());
    }
    if stage == "relax" {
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
        let mut c = method().prepare(s).map_err(|e| e.to_string())?;
        c.replace_state(initial_state).map_err(|e| e.to_string())?;
        let o = c
            .optimize(&settings)
            .map_err(|e| format!("relaxation: {e}"))?;
        // optimize resets session state; its public result exposes only observables.
        s = o.structure;
        r["relaxation"] = json!({"converged":o.converged,"cycles":o.cycles,"evaluations":o.evaluations,
            "force_max":o.metrics.force_max,"force_rms":o.metrics.force_rms,
            "cell_max":o.metrics.cell_gradient_max,"cell_rms":o.metrics.cell_gradient_rms,
            "result":obs(&o.final_result),
            "trace":o.trace.iter().map(|v|json!({"step":v.step,"evaluations":v.evaluations,"energy":v.value,"gradient_norm":v.gradient_norm,"alpha":v.alpha})).collect::<Vec<_>>()});
        r["final_geometry"] = geom(&s);
        save(path, r);
        accepted(&o.final_result)?;
        if !o.converged
            || o.metrics.force_max > 1e-5
            || o.metrics.force_rms > 5e-6
            || o.metrics.cell_gradient_max > 1e-5
            || o.metrics.cell_gradient_rms > 5e-6
        {
            return Err("own-model geometry thresholds not reached; no phonons".into());
        }
        let (cold, cold_state) = eval(&s, None)?;
        r["final_cold"] = obs(&cold);
        r["final_state"] = state_json(&cold_state);
        save(path, r);
        accepted(&cold)?;
        let (warm, warm_state) = eval(&s, Some(&cold_state))?;
        r["final_restart"] = obs(&warm);
        r["final_restart_state"] = state_json(&warm_state);
        save(path, r);
        accepted(&warm)?;
        r["final_cold_stationarity"] = stationarity(&cold, &s)?;
        r["final_restart_stationarity"] = stationarity(&warm, &s)?;
        r["final_restart"] = obs(&warm);
        r["final_restart_comparison"] = comparison(&cold, &warm, &cold_state, &warm_state);
        let ed = (cold.energy.total - o.final_result.energy.total).abs();
        let gd = maxdelta(
            cold.gradient.iter().copied(),
            o.final_result.gradient.iter().copied(),
        );
        let sd = maxdelta(
            cold.deformation_derivative
                .as_ref()
                .unwrap()
                .iter()
                .copied(),
            o.final_result
                .deformation_derivative
                .as_ref()
                .unwrap()
                .iter()
                .copied(),
        );
        r["cold_vs_optimizer"] = json!({"energy_delta_hartree":ed,"gradient_max_delta":gd,"strain_max_delta":sd,"occupation_identity_tested":false,"limitation":"public optimizer result has no electronic state; fresh cold/restart states are separately checked"});
        save(path, r);
        branch_gate(&r["final_restart_comparison"])?;
        if r["final_cold_stationarity"]["pass"] != true
            || r["final_restart_stationarity"]["pass"] != true
        {
            return Err("fresh final geometry stationarity failed".into());
        }
        if ed > 1e-7 || gd > 1e-5 || sd > 1e-5 {
            return Err("cold versus optimized branch discrepancy".into());
        }
        return Ok(());
    }
    if stage == "sampling" {
        r["sampling"] = json!([]);
        for axis in 0..3 {
            let bigger = repeat(&s, axis, 2);
            let (v, st) = eval(&bigger, None)?;
            r["sampling"].as_array_mut().unwrap().push(
                json!({"axis":axis,"geometry":geom(&bigger),
                "observation":obs(&v),"state":state_json(&st),
                "energy_per_input_delta":v.energy.total/2.0-first.energy.total}),
            );
            save(path, r);
            accepted(&v)?;
        }
        return Ok(());
    }
    if stage != "derivatives" {
        return Err(format!("unknown stage {stage}"));
    }
    r["derivative_center_stationarity"] = stationarity(&first, &s)?;
    save(path, r);
    if r["derivative_center_stationarity"]["pass"] != true {
        return Err("derivative center is not own-model stationary".into());
    }
    r["derivatives"] = json!([]);
    r["derivative_points"] = json!([]);
    for col in 0..3 * s.natoms {
        for h in [0.001, 0.0005] {
            let mut points = Vec::new();
            for sign in [-1.0, 1.0] {
                let mut t = s.clone();
                t.positions[col / 3][col % 3] += sign * h;
                let (v, st) = eval(&t, Some(&initial_state))
                    .map_err(|e| format!("atomic col={col} h={h} sign={sign}: {e}"))?;
                r["derivative_points"].as_array_mut().unwrap().push(json!({"kind":"atomic","column":col,"h":h,"sign":sign,"observation":obs(&v),"state":state_json(&st)}));
                save(path, r);
                accepted(&v).map_err(|e| format!("atomic col={col} h={h} sign={sign}: {e}"))?;
                points.push(v);
            }
            let fd = (points[1].energy.total - points[0].energy.total) / (2.0 * h);
            let error = (fd - first.gradient[[col / 3, col % 3]]).abs();
            r["derivatives"]
                .as_array_mut()
                .unwrap()
                .push(json!({"kind":"atomic","column":col,"h":h,"fd":fd,"error":error}));
            save(path, r);
            if error > 1e-6 {
                return Err("atomic derivative gate failed".into());
            }
        }
    }
    for i in 0..3 {
        for j in i..3 {
            let mut d = Matrix3::zeros();
            if i == j {
                d[(i, j)] = 1.0;
            } else {
                d[(i, j)] = 0.5;
                d[(j, i)] = 0.5;
            }
            let sig = first.deformation_derivative.as_ref().unwrap();
            let a = (0..3)
                .flat_map(|i| (0..3).map(move |j| sig[[i, j]] * d[(i, j)]))
                .sum::<f64>();
            for h in [1.25e-5, 6.25e-6] {
                let mut points = Vec::new();
                for sign in [-1.0, 1.0] {
                    let f = Matrix3::identity() + d * (sign * h);
                    let mut t = s.clone();
                    for p in &mut t.positions {
                        p.coords = f * p.coords;
                    }
                    t.lattice = Some(Lattice::new(f * s.lattice.as_ref().unwrap().vectors));
                    let (v, st) = eval(&t, Some(&initial_state))
                        .map_err(|e| format!("strain i={i} j={j} h={h} sign={sign}: {e}"))?;
                    r["derivative_points"].as_array_mut().unwrap().push(json!({"kind":"strain","ij":[i,j],"h":h,"sign":sign,"observation":obs(&v),"state":state_json(&st)}));
                    save(path, r);
                    accepted(&v)
                        .map_err(|e| format!("strain i={i} j={j} h={h} sign={sign}: {e}"))?;
                    points.push(v);
                }
                let fd = (points[1].energy.total - points[0].energy.total) / (2.0 * h);
                let error = (fd - a).abs();
                r["derivatives"].as_array_mut().unwrap().push(
                    json!({"kind":"strain","ij":[i,j],"h":h,"analytic":a,"fd":fd,"error":error}),
                );
                save(path, r);
                if error > 2e-5 {
                    return Err("strain derivative gate failed".into());
                }
            }
        }
    }
    Ok(())
}
#[test]
#[ignore = "bounded opt-in endmember experiment; process success is not physical acceptance"]
fn qualify_endmember() {
    let path = PathBuf::from(std::env::var("ENDMEMBER_OUTPUT").unwrap());
    assert!(
        !path.exists(),
        "fresh output path required; never overwrite evidence or input"
    );
    let exe = std::env::current_exe().unwrap();
    let start = Instant::now();
    let (c, w) = policy();
    let mut r = json!({"schema":1,"backend":"native CPU f64","model":"g-xTB",
        "binary":exe,"binary_sha256":sha(&exe),"runner_sha256":format!("{:x}",Sha256::digest(include_bytes!("gxtb_endmember_qualification.rs"))),
        "scf":{"energy_hartree":1e-11,"density":1e-9,"max_cycles":250,"temperature":"method-default 0 K","integral_cutoff":1e-10},
        "cutoffs_bohr":{"cn":c.cn,"pair":c.disp2,"atm":c.disp3,"widths":w},
        "stage":std::env::var("ENDMEMBER_STAGE").unwrap_or_else(|_|"relax".into()),
        "sampling":"Gamma for declared input cell; no primitive/supercell equivalence assumed",
        "physical_thermal_admitted":false,"voltage_admitted":false,"sampling_convergence_admitted":false,"displaced_cold_branch_identity_tested":false});
    save(&path, &r);
    let result = run(&path, &mut r);
    r["outcome"] = match result {
        Ok(()) => json!("requested gate completed; inspect scope"),
        Err(e) => json!({"blocked":e}),
    };
    r["elapsed_seconds"] = json!(start.elapsed().as_secs_f64());
    save(&path, &r);
    println!(
        "{}",
        json!({"report":path,"outcome":r["outcome"],"seconds":r["elapsed_seconds"]})
    );
}
#[test]
fn even_lic6_repetition_keeps_composition_and_lattice() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic6.poscar");
    let s = read_poscar(fs::File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap();
    for axis in 0..3 {
        let r = repeat(&s, axis, 2);
        assert_eq!(r.natoms, 14);
        assert!(
            (r.lattice.as_ref().unwrap().volume / s.lattice.as_ref().unwrap().volume - 2.0).abs()
                < 1e-12
        );
        assert!(
            (r.lattice.as_ref().unwrap().reciprocal.column(axis)
                - s.lattice.as_ref().unwrap().reciprocal.column(axis) * 0.5)
                .norm()
                < 1e-12
        );
        assert_eq!(
            r.elements
                .iter()
                .filter(|e| format!("{e:?}") == "Lithium")
                .count(),
            2
        );
    }
}

#[test]
fn branch_comparisons_reject_bad_shape_and_nonfinite() {
    assert!(maxdelta([1.0].into_iter(), [1.0, 2.0].into_iter()).is_infinite());
    assert!(maxdelta([f64::NAN].into_iter(), [1.0].into_iter()).is_infinite());
    let good = json!({"identity_matches":true,"charge_max_delta":0.0,"energy_delta_hartree":0.0,"gradient_max_delta":0.0,"strain_max_delta":0.0,"occupation_max_delta":0.0});
    assert!(branch_gate(&good).is_ok());
    let mut bad = good.clone();
    bad["charge_max_delta"] = json!(1e-5);
    assert!(branch_gate(&bad).is_err());
    bad = good;
    bad["identity_matches"] = json!(false);
    assert!(branch_gate(&bad).is_err());
}
