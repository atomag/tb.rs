//! Opt-in four-phase CPU repair workflow. Every failed state remains evidence.
//! Ordinary SCF certificates retain their stationarity-only meaning.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Structure};
use ndarray::Array2;
use serde_json::{json, Value};
use std::{cell::Cell, collections::BTreeMap, fs::File, path::PathBuf};
use tb::electronic::ElectronicState;
use tb::scf::types::ScfGxtbPeriodicPulay;
use tb::xtb::gxtb::{
    CpuDensityRequest, CpuRootSeed, GxtbCalculation, GxtbCpuRootSearch, GxtbPeriodicSampling,
};
use tb::xtb::{Gxtb, ScfOptions};

#[path = "support/gxtb_periodic_exchange_audit.rs"]
mod exchange_audit;
#[path = "support/gxtb_lowdin_population.rs"]
mod lowdin;
#[path = "support/gxtb_orbital_escape.rs"]
mod orbital_escape;
#[path = "support/gxtb_orbital_line_search.rs"]
mod orbital_line_search;
#[path = "support/gxtb_voltage_stability.rs"]
mod orbital_stability;

fn structure(name: &str) -> Structure {
    assert!(matches!(name, "graphite" | "liBcc" | "lic6" | "lic12"));
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn controls() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    }
}
fn method() -> Gxtb {
    Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap()
}
fn sample(
    calc: &GxtbCalculation,
    p: &[Array2<f64>],
    count: &Cell<usize>,
) -> Result<orbital_stability::EnergySample, String> {
    count.set(count.get() + 1);
    let x = calc
        .evaluate_cpu_density(p, &controls(), CpuDensityRequest::Energy)
        .map_err(|e| e.to_string())?;
    Ok(orbital_stability::EnergySample {
        total_energy: x.total_energy,
        combined_exchange_energy: x.energy_terms["combined_exchange"],
        shell_charge_absmax: x.state.qsh[0].iter().map(|q| q.abs()).fold(0.0, f64::max),
    })
}
fn probe(search: &GxtbCpuRootSearch, count: &Cell<usize>) -> Result<Value, String> {
    let calc = search.calculation();
    let state = calc
        .state()
        .map_err(|e| e.to_string())?
        .ok_or("missing state")?;
    let e = search.result().ok_or("missing energy")?.total;
    Ok(orbital_stability::probe(
        state,
        calc.overlap().map_err(|e| e.to_string())?,
        e,
        |p| sample(calc, p, count),
    ))
}
fn seed(
    original: &ElectronicState,
    rotation: orbital_escape::Rotation,
    calc: &GxtbCalculation,
    count: &Cell<usize>,
) -> Result<orbital_escape::PreparedSeed, String> {
    let mut energy = None;
    let (state, diagnostics) = orbital_line_search::geodesic_restart(
        original,
        calc.overlap().map_err(|e| e.to_string())?,
        rotation,
        |p| {
            count.set(count.get() + 1);
            let x = calc
                .evaluate_cpu_density(p, &controls(), CpuDensityRequest::Energy)
                .map_err(|e| e.to_string())?;
            energy = Some((x.total_energy, x.energy_terms["combined_exchange"]));
            Ok(x.state)
        },
    )?;
    let (total_energy, combined_exchange_energy) = energy.ok_or("missing geodesic objective")?;
    Ok(orbital_escape::PreparedSeed {
        state,
        diagnostics,
        total_energy,
        combined_exchange_energy,
    })
}
fn snapshot(search: &GxtbCpuRootSearch, copies: usize) -> Value {
    let calc = search.calculation();
    let Some(state) = calc.state().unwrap() else {
        return json!({"qualified":false,"state_available":false});
    };
    let population = lowdin::report(calc.structure(), state, calc.overlap().unwrap());
    let mut charges = BTreeMap::new();
    for z in ["Li", "C"] {
        let atoms: Vec<_> = calc
            .structure()
            .elements
            .iter()
            .enumerate()
            .filter_map(|(i, e)| (e.symbol() == z).then_some(i))
            .collect();
        if !atoms.is_empty() {
            charges.insert(
                z,
                atoms.iter().map(|&i| state.qat[0][i]).sum::<f64>() / atoms.len() as f64,
            );
        }
    }
    json!({"qualified":search.certificate().is_some(),"total_energy_hartree":search.result().map(|e|e.total),
        "energy_hartree_per_input_cell":search.result().map(|e|e.total/copies as f64),
        "mean_mulliken_charge":charges,"lowdin":population,"nspin":state.nspin,"nel":state.nel,
        "native_occupations":state.focc.iter().map(|f|f.to_vec()).collect::<Vec<_>>(),
        "certificate":search.certificate().map(|c|format!("{c:?}")),"work":format!("{:?}",search.work())})
}

// All patterns preserve the declared total alpha-minus-beta electron number.
fn moments(input: &Structure, copies: usize, unpaired: usize) -> Vec<f64> {
    let nat = input.natoms;
    let mut pattern = vec![0.0; nat];
    if nat >= 2 {
        pattern[0] = 0.2;
        pattern[1] = -0.2;
    }
    let mut result = pattern.repeat(copies);
    let offset = unpaired as f64 / result.len() as f64;
    for m in &mut result {
        *m += offset;
    }
    result
}

// A controlled occupied/empty rotation that changes Li population. The native
// spectrum and total particle count stay fixed. This is an objective scan, with
// no charge constraint, parameter adjustment, SCF selection or voltage claim.
fn charge_path(
    search: &GxtbCpuRootSearch,
    copies: usize,
    count: &Cell<usize>,
) -> Result<Value, String> {
    let calc = search.calculation();
    let st = calc
        .state()
        .map_err(|e| e.to_string())?
        .ok_or("missing charge-path state")?;
    let li: Vec<usize> = calc
        .structure()
        .elements
        .iter()
        .enumerate()
        .filter_map(|(a, e)| (e.symbol() == "Li").then_some(a))
        .collect();
    let carbon = calc.structure().elements.iter().any(|e| e.symbol() == "C");
    if li.is_empty() || !carbon {
        return Ok(json!({"status":"no_Li_C_pair"}));
    }
    let s = calc.overlap().map_err(|e| e.to_string())?;
    let n = s.nrows();
    let mut best = None;
    for spin in 0..st.nspin {
        let c = &st.coeff[spin];
        let sc = s.dot(c);
        let weights: Vec<f64> = (0..n)
            .map(|j| {
                (0..n)
                    .filter(|&mu| li.contains(&st.ao_to_atom[mu]))
                    .map(|mu| c[[mu, j]] * sc[[mu, j]])
                    .sum()
            })
            .collect();
        let f = st.logical_occupation(spin).ok_or("missing occupations")?;
        for i in 0..n {
            for a in 0..n {
                if f[i] <= 1e-8 || f[a] > 1e-8 {
                    continue;
                }
                let score = (f[i] - f[a]) * (weights[i] - weights[a]);
                if best.as_ref().is_none_or(|&(old, _, _, _)| score > old) {
                    best = Some((score, spin, i, a));
                }
            }
        }
    }
    let (score, spin, i, a) = best.ok_or("no occupied/empty charge direction")?;
    let center = calc
        .evaluate_cpu_density(&st.density, &controls(), CpuDensityRequest::Energy)
        .map_err(|e| e.to_string())?;
    count.set(count.get() + 1);
    let q0 = li.iter().map(|&a| st.qat[0][a]).sum::<f64>() / li.len() as f64;
    let mut samples = Vec::new();
    for theta in [-0.2, -0.05, -0.01, 0.01, 0.05, 0.2] {
        let trial = seed(
            st,
            orbital_escape::Rotation {
                spin,
                occupied: i,
                virtual_orbital: a,
                angle_rad: theta,
                source_curvature: 0.0,
            },
            calc,
            count,
        )?;
        let x = calc
            .evaluate_cpu_density(&trial.state.density, &controls(), CpuDensityRequest::Energy)
            .map_err(|e| e.to_string())?;
        count.set(count.get() + 1);
        let q = li.iter().map(|&a| x.state.qat[0][a]).sum::<f64>() / li.len() as f64;
        let delta: BTreeMap<_, _> = x
            .energy_terms
            .iter()
            .map(|(&label, &e)| (label, (e - center.energy_terms[label]) / copies as f64))
            .collect();
        samples.push(json!({"angle_rad":theta,"Li_charge":q,"Li_charge_change":q-q0,
            "delta_energy_hartree_per_input_cell":(x.total_energy-center.total_energy)/copies as f64,
            "component_changes_hartree_per_input_cell":delta,"seed_invariants":trial.diagnostics}));
    }
    Ok(
        json!({"status":"evaluated","selection_score":score,"spin":spin,"occupied":i,"virtual":a,
        "initial_Li_charge":q0,"samples":samples,"production_density_changed":false}),
    )
}

// One optional atomic backtracking step. There is no claim of completed cell
// relaxation. Failed SCF sides do not reach the optimizer's acceptance branch.
fn geometry_step(search: &mut GxtbCpuRootSearch) -> Value {
    let derivatives = match search.qualified_gradient_with_polish(250) {
        Ok(x) => x,
        Err(e) => {
            return json!({"status":"derivative_root_failed","error":e.to_string(),"accepted":false})
        }
    };
    let max = derivatives
        .gradient
        .outer_iter()
        .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    if max < 1e-5 {
        return json!({"status":"atomic_force_small_cell_unrelaxed","accepted":false,"max_force_hartree_per_bohr":max});
    }
    let reference = search.reference().unwrap();
    let before = reference.energy().total;
    let mut attempts = Vec::new();
    for radius in [0.002, 0.001, 0.0005] {
        let mut trial = reference.structure().clone();
        for (i, position) in trial.positions.iter_mut().enumerate() {
            for k in 0..3 {
                position[k] -= radius * derivatives.gradient[[i, k]] / max;
            }
        }
        match reference.continue_at_with_polish(trial,0.5,250) {
            Ok(candidate)=>{
                let energy=candidate.result().unwrap().total;
                let accepted=energy<before-1e-11&&candidate.certificate().is_some();
                attempts.push(json!({"max_displacement_bohr":radius,"qualified":true,"total_energy_hartree":energy,
                    "delta_energy_hartree":energy-before,"accepted":accepted,"work":format!("{:?}",candidate.work())}));
                if accepted {*search=candidate;return json!({"status":"one_atomic_step_accepted","accepted":true,
                    "initial_max_force_hartree_per_bohr":max,"attempts":attempts,"cell_relaxed":false});}
            }
            Err(e)=>attempts.push(json!({"max_displacement_bohr":radius,"qualified":false,"accepted":false,"error":e.to_string()})),
        }
    }
    json!({"status":"no_qualified_descent","accepted":false,"attempts":attempts,"cell_relaxed":false})
}

#[test]
fn phase_moment_patterns_preserve_total_spin_and_cell_order() {
    for name in ["graphite", "liBcc", "lic6", "lic12"] {
        for copies in [1, 2, 4] {
            for spin in [0, 1, 2] {
                let input = structure(name);
                let m = moments(&input, copies, spin);
                assert_eq!(m.len(), input.natoms * copies);
                assert!((m.iter().sum::<f64>() - spin as f64).abs() < 1e-12);
                for cell in 1..copies {
                    assert_eq!(
                        &m[..input.natoms],
                        &m[cell * input.natoms..(cell + 1) * input.natoms]
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit bounded phase/root experiment; no admitted voltage"]
fn phase_repair() {
    let name = std::env::var("GXTB_REPAIR_PHASE").unwrap_or("graphite".into());
    let mesh: [usize; 3] = std::env::var("GXTB_REPAIR_MESH")
        .unwrap_or("1,1,1".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(mesh.iter().all(|&n| n > 0 && n <= 4));
    let copies: usize = mesh.iter().product();
    let nominal = usize::from(matches!(name.as_str(), "lic6" | "lic12") && copies % 2 == 1);
    let spin = std::env::var("GXTB_REPAIR_SPIN")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(nominal);
    let input = structure(&name);
    let grid = GxtbPeriodicSampling::new(&input, mesh, spin, 128).unwrap();
    let mut search = grid.prepare(method(), controls()).unwrap();
    let primary = search.qualify_with_polish(250).err().map(|e| e.to_string());
    let raw_primary = snapshot(&search, copies);
    // Preserve the old phase policy as a separately qualified baseline. Its
    // finite warm stage remains a hypothesis; only the cooled root is usable.
    let baseline_recovery =
        if search.certificate().is_none() && matches!(name.as_str(), "lic6" | "lic12") {
            Some(format!(
                "{:?}",
                search.try_thermal_candidate(0.001, 128, 250)
            ))
        } else {
            None
        };
    let baseline = snapshot(&search, copies);
    println!(
        "PHASE_REPAIR_STAGE {}",
        json!({"phase":name,"mesh":mesh,"stage":"baseline","state":baseline})
    );
    let mut attempts = Vec::new();
    // A primary success no longer suppresses explicitly requested exploration.
    for (label, seed, pp) in [
        ("zero_charge", CpuRootSeed::ZeroCharge, None),
        (
            "configured_periodic_pulay",
            CpuRootSeed::Configured,
            Some(ScfGxtbPeriodicPulay::default()),
        ),
        (
            "balanced_local_moments",
            CpuRootSeed::MagneticMoments(moments(&input, copies, spin)),
            None,
        ),
    ] {
        let before = search.result().map(|e| e.total);
        let trial = search.try_candidate(seed, pp, 250);
        attempts.push(json!({"seed":label,"report":format!("{trial:?}"),"before_energy":before,
            "after_energy":search.result().map(|e|e.total),"qualified":search.certificate().is_some()}));
    }
    let thermal = search.try_thermal_candidate(0.001, 128, 250);
    attempts.push(
        json!({"seed":"thermal_then_actual_zero_temperature","report":format!("{thermal:?}")}),
    );
    let evaluations = Cell::new(0);
    let mut result = json!({"contract":"cpu-phase-repair-v1","phase":name,"mesh":mesh,"copies":copies,
        "total_spin_excess":spin,"temperature_hartree":0.0,"baseline":baseline,"raw_primary":raw_primary,"baseline_recovery":baseline_recovery,"primary_error":primary,
        "attempts":attempts,"structure_relaxed":false,"periodic_model_validated":false,
        "voltage_accepted":false});
    if search.certificate().is_some() {
        let initial = probe(&search, &evaluations).unwrap();
        let escape = orbital_line_search::try_iterated_line_escape(
            &mut search,
            &initial,
            |st, rot, calc| seed(st, rot, calc, &evaluations),
            |s| probe(s, &evaluations),
        );
        result["orbital_search"] = escape;
        result["root_selected"] = snapshot(&search, copies);
        result["exchange_image_audit"] =
            match exchange_audit::report(search.calculation(), &controls(), copies) {
                Ok(report) => report,
                Err(error) => json!({"status":"failed","error":error}),
            };
        let calc = search.calculation();
        let s_error = grid
            .translation_error(calc.overlap().unwrap().view())
            .unwrap();
        let p_error = calc
            .state()
            .unwrap()
            .unwrap()
            .density
            .iter()
            .map(|p| grid.translation_error(p.view()).unwrap())
            .fold(0.0_f64, f64::max);
        result["selected_translation"] = json!({"overlap_error":s_error,"density_error":p_error,
            "passes":s_error<=1e-8&&p_error<=1e-8,"tolerance":1e-8});
        println!(
            "PHASE_REPAIR_STAGE {}",
            json!({"phase":name,"mesh":mesh,"stage":"selected_root","state":result["root_selected"],"translation":result["selected_translation"]})
        );
        result["charge_path"] = match charge_path(&search, copies, &evaluations) {
            Ok(x) => x,
            Err(e) => json!({"status":"failed","error":e}),
        };
        if std::env::var("GXTB_REPAIR_RELAX").as_deref() == Ok("1") {
            let step = geometry_step(&mut search);
            result["geometry_step"] = step;
            // A geometry change invalidates all earlier orbital/population tests.
            result["after_geometry"] = snapshot(&search, copies);
            result["after_geometry_probe"] = match probe(&search, &evaluations) {
                Ok(x) => x,
                Err(e) => json!({"status":"failed","error":e}),
            };
        }
    } else {
        result["root_selected"] = snapshot(&search, copies);
    }
    result["complete_scalar_evaluations"] = json!(evaluations.get());
    result["work"] = json!(format!("{:?}", search.work()));
    result["work_scope"]=json!("final selected calculation; previous root and continuation work remains in snapshots and attempt records");
    println!("PHASE_REPAIR {result}");
}
