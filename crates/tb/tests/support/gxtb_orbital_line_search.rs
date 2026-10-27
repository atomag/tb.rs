//! Bounded one-dimensional orbital geodesics beyond the small SCF basin.
//!
//! This is a separate experiment: the original twelve-seed escape stays intact.
//! Every trial is C(theta)=C_original G(theta), with unchanged native occupations.
//! A line minimum is only a restart hypothesis; ordinary qualified root selection
//! and a complete selected-state curvature probe remain separate admission gates.

use super::orbital_escape::{rotation_plan, PreparedSeed, Rotation, CANDIDATE_CYCLE_BUDGET};
use ndarray::Array2;
use serde_json::{json, Value};
use std::f64::consts::FRAC_PI_2;
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{CpuRootDecision, CpuRootSeed, GxtbCalculation, GxtbCpuRootSearch};

pub(super) const LINE_ANGLE_CAP: f64 = FRAC_PI_2;
const EXPANSION: [f64; 6] = [0.05, 0.1, 0.2, 0.4, 0.8, LINE_ANGLE_CAP];
const GOLDEN_ITERATIONS: usize = 16;
const MAXIMUM_LINES: usize = 4;
const MAXIMUM_LINE_EVALUATIONS: usize = EXPANSION.len() + 2 + GOLDEN_ITERATIONS;
const FRAME_TOLERANCE: f64 = 1e-8;

fn trace_ps(p: &Array2<f64>, s: &Array2<f64>) -> f64 {
    (0..s.nrows())
        .map(|i| (0..s.ncols()).map(|j| p[[i, j]] * s[[j, i]]).sum::<f64>())
        .sum()
}

fn validate_frame(state: &ElectronicState, s: &Array2<f64>) -> Result<Value, String> {
    let n = s.nrows();
    if n == 0
        || s.ncols() != n
        || !s.iter().all(|v| v.is_finite())
        || !matches!(state.nspin, 1 | 2)
        || state.kt != 0.0
        || state.coeff.len() != state.nspin
        || state.density.len() != state.nspin
        || state.emo.len() != state.nspin
        || state.focc.len() != 2
        || state.nel.len() != 2
        || !state.nocc.is_finite()
        || !state.nuhf.is_finite()
        || !state.nel.iter().all(|v| v.is_finite() && *v >= 0.0)
        || (state.nocc - state.nel.iter().sum::<f64>()).abs() > FRAME_TOLERANCE
    {
        return Err("invalid zero-temperature orbital frame or sector".into());
    }
    for raw in 0..2 {
        if state.focc[raw].len() != n
            || !state.focc[raw]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
            || (state.focc[raw].sum() - state.nel[raw]).abs() > FRAME_TOLERANCE
        {
            return Err(format!("invalid raw occupation channel {raw}"));
        }
    }
    let mut metric_error = 0.0_f64;
    let mut density_error = 0.0_f64;
    let mut particle_error = 0.0_f64;
    let mut electrons = Vec::new();
    for spin in 0..state.nspin {
        let c = &state.coeff[spin];
        let p = &state.density[spin];
        if c.dim() != (n, n)
            || p.dim() != (n, n)
            || state.emo[spin].len() != n
            || !c
                .iter()
                .chain(p.iter())
                .chain(state.emo[spin].iter())
                .all(|v| v.is_finite())
        {
            return Err(format!("invalid matrix channel {spin}"));
        }
        let occ = state
            .logical_occupation(spin)
            .ok_or("missing logical occupations")?;
        let metric = c.t().dot(s).dot(c);
        if !metric.iter().all(|v| v.is_finite()) {
            return Err("nonfinite metric contraction".into());
        }
        for ((i, j), value) in metric.indexed_iter() {
            metric_error = metric_error.max((value - if i == j { 1.0 } else { 0.0 }).abs());
        }
        for i in 0..n {
            for j in 0..n {
                let expected = (0..n).map(|a| occ[a] * c[[i, a]] * c[[j, a]]).sum::<f64>();
                if !expected.is_finite() {
                    return Err("nonfinite density reconstruction".into());
                }
                density_error = density_error.max((p[[i, j]] - expected).abs());
            }
        }
        let count = trace_ps(p, s);
        if !count.is_finite() {
            return Err("nonfinite particle contraction".into());
        }
        particle_error = particle_error.max((count - occ.sum()).abs());
        electrons.push(count);
    }
    if metric_error > FRAME_TOLERANCE
        || density_error > FRAME_TOLERANCE
        || particle_error > FRAME_TOLERANCE
    {
        return Err(format!("incoherent geodesic frame: metric={metric_error:e}, density={density_error:e}, particles={particle_error:e}"));
    }
    Ok(json!({
        "metric_orthonormality_error":metric_error,"density_reconstruction_error":density_error,
        "particle_count_error":particle_error,"electrons_by_density_channel":electrons
    }))
}

/// A separate large-angle factory. It never edits the original frame or changes
/// occupations. At pi/2 the two columns swap up to sign; the metric eigenvalues
/// of P and each spin particle count are unchanged even at that boundary.
pub(super) fn geodesic_restart(
    original: &ElectronicState,
    overlap: &Array2<f64>,
    rotation: Rotation,
    mut refresh: impl FnMut(&[Array2<f64>]) -> Result<ElectronicState, String>,
) -> Result<(ElectronicState, Value), String> {
    let original_check = validate_frame(original, overlap)?;
    let n = overlap.nrows();
    if rotation.spin >= original.nspin
        || rotation.occupied >= n
        || rotation.virtual_orbital >= n
        || rotation.occupied == rotation.virtual_orbital
        || !rotation.angle_rad.is_finite()
        || rotation.angle_rad == 0.0
        || rotation.angle_rad.abs() > LINE_ANGLE_CAP
    {
        return Err("geodesic rotation exceeds its declared plane or angle boundary".into());
    }
    let occ = original.logical_occupation(rotation.spin).unwrap();
    if occ[rotation.occupied] <= 1e-8 || occ[rotation.virtual_orbital] > 1e-8 {
        return Err("geodesic requires the original occupied-virtual pair".into());
    }
    let mut rotated = original.clone();
    let (sine, cosine) = rotation.angle_rad.sin_cos();
    for mu in 0..n {
        let x = original.coeff[rotation.spin][[mu, rotation.occupied]];
        let y = original.coeff[rotation.spin][[mu, rotation.virtual_orbital]];
        rotated.coeff[rotation.spin][[mu, rotation.occupied]] = cosine * x + sine * y;
        rotated.coeff[rotation.spin][[mu, rotation.virtual_orbital]] = cosine * y - sine * x;
    }
    rotated.update_density();
    let mut fresh = refresh(&rotated.density)?;
    if fresh.nspin != original.nspin
        || fresh.density != rotated.density
        || fresh.n0at != original.n0at
        || fresh.n0sh != original.n0sh
        || fresh.ao_to_atom != original.ao_to_atom
        || fresh.ao_to_shell != original.ao_to_shell
        || fresh.shell_to_atom != original.shell_to_atom
        || fresh.atomic_numbers != original.atomic_numbers
        || fresh.qat.len() != original.nspin
        || fresh.qsh.len() != original.nspin
        || fresh.dpat.len() != original.nspin
        || fresh.qpat.len() != original.nspin
        || fresh.qat.iter().any(|v| v.len() != original.n0at.len())
        || fresh.qsh.iter().any(|v| v.len() != original.n0sh.len())
        || fresh
            .dpat
            .iter()
            .any(|v| v.dim() != (3, original.n0at.len()))
        || fresh
            .qpat
            .iter()
            .any(|v| v.dim() != (6, original.n0at.len()))
        || !fresh
            .qat
            .iter()
            .chain(&fresh.qsh)
            .all(|v| v.iter().all(|x| x.is_finite()))
        || !fresh
            .dpat
            .iter()
            .chain(&fresh.qpat)
            .all(|v| v.iter().all(|x| x.is_finite()))
    {
        return Err("geodesic population refresh changed source density/reference data or returned invalid channels".into());
    }
    fresh.kt = original.kt;
    fresh.nocc = original.nocc;
    fresh.nuhf = original.nuhf;
    fresh.nel = original.nel.clone();
    fresh.coeff = rotated.coeff;
    fresh.focc = original.focc.clone();
    fresh.emo = original.emo.clone(); // guesses only; the seed is not canonical.
    fresh.xmat = vec![Array2::zeros((0, 0)); original.nspin];
    fresh.dqatdr.clear();
    fresh.dqatdL.clear();
    fresh.dqshdr.clear();
    fresh.dqshdL.clear();
    let trial_check = validate_frame(&fresh, overlap)?;
    let particle_drift = fresh
        .density
        .iter()
        .zip(&original.density)
        .map(|(trial, source)| (trace_ps(trial, overlap) - trace_ps(source, overlap)).abs())
        .fold(0.0_f64, f64::max);
    if particle_drift > FRAME_TOLERANCE {
        return Err(format!(
            "geodesic changed a spin particle count: {particle_drift:e}"
        ));
    }
    Ok((
        fresh,
        json!({
            "source_frame":original_check,"trial_frame":trial_check,
            "spin_particle_count_drift":particle_drift,"native_occupations_preserved":true,
            "reference_shell_data_preserved":true,"seed_origin":"immutable original C, f and P",
            "xmat_invalidated":true,"geometric_charge_derivatives_invalidated":true
        }),
    ))
}

pub(super) struct LineResult {
    pub best_seed: Option<PreparedSeed>,
    pub record: Value,
}

/// Scalar geodesic search, not a proof of a line minimum. Stops expansion at the
/// first upturn and records the actual (left, middle, right) energy bracket,
/// including theta=0 when the first step supplies the bracket minimum.
pub(super) fn minimize_line(
    original_energy: f64,
    energy_threshold: f64,
    direction: Rotation,
    sign: f64,
    mut evaluate: impl FnMut(Rotation) -> Result<PreparedSeed, String>,
) -> LineResult {
    if !original_energy.is_finite()
        || !energy_threshold.is_finite()
        || energy_threshold <= 0.0
        || (sign != -1.0 && sign != 1.0)
    {
        return LineResult {
            best_seed: None,
            record: json!({"status":"invalid_line_controls"}),
        };
    }
    let mut rows = vec![json!({
        "angle_rad":0.0,"total_energy_hartree":original_energy,"status":"qualified_original_center"
    })];
    let mut evaluations = 0usize;
    let mut best = None::<(Rotation, PreparedSeed)>;
    let mut sample = |magnitude: f64| -> Result<f64, String> {
        evaluations += 1;
        let rotation = Rotation {
            angle_rad: sign * magnitude,
            ..direction
        };
        let mut row = json!({
            "spin":rotation.spin,"occupied":rotation.occupied,"virtual":rotation.virtual_orbital,
            "angle_rad":rotation.angle_rad
        });
        let seed = match evaluate(rotation) {
            Ok(seed)
                if seed.total_energy.is_finite() && seed.combined_exchange_energy.is_finite() =>
            {
                seed
            }
            Ok(_) => {
                let error = "nonfinite full-energy line sample".to_string();
                row["status"] = json!("energy_evaluation_failed");
                row["error"] = json!(error);
                println!("ORBITAL_LINE_EVAL {row}");
                rows.push(row);
                return Err(error);
            }
            Err(error) => {
                row["status"] = json!("energy_evaluation_failed");
                row["error"] = json!(error);
                println!("ORBITAL_LINE_EVAL {row}");
                rows.push(row);
                return Err(error);
            }
        };
        let energy = seed.total_energy;
        let genuine_descent = original_energy - energy > energy_threshold;
        let new_best = genuine_descent
            && best
                .as_ref()
                .map_or(true, |(_, old)| energy < old.total_energy);
        row["status"] = json!("evaluated");
        row["total_energy_hartree"] = json!(energy);
        row["combined_exchange_energy_hartree"] = json!(seed.combined_exchange_energy);
        row["minus_original_energy_hartree"] = json!(energy - original_energy);
        row["genuine_descent"] = json!(genuine_descent);
        row["new_best_descent"] = json!(new_best);
        row["seed_invariants"] = seed.diagnostics.clone();
        println!("ORBITAL_LINE_EVAL {row}");
        rows.push(row);
        if new_best {
            best = Some((rotation, seed));
        }
        Ok(energy)
    };

    let mut older = (0.0, original_energy);
    let mut previous = older;
    let mut bracket = None;
    let mut bracket_record = Value::Null;
    let mut failure = None;
    let mut status = "no_resolved_descent";
    for angle in EXPANSION {
        let energy = match sample(angle) {
            Ok(energy) => energy,
            Err(error) => {
                failure = Some(error);
                status = "expansion_evaluation_failed";
                break;
            }
        };
        if energy < previous.1 {
            older = previous;
            previous = (angle, energy);
            if angle == LINE_ANGLE_CAP {
                status = "angular_boundary_reached";
            }
        } else {
            if previous.0 > 0.0 {
                bracket = Some((older.0, angle));
                bracket_record = json!({
                    "angle_magnitudes_rad":[older.0,previous.0,angle],
                    "energies_hartree":[older.1,previous.1,energy],
                    "middle_is_no_higher_than_endpoints":previous.1 <= older.1 && previous.1 <= energy
                });
                status = "bracket_found";
            } else {
                status = "initial_step_did_not_lower_energy";
            }
            break;
        }
    }
    let mut golden_iterations = 0usize;
    if let Some((mut left, mut right)) = bracket {
        let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
        let mut x1 = right - ratio * (right - left);
        let mut x2 = left + ratio * (right - left);
        let initial = sample(x1).and_then(|e1| sample(x2).map(|e2| (e1, e2)));
        match initial {
            Ok((mut e1, mut e2)) => {
                status = "bracket_refined_with_finite_budget";
                for _ in 0..GOLDEN_ITERATIONS {
                    golden_iterations += 1;
                    if e1 <= e2 {
                        right = x2;
                        x2 = x1;
                        e2 = e1;
                        x1 = right - ratio * (right - left);
                        match sample(x1) {
                            Ok(value) => e1 = value,
                            Err(error) => {
                                failure = Some(error);
                                status = "refinement_evaluation_failed";
                                break;
                            }
                        }
                    } else {
                        left = x1;
                        x1 = x2;
                        e1 = e2;
                        x2 = left + ratio * (right - left);
                        match sample(x2) {
                            Ok(value) => e2 = value,
                            Err(error) => {
                                failure = Some(error);
                                status = "refinement_evaluation_failed";
                                break;
                            }
                        }
                    }
                }
                bracket_record["final_angle_interval_magnitudes_rad"] = json!([left, right]);
            }
            Err(error) => {
                failure = Some(error);
                status = "refinement_evaluation_failed";
            }
        }
    }
    drop(sample);
    let best_angle = best.as_ref().map(|(rotation, _)| rotation.angle_rad);
    let best_energy = best.as_ref().map(|(_, seed)| seed.total_energy);
    let record = json!({
        "status":status,"spin":direction.spin,"occupied":direction.occupied,
        "virtual":direction.virtual_orbital,"direction_sign":sign,
        "source_curvature_hartree_per_rad2":direction.source_curvature,
        "original_total_energy_hartree":original_energy,"energy_threshold_hartree":energy_threshold,
        "energy_reference":"same fixed-density objective at theta=0",
        "angle_cap_rad":LINE_ANGLE_CAP,"expansion_angle_magnitudes_rad":EXPANSION,
        "maximum_golden_iterations":GOLDEN_ITERATIONS,"golden_iterations":golden_iterations,
        "maximum_line_energy_evaluations":MAXIMUM_LINE_EVALUATIONS,
        "line_energy_evaluations":evaluations,"bracket":bracket_record,
        "best_angle_rad":best_angle,"best_energy_hartree":best_energy,
        "line_minimum_certified":false,"samples":rows,"failure":failure
    });
    println!("ORBITAL_LINE_RESULT {record}");
    LineResult {
        best_seed: best.map(|(_, seed)| seed),
        record,
    }
}

/// At most four line minima are offered as independent restart guesses.
/// The selected root can change only through the existing strict lower-energy
/// qualification transaction, then receives the caller's complete new probe.
pub(super) fn try_line_escape(
    search: &mut GxtbCpuRootSearch,
    original_probe: &Value,
    mut prepare: impl FnMut(
        &ElectronicState,
        Rotation,
        &GxtbCalculation,
    ) -> Result<PreparedSeed, String>,
    mut reprobe: impl FnMut(&GxtbCpuRootSearch) -> Result<Value, String>,
) -> Value {
    let certificate = match search.certificate() {
        Some(value) => value.clone(),
        None => return json!({"status":"unqualified_original","stability_certified":false}),
    };
    let original_energy = match search.result() {
        Some(value) if value.total.is_finite() => value.total,
        _ => return json!({"status":"invalid_original_energy","stability_certified":false}),
    };
    let line_origin = match fixed_density_line_origin(original_energy, original_probe) {
        Ok(center) => center,
        Err(error) => {
            return json!({"status":"probe_center_does_not_match_original","error":error,"stability_certified":false})
        }
    };
    let original = match search.calculation().state() {
        Ok(Some(value)) => value.clone(),
        other => {
            return json!({"status":"invalid_original_state","error":format!("{other:?}"),"stability_certified":false})
        }
    };
    let plan = match rotation_plan(original_probe) {
        Ok(plan) => plan,
        Err(error) => {
            return json!({"status":"no_negative_direction_plan","error":error,"original_probe":original_probe,"stability_certified":false})
        }
    };
    let mut directions = Vec::<Rotation>::new();
    for rotation in plan {
        if !directions.iter().any(|old| {
            (old.spin, old.occupied, old.virtual_orbital)
                == (rotation.spin, rotation.occupied, rotation.virtual_orbital)
        }) {
            directions.push(rotation);
        }
    }
    let mut attempts = Vec::new();
    let mut line_evaluations = 0usize;
    let mut candidate_cycles = 0usize;
    let mut candidate_count = 0usize;
    let mut improvements = 0usize;
    let mut contract_error = None;
    'directions: for direction in directions {
        for sign in [-1.0, 1.0] {
            let LineResult { best_seed, record } = minimize_line(
                line_origin,
                certificate.energy_threshold,
                direction,
                sign,
                |rotation| prepare(&original, rotation, search.calculation()),
            );
            line_evaluations += record["line_energy_evaluations"].as_u64().unwrap_or(0) as usize;
            let mut row = json!({"line":record});
            let Some(seed) = best_seed else {
                row["status"] = json!("no_genuine_descent_seed");
                println!("ORBITAL_LINE_SELECTION {row}");
                attempts.push(row);
                continue;
            };
            let before = search.result().unwrap().total;
            row["selected_before_total_energy_hartree"] = json!(before);
            row["status"] = json!("candidate_started");
            println!("ORBITAL_LINE_SELECTION {row}");
            candidate_count += 1;
            match search.try_candidate(
                CpuRootSeed::Restart(seed.state),
                None,
                CANDIDATE_CYCLE_BUDGET,
            ) {
                Ok(report) => {
                    improvements += usize::from(report.decision == CpuRootDecision::Improved);
                    candidate_cycles += report.work.completed_cycles();
                    row["status"] = json!(format!("{:?}", report.decision));
                    row["candidate_total_energy_hartree"] =
                        json!(report.candidate.as_ref().map(|value| value.total));
                    row["candidate_converged"] = json!(report
                        .candidate
                        .as_ref()
                        .map(|value| value.convergence.converged));
                    row["candidate_certificate"] = json!(report
                        .certificate
                        .as_ref()
                        .map(|value| format!("{value:?}")));
                    row["trial_report"] = json!(format!("{report:?}"));
                }
                Err(error) => {
                    row["status"] = json!("candidate_call_failed");
                    row["error"] = json!(error.to_string());
                }
            }
            let after = search.result().unwrap().total;
            row["selected_after_total_energy_hartree"] = json!(after);
            println!("ORBITAL_LINE_SELECTION {row}");
            attempts.push(row);
            if !after.is_finite() || after > before || search.certificate().is_none() {
                contract_error = Some("root selector lost qualified monotone ownership");
                break 'directions;
            }
        }
    }
    let selected_energy = search.result().unwrap().total;
    let selected_probe = match reprobe(search) {
        Ok(probe) => probe,
        Err(error) => json!({"status":"reprobe_failed","error":error,"stability_certified":false}),
    };
    let status = if contract_error.is_some() {
        "selection_contract_failed"
    } else if improvements == 0 {
        "no_lower_qualified_root"
    } else if selected_probe["status"] == "unstable_negative_curvature" {
        "lower_qualified_root_has_negative_curvature"
    } else if selected_probe["status"] == "no_negative_direction_in_limited_probe" {
        "lower_qualified_root_with_limited_probe"
    } else {
        "lower_qualified_root_reprobe_incomplete"
    };
    json!({
        "status":status,"stability_certified":false,"voltage_accepted":false,
        "original_total_energy_hartree":original_energy,
        "original_fixed_density_energy_hartree":line_origin,
        "fixed_density_minus_scf_energy_hartree":line_origin-original_energy,
        "line_energy_reference":"fixed-density probe center; SCF energy retained separately for qualified selection",
        "original_certificate":format!("{certificate:?}"),"original_probe":original_probe,
        "seed_origin":"direct rotations of the immutable original saddle for every line evaluation",
        "maximum_line_count":MAXIMUM_LINES,"maximum_candidate_count":MAXIMUM_LINES,
        "maximum_line_energy_evaluations":MAXIMUM_LINES*MAXIMUM_LINE_EVALUATIONS,
        "line_energy_evaluations":line_evaluations,"candidate_count":candidate_count,
        "candidate_cycle_budget_including_restart":CANDIDATE_CYCLE_BUDGET,
        "maximum_candidate_and_restart_cycles":MAXIMUM_LINES*CANDIDATE_CYCLE_BUDGET,
        "completed_candidate_and_restart_cycles":candidate_cycles,
        "accepted_improvement_count":improvements,"attempts":attempts,
        "selected_total_energy_hartree":selected_energy,
        "selected_minus_original_energy_hartree":selected_energy-original_energy,
        "selected_certificate":search.certificate().map(|value|format!("{value:?}")),
        "selected_probe":selected_probe,"contract_error":contract_error
    })
}

// The fixed-density objective and the SCF scalar are independently reconstructed.
// Their ledger agreement tolerance is deliberately wider than the line descent
// threshold, so only this same-objective value can anchor theta=0.
pub(super) fn fixed_density_line_origin(scf_energy: f64, probe: &Value) -> Result<f64, String> {
    let center = probe["baseline_total_energy_hartree"]
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| "probe has no finite fixed-density center".to_string())?;
    if !scf_energy.is_finite() || (center - scf_energy).abs() > 1e-9 {
        return Err("fixed-density center does not match the SCF ledger".into());
    }
    Ok(center)
}

const MAXIMUM_ROUNDS: usize = 3;

/// A separate bounded experiment. Each round creates a new immutable source
/// from its qualified incumbent, then invokes the unchanged four-line workflow.
/// This is not a convergence loop without a budget, or a stability certificate.
pub(super) fn try_iterated_line_escape(
    search: &mut GxtbCpuRootSearch,
    initial_probe: &Value,
    mut prepare: impl FnMut(
        &ElectronicState,
        Rotation,
        &GxtbCalculation,
    ) -> Result<PreparedSeed, String>,
    mut reprobe: impl FnMut(&GxtbCpuRootSearch) -> Result<Value, String>,
) -> Value {
    let Some(initial_energy) = search
        .result()
        .map(|value| value.total)
        .filter(|v| v.is_finite())
    else {
        return json!({"status":"invalid_original_energy","stability_certified":false,"voltage_accepted":false});
    };
    let Some(initial_certificate) = search.certificate().cloned() else {
        return json!({"status":"unqualified_original","stability_certified":false,"voltage_accepted":false});
    };
    let initial_work = search.work();
    let mut probe_evaluations = initial_probe["energy_evaluation_count"]
        .as_u64()
        .unwrap_or(0) as usize;
    let mut current_probe = initial_probe.clone();
    let mut rounds = Vec::new();
    let mut line_evaluations = 0usize;
    let mut candidate_cycles = 0usize;
    let mut candidates = 0usize;
    let mut improvements = 0usize;
    let mut stop_reason = None;
    let mut status = "round_budget_exhausted_with_negative_directions";
    for round_index in 0..MAXIMUM_ROUNDS {
        if let Err(error) = rotation_plan(&current_probe) {
            status = if current_probe["status"] == "no_negative_direction_in_limited_probe" {
                "no_negative_direction_in_limited_probe"
            } else {
                "probe_not_actionable"
            };
            stop_reason = Some(error);
            break;
        }
        let before = search.result().unwrap().total;
        println!(
            "ORBITAL_GEODESIC_ROUND {}",
            json!({
                "round":round_index+1,"status":"started","selected_total_energy_hartree":before,
                "source":"new immutable incumbent and complete probe for this round"
            })
        );
        let result = try_line_escape(
            search,
            &current_probe,
            |source, rotation, calc| prepare(source, rotation, calc),
            |selected| reprobe(selected),
        );
        let after = search.result().unwrap().total;
        line_evaluations += result["line_energy_evaluations"].as_u64().unwrap_or(0) as usize;
        candidate_cycles += result["completed_candidate_and_restart_cycles"]
            .as_u64()
            .unwrap_or(0) as usize;
        candidates += result["candidate_count"].as_u64().unwrap_or(0) as usize;
        let accepted = result["accepted_improvement_count"].as_u64().unwrap_or(0) as usize;
        improvements += accepted;
        let workflow_completed =
            result["attempts"].is_array() && result["selected_probe"].is_object();
        if result["selected_probe"].is_object() {
            probe_evaluations += result["selected_probe"]["energy_evaluation_count"]
                .as_u64()
                .unwrap_or(0) as usize;
            current_probe = result["selected_probe"].clone();
        }
        let valid_transaction = result["status"] != "selection_contract_failed"
            && after.is_finite()
            && after <= before
            && search.certificate().is_some()
            && (accepted == 0 || before - after > initial_certificate.energy_threshold);
        let row = json!({
            "round":round_index+1,"status":"completed",
            "selected_before_total_energy_hartree":before,
            "selected_after_total_energy_hartree":after,
            "qualified_monotone_transaction":valid_transaction,
            "round_workflow_completed":workflow_completed,"result":result
        });
        println!("ORBITAL_GEODESIC_ROUND {row}");
        rounds.push(row);
        if !valid_transaction {
            status = "selection_contract_failed";
            stop_reason = Some("iterated search lost qualified monotone ownership".to_string());
            break;
        }
        if !workflow_completed {
            status = "round_failed";
            stop_reason = Some(
                "round returned before the line workflow and selected-state reprobe completed"
                    .to_string(),
            );
            break;
        }
        if accepted == 0 {
            status = "no_lower_qualified_root";
            stop_reason = Some("the completed round accepted no lower qualified root".to_string());
            break;
        }
        if let Err(error) = rotation_plan(&current_probe) {
            status = if current_probe["status"] == "no_negative_direction_in_limited_probe" {
                "no_negative_direction_in_limited_probe"
            } else {
                "selected_probe_not_actionable"
            };
            stop_reason = Some(error);
            break;
        }
    }
    let selected_energy = search.result().unwrap().total;
    json!({
        "status":status,"stability_certified":false,"voltage_accepted":false,
        "maximum_rounds":MAXIMUM_ROUNDS,"completed_rounds":rounds.len(),
        "maximum_lines_per_round":MAXIMUM_LINES,
        "maximum_candidate_count":MAXIMUM_ROUNDS*MAXIMUM_LINES,
        "maximum_line_energy_evaluations":MAXIMUM_ROUNDS*MAXIMUM_LINES*MAXIMUM_LINE_EVALUATIONS,
        "maximum_candidate_and_restart_cycles":MAXIMUM_ROUNDS*MAXIMUM_LINES*CANDIDATE_CYCLE_BUDGET,
        "line_energy_evaluations":line_evaluations,"candidate_count":candidates,
        "reported_probe_energy_evaluations_including_supplied_initial":probe_evaluations,
        "reported_total_fixed_density_energy_evaluations":line_evaluations+probe_evaluations,
        "root_work_before":format!("{initial_work:?}"),"root_work_after":format!("{:?}",search.work()),
        "observed_extra_root_cycles":search.work().completed_cycles()-initial_work.completed_cycles(),
        "completed_candidate_and_restart_cycles":candidate_cycles,
        "accepted_improvement_count":improvements,"rounds":rounds,
        "original_total_energy_hartree":initial_energy,
        "original_certificate":format!("{initial_certificate:?}"),"original_probe":initial_probe,
        "selected_total_energy_hartree":selected_energy,
        "selected_minus_original_energy_hartree":selected_energy-initial_energy,
        "selected_certificate":search.certificate().map(|value|format!("{value:?}")),
        "selected_probe":current_probe,"stop_reason":stop_reason,
        "scope":"bounded real orbital rotations at fixed native occupations; no global, full-Hessian, spin-sector or occupation-variation certificate"
    })
}
