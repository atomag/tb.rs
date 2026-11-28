
use super::orbital_escape::{PreparedSeed, Rotation};
use ndarray::Array2;
use serde_json::{json, Value};
use std::f64::consts::FRAC_PI_2;
use tb::electronic::ElectronicState;

pub(super) const LINE_ANGLE_CAP: f64 = FRAC_PI_2;
const EXPANSION: [f64; 6] = [0.05, 0.1, 0.2, 0.4, 0.8, LINE_ANGLE_CAP];
const GOLDEN_ITERATIONS: usize = 16;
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
