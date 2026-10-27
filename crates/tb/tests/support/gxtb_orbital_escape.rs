//! Bounded CPU saddle escape using the existing transactional root selector.
//!
//! This harness helper changes only an initial-state hypothesis. All seeds use
//! one immutable, qualified saddle; coefficients undergo an S-metric-preserving
//! Givens rotation, while native occupations and spin populations stay fixed.
//! Candidate SCF and independent restart retain the root owner's controls.
//! Neither this search nor its frontier-pair reprobe certifies orbital stability.

use ndarray::Array2;
use serde_json::{json, Value};
use tb::electronic::ElectronicState;
use tb::xtb::gxtb::{CpuRootDecision, CpuRootSeed, GxtbCalculation, GxtbCpuRootSearch};

pub(super) const DIRECTION_LIMIT: usize = 2;
pub(super) const CANDIDATE_CYCLE_BUDGET: usize = 250;
const ANGLES: [f64; 3] = [0.005, 0.01, 0.05];
const METRIC_TOLERANCE: f64 = 1e-8;

#[derive(Clone, Copy, Debug)]
pub(super) struct Rotation {
    pub spin: usize,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub angle_rad: f64,
    pub source_curvature: f64,
}

impl Rotation {
    fn key(self) -> (usize, usize, usize) {
        (self.spin, self.occupied, self.virtual_orbital)
    }

    fn record(self) -> Value {
        json!({
            "spin":self.spin,"occupied":self.occupied,"virtual":self.virtual_orbital,
            "angle_rad":self.angle_rad,
            "source_richardson_curvature_hartree_per_rad2":self.source_curvature
        })
    }
}

/// A fully refreshed restart and its complete fixed-density energy.
pub(super) struct PreparedSeed {
    pub state: ElectronicState,
    pub total_energy: f64,
    pub combined_exchange_energy: f64,
    pub diagnostics: Value,
}

fn scalar(v: &Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("missing/nonfinite probe field {key}"))
}

fn index(v: &Value, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| format!("invalid probe index {key}"))
}

/// At most twelve deterministic seeds, always based on the same saddle.
pub(super) fn rotation_plan(probe: &Value) -> Result<Vec<Rotation>, String> {
    if probe["status"] != "unstable_negative_curvature" {
        return Err("escape requires a resolved negative-curvature probe".into());
    }
    let rows = probe["directions"]
        .as_array()
        .ok_or_else(|| "negative-curvature probe has no directions".to_string())?;
    let mut directions = Vec::<Rotation>::new();
    for row in rows.iter().filter(|row| row["negative_curvature"] == true) {
        let values = row["curvature_hartree_per_rad2"]
            .as_array()
            .filter(|values| values.len() == 2)
            .ok_or_else(|| "negative direction needs two curvature estimates".to_string())?;
        let coarse = values[0]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| "nonfinite coarse curvature".to_string())?;
        let fine = values[1]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| "nonfinite fine curvature".to_string())?;
        let noise = scalar(row, "curvature_roundoff_floor")?;
        let step_error = scalar(row, "curvature_step_error_estimate")?;
        if noise < 0.0
            || step_error < 0.0
            || coarse >= -(noise + step_error)
            || fine >= -(noise + step_error)
        {
            return Err("negative-direction flag is inconsistent with its uncertainty".into());
        }
        let direction = Rotation {
            spin: index(row, "spin")?,
            occupied: index(row, "occupied")?,
            virtual_orbital: index(row, "virtual")?,
            angle_rad: 0.0,
            source_curvature: (4.0 * fine - coarse) / 3.0,
        };
        if direction.occupied == direction.virtual_orbital {
            return Err("occupied and virtual indices coincide".into());
        }
        if !directions.iter().any(|old| old.key() == direction.key()) {
            directions.push(direction);
        }
    }
    directions.sort_by(|a, b| {
        a.source_curvature
            .total_cmp(&b.source_curvature)
            .then_with(|| a.key().cmp(&b.key()))
    });
    directions.truncate(DIRECTION_LIMIT);
    if directions.is_empty() {
        return Err("probe has no resolved negative directions".into());
    }
    let mut rotations = Vec::new();
    for direction in directions {
        for angle in ANGLES {
            for sign in [-1.0, 1.0] {
                rotations.push(Rotation {
                    angle_rad: sign * angle,
                    ..direction
                });
            }
        }
    }
    Ok(rotations)
}

fn trace_ps(p: &Array2<f64>, s: &Array2<f64>) -> f64 {
    (0..s.nrows())
        .map(|mu| {
            (0..s.ncols())
                .map(|nu| p[[mu, nu]] * s[[nu, mu]])
                .sum::<f64>()
        })
        .sum()
}

// Dense, explicit restart invariant checks; there is no SCF convergence claim.
fn check_frame(state: &ElectronicState, s: &Array2<f64>) -> Result<Value, String> {
    let n = s.nrows();
    if n == 0
        || s.ncols() != n
        || !s.iter().all(|x| x.is_finite())
        || !matches!(state.nspin, 1 | 2)
        || state.kt != 0.0
        || state.nel.len() != 2
        || state.focc.len() != 2
        || state.coeff.len() != state.nspin
        || state.density.len() != state.nspin
        || state.emo.len() != state.nspin
        || !state.nel.iter().all(|x| x.is_finite() && *x >= 0.0)
        || !state.nocc.is_finite()
        || (state.nocc - state.nel.iter().sum::<f64>()).abs() > METRIC_TOLERANCE
    {
        return Err("invalid zero-temperature restart layout/populations".into());
    }
    for spin in 0..2 {
        if state.focc[spin].len() != n
            || !state.focc[spin]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0)
            || (state.focc[spin].sum() - state.nel[spin]).abs() > METRIC_TOLERANCE
        {
            return Err(format!("invalid raw occupation channel {spin}"));
        }
    }
    let mut metric_error = 0.0_f64;
    let mut reconstruction_error = 0.0_f64;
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
                .all(|x| x.is_finite())
        {
            return Err(format!("invalid restart matrices in spin {spin}"));
        }
        let f = state
            .logical_occupation(spin)
            .ok_or_else(|| format!("missing logical occupation channel {spin}"))?;
        let metric = c.t().dot(s).dot(c);
        for ((i, j), value) in metric.indexed_iter() {
            metric_error = metric_error.max((value - if i == j { 1.0 } else { 0.0 }).abs());
        }
        for mu in 0..n {
            for nu in 0..n {
                let expected = (0..n)
                    .map(|orb| f[orb] * c[[mu, orb]] * c[[nu, orb]])
                    .sum::<f64>();
                reconstruction_error = reconstruction_error.max((p[[mu, nu]] - expected).abs());
            }
        }
        let count = trace_ps(p, s);
        particle_error = particle_error.max((count - f.sum()).abs());
        electrons.push(count);
    }
    if metric_error > METRIC_TOLERANCE
        || reconstruction_error > METRIC_TOLERANCE
        || particle_error > METRIC_TOLERANCE
    {
        return Err(format!(
            "incoherent restart: metric={metric_error:e}, density={reconstruction_error:e}, particles={particle_error:e}"
        ));
    }
    Ok(json!({
        "metric_orthonormality_error":metric_error,
        "density_reconstruction_error":reconstruction_error,
        "particle_count_error":particle_error,
        "electrons_by_density_channel":electrons
    }))
}

/// Rotate C and rebuild P, then retain the caller's whole refreshed population
/// state. Only unchanged sector/spectral metadata is restored from the saddle.
/// The refresh callback must use the same geometry, basis and SCF integrals.
pub(super) fn rotated_restart(
    reference: &ElectronicState,
    overlap: &Array2<f64>,
    rotation: Rotation,
    mut refresh: impl FnMut(&[Array2<f64>]) -> Result<ElectronicState, String>,
) -> Result<(ElectronicState, Value), String> {
    let before = check_frame(reference, overlap)?;
    let n = overlap.nrows();
    if rotation.spin >= reference.nspin
        || rotation.occupied >= n
        || rotation.virtual_orbital >= n
        || rotation.occupied == rotation.virtual_orbital
        || !rotation.angle_rad.is_finite()
        || rotation.angle_rad == 0.0
        || rotation.angle_rad.abs() > ANGLES[2]
    {
        return Err("invalid bounded orbital rotation".into());
    }
    let occupation = reference.logical_occupation(rotation.spin).unwrap();
    if occupation[rotation.occupied] <= 1e-8 || occupation[rotation.virtual_orbital] > 1e-8 {
        return Err("rotation is not an occupied-virtual direction".into());
    }
    let mut rotated = reference.clone();
    let (sine, cosine) = rotation.angle_rad.sin_cos();
    for mu in 0..n {
        let occupied = reference.coeff[rotation.spin][[mu, rotation.occupied]];
        let virtual_orbital = reference.coeff[rotation.spin][[mu, rotation.virtual_orbital]];
        rotated.coeff[rotation.spin][[mu, rotation.occupied]] =
            cosine * occupied + sine * virtual_orbital;
        rotated.coeff[rotation.spin][[mu, rotation.virtual_orbital]] =
            cosine * virtual_orbital - sine * occupied;
    }
    rotated.update_density();
    let mut fresh = refresh(&rotated.density)?;
    if fresh.nspin != reference.nspin
        || fresh.n0at != reference.n0at
        || fresh.n0sh != reference.n0sh
        || fresh.ao_to_atom != reference.ao_to_atom
        || fresh.ao_to_shell != reference.ao_to_shell
        || fresh.shell_to_atom != reference.shell_to_atom
        || fresh.atomic_numbers != reference.atomic_numbers
        || fresh.density != rotated.density
        || fresh.qat.len() != reference.nspin
        || fresh.qsh.len() != reference.nspin
        || fresh.dpat.len() != reference.nspin
        || fresh.qpat.len() != reference.nspin
        || fresh.qat.iter().any(|v| v.len() != reference.n0at.len())
        || fresh.qsh.iter().any(|v| v.len() != reference.n0sh.len())
        || fresh
            .dpat
            .iter()
            .any(|v| v.dim() != (3, reference.n0at.len()))
        || fresh
            .qpat
            .iter()
            .any(|v| v.dim() != (6, reference.n0at.len()))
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
        return Err("population refresh changed density/basis or returned invalid channels".into());
    }
    // Keep the fresh geometry/reference/scratch metadata and every refreshed
    // density-derived population. The source eigenvalues are restart guesses;
    // rotated coefficients are not claimed to diagonalize a physical Fock.
    fresh.kt = reference.kt;
    fresh.nocc = reference.nocc;
    fresh.nuhf = reference.nuhf;
    fresh.nel = reference.nel.clone();
    fresh.coeff = rotated.coeff;
    fresh.focc = reference.focc.clone();
    fresh.emo = reference.emo.clone();
    // Native ElectronicState::new uses lazy (0,0) X channels. The scalar SCF
    // path clears X; the gradient path rebuilds it from its converged orbitals.
    fresh.xmat = vec![Array2::zeros((0, 0)); reference.nspin];
    fresh.dqatdr.clear();
    fresh.dqatdL.clear();
    fresh.dqshdr.clear();
    fresh.dqshdL.clear();
    let after = check_frame(&fresh, overlap)?;
    let particle_drift = fresh
        .density
        .iter()
        .zip(&reference.density)
        .map(|(new, old)| (trace_ps(new, overlap) - trace_ps(old, overlap)).abs())
        .fold(0.0_f64, f64::max);
    if particle_drift > METRIC_TOLERANCE {
        return Err(format!(
            "rotation changed spin particle count: {particle_drift:e}"
        ));
    }
    Ok((
        fresh,
        json!({
            "reference":before,"rotated":after,"spin_particle_count_drift":particle_drift,
            "native_occupations_preserved":true,"xmat_invalidated":true,
            "geometric_charge_derivatives_invalidated":true
        }),
    ))
}

/// Attempt one finite rotation panel. The callback screens the *complete* scalar
/// energy, including current-charge repulsion and D4. Every candidate is selected
/// by the existing qualified lower-energy transaction, then the selected state
/// is reprobed. Failure records and the original saddle certificate are retained.
pub(super) fn try_bounded_escape(
    search: &mut GxtbCpuRootSearch,
    saddle_probe: &Value,
    mut prepare: impl FnMut(
        &ElectronicState,
        Rotation,
        &GxtbCalculation,
    ) -> Result<PreparedSeed, String>,
    mut reprobe: impl FnMut(&GxtbCpuRootSearch) -> Result<Value, String>,
) -> Value {
    let certificate = match search.certificate() {
        Some(value) => value.clone(),
        None => return json!({"status":"unqualified_reference","stability_certified":false}),
    };
    let saddle_energy = match search.result() {
        Some(value) if value.total.is_finite() => value.total,
        _ => return json!({"status":"invalid_reference_energy","stability_certified":false}),
    };
    let saddle = match search.calculation().state() {
        Ok(Some(value)) => value.clone(),
        other => {
            return json!({"status":"invalid_reference_state","error":format!("{other:?}"),"stability_certified":false})
        }
    };
    let rotations = match rotation_plan(saddle_probe) {
        Ok(value) => value,
        Err(error) => {
            return json!({"status":"no_escape_plan","error":error,"saddle_probe":saddle_probe,"stability_certified":false})
        }
    };
    let probe_center = match scalar(saddle_probe, "baseline_total_energy_hartree") {
        Ok(value) if (value - saddle_energy).abs() <= 1e-9 => value,
        _ => {
            return json!({"status":"probe_does_not_match_reference_energy","saddle_probe":saddle_probe,"stability_certified":false})
        }
    };
    let mut attempts = Vec::new();
    let mut improvements = 0usize;
    let mut cycles = 0usize;
    let mut contract_error = None;
    for rotation in rotations {
        let mut row = rotation.record();
        let seed = match prepare(&saddle, rotation, search.calculation()) {
            Ok(value) => value,
            Err(error) => {
                row["status"] = json!("seed_preparation_failed");
                row["error"] = json!(error);
                println!("ORBITAL_ESCAPE_TRIAL {row}");
                attempts.push(row);
                continue;
            }
        };
        row["seed_total_energy_hartree"] = json!(seed.total_energy);
        row["seed_exchange_energy_hartree"] = json!(seed.combined_exchange_energy);
        row["seed_minus_saddle_energy_hartree"] = json!(seed.total_energy - saddle_energy);
        row["seed_invariants"] = seed.diagnostics;
        if !seed.total_energy.is_finite()
            || !seed.combined_exchange_energy.is_finite()
            || saddle_energy - seed.total_energy <= certificate.energy_threshold
        {
            row["status"] = json!("seed_not_a_resolved_descent");
            println!("ORBITAL_ESCAPE_TRIAL {row}");
            attempts.push(row);
            continue;
        }
        let before = search.result().unwrap().total;
        row["selected_before_total_energy_hartree"] = json!(before);
        row["status"] = json!("candidate_started");
        println!("ORBITAL_ESCAPE_SEED {row}");
        match search.try_candidate(
            CpuRootSeed::Restart(seed.state),
            None,
            CANDIDATE_CYCLE_BUDGET,
        ) {
            Ok(report) => {
                improvements += usize::from(report.decision == CpuRootDecision::Improved);
                cycles += report.work.completed_cycles();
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
        println!("ORBITAL_ESCAPE_TRIAL {row}");
        attempts.push(row);
        if !after.is_finite() || after > before || search.certificate().is_none() {
            contract_error = Some("root selector failed qualified monotone ownership");
            break;
        }
    }
    let selected_energy = search.result().unwrap().total;
    let final_probe = match reprobe(search) {
        Ok(value) => value,
        Err(error) => json!({"status":"reprobe_failed","error":error,"stability_certified":false}),
    };
    let status = if contract_error.is_some() {
        "selection_contract_failed"
    } else if improvements == 0 {
        "no_lower_qualified_root"
    } else if final_probe["status"] == "unstable_negative_curvature" {
        "lower_qualified_root_has_negative_curvature"
    } else if final_probe["status"] == "no_negative_direction_in_limited_probe" {
        "lower_qualified_root_with_limited_probe"
    } else {
        "lower_qualified_root_reprobe_incomplete"
    };
    json!({
        "status":status,"stability_certified":false,"voltage_accepted":false,
        "saddle_total_energy_hartree":saddle_energy,
        "saddle_certificate":format!("{certificate:?}"),"saddle_probe":saddle_probe,
        "probe_center_minus_saddle_hartree":probe_center - saddle_energy,
        "seed_origin":"every seed is a rotation of the same original saddle",
        "maximum_direction_count":DIRECTION_LIMIT,"angle_magnitudes_rad":ANGLES,
        "maximum_seed_count":DIRECTION_LIMIT * ANGLES.len() * 2,
        "candidate_cycle_budget_including_restart":CANDIDATE_CYCLE_BUDGET,
        "maximum_candidate_and_restart_cycles":DIRECTION_LIMIT * ANGLES.len() * 2 * CANDIDATE_CYCLE_BUDGET,
        "completed_candidate_and_restart_cycles":cycles,
        "accepted_improvement_count":improvements,"attempts":attempts,
        "selected_total_energy_hartree":selected_energy,
        "selected_minus_saddle_energy_hartree":selected_energy - saddle_energy,
        "selected_certificate":search.certificate().map(|value| format!("{value:?}")),
        "selected_probe":final_probe,"contract_error":contract_error
    })
}
