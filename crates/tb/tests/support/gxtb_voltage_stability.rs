//! Fixed-occupation orbital curvature probe; this never certifies stability.
//!
//! A real Givens rotation in an S-orthonormal MO frame preserves the
//! eigenvalues of S^(1/2) P S^(1/2), including each spin particle count.
//! Every displaced density is passed to the caller's complete energy owner.

use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use tb::electronic::ElectronicState;

#[derive(Clone, Copy)]
pub(super) struct EnergySample {
    pub total_energy: f64,
    pub combined_exchange_energy: f64,
    pub shell_charge_absmax: f64,
}

struct Frame {
    occupation: Vec<Array1<f64>>,
    electrons: Vec<f64>,
    metric_error: f64,
    reconstruction_error: f64,
}

fn trace_ps(density: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    (0..overlap.nrows())
        .map(|mu| {
            (0..overlap.ncols())
                .map(|nu| density[[mu, nu]] * overlap[[nu, mu]])
                .sum::<f64>()
        })
        .sum()
}

fn frame(state: &ElectronicState, overlap: &Array2<f64>) -> Result<Frame, String> {
    let nao = overlap.nrows();
    if nao == 0
        || overlap.ncols() != nao
        || !overlap.iter().all(|v| v.is_finite())
        || !matches!(state.nspin, 1 | 2)
        || state.density.len() != state.nspin
        || state.coeff.len() != state.nspin
        || state.emo.len() != state.nspin
    {
        return Err("invalid overlap or spin-channel dimensions".into());
    }
    let mut occupation = Vec::new();
    let mut electrons = Vec::new();
    let mut metric_error = 0.0_f64;
    let mut reconstruction_error = 0.0_f64;
    for spin in 0..state.nspin {
        let coeff = &state.coeff[spin];
        let density = &state.density[spin];
        let occ = state
            .logical_occupation(spin)
            .ok_or_else(|| format!("missing logical occupations for channel {spin}"))?;
        if coeff.nrows() != nao
            || occ.len() != coeff.ncols()
            || state.emo[spin].len() != occ.len()
            || density.dim() != overlap.dim()
            || !coeff
                .iter()
                .chain(density.iter())
                .chain(occ.iter())
                .chain(state.emo[spin].iter())
                .all(|v| v.is_finite())
            || occ
                .iter()
                .any(|&f| f < -1e-12 || f > (if state.nspin == 1 { 2.0 } else { 1.0 }) + 1e-12)
        {
            return Err(format!(
                "invalid density/orbital/occupation data for channel {spin}"
            ));
        }
        let metric = coeff.t().dot(overlap).dot(coeff);
        for ((i, j), &value) in metric.indexed_iter() {
            metric_error = metric_error.max((value - if i == j { 1.0 } else { 0.0 }).abs());
        }
        for mu in 0..nao {
            for nu in 0..nao {
                let expected: f64 = (0..occ.len())
                    .map(|orb| occ[orb] * coeff[[mu, orb]] * coeff[[nu, orb]])
                    .sum();
                reconstruction_error =
                    reconstruction_error.max((density[[mu, nu]] - expected).abs());
            }
        }
        let n = trace_ps(density, overlap);
        if (n - occ.sum()).abs() > 1e-8 {
            return Err(format!(
                "Tr(P S) differs from occupations in channel {spin}: {n} vs {}",
                occ.sum()
            ));
        }
        electrons.push(n);
        occupation.push(occ);
    }
    if metric_error > 1e-8 || reconstruction_error > 1e-8 {
        return Err(format!(
            "orbital frame does not represent accepted density: C^TSC error={metric_error:e}, P reconstruction error={reconstruction_error:e}"
        ));
    }
    Ok(Frame {
        occupation,
        electrons,
        metric_error,
        reconstruction_error,
    })
}

// x' = cos(theta)x + sin(theta)y, y' = cos(theta)y - sin(theta)x.
// Delta P = (f_x-f_y) [sin^2(theta)(yy^T-xx^T) + sin(theta)cos(theta)(xy^T+yx^T)].
fn rotated_density(
    state: &ElectronicState,
    occupation: &Array1<f64>,
    spin: usize,
    occupied: usize,
    virtual_orbital: usize,
    angle: f64,
) -> Vec<Array2<f64>> {
    let mut result = state.density.clone();
    let coeff = &state.coeff[spin];
    let delta_occ = occupation[occupied] - occupation[virtual_orbital];
    let (s, c) = angle.sin_cos();
    for mu in 0..coeff.nrows() {
        let xm = coeff[[mu, occupied]];
        let ym = coeff[[mu, virtual_orbital]];
        for nu in 0..coeff.nrows() {
            let xn = coeff[[nu, occupied]];
            let yn = coeff[[nu, virtual_orbital]];
            result[spin][[mu, nu]] +=
                delta_occ * (s * s * (ym * yn - xm * xn) + s * c * (xm * yn + ym * xn));
        }
    }
    result
}

fn finite(sample: EnergySample) -> Result<EnergySample, String> {
    if sample.total_energy.is_finite()
        && sample.combined_exchange_energy.is_finite()
        && sample.shell_charge_absmax.is_finite()
    {
        Ok(sample)
    } else {
        Err("nonfinite complete-energy sample".into())
    }
}

pub(super) fn probe(
    state: &ElectronicState,
    overlap: &Array2<f64>,
    accepted_total_energy: f64,
    mut evaluate: impl FnMut(&[Array2<f64>]) -> Result<EnergySample, String>,
) -> Value {
    let frame = match frame(state, overlap) {
        Ok(frame) => frame,
        Err(error) => {
            return json!({"status":"invalid_orbital_frame","error":error,"stability_certified":false});
        }
    };
    let center = match evaluate(&state.density).and_then(finite) {
        Ok(sample) => sample,
        Err(error) => {
            return json!({"status":"energy_evaluation_failed","error":error,"stability_certified":false});
        }
    };
    let center_energy_error = center.total_energy - accepted_total_energy;
    if !accepted_total_energy.is_finite() || center_energy_error.abs() > 1e-9 {
        return json!({
            "status":"center_total_energy_mismatch","stability_certified":false,
            "baseline_total_energy_hartree":center.total_energy,
            "accepted_total_energy_hartree":accepted_total_energy,
            "center_energy_error_hartree":center_energy_error,
            "center_energy_tolerance_hartree":1e-9
        });
    }
    let angles: [f64; 2] = [0.01, 0.005];
    let frontier_limit = 3;
    let mut directions = Vec::new();
    let mut failures = Vec::new();
    let mut negative_count = 0usize;
    let mut nonstationary_count = 0usize;
    let mut available_pairs = 0usize;
    let mut max_particle_error = 0.0_f64;
    let mut evaluation_count = 1usize;

    for spin in 0..state.nspin {
        let occ = &frame.occupation[spin];
        let mut occupied = (0..occ.len())
            .filter(|&orb| occ[orb] > 1e-8)
            .collect::<Vec<_>>();
        let mut virtuals = (0..occ.len())
            .filter(|&orb| occ[orb] <= 1e-8)
            .collect::<Vec<_>>();
        occupied.sort_by(|&a, &b| state.emo[spin][b].total_cmp(&state.emo[spin][a]));
        virtuals.sort_by(|&a, &b| state.emo[spin][a].total_cmp(&state.emo[spin][b]));
        available_pairs += occupied.len() * virtuals.len();
        occupied.truncate(frontier_limit);
        virtuals.truncate(frontier_limit);

        for &i in &occupied {
            for &a in &virtuals {
                let mut curvatures = Vec::new();
                let mut exchange_curvatures = Vec::new();
                let mut slopes = Vec::new();
                let mut endpoint_rows = Vec::new();
                let mut noise = 0.0_f64;
                let mut slope_noise = 0.0_f64;
                let mut failed = false;
                for &angle in &angles {
                    let mut samples = Vec::new();
                    for sign in [-1.0, 1.0] {
                        let density = rotated_density(state, occ, spin, i, a, sign * angle);
                        let particle_error = density
                            .iter()
                            .zip(&frame.electrons)
                            .map(|(p, &n)| (trace_ps(p, overlap) - n).abs())
                            .fold(0.0_f64, f64::max);
                        max_particle_error = max_particle_error.max(particle_error);
                        if !density.iter().all(|p| p.iter().all(|v| v.is_finite()))
                            || particle_error > 1e-8
                        {
                            failures.push(json!({"spin":spin,"occupied":i,"virtual":a,
                                "angle":sign * angle,"error":"rotation failed metric particle conservation",
                                "particle_error":particle_error}));
                            failed = true;
                            break;
                        }
                        evaluation_count += 1;
                        match evaluate(&density).and_then(finite) {
                            Ok(sample) => samples.push(sample),
                            Err(error) => {
                                failures.push(json!({"spin":spin,"occupied":i,"virtual":a,"angle":sign * angle,"error":error}));
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        break;
                    }
                    let minus = samples[0];
                    let plus = samples[1];
                    let curvature = (plus.total_energy + minus.total_energy
                        - 2.0 * center.total_energy)
                        / angle.powi(2);
                    let slope = (plus.total_energy - minus.total_energy) / (2.0 * angle);
                    curvatures.push(curvature);
                    slopes.push(slope);
                    exchange_curvatures.push(
                        (plus.combined_exchange_energy + minus.combined_exchange_energy
                            - 2.0 * center.combined_exchange_energy)
                            / angle.powi(2),
                    );
                    noise = noise.max(
                        64.0 * f64::EPSILON
                            * (plus.total_energy.abs()
                                + minus.total_energy.abs()
                                + 2.0 * center.total_energy.abs())
                            / angle.powi(2),
                    );
                    slope_noise = slope_noise.max(
                        64.0 * f64::EPSILON * (plus.total_energy.abs() + minus.total_energy.abs())
                            / (2.0 * angle),
                    );
                    endpoint_rows.push(json!({
                        "angle_abs_rad":angle,
                        "minus_delta_energy_hartree":minus.total_energy - center.total_energy,
                        "plus_delta_energy_hartree":plus.total_energy - center.total_energy,
                        "minus_shell_charge_absmax":minus.shell_charge_absmax,
                        "plus_shell_charge_absmax":plus.shell_charge_absmax
                    }));
                }
                if failed {
                    continue;
                }
                let step_error = (curvatures[1] - curvatures[0]).abs() / 3.0;
                let uncertainty = step_error + noise;
                let negative = curvatures.iter().all(|&value| value < -uncertainty);
                negative_count += usize::from(negative);
                let richardson_slope = (4.0 * slopes[1] - slopes[0]) / 3.0;
                let slope_step_error = (slopes[1] - slopes[0]).abs() / 3.0;
                let nonstationary = richardson_slope.abs() > 1e-6 + slope_step_error + slope_noise;
                nonstationary_count += usize::from(nonstationary);
                directions.push(json!({
                    "spin":spin,"occupied":i,"virtual":a,
                    "occupation_difference":occ[i] - occ[a],
                    "curvature_hartree_per_rad2":curvatures,
                    "richardson_curvature_hartree_per_rad2":(4.0 * curvatures[1] - curvatures[0]) / 3.0,
                    "curvature_step_error_estimate":step_error,
                    "curvature_roundoff_floor":noise,
                    "exchange_curvature_hartree_per_rad2":exchange_curvatures,
                    "slope_hartree_per_rad":slopes,
                    "richardson_slope_hartree_per_rad":richardson_slope,
                    "slope_step_error_estimate":slope_step_error,
                    "slope_roundoff_floor":slope_noise,
                    "slope_threshold_hartree_per_rad":1e-6,
                    "nonstationary_direction":nonstationary,
                    "negative_curvature":negative,"endpoints":endpoint_rows
                }));
            }
        }
    }

    let status = if negative_count > 0 {
        "unstable_negative_curvature"
    } else if !failures.is_empty() {
        "incomplete_probe"
    } else if directions.is_empty() {
        "no_occupied_virtual_directions"
    } else if nonstationary_count > 0 {
        "nonstationary_in_limited_probe"
    } else {
        "no_negative_direction_in_limited_probe"
    };
    json!({
        "status":status,"stability_certified":false,
        "scope":"fixed occupations; real occupied-virtual pairs within each existing spin channel",
        "omitted":"coupled directions, full orbital Hessian, spin-sector changes, occupation relaxation",
        "frontier_orbitals_per_side":frontier_limit,"available_pair_count":available_pairs,
        "tested_direction_count":directions.len(),"negative_direction_count":negative_count,
        "nonstationary_direction_count":nonstationary_count,"energy_evaluation_count":evaluation_count,
        "angles_rad":angles,"baseline_total_energy_hartree":center.total_energy,
        "center_energy_error_hartree":center_energy_error,"center_energy_tolerance_hartree":1e-9,
        "baseline_exchange_energy_hartree":center.combined_exchange_energy,
        "baseline_shell_charge_absmax":center.shell_charge_absmax,
        "metric_orthonormality_error":frame.metric_error,
        "density_reconstruction_error":frame.reconstruction_error,
        "baseline_electrons_by_density_channel":frame.electrons,
        "max_trial_particle_count_error":max_particle_error,
        "directions":directions,"failures":failures
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2};

    fn two_orbital_state() -> (ElectronicState, Array2<f64>) {
        let overlap = arr2(&[[1.0, 0.2], [0.2, 1.0]]);
        let a = 1.0 / 2.4_f64.sqrt();
        let b = 1.0 / 1.6_f64.sqrt();
        let mut state = ElectronicState::default();
        state.nocc = 2.0;
        state.nel = vec![1.0, 1.0];
        state.coeff = vec![arr2(&[[a, b], [a, -b]])];
        state.focc = vec![arr1(&[1.0, 0.0]), arr1(&[1.0, 0.0])];
        state.emo = vec![arr1(&[0.0, 1.0])];
        state.density = vec![Array2::from_elem((2, 2), 2.0 * a * a)];
        (state, overlap)
    }

    #[test]
    fn metric_orbital_rotation_preserves_density_occupations() {
        let (state, overlap) = two_orbital_state();
        let f = frame(&state, &overlap).unwrap();
        for angle in [-0.01, -0.005, 0.005, 0.01] {
            let actual = rotated_density(&state, &f.occupation[0], 0, 0, 1, angle);
            let (s, c) = angle.sin_cos();
            let orbital =
                state.coeff[0].column(0).mapv(|v| v * c) + state.coeff[0].column(1).mapv(|v| v * s);
            for mu in 0..2 {
                for nu in 0..2 {
                    assert!((actual[0][[mu, nu]] - 2.0 * orbital[mu] * orbital[nu]).abs() < 1e-14);
                }
            }
            assert!((trace_ps(&actual[0], &overlap) - 2.0).abs() < 1e-14);
        }
    }

    #[test]
    fn cubic_truncation_does_not_report_a_nonstationary_root() {
        let (state, overlap) = two_orbital_state();
        let occupied_covector = overlap.dot(&state.coeff[0].column(0));
        let virtual_covector = overlap.dot(&state.coeff[0].column(1));
        let report = probe(&state, &overlap, 0.0, |density| {
            let virtual_population = virtual_covector.dot(&density[0].dot(&virtual_covector));
            let mixing = occupied_covector.dot(&density[0].dot(&virtual_covector));
            // E = 2 sin^2(theta) + sin^3(2 theta), with E'(0) = 0.
            // A raw central slope at finite theta has a visible O(theta^2) term.
            Ok(EnergySample {
                total_energy: virtual_population + mixing.powi(3),
                combined_exchange_energy: 0.0,
                shell_charge_absmax: 0.0,
            })
        });
        assert!(
            report["directions"][0]["slope_hartree_per_rad"][1]
                .as_f64()
                .unwrap()
                .abs()
                > 1e-6
        );
        assert!(
            report["directions"][0]["richardson_slope_hartree_per_rad"]
                .as_f64()
                .unwrap()
                .abs()
                < 1e-6
        );
        assert_eq!(report["nonstationary_direction_count"], 0);
        assert_eq!(report["status"], "no_negative_direction_in_limited_probe");
    }

    #[test]
    fn curvature_probe_detects_known_negative_direction() {
        let (state, overlap) = two_orbital_state();
        let virtual_covector = overlap.dot(&state.coeff[0].column(1));
        for sign in [-1.0, 1.0] {
            let report = probe(&state, &overlap, 0.0, |density| {
                // E(theta) = sign * 2 sin^2(theta), so E''(0) = sign * 4.
                let energy = sign * virtual_covector.dot(&density[0].dot(&virtual_covector));
                Ok(EnergySample {
                    total_energy: energy,
                    combined_exchange_energy: 0.0,
                    shell_charge_absmax: 0.0,
                })
            });
            assert_eq!(report["stability_certified"], false);
            assert_eq!(report["tested_direction_count"], 1);
            assert_eq!(report["negative_direction_count"], usize::from(sign < 0.0));
            let curvature = report["directions"][0]["richardson_curvature_hartree_per_rad2"]
                .as_f64()
                .unwrap();
            assert!((curvature - sign * 4.0).abs() < 1e-8, "{report}");
            if sign > 0.0 {
                assert_eq!(report["status"], "no_negative_direction_in_limited_probe");
            } else {
                assert_eq!(report["status"], "unstable_negative_curvature");
            }
        }
        let mut inconsistent = state.clone();
        inconsistent.density[0][[0, 0]] += 0.01;
        let invalid = probe(&inconsistent, &overlap, 0.0, |_| {
            panic!("invalid frame must be rejected before energy evaluation")
        });
        assert_eq!(invalid["status"], "invalid_orbital_frame");
        let mismatch = probe(&state, &overlap, 1.0, |_| {
            Ok(EnergySample {
                total_energy: 0.0,
                combined_exchange_energy: 0.0,
                shell_charge_absmax: 0.0,
            })
        });
        assert_eq!(mismatch["status"], "center_total_energy_mismatch");
    }
}
