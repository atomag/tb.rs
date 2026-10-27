//! Complete real fixed-spectrum orbital Hessian diagnostic.
//!
//! Every i<j with EXACTLY unequal native occupations is included. This is the
//! occupied--virtual tangent for integer fillings and also includes rotations
//! between fractionally occupied orbitals. No occupation is rounded, modified,
//! or removed because its difference is small. Near-flat directions may remain
//! numerically unresolved. The 600-call bound covers 142 directions (569 calls)
//! for graphite's native near-integer spectrum; larger cases fail before work.
//!
//! For Ci(theta)=cos(theta)Ci+sin(theta)Ca, dE/dtheta is
//! 2(fi-fa) Ci^T F Ca. Every gradient uses the DISPLACED orbital frame,
//! including the orbital-gap term omitted by differencing F alone.
//! At a stationary point these moving-frame derivatives form a symmetric
//! Hessian. Its measured antisymmetry is retained and qualified before any
//! symmetrization. Primary scope reference (accessed 2026-10-09):
//! https://pyscf.org/_modules/pyscf/scf/stability.html
//!
//! Two centered steps estimate discretization error; they do not rigorously
//! bound the unknown finite-difference remainder. A checked pure-Rust LAPACK
//! eigensystem separately bounds the numerical spectrum of the computed
//! symmetric matrix. This is never a global, complex, noncollinear, occupation,
//! lattice, or voltage certificate. The caller owns the complete physical Fock.

use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use std::time::Instant;
use tb::electronic::ElectronicState;

const STEPS: [f64; 2] = [1e-3, 5e-4];
const MAX_FOCK_CALLS: usize = 600;
const MAX_SECONDS: f64 = 240.0;
const FRAME_TOLERANCE: f64 = 1e-9;
const PARTICLE_TOLERANCE: f64 = 1e-8;
const STATIONARITY_TOLERANCE: f64 = 1e-8;
const EIGENSYSTEM_TOLERANCE: f64 = 1e-10;

#[derive(Clone, Copy, Debug)]
pub(super) enum RealManifold {
    ExistingSpin,
    UnrestrictedFromClosedShell,
}

#[derive(Clone, Copy)]
struct Direction {
    spin: usize,
    occupied: usize,
    virtual_orbital: usize,
    delta_occupation: f64,
}

#[derive(Clone)]
struct Frame {
    coeff: Vec<Array2<f64>>,
    occupation: Vec<Array1<f64>>,
    density: Vec<Array2<f64>>,
    directions: Vec<Direction>,
    report: Value,
}

fn absmax(matrix: &Array2<f64>) -> f64 {
    matrix.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn norm(matrix: &Array2<f64>) -> f64 {
    matrix.iter().fold(0.0_f64, |n, &x| n.hypot(x))
}

fn symmetry(matrix: &Array2<f64>, label: &str) -> Result<f64, String> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n || matrix.iter().any(|x| !x.is_finite()) {
        return Err(format!("{label}: expected a finite nonempty square matrix"));
    }
    let error = absmax(&(matrix - &matrix.t()));
    if error > 1e-12 * absmax(matrix).max(1.0) {
        return Err(format!("{label}: nonsymmetric matrix ({error:.16e})"));
    }
    Ok(error)
}

fn density(coeff: &Array2<f64>, occupation: &Array1<f64>) -> Array2<f64> {
    let mut weighted = coeff.clone();
    for ((_, orbital), value) in weighted.indexed_iter_mut() {
        *value *= occupation[orbital];
    }
    weighted.dot(&coeff.t())
}

fn trace_ps(p: &Array2<f64>, s: &Array2<f64>) -> f64 {
    p.indexed_iter().map(|((i, j), &x)| x * s[[j, i]]).sum()
}

fn frame(
    original: &ElectronicState,
    overlap: &Array2<f64>,
    manifold: RealManifold,
) -> Result<Frame, String> {
    symmetry(overlap, "overlap")?;
    let n = overlap.nrows();
    if !matches!(original.nspin, 1 | 2)
        || original.coeff.len() != original.nspin
        || original.density.len() != original.nspin
        || original.focc.len() != 2
        || original.nel.len() != 2
        || !original.kt.is_finite()
        || original.kt.abs() > 1e-15
        || !original.nocc.is_finite()
        || original.nel.iter().any(|&x| !x.is_finite() || x < 0.0)
        || (original.nel.iter().sum::<f64>() - original.nocc).abs() > PARTICLE_TOLERANCE
    {
        return Err(
            "requires a finite zero-temperature state with consistent spin/electron metadata"
                .into(),
        );
    }
    for spin in 0..2 {
        let f = &original.focc[spin];
        if f.len() != n
            || f.iter()
                .any(|&x| !x.is_finite() || x < -1e-12 || x > 1.0 + 1e-12)
            || (f.sum() - original.nel[spin]).abs() > PARTICLE_TOLERANCE
        {
            return Err(format!(
                "invalid raw occupation/electron target in spin {spin}"
            ));
        }
    }
    let mut coeff = original.coeff.clone();
    let mut occupation: Vec<Array1<f64>> = (0..original.nspin)
        .map(|spin| original.logical_occupation(spin).unwrap())
        .collect();
    let mut input_density = original.density.clone();
    let mut electrons = if original.nspin == 1 {
        vec![original.nel.iter().sum::<f64>()]
    } else {
        original.nel.clone()
    };
    let mut expansion_error = 0.0_f64;
    if matches!(manifold, RealManifold::UnrestrictedFromClosedShell) {
        if original.nspin != 1
            || original.nel[0] != original.nel[1]
            || original.focc[0]
                .iter()
                .zip(&original.focc[1])
                .any(|(&a, &b)| a != b)
        {
            return Err(
                "RHF-to-UHF expansion requires identical native raw alpha/beta occupations and electron targets"
                    .into(),
            );
        }
        coeff = vec![original.coeff[0].clone(), original.coeff[0].clone()];
        occupation = original.focc.clone();
        input_density = vec![&original.density[0] * 0.5, &original.density[0] * 0.5];
        expansion_error = absmax(&(&input_density[0] + &input_density[1] - &original.density[0]));
        electrons = original.nel.clone();
    }
    let cap = if coeff.len() == 1 { 2.0 } else { 1.0 };
    let mut metric_error = 0.0_f64;
    let mut metric_norm_bound = 0.0_f64;
    let mut reconstruction_error = 0.0_f64;
    let mut electron_error = 0.0_f64;
    let mut directions = Vec::new();
    let mut generated_density = Vec::new();
    for spin in 0..coeff.len() {
        if coeff[spin].dim() != (n, n)
            || input_density[spin].dim() != (n, n)
            || occupation[spin].len() != n
            || coeff[spin]
                .iter()
                .chain(input_density[spin].iter())
                .any(|x| !x.is_finite())
        {
            return Err(format!("spin {spin}: full finite AO/MO frame required"));
        }
        let occ = &occupation[spin];
        if occ
            .iter()
            .any(|&f| !f.is_finite() || f < -1e-12 || f > cap + 1e-12)
        {
            return Err("logical occupations violate the unchanged physical Pauli bounds".into());
        }
        let gram = coeff[spin].t().dot(overlap).dot(&coeff[spin]);
        let error = &gram - &Array2::<f64>::eye(n);
        if error.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite overlap metric product".into());
        }
        metric_error = metric_error.max(absmax(&error));
        metric_norm_bound = metric_norm_bound.max(norm(&error));
        let p = density(&coeff[spin], occ);
        if p.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite reconstructed density".into());
        }
        reconstruction_error = reconstruction_error.max(absmax(&(&p - &input_density[spin])));
        electron_error = electron_error
            .max((trace_ps(&p, overlap) - electrons[spin]).abs())
            .max((trace_ps(&input_density[spin], overlap) - electrons[spin]).abs())
            .max((occ.sum() - electrons[spin]).abs());
        for i in 0..n {
            for a in i + 1..n {
                if occ[i] != occ[a] {
                    directions.push(Direction {
                        spin,
                        occupied: i,
                        virtual_orbital: a,
                        delta_occupation: occ[i] - occ[a],
                    });
                }
            }
        }
        generated_density.push(p);
    }
    if metric_error > FRAME_TOLERANCE
        || metric_norm_bound >= 0.1
        || reconstruction_error > FRAME_TOLERANCE
        || electron_error > PARTICLE_TOLERANCE
        || expansion_error > FRAME_TOLERANCE
    {
        return Err(format!(
            "unqualified frame: metric {metric_error:.16e}, metric norm bound {metric_norm_bound:.16e}, density reconstruction {reconstruction_error:.16e}, electrons {electron_error:.16e}, spin expansion {expansion_error:.16e}"
        ));
    }
    let report = json!({
        "ao_dimension":n,"physical_spin_channels":coeff.len(),"occupation_cap":cap,
        "electrons_per_channel":electrons,"total_electrons":original.nocc,
        "exact_logical_occupations":occupation.iter().map(|f|f.to_vec()).collect::<Vec<_>>(),
        "occupations_changed_by_probe":false,
        "metric_orthogonality_absmax":metric_error,
        "metric_orthogonality_norm_bound":metric_norm_bound,
        "density_reconstruction_absmax":reconstruction_error,
        "electron_count_error":electron_error,
        "expanded_total_density_error":expansion_error,
        "all_overlap_directions_retained":true,"pauli_admissible":true,
    });
    Ok(Frame {
        coeff,
        occupation,
        density: generated_density,
        directions,
        report,
    })
}

fn rotated(original: &Frame, direction: Direction, angle: f64) -> Frame {
    let mut displaced = original.clone();
    let (sin, cos) = angle.sin_cos();
    let c = &original.coeff[direction.spin];
    let next = &mut displaced.coeff[direction.spin];
    for mu in 0..c.nrows() {
        let ci = c[[mu, direction.occupied]];
        let ca = c[[mu, direction.virtual_orbital]];
        next[[mu, direction.occupied]] = cos * ci + sin * ca;
        next[[mu, direction.virtual_orbital]] = cos * ca - sin * ci;
    }
    displaced.density[direction.spin] = density(next, &original.occupation[direction.spin]);
    displaced
}

fn projected_focks(frame: &Frame, focks: &[Array2<f64>]) -> Result<Vec<Array2<f64>>, String> {
    if focks.len() != frame.coeff.len() {
        return Err("physical Fock callback returned the wrong spin channel count".into());
    }
    focks
        .iter()
        .enumerate()
        .map(|(spin, fock)| {
            symmetry(fock, "physical Fock")?;
            if fock.dim() != frame.density[spin].dim() {
                return Err("physical Fock callback returned wrong AO dimensions".into());
            }
            let projected = frame.coeff[spin].t().dot(fock).dot(&frame.coeff[spin]);
            if projected.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite projected physical Fock".into());
            }
            Ok(projected)
        })
        .collect()
}

fn gradients(frame: &Frame, projected: &[Array2<f64>]) -> Vec<f64> {
    frame
        .directions
        .iter()
        .map(|d| 2.0 * d.delta_occupation * projected[d.spin][[d.occupied, d.virtual_orbital]])
        .collect()
}

struct Budget {
    started: Instant,
    calls: usize,
    completed_columns: [usize; 2],
}

impl Budget {
    fn check_time(&self) -> Result<(), String> {
        if self.started.elapsed().as_secs_f64() > MAX_SECONDS {
            Err(format!(
                "bounded diagnostic unavailable: exceeded {MAX_SECONDS}s wall budget"
            ))
        } else {
            Ok(())
        }
    }

    fn sample(
        &mut self,
        frame: &Frame,
        callback: &mut impl FnMut(&[Array2<f64>]) -> Result<Vec<Array2<f64>>, String>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.check_time()?;
        if self.calls >= MAX_FOCK_CALLS {
            return Err(
                "bounded diagnostic unavailable: exhausted physical Fock call budget".into(),
            );
        }
        self.calls += 1;
        let focks = callback(&frame.density)?;
        self.check_time()?;
        projected_focks(frame, &focks)
    }
}

fn rows(matrix: &Array2<f64>) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|row| row.to_vec()).collect()
}

fn checked_spectrum(matrix: &Array2<f64>) -> Result<Value, String> {
    symmetry(matrix, "symmetrized extrapolated Hessian")?;
    let n = matrix.nrows();
    let (values, vectors) = tb::lapack::eigenvalues_eigenvectors(matrix)
        .map_err(|e| format!("Hessian eigensolver: {e}"))?;
    if values.len() != n
        || vectors.dim() != (n, n)
        || values.iter().chain(vectors.iter()).any(|x| !x.is_finite())
    {
        return Err("invalid Hessian eigensystem".into());
    }
    let mut residual = matrix.dot(&vectors);
    for ((i, j), x) in residual.indexed_iter_mut() {
        *x -= vectors[[i, j]] * values[j];
    }
    let gram_error = vectors.t().dot(&vectors) - Array2::<f64>::eye(n);
    let delta = norm(&gram_error);
    let residual_bound = norm(&residual);
    let scale = norm(matrix).max(1.0);
    if residual_bound / scale > EIGENSYSTEM_TOLERANCE
        || delta > EIGENSYSTEM_TOLERANCE
        || !residual_bound.is_finite()
        || !delta.is_finite()
    {
        return Err(format!(
            "unresolved Hessian eigensystem: relative residual {:.16e}, Gram norm bound {delta:.16e}",
            residual_bound / scale
        ));
    }
    let mut weighted = vectors.clone();
    for ((_, j), x) in weighted.indexed_iter_mut() {
        *x *= values[j];
    }
    let reconstruction_bound = norm(&(matrix - &weighted.dot(&vectors.t())));
    // Polar decomposition Q=UR, ||R-I|| <= delta/(1+sqrt(1-delta)).
    // Weyl bounds the spectrum against U Lambda U^T by reconstruction error
    // plus ||R Lambda R-Lambda||. This bound concerns the COMPUTED matrix.
    let lambda_scale = values.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let polar_error_bound = delta / (1.0 + (1.0 - delta).sqrt());
    let eigenvalue_error_bound =
        reconstruction_bound + lambda_scale * polar_error_bound * ((1.0 + delta).sqrt() + 1.0);
    let lowest = values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    let mut lowest_vector = vectors.column(lowest).to_owned();
    let length = lowest_vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    lowest_vector /= length;
    let product = matrix.dot(&lowest_vector);
    let rayleigh = lowest_vector.dot(&product);
    let rayleigh_residual = (&product - &(&lowest_vector * rayleigh))
        .iter()
        .fold(0.0_f64, |r, &x| r.hypot(x));
    if !eigenvalue_error_bound.is_finite()
        || !rayleigh.is_finite()
        || !rayleigh_residual.is_finite()
    {
        return Err("nonfinite Hessian spectral error bound".into());
    }
    Ok(json!({
        "eigenvalues_hartree_per_rad2":values.to_vec(),
        "lowest_eigenvalue_hartree_per_rad2":values[lowest],
        "lowest_mode_coefficients":lowest_vector.to_vec(),
        "lowest_mode_rayleigh_hartree_per_rad2":rayleigh,
        "lowest_mode_residual_norm":rayleigh_residual,
        "eigensystem_residual_norm":residual_bound,
        "eigensystem_relative_residual":residual_bound / scale,
        "eigenvector_gram_error_norm_bound":delta,
        "matrix_reconstruction_norm_bound":reconstruction_bound,
        "computed_matrix_eigenvalue_error_bound":eigenvalue_error_bound,
        "eigensolver":"tb::lapack pure Rust; independently checked",
    }))
}

fn evaluate(
    original: &ElectronicState,
    overlap: &Array2<f64>,
    manifold: RealManifold,
    callback: &mut impl FnMut(&[Array2<f64>]) -> Result<Vec<Array2<f64>>, String>,
    budget: &mut Budget,
    output: &mut Value,
) -> Result<(), String> {
    let base = frame(original, overlap, manifold)?;
    output["frame"] = base.report.clone();
    let dimension = base.directions.len();
    output["dimension"] = json!(dimension);
    let required_calls = 1 + 4 * dimension;
    output["required_fock_calls"] = json!(required_calls);
    if dimension == 0 {
        return Err(
            "no unequal-occupation directions in the requested fixed-spectrum manifold".into(),
        );
    }
    output["directions"] = json!(base
        .directions
        .iter()
        .map(|d| json!({
            "spin":d.spin,"orbital_i":d.occupied,"orbital_j":d.virtual_orbital,
            "occupation_i":base.occupation[d.spin][d.occupied],
            "occupation_j":base.occupation[d.spin][d.virtual_orbital],
            "delta_occupation":d.delta_occupation,
        }))
        .collect::<Vec<_>>());
    if required_calls > MAX_FOCK_CALLS {
        return Err(format!(
            "bounded diagnostic unavailable: {dimension} directions require {required_calls} Fock calls, cap {MAX_FOCK_CALLS}"
        ));
    }
    let center_focks = budget.sample(&base, callback)?;
    let center_gradient = gradients(&base, &center_focks);
    let gradient_absmax = center_gradient.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let gradient_norm = center_gradient.iter().fold(0.0_f64, |n, &x| n.hypot(x));
    let gaps: Vec<f64> = base
        .directions
        .iter()
        .map(|d| {
            center_focks[d.spin][[d.virtual_orbital, d.virtual_orbital]]
                - center_focks[d.spin][[d.occupied, d.occupied]]
        })
        .collect();
    output["center"] = json!({
        "gradient_hartree_per_rad":center_gradient,"gradient_absmax":gradient_absmax,
        "gradient_norm":gradient_norm,"stationarity_tolerance":STATIONARITY_TOLERANCE,
        "signed_physical_orbital_gaps_hartree":gaps,
        "negative_signed_gap_count":gaps.iter().filter(|&&x| x < -1e-10).count(),
        "gaps_do_not_substitute_for_fixed_occupation_hessian":true,
    });
    if matches!(manifold, RealManifold::UnrestrictedFromClosedShell) {
        let error = absmax(&(&center_focks[0] - &center_focks[1]));
        output["center"]["expanded_alpha_beta_fock_error"] = json!(error);
        if error > 1e-10 {
            return Err(format!(
                "balanced expanded center has inequivalent spin Focks: {error:.16e}"
            ));
        }
    }
    if gradient_absmax > STATIONARITY_TOLERANCE || !gradient_norm.is_finite() {
        return Err(format!(
            "center is not stationary in the requested full real manifold: gradient {gradient_absmax:.16e}"
        ));
    }
    let mut matrices = [
        Array2::<f64>::zeros((dimension, dimension)),
        Array2::<f64>::zeros((dimension, dimension)),
    ];
    for (step_index, &step) in STEPS.iter().enumerate() {
        for (column, &direction) in base.directions.iter().enumerate() {
            let plus = rotated(&base, direction, step);
            let minus = rotated(&base, direction, -step);
            let gp = gradients(&plus, &budget.sample(&plus, callback)?);
            let gm = gradients(&minus, &budget.sample(&minus, callback)?);
            for row in 0..dimension {
                let value = (gp[row] - gm[row]) / (2.0 * step);
                if !value.is_finite() {
                    return Err(format!(
                        "nonfinite Hessian entry ({row},{column}) at step {step}"
                    ));
                }
                matrices[step_index][[row, column]] = value;
            }
            budget.completed_columns[step_index] += 1;
            if (column + 1) % 16 == 0 || column + 1 == dimension {
                eprintln!(
                    "ORBITAL_HESSIAN_PROGRESS {}",
                    json!({
                        "step":step,"completed_columns":column+1,"dimension":dimension,
                        "fock_calls":budget.calls,"elapsed_seconds":budget.started.elapsed().as_secs_f64(),
                    })
                );
            }
        }
    }
    let coarse = &matrices[0];
    let fine = &matrices[1];
    let extrapolated = (fine * 4.0 - coarse) / 3.0;
    let symmetric = (&extrapolated + &extrapolated.t()) * 0.5;
    let step_difference = norm(&(fine - coarse));
    let antisym_coarse = norm(&(coarse - &coarse.t())) * 0.5;
    let antisym_fine = norm(&(fine - &fine.t())) * 0.5;
    let antisym_extrapolated = norm(&(&extrapolated - &extrapolated.t())) * 0.5;
    let floating_estimate = 128.0
        * f64::EPSILON
        * dimension as f64
        * center_focks.iter().map(norm).fold(1.0_f64, f64::max)
        / STEPS[1];
    let symmetry_tolerance =
        8.0 * step_difference + 8.0 * gradient_norm * (dimension as f64).sqrt() + floating_estimate;
    output["hessian"] = json!({
        "units":"hartree/radian^2","steps_radian":STEPS,
        "coarse_moving_frame_matrix":rows(coarse),"fine_moving_frame_matrix":rows(fine),
        "richardson_symmetric_matrix":rows(&symmetric),
        "step_difference_norm_bound":step_difference,
        "richardson_correction_norm_bound":norm(&(&extrapolated - fine)),
        "coarse_antisymmetric_norm_bound":antisym_coarse,
        "fine_antisymmetric_norm_bound":antisym_fine,
        "extrapolated_antisymmetric_norm_bound":antisym_extrapolated,
        "symmetry_tolerance":symmetry_tolerance,"floating_point_error_estimate":floating_estimate,
        "unknown_finite_difference_remainder_rigorously_bounded":false,
    });
    if !symmetry_tolerance.is_finite() || antisym_extrapolated > symmetry_tolerance {
        return Err(format!(
            "Hessian reciprocity unresolved: antisymmetric norm {antisym_extrapolated:.16e}, tolerance {symmetry_tolerance:.16e}"
        ));
    }
    budget.check_time()?;
    let spectrum = checked_spectrum(&symmetric)?;
    budget.check_time()?;
    let eigen_error = spectrum["computed_matrix_eigenvalue_error_bound"]
        .as_f64()
        .unwrap();
    // Conservatively retain the entire observed step change (rather than only
    // its 1/3 Richardson correction). This is still an estimate of FD error.
    let resolution = step_difference
        + antisym_extrapolated
        + floating_estimate
        + eigen_error
        + 8.0 * gradient_norm * (dimension as f64).sqrt();
    let eigenvalues = spectrum["eigenvalues_hartree_per_rad2"].as_array().unwrap();
    let negative_count = eigenvalues
        .iter()
        .filter(|x| x.as_f64().unwrap() < -resolution)
        .count();
    let unresolved_count = eigenvalues
        .iter()
        .filter(|x| x.as_f64().unwrap().abs() <= resolution)
        .count();
    output["spectrum"] = spectrum;
    output["resolution"] = json!({
        "curvature_resolution_estimate_hartree_per_rad2":resolution,
        "resolved_negative_eigenvalue_count":negative_count,
        "near_zero_unresolved_eigenvalue_count":unresolved_count,
        "definition":"observed full step difference + antisymmetry + rounding estimate + checked eigensystem bound + center-gradient allowance",
        "finite_difference_remainder_is_estimated_not_proved":true,
    });
    output["status"] = json!(if negative_count > 0 {
        "resolved_negative_curvature"
    } else {
        "no_negative_eigenvalue_resolved_in_fixed_real_manifold"
    });
    Ok(())
}

/// The callback must refresh all density-derived populations/multipoles and
/// evaluate the COMPLETE physical Fock for exactly these density channels.
/// It must neither relax the density nor change its spin/occupation sector.
pub(super) fn probe(
    original: &ElectronicState,
    overlap: &Array2<f64>,
    manifold: RealManifold,
    mut full_fock: impl FnMut(&[Array2<f64>]) -> Result<Vec<Array2<f64>>, String>,
) -> Value {
    let mut budget = Budget {
        started: Instant::now(),
        calls: 0,
        completed_columns: [0, 0],
    };
    let mut output = json!({
        "status":"unavailable","manifold":format!("{manifold:?}"),
        "input_native_state":{
            "nspin":original.nspin,"kt_hartree":original.kt,
            "nocc":original.nocc,"nel":original.nel,"nuhf":original.nuhf,
            "raw_focc":original.focc.iter().map(|f|f.to_vec()).collect::<Vec<_>>(),
            "logical_occupations":(0..original.nspin.min(2))
                .map(|s|original.logical_occupation(s).map(|f|f.to_vec())).collect::<Vec<_>>(),
            "reference_shell_electron_sum":original.n0sh.iter().sum::<f64>(),
            "reference_atom_electron_sum":original.n0at.iter().sum::<f64>(),
        },
        "requested_manifold_includes_every_real_unequal_occupation_pair":true,
        "exact_native_fixed_spectrum_preserved":true,
        "complete_requested_manifold_evaluated":false,
        "complex_rotations_included":false,"spin_mixing_rotations_included":false,
        "occupation_variations_included":false,"cell_variations_included":false,
        "global_stability_certified":false,"voltage_accepted":false,
        "max_fock_calls":MAX_FOCK_CALLS,"max_elapsed_seconds":MAX_SECONDS,
        "two_centered_step_sizes_radian":STEPS,
    });
    if let Err(reason) = evaluate(
        original,
        overlap,
        manifold,
        &mut full_fock,
        &mut budget,
        &mut output,
    ) {
        output["status"] = json!("unavailable");
        output["reason"] = json!(reason);
    }
    if budget.started.elapsed().as_secs_f64() > MAX_SECONDS {
        output["status"] = json!("unavailable");
        output["reason"] = json!("bounded diagnostic exceeded wall budget");
    }
    output["complete_requested_manifold_evaluated"] = json!(output["status"] != "unavailable");
    output["fock_calls"] = json!(budget.calls);
    output["completed_columns_per_step"] = json!(budget.completed_columns);
    output["elapsed_seconds"] = json!(budget.started.elapsed().as_secs_f64());
    output["budget_satisfied"] = json!(
        budget.calls <= MAX_FOCK_CALLS && budget.started.elapsed().as_secs_f64() <= MAX_SECONDS
    );
    output
}
