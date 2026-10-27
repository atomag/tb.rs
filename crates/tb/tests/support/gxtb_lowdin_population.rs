//! Read-only symmetric Lowdin populations on the original AO basis.
//!
//! For S = U diag(s) U^T, X = S^(-1/2) defines orthonormal AOs and
//! X^(-1) P X^(-T) = S^(1/2) P S^(1/2) is their density. Its diagonal
//! gives this population partition; the model still uses Mulliken populations.
//! Primary implementation references (accessed 2026-10-09):
//! https://pyscf.org/_modules/pyscf/lo/orth.html (lowdin)
//! https://pyscf.org/_modules/pyscf/scf/hf.html (orthogonal-density transformation)
//! This is plain symmetric Lowdin, without pre-orthogonalization or meta-Lowdin.
//!
//! Unlike basis::lowdin_orthogonalization, this diagnostic never discards overlap
//! eigenvectors. An unresolved positive metric is an explicit failure. Both S and
//! the orthogonal densities use tb::lapack's checked-in pure-Rust eigensolver,
//! with residuals independently checked here. Population bounds do not establish
//! an SCF minimum, chemical validity, or a reliable voltage.

use mctc::io::Structure;
use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use tb::electronic::ElectronicState;

const SYMMETRY_TOLERANCE: f64 = 1e-12;
const EIGENSYSTEM_TOLERANCE: f64 = 1e-10;
const TRACE_TOLERANCE: f64 = 1e-8;
const OCCUPATION_TOLERANCE: f64 = 1e-8;

struct Eigensystem {
    values: Array1<f64>,
    vectors: Array2<f64>,
    residual_absmax: f64,
    relative_residual: f64,
    orthogonality_absmax: f64,
    orthogonality_norm_bound: f64,
    symmetry_absmax: f64,
}

fn absmax(matrix: &Array2<f64>) -> f64 {
    matrix.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn frobenius_norm(matrix: &Array2<f64>) -> f64 {
    matrix
        .iter()
        .fold(0.0_f64, |norm, &value| norm.hypot(value))
}

fn infinity_norm(matrix: &Array2<f64>) -> f64 {
    matrix
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

fn symmetric_finite(matrix: &Array2<f64>, label: &str) -> Result<f64, String> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n || matrix.iter().any(|x| !x.is_finite()) {
        return Err(format!("{label}: expected a nonempty finite square matrix"));
    }
    let mut error = 0.0_f64;
    for i in 0..n {
        for j in 0..i {
            error = error.max((matrix[[i, j]] - matrix[[j, i]]).abs());
        }
    }
    if error > SYMMETRY_TOLERANCE * absmax(matrix).max(1.0) {
        return Err(format!(
            "{label}: nonsymmetric matrix, absmax residual {error:.16e}"
        ));
    }
    Ok(error)
}

fn checked_eigensystem(matrix: &Array2<f64>, label: &str) -> Result<Eigensystem, String> {
    let symmetry_absmax = symmetric_finite(matrix, label)?;
    let n = matrix.nrows();
    let scale = infinity_norm(matrix).max(1.0);
    if !scale.is_finite() {
        return Err(format!("{label}: nonfinite matrix norm"));
    }
    let (values, vectors) = tb::lapack::eigenvalues_eigenvectors(matrix)
        .map_err(|error| format!("{label}: eigensolver failed: {error}"))?;
    if values.len() != n
        || vectors.dim() != (n, n)
        || values.iter().chain(vectors.iter()).any(|x| !x.is_finite())
    {
        return Err(format!(
            "{label}: eigensolver returned invalid shapes or nonfinite values"
        ));
    }
    let product = matrix.dot(&vectors);
    let gram = vectors.t().dot(&vectors);
    if product.iter().chain(gram.iter()).any(|x| !x.is_finite()) {
        return Err(format!("{label}: nonfinite eigensystem residual products"));
    }
    let mut residual_absmax = 0.0_f64;
    let mut orthogonality_absmax = 0.0_f64;
    let mut orthogonality_norm_bound = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            residual_absmax =
                residual_absmax.max((product[[i, j]] - vectors[[i, j]] * values[j]).abs());
            let expected = if i == j { 1.0 } else { 0.0 };
            let error = gram[[i, j]] - expected;
            orthogonality_absmax = orthogonality_absmax.max(error.abs());
            orthogonality_norm_bound = orthogonality_norm_bound.hypot(error);
        }
    }
    let relative_residual = residual_absmax / scale;
    if !relative_residual.is_finite()
        || relative_residual > EIGENSYSTEM_TOLERANCE
        || !orthogonality_absmax.is_finite()
        || orthogonality_absmax > EIGENSYSTEM_TOLERANCE
    {
        return Err(format!(
            "{label}: unresolved eigensystem, relative residual {relative_residual:.16e}, orthogonality {orthogonality_absmax:.16e}"
        ));
    }
    Ok(Eigensystem {
        values,
        vectors,
        residual_absmax,
        relative_residual,
        orthogonality_absmax,
        orthogonality_norm_bound,
        symmetry_absmax,
    })
}

// For R = V sqrt(Lambda) V^T and delta >= ||V^T V-I||_2, delta < 1,
// lambda_min(R^2) >= lambda_min(Lambda) (1-delta)^2. Weyl's bound then
// subtracts ||R^2-S||_2. Frobenius norms bound both operator norms here.
// This ties positive definiteness to the observed backward error instead of
// assuming that a positive approximate eigenvalue has a resolved sign.
fn positive_metric_lower_bound(
    min_eigenvalue: f64,
    orthogonality_norm_bound: f64,
    reconstruction_norm_bound: f64,
    rounding_floor: f64,
) -> Result<f64, String> {
    let lower_bound =
        min_eigenvalue * (1.0 - orthogonality_norm_bound).powi(2) - reconstruction_norm_bound;
    if !lower_bound.is_finite() || orthogonality_norm_bound >= 1.0 || lower_bound <= rounding_floor
    {
        return Err(format!(
            "overlap: positive metric unresolved by observed backward error; eigenvalue lower bound {lower_bound:.16e}, reconstruction norm bound {reconstruction_norm_bound:.16e}, orthogonality norm bound {orthogonality_norm_bound:.16e}, rounding floor {rounding_floor:.16e}; no directions discarded"
        ));
    }
    Ok(lower_bound)
}

fn bounds(values: &[f64], cap: f64) -> Value {
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    json!({
        "min": min, "max": max, "upper_bound": cap,
        "lower_violation": (-min).max(0.0),
        "upper_violation": (max - cap).max(0.0),
        "within_tolerance": min >= -OCCUPATION_TOLERANCE
            && max <= cap + OCCUPATION_TOLERANCE
    })
}

fn summary(values: &[f64]) -> Value {
    json!({
        "min": values.iter().copied().fold(f64::INFINITY, f64::min),
        "max": values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "mean": values.iter().sum::<f64>() / values.len() as f64,
        "sum": values.iter().sum::<f64>()
    })
}

fn try_report(
    structure: &Structure,
    state: &ElectronicState,
    overlap: &Array2<f64>,
) -> Result<Value, String> {
    let n = overlap.nrows();
    let nat = structure.natoms;
    if nat == 0
        || structure.elements.len() != nat
        || state.n0at.len() != nat
        || state.ao_to_atom.len() != n
        || state.ao_to_shell.len() != n
        || state.n0sh.len() != state.shell_to_atom.len()
        || !matches!(state.nspin, 1 | 2)
        || state.density.len() != state.nspin
        || state.nel.len() != 2
        || state.nel.iter().any(|x| !x.is_finite() || *x < 0.0)
        || !state.nocc.is_finite()
        || state.nocc < 0.0
        || state
            .n0at
            .iter()
            .chain(state.n0sh.iter())
            .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err("invalid atom/reference/AO shapes, spin convention, or electron target".into());
    }
    let raw_target_electrons = state.nel.iter().sum::<f64>();
    if !raw_target_electrons.is_finite() {
        return Err("nonfinite sum of raw alpha/beta electron targets".into());
    }
    let raw_target_error = (raw_target_electrons - state.nocc).abs();
    let raw_targets_consistent = raw_target_error <= TRACE_TOLERANCE * state.nocc.abs().max(1.0);
    let mut reference_by_atom = vec![0.0; nat];
    for (shell, &atom) in state.shell_to_atom.iter().enumerate() {
        if atom >= nat {
            return Err(format!("shell {shell}: atom mapping out of range"));
        }
        reference_by_atom[atom] += state.n0sh[shell];
    }
    for (atom, (&actual, &expected)) in reference_by_atom.iter().zip(&state.n0at).enumerate() {
        if (actual - expected).abs() > TRACE_TOLERANCE {
            return Err(format!("atom {atom}: shell references disagree with n0at"));
        }
    }
    let mut ao_count_by_atom = vec![0_usize; nat];
    for ao in 0..n {
        let atom = state.ao_to_atom[ao];
        let shell = state.ao_to_shell[ao];
        if atom >= nat || state.shell_to_atom.get(shell) != Some(&atom) {
            return Err(format!("AO {ao}: inconsistent AO/shell/atom mapping"));
        }
        ao_count_by_atom[atom] += 1;
    }
    if ao_count_by_atom.contains(&0) {
        return Err("atom without mapped AOs".into());
    }

    let metric = checked_eigensystem(overlap, "overlap")?;
    let min_eigenvalue = metric.values.iter().copied().fold(f64::INFINITY, f64::min);
    let max_eigenvalue = metric
        .values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    // This rounding-scale resolution gate changes no eigenvalue or model threshold.
    let positive_resolution_floor =
        64.0 * f64::EPSILON * n as f64 * infinity_norm(overlap).max(1.0);
    if min_eigenvalue <= positive_resolution_floor {
        return Err(format!(
            "overlap: positive metric unresolved; min eigenvalue {min_eigenvalue:.16e}, numerical floor {positive_resolution_floor:.16e}; no directions discarded"
        ));
    }
    let condition_number = max_eigenvalue / min_eigenvalue;
    let mut square_root = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let weight = metric.values[k].sqrt();
        for i in 0..n {
            for j in 0..n {
                square_root[[i, j]] += metric.vectors[[i, k]] * weight * metric.vectors[[j, k]];
            }
        }
    }
    let square_root_symmetry = symmetric_finite(&square_root, "overlap square root")?;
    let square_root_residual = square_root.dot(&square_root) - overlap;
    if square_root_residual.iter().any(|x| !x.is_finite()) {
        return Err("overlap square root: nonfinite reconstruction residual".into());
    }
    let square_root_error = absmax(&square_root_residual);
    let square_root_relative_error = square_root_error / infinity_norm(overlap).max(1.0);
    if !square_root_relative_error.is_finite() || square_root_relative_error > EIGENSYSTEM_TOLERANCE
    {
        return Err(format!(
            "overlap square root: reconstruction residual {square_root_relative_error:.16e}"
        ));
    }

    let reconstruction_norm_bound = frobenius_norm(&square_root_residual);
    let min_eigenvalue_lower_bound = positive_metric_lower_bound(
        min_eigenvalue,
        metric.orthogonality_norm_bound,
        reconstruction_norm_bound,
        positive_resolution_floor,
    )?;

    let cap = if state.nspin == 1 { 2.0 } else { 1.0 };
    let mut channels = Vec::with_capacity(state.nspin);
    let mut lowdin_atoms_by_spin = Vec::with_capacity(state.nspin);
    let mut ao_lowdin_total = vec![0.0; n];
    let mut ao_mulliken_total = vec![0.0; n];
    let mut electrons_by_spin = Vec::with_capacity(state.nspin);
    let mut all_pauli_bounds = true;
    let mut all_channel_counts_match = true;
    for (spin, density) in state.density.iter().enumerate() {
        if density.dim() != (n, n) {
            return Err(format!(
                "density channel {spin}: shape differs from overlap"
            ));
        }
        let density_symmetry = symmetric_finite(density, &format!("density channel {spin}"))?;
        let orthogonal_density = square_root.dot(density).dot(&square_root);
        let eigen = checked_eigensystem(
            &orthogonal_density,
            &format!("orthogonal density channel {spin}"),
        )?;
        let diagonal = orthogonal_density.diag().to_vec();
        let mut mulliken = vec![0.0; n];
        let mut atom_electrons = vec![0.0; nat];
        for i in 0..n {
            for j in 0..n {
                mulliken[i] += density[[i, j]] * overlap[[j, i]];
            }
            if !mulliken[i].is_finite() {
                return Err(format!(
                    "density channel {spin}: nonfinite scalar Mulliken contraction"
                ));
            }
            atom_electrons[state.ao_to_atom[i]] += diagonal[i];
            ao_lowdin_total[i] += diagonal[i];
            ao_mulliken_total[i] += mulliken[i];
        }
        let trace_ps = mulliken.iter().sum::<f64>();
        let trace_lowdin = diagonal.iter().sum::<f64>();
        let trace_error = (trace_ps - trace_lowdin).abs();
        let trace_limit = TRACE_TOLERANCE * trace_ps.abs().max(1.0);
        if !trace_error.is_finite() || trace_error > trace_limit {
            return Err(format!(
                "density channel {spin}: trace identity failed with error {trace_error:.16e}"
            ));
        }
        let channel_target = if state.nspin == 1 {
            raw_target_electrons
        } else {
            state.nel[spin]
        };
        let channel_target_error = (trace_lowdin - channel_target).abs();
        let channel_target_matches =
            channel_target_error <= TRACE_TOLERANCE * channel_target.abs().max(1.0);
        all_channel_counts_match &= channel_target_matches;
        let eigenoccupation_bounds = bounds(&eigen.values.to_vec(), cap);
        all_pauli_bounds &= eigenoccupation_bounds["within_tolerance"] == true;
        channels.push(json!({
            "density_channel":spin,
            "label":if state.nspin == 1 { "spin_sum" } else if spin == 0 { "alpha" } else { "beta" },
            "ao_lowdin_electrons":diagonal,
            "ao_mulliken_electrons_scalar":mulliken,
            "ao_diagonal_bounds":bounds(&diagonal, cap),
            "orthogonal_density_eigenoccupation_bounds":eigenoccupation_bounds,
            "electron_count_trace_ps":trace_ps,
            "electron_count_lowdin_trace":trace_lowdin,
            "target_electrons":channel_target,
            "target_electron_abs_error":channel_target_error,
            "target_electron_count_matches":channel_target_matches,
            "trace_identity_abs_error":trace_error,
            "trace_identity_tolerance":trace_limit,
            "input_density_symmetry_absmax":density_symmetry,
            "orthogonal_density_symmetry_absmax":eigen.symmetry_absmax,
            "eigensolver_relative_residual":eigen.relative_residual,
            "eigenvector_orthogonality_absmax":eigen.orthogonality_absmax
        }));
        electrons_by_spin.push(trace_lowdin);
        lowdin_atoms_by_spin.push(atom_electrons);
    }
    let mut lowdin_atom_total = vec![0.0; nat];
    let mut mulliken_atom_total = vec![0.0; nat];
    for ao in 0..n {
        lowdin_atom_total[state.ao_to_atom[ao]] += ao_lowdin_total[ao];
        mulliken_atom_total[state.ao_to_atom[ao]] += ao_mulliken_total[ao];
    }
    let lowdin_charge = state
        .n0at
        .iter()
        .zip(&lowdin_atom_total)
        .map(|(reference, electrons)| reference - electrons)
        .collect::<Vec<_>>();
    let mulliken_charge = state
        .n0at
        .iter()
        .zip(&mulliken_atom_total)
        .map(|(reference, electrons)| reference - electrons)
        .collect::<Vec<_>>();
    let atom_spin = (state.nspin == 2).then(|| {
        lowdin_atoms_by_spin[0]
            .iter()
            .zip(&lowdin_atoms_by_spin[1])
            .map(|(alpha, beta)| alpha - beta)
            .collect::<Vec<_>>()
    });
    let atoms = (0..nat).map(|atom| json!({
        "atom":atom,"element":structure.elements[atom].symbol(),"ao_count":ao_count_by_atom[atom],
        "reference_valence_electrons":state.n0at[atom],
        "lowdin_electrons":lowdin_atom_total[atom],
        "lowdin_charge":lowdin_charge[atom],
        "mulliken_electrons_scalar":mulliken_atom_total[atom],
        "mulliken_charge_scalar":mulliken_charge[atom],
        "lowdin_minus_mulliken_charge":lowdin_charge[atom] - mulliken_charge[atom],
        "lowdin_electrons_by_density_channel":lowdin_atoms_by_spin.iter().map(|v|v[atom]).collect::<Vec<_>>(),
        "lowdin_spin_alpha_minus_beta":atom_spin.as_ref().map(|v|v[atom])
    })).collect::<Vec<_>>();
    let mut elements = serde_json::Map::new();
    for &element in &structure.elements {
        if elements.contains_key(element.symbol()) {
            continue;
        }
        let indices = structure
            .elements
            .iter()
            .enumerate()
            .filter_map(|(atom, &actual)| (actual == element).then_some(atom))
            .collect::<Vec<_>>();
        let collect = |values: &[f64]| indices.iter().map(|&atom| values[atom]).collect::<Vec<_>>();
        elements.insert(
            element.symbol().into(),
            json!({
                "atom_count":indices.len(),"atom_indices":indices,
                "lowdin_electrons":summary(&collect(&lowdin_atom_total)),
                "lowdin_charge":summary(&collect(&lowdin_charge)),
                "mulliken_electrons_scalar":summary(&collect(&mulliken_atom_total)),
                "mulliken_charge_scalar":summary(&collect(&mulliken_charge)),
                "lowdin_spin_alpha_minus_beta":atom_spin.as_ref().map(|v|summary(&collect(v)))
            }),
        );
    }
    let total_electrons = electrons_by_spin.iter().sum::<f64>();
    let target_error = (total_electrons - state.nocc).abs();
    let target_matches = target_error <= TRACE_TOLERANCE * state.nocc.abs().max(1.0);
    Ok(json!({
        "available":true,
        "status":if !all_pauli_bounds { "occupation_bound_violation" }
            else if !raw_targets_consistent { "electron_target_metadata_mismatch" }
            else if !target_matches { "electron_count_mismatch" }
            else if !all_channel_counts_match { "spin_electron_count_mismatch" }
            else { "available" },
        "overlap":{
            "eigenvalue_min":min_eigenvalue,"eigenvalue_max":max_eigenvalue,
            "condition_number":condition_number,"positive_resolution_floor":positive_resolution_floor,
            "symmetry_absmax":metric.symmetry_absmax,
            "eigensolver_residual_absmax":metric.residual_absmax,
            "eigensolver_relative_residual":metric.relative_residual,
            "eigenvector_orthogonality_absmax":metric.orthogonality_absmax,
            "eigenvector_orthogonality_norm_bound":metric.orthogonality_norm_bound,
            "positive_eigenvalue_lower_bound":min_eigenvalue_lower_bound,
            "square_root_symmetry_absmax":square_root_symmetry,
            "square_root_reconstruction_absmax":square_root_error,
            "square_root_reconstruction_relative_error":square_root_relative_error,
            "square_root_reconstruction_norm_bound":reconstruction_norm_bound,
            "discarded_eigenvectors":0
        },
        "density_channels":channels,
        "density_pauli_bounds_satisfied":all_pauli_bounds,
        "ao_lowdin_electrons_total":ao_lowdin_total,
        "ao_total_diagonal_bounds":bounds(&ao_lowdin_total, 2.0),
        "ao_to_atom":state.ao_to_atom,
        "atoms":atoms,"elements":elements,
        "reference_valence_electrons":state.n0at.iter().sum::<f64>(),
        "target_electrons":state.nocc,"total_lowdin_electrons":total_electrons,
        "target_electron_abs_error":target_error,"target_electron_count_matches":target_matches,
        "raw_alpha_beta_electron_targets":state.nel,
        "raw_electron_target_sum":raw_target_electrons,
        "raw_target_electron_abs_error":raw_target_error,
        "raw_electron_targets_consistent":raw_targets_consistent,
        "density_channel_electron_counts_match":all_channel_counts_match,
        "total_lowdin_charge":lowdin_charge.iter().sum::<f64>(),
        "total_mulliken_charge_scalar":mulliken_charge.iter().sum::<f64>(),
        "total_lowdin_spin_alpha_minus_beta":atom_spin.as_ref().map(|v|v.iter().sum::<f64>())
    }))
}

/// This report is optional and immutable; it never substitutes for SCF qualification.
pub(super) fn report(
    structure: &Structure,
    state: &ElectronicState,
    overlap: &Array2<f64>,
) -> Value {
    let mut output = match try_report(structure, state, overlap) {
        Ok(value) => value,
        Err(error) => json!({"available":false,"status":"unavailable","error":error}),
    };
    output["method"] = json!("symmetric_lowdin_original_ao");
    output["formula"] =
        json!("D_sigma = S^(1/2) P_sigma S^(1/2); q_A = n0at_A - sum_mu_in_A D_mu_mu");
    output["model_populations_changed"] = json!(false);
    output["physical_state_certified"] = json!(false);
    output["population_partition_is_basis_dependent"] = json!(true);
    output["ao_diagonal_bounds_alone_certify_pauli_admissibility"] = json!(false);
    output["tolerances"] = json!({
        "symmetry_scaled":SYMMETRY_TOLERANCE,
        "eigensystem_scaled":EIGENSYSTEM_TOLERANCE,
        "trace_scaled":TRACE_TOLERANCE,
        "occupation_absolute":OCCUPATION_TOLERANCE
    });
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::arr2;

    fn fixture() -> (Structure, ElectronicState, Array2<f64>) {
        // A mathematical two-AO Li/C reporting fixture, not a fitted g-xTB basis.
        let structure = Structure::new(
            vec![Element::Lithium, Element::C],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let mut state = ElectronicState::default();
        state.nocc = 2.0;
        state.nel = vec![1.0, 1.0];
        state.n0at = vec![1.0, 4.0];
        state.n0sh = state.n0at.clone();
        state.ao_to_atom = vec![0, 1];
        state.ao_to_shell = vec![0, 1];
        state.shell_to_atom = vec![0, 1];
        // S^(1/2) = [[2,1],[1,2]] / sqrt(5).
        // S^(-1/2) = sqrt(5) * [[2,-1],[-1,2]] / 3.
        // D = diag(2,0) gives this P without invoking any numerical eigensolver.
        state.density = vec![arr2(&[
            [40.0 / 9.0, -20.0 / 9.0],
            [-20.0 / 9.0, 10.0 / 9.0],
        ])];
        (structure, state, arr2(&[[1.0, 0.8], [0.8, 1.0]]))
    }

    fn close(value: &Value, expected: f64) {
        let actual = value.as_f64().unwrap();
        assert!(
            (actual - expected).abs() < 2e-12,
            "actual {actual:.16e}, expected {expected:.16e}"
        );
    }

    #[test]
    fn nonorthogonal_lowdin_distinguishes_a_mulliken_partition_artifact() {
        let (structure, state, overlap) = fixture();
        let original = state.density[0].clone();
        let actual = report(&structure, &state, &overlap);
        assert_eq!(actual["status"], "available", "{actual:#}");
        assert_eq!(actual["density_pauli_bounds_satisfied"], true);
        assert_eq!(state.density[0], original);
        close(&actual["overlap"]["eigenvalue_min"], 0.2);
        close(&actual["overlap"]["eigenvalue_max"], 1.8);
        close(&actual["overlap"]["condition_number"], 9.0);
        for key in [
            "eigensolver_relative_residual",
            "eigenvector_orthogonality_absmax",
            "square_root_reconstruction_relative_error",
        ] {
            assert!(actual["overlap"][key].as_f64().unwrap() < 2e-13);
        }
        close(&actual["ao_lowdin_electrons_total"][0], 2.0);
        close(&actual["ao_lowdin_electrons_total"][1], 0.0);
        close(
            &actual["density_channels"][0]["ao_mulliken_electrons_scalar"][0],
            8.0 / 3.0,
        );
        close(
            &actual["density_channels"][0]["ao_mulliken_electrons_scalar"][1],
            -2.0 / 3.0,
        );
        close(
            &actual["density_channels"][0]["electron_count_trace_ps"],
            2.0,
        );
        close(
            &actual["density_channels"][0]["electron_count_lowdin_trace"],
            2.0,
        );
        close(&actual["elements"]["Li"]["lowdin_charge"]["mean"], -1.0);
        close(&actual["elements"]["C"]["lowdin_charge"]["mean"], 4.0);
        close(&actual["total_lowdin_charge"], 3.0);
        assert_eq!(actual["physical_state_certified"], false);
    }

    #[test]
    fn unrestricted_lowdin_keeps_physical_spin_channels_and_unit_caps() {
        let (structure, mut state, overlap) = fixture();
        state.nspin = 2;
        state.nocc = 1.25;
        state.nel = vec![1.0, 0.25];
        state.nuhf = 0.75;
        state.density = vec![
            arr2(&[[20.0 / 9.0, -10.0 / 9.0], [-10.0 / 9.0, 5.0 / 9.0]]),
            arr2(&[[5.0 / 36.0, -10.0 / 36.0], [-10.0 / 36.0, 20.0 / 36.0]]),
        ];
        let actual = report(&structure, &state, &overlap);
        assert_eq!(actual["status"], "available", "{actual:#}");
        close(
            &actual["density_channels"][0]["electron_count_lowdin_trace"],
            1.0,
        );
        close(
            &actual["density_channels"][1]["electron_count_lowdin_trace"],
            0.25,
        );
        close(
            &actual["density_channels"][0]["ao_diagonal_bounds"]["upper_bound"],
            1.0,
        );
        close(
            &actual["density_channels"][1]["ao_diagonal_bounds"]["upper_bound"],
            1.0,
        );
        close(&actual["atoms"][0]["lowdin_spin_alpha_minus_beta"], 1.0);
        close(&actual["atoms"][1]["lowdin_spin_alpha_minus_beta"], -0.25);
        close(&actual["total_lowdin_spin_alpha_minus_beta"], 0.75);
        close(&actual["total_lowdin_electrons"], 1.25);
    }

    #[test]
    fn lowdin_rejects_spin_transfer_with_unchanged_total_density_and_pauli_bounds() {
        let (structure, mut state, overlap) = fixture();
        state.nspin = 2;
        state.nocc = 1.25;
        state.nel = vec![1.0, 0.25];
        state.nuhf = 0.75;
        let alpha = arr2(&[[20.0 / 9.0, -10.0 / 9.0], [-10.0 / 9.0, 5.0 / 9.0]]);
        let beta = arr2(&[[5.0 / 36.0, -10.0 / 36.0], [-10.0 / 36.0, 20.0 / 36.0]]);
        // Transfer 0.25 electron from alpha to beta in the first Lowdin AO.
        // D_total=diag(1,0.25) and both physical Pauli bounds stay unchanged.
        state.density = vec![&alpha * 0.75, &beta + &(&alpha * 0.25)];
        let actual = report(&structure, &state, &overlap);
        assert_eq!(actual["available"], true, "{actual:#}");
        assert_eq!(actual["status"], "spin_electron_count_mismatch");
        assert_eq!(actual["density_pauli_bounds_satisfied"], true);
        assert_eq!(actual["target_electron_count_matches"], true);
        assert_eq!(actual["raw_electron_targets_consistent"], true);
        assert_eq!(actual["density_channel_electron_counts_match"], false);
        close(&actual["ao_lowdin_electrons_total"][0], 1.0);
        close(&actual["ao_lowdin_electrons_total"][1], 0.25);
        for spin in 0..2 {
            close(
                &actual["density_channels"][spin]["target_electron_abs_error"],
                0.25,
            );
            assert_eq!(
                actual["density_channels"][spin]["target_electron_count_matches"],
                false
            );
        }

        // Independently reject inconsistent target metadata even when the
        // total density still agrees with nocc.
        state.nel = vec![1.0, 0.5];
        let wrong_targets = report(&structure, &state, &overlap);
        assert_eq!(wrong_targets["status"], "electron_target_metadata_mismatch");
        assert_eq!(wrong_targets["target_electron_count_matches"], true);
        close(&wrong_targets["raw_target_electron_abs_error"], 0.25);
    }

    #[test]
    fn lowdin_positive_metric_gate_resolves_the_observed_backward_error() {
        // An approximate positive eigensystem with lambda_min=1e-12 and
        // residual=2e-12 passes the global 1e-10 eigensystem tolerance, yet
        // cannot establish positivity of diag(-1e-12,1).
        let square_root = arr2(&[[1e-6, 0.0], [0.0, 1.0]]);
        let indefinite = arr2(&[[-1e-12, 0.0], [0.0, 1.0]]);
        let residual = square_root.dot(&square_root) - &indefinite;
        let rounding_floor = 64.0 * f64::EPSILON * 2.0 * infinity_norm(&indefinite);
        assert!(1e-12 > rounding_floor);
        assert!(frobenius_norm(&residual) < EIGENSYSTEM_TOLERANCE);
        assert!(
            positive_metric_lower_bound(1e-12, 0.0, frobenius_norm(&residual), rounding_floor,)
                .is_err()
        );
        // The same small eigenvalue is retained when the actual reconstruction
        // resolves its positive sign; no fixed overlap truncation is introduced.
        let definite = arr2(&[[1e-12, 0.0], [0.0, 1.0]]);
        let resolved = square_root.dot(&square_root) - &definite;
        let lower_bound =
            positive_metric_lower_bound(1e-12, 0.0, frobenius_norm(&resolved), rounding_floor)
                .unwrap();
        assert!(lower_bound > rounding_floor);
    }

    #[test]
    fn lowdin_spectrum_exposes_invalid_density_even_when_diagonal_bounds_pass() {
        let (structure, mut state, _) = fixture();
        state.density = vec![arr2(&[[1.0, 1.1], [1.1, 1.0]])];
        let actual = report(&structure, &state, &Array2::eye(2));
        assert_eq!(actual["available"], true, "{actual:#}");
        assert_eq!(actual["ao_total_diagonal_bounds"]["within_tolerance"], true);
        assert_eq!(actual["density_pauli_bounds_satisfied"], false);
        assert_eq!(actual["status"], "occupation_bound_violation");
        close(
            &actual["density_channels"][0]["orthogonal_density_eigenoccupation_bounds"]["min"],
            -0.1,
        );
        close(
            &actual["density_channels"][0]["orthogonal_density_eigenoccupation_bounds"]["max"],
            2.1,
        );
        // Preserve the invalid density as evidence; the report cannot repair it.
        assert_eq!(state.density[0][[0, 1]], 1.1);
    }

    #[test]
    fn lowdin_rejects_unresolved_metric_nonfinite_input_and_bad_mappings() {
        let (structure, mut state, overlap) = fixture();
        for invalid in [
            arr2(&[[1.0, 1.0], [1.0, 1.0]]),
            arr2(&[[1.0, 1.2], [1.2, 1.0]]),
            arr2(&[[1.0, 0.8], [0.7, 1.0]]),
            arr2(&[[1.0, f64::NAN], [f64::NAN, 1.0]]),
        ] {
            let actual = report(&structure, &state, &invalid);
            assert_eq!(actual["available"], false, "{actual:#}");
            assert_eq!(actual["physical_state_certified"], false);
        }
        state.nocc = 3.0;
        state.nel = vec![1.5, 1.5];
        let wrong_count = report(&structure, &state, &overlap);
        assert_eq!(wrong_count["status"], "electron_count_mismatch");
        close(&wrong_count["total_lowdin_electrons"], 2.0);
        state.nocc = 2.0;
        state.nel = vec![1.0, 1.0];
        state.ao_to_atom[1] = 0;
        assert_eq!(report(&structure, &state, &overlap)["available"], false);
        state.ao_to_atom[1] = 1;
        state.density[0][[0, 0]] = f64::NAN;
        assert_eq!(report(&structure, &state, &overlap)["available"], false);
    }
}
