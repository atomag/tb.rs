// Convergence-state helpers, orbital assignment, and trace snapshots.
// Included into scf::driver to retain private zero-cost boundaries.

fn mixed_state_rmsd_between_wavefunctions(
    lhs: &ElectronicState,
    rhs: &ElectronicState,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> f64 {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for_each_mixed_state_segment(lhs, basis, nat, info, |_, values| {
        left.extend_from_slice(values);
    });
    for_each_mixed_state_segment(rhs, basis, nat, info, |_, values| {
        right.extend_from_slice(values);
    });
    assert_eq!(
        left.len(),
        right.len(),
        "mixed-state RMSD vector length mismatch"
    );
    let len = left.len();
    if len == 0 {
        return 0.0;
    }
    let sum_sq = left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| {
            let diff = a - b;
            diff * diff
        })
        .sum::<f64>();
    (sum_sq / len as f64).sqrt()
}

fn scf_convergence_status(
    energy_converged: bool,
    density_converged: bool,
    trah_active: bool,
    trah_orbital_state_converged: bool,
) -> ConvergenceStatus {
    let orbital_state_converged = if trah_active {
        trah_orbital_state_converged
    } else {
        density_converged
    };
    match (energy_converged, orbital_state_converged) {
        (true, true) => ConvergenceStatus::FullyConverged,
        (true, false) => ConvergenceStatus::EnergyConverged,
        (false, true) => ConvergenceStatus::DensityConverged,
        (false, false) => ConvergenceStatus::NotConverged,
    }
}

fn trah_scc_guard_allows_convergence(
    density_converged: bool,
    _delta_p: f64,
    _previous_delta_p: Option<f64>,
    _convergence_density: f64,
) -> bool {
    density_converged
}

fn trah_can_replace_diagonalization(
    trah_active: bool,
    _activated_this_macrocycle: bool,
    _zero_based_iteration: usize,
    _direct_molecular_trah_start: bool,
) -> bool {
    trah_active
}

impl TrahAoResponse for ScfAoSigmaResponse<'_> {
    fn response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        step: ArrayView1<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        let sigma_started = Instant::now();
        #[cfg(test)]
        increment_trah_ao_sigma_response_calls();
        let mut density_response = problem.density_response(step)?;
        let mut response_focks =
            self.response_focks_for_density_response(problem, &density_response)?;
        if self.temperature <= 0.0 {
            self.record_sigma_call(sigma_started);
            return Ok(response_focks);
        }

        for _ in 0..TRAH_OCCUPATION_RESPONSE_MAX_ITERS {
            let next_density_response = problem.density_response_with_response_focks(
                step,
                &response_focks,
                self.temperature,
            )?;
            let delta = max_density_response_delta(&density_response, &next_density_response)?;
            density_response = next_density_response;
            response_focks =
                self.response_focks_for_density_response(problem, &density_response)?;
            if delta <= TRAH_OCCUPATION_RESPONSE_DENSITY_TOL {
                break;
            }
        }
        self.record_sigma_call(sigma_started);
        Ok(response_focks)
    }
}

fn max_density_response_delta(lhs: &[Array2<f64>], rhs: &[Array2<f64>]) -> Result<f64> {
    if lhs.len() != rhs.len() {
        return Err(Error::InvalidInput(format!(
            "TRAH occupation-response density channel count mismatch: lhs={} rhs={}",
            lhs.len(),
            rhs.len()
        )));
    }
    let mut max_delta = 0.0_f64;
    for (spin, (left, right)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if left.dim() != right.dim() {
            return Err(Error::InvalidInput(format!(
                "TRAH occupation-response density channel {spin} shape mismatch: left {:?} right {:?}",
                left.dim(),
                right.dim()
            )));
        }
        for (a, b) in left.iter().zip(right.iter()) {
            let diff = (a - b).abs();
            if !diff.is_finite() {
                return Err(Error::Numerical(
                    "TRAH occupation-response density update produced a non-finite value"
                        .to_string(),
                ));
            }
            max_delta = max_delta.max(diff);
        }
    }
    Ok(max_delta)
}

// This is a startup representation check, not an SCF acceptance tolerance.
// Charge-only guesses have no coherent orbital projector and must be
// diagonalized once before an orbital optimizer may replace the eigensolve.
fn initial_orbital_reference_is_coherent(
    wfn: &ElectronicState,
    overlap: &Array2<f64>,
) -> Result<bool> {
    let reference = capture_orbital_update_reference(wfn)?;
    if wfn.density.len() != wfn.nspin {
        return Err(Error::InvalidInput(
            "initial orbital-reference density channel mismatch".into(),
        ));
    }
    for spin in 0..wfn.nspin {
        let c = &reference.coefficients[spin];
        let density = &wfn.density[spin];
        let occ = &reference.occupations[spin];
        if overlap.dim() != (c.nrows(), c.nrows())
            || density.dim() != overlap.dim()
            || !c
                .iter()
                .chain(density.iter())
                .chain(occ.iter())
                .chain(overlap.iter())
                .all(|v| v.is_finite())
        {
            return Err(Error::InvalidInput(
                "invalid initial orbital-reference dimensions or values".into(),
            ));
        }
        let mut weighted = c.clone();
        for (col, &value) in occ.iter().enumerate() {
            let value = if value.abs() > crate::electronic::OCC_TAIL_CUTOFF {
                value
            } else {
                0.0
            };
            weighted.column_mut(col).mapv_inplace(|v| v * value);
        }
        let reconstructed = weighted.dot(&c.t());
        if reconstructed
            .iter()
            .zip(density.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8)
        {
            return Ok(false);
        }
        let metric = c.t().dot(&overlap.dot(c));
        for i in 0..metric.nrows() {
            for j in 0..metric.ncols() {
                let expected = if i == j { 1.0 } else { 0.0 };
                if (metric[[i, j]] - expected).abs() > 1e-8 {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

fn capture_orbital_update_reference(wfn: &ElectronicState) -> Result<OrbitalUpdateReference> {
    let nspin = wfn.nspin.max(1);
    if !matches!(wfn.nspin, 1 | 2) {
        return Err(Error::InvalidInput(format!(
            "orbital update requires one or two spin channels, got {}",
            wfn.nspin
        )));
    }
    if wfn.coeff.len() != nspin || wfn.emo.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-update reference channel mismatch: nspin={nspin}, coefficients={}, energies={}",
            wfn.coeff.len(),
            wfn.emo.len()
        )));
    }
    if wfn.focc.len() != wfn.raw_spin_channels() {
        return Err(Error::InvalidInput(format!(
            "orbital-update occupation-channel mismatch: got {}, expected {}",
            wfn.focc.len(),
            wfn.raw_spin_channels()
        )));
    }
    let mut occupations = Vec::with_capacity(nspin);
    for ispin in 0..nspin {
        let occupation = wfn.logical_occupation(ispin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "orbital-update reference is missing logical occupation channel {ispin}"
            ))
        })?;
        if occupation.len() != wfn.coeff[ispin].ncols() || occupation.len() != wfn.emo[ispin].len()
        {
            return Err(Error::InvalidInput(format!(
                "orbital-update channel {ispin} length mismatch: occupations={}, coefficient columns={}, energies={}",
                occupation.len(),
                wfn.coeff[ispin].ncols(),
                wfn.emo[ispin].len()
            )));
        }
        occupations.push(occupation);
    }
    Ok(OrbitalUpdateReference {
        coefficients: wfn.coeff.clone(),
        energies: wfn.emo.clone(),
        occupations,
        raw_occupations: wfn.focc.clone(),
    })
}

fn assign_rotated_orbital_update(
    wfn: &mut ElectronicState,
    rotated_coefficients: Vec<Array2<f64>>,
    orbital_energies: Vec<Array1<f64>>,
) -> Result<()> {
    let nspin = wfn.nspin.max(1);
    if wfn.coeff.len() != nspin
        || wfn.emo.len() != nspin
        || rotated_coefficients.len() != nspin
        || orbital_energies.len() != nspin
    {
        return Err(Error::InvalidInput(format!(
            "rotated orbital-update channel mismatch: nspin={nspin}, coefficients={}, energies={}, rotated coefficients={}, rotated energies={}",
            wfn.coeff.len(),
            wfn.emo.len(),
            rotated_coefficients.len(),
            orbital_energies.len()
        )));
    }
    for ispin in 0..nspin {
        if rotated_coefficients[ispin].dim() != wfn.coeff[ispin].dim() {
            return Err(Error::InvalidInput(format!(
                "rotated coefficient channel {ispin} has dimension {:?}, expected {:?}",
                rotated_coefficients[ispin].dim(),
                wfn.coeff[ispin].dim()
            )));
        }
        if orbital_energies[ispin].len() != wfn.emo[ispin].len() {
            return Err(Error::InvalidInput(format!(
                "rotated orbital-energy channel {ispin} has length {}, expected {}",
                orbital_energies[ispin].len(),
                wfn.emo[ispin].len()
            )));
        }
        wfn.coeff[ispin].assign(&rotated_coefficients[ispin]);
        wfn.emo[ispin].assign(&orbital_energies[ispin]);
    }
    Ok(())
}

fn assign_orbital_update_occupations(
    wfn: &mut ElectronicState,
    occupations: &[Array1<f64>],
) -> Result<()> {
    let raw_channels = wfn.raw_spin_channels();
    if wfn.focc.len() != raw_channels || occupations.len() != raw_channels {
        return Err(Error::InvalidInput(format!(
            "orbital-update raw occupation-channel mismatch: expected={raw_channels}, stored={}, supplied={}",
            wfn.focc.len(),
            occupations.len()
        )));
    }
    // Validate the whole snapshot before mutating any channel. A malformed beta
    // channel must not leave a partially restored alpha occupation behind.
    for ispin in 0..raw_channels {
        if occupations[ispin].len() != wfn.focc[ispin].len()
            || occupations[ispin].iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "orbital-update raw occupation channel {ispin} has invalid length or nonfinite values"
            )));
        }
    }
    for (target, source) in wfn.focc.iter_mut().zip(occupations) {
        target.assign(source);
    }
    Ok(())
}

fn clone_fock_trace_snapshot(focks: &[Array2<f64>], nspin: usize) -> Vec<Array2<f64>> {
    focks
        .iter()
        .take(nspin.max(1))
        .map(|matrix| {
            let mut cloned = matrix.clone();
            symmetrize_fock_storage(&mut cloned);
            cloned
        })
        .collect()
}

fn clone_raw_h1_delta_trace_snapshot(
    focks: &[Array2<f64>],
    h0: &Array2<f64>,
    nspin: usize,
) -> Vec<Array2<f64>> {
    clone_fock_trace_snapshot(focks, nspin)
        .into_iter()
        .map(|fock| {
            if fock.dim() == h0.dim() {
                fock - h0
            } else {
                fock
            }
        })
        .collect()
}

fn should_apply_initial_magnetic_moment_seed(
    reused_in_memory_restart: bool,
    initial_guess: &InitialGuess,
) -> bool {
    !reused_in_memory_restart && !matches!(initial_guess, InitialGuess::Restart { .. })
}
