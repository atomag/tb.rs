//! Independent full-functional qualification, paid only at explicit root gates.
use super::*;
use nalgebra::DMatrix;

pub(super) fn certify(
    calc: &GxtbCalculation,
    energy: &EnergyResult,
    method: &Gxtb,
    options: &ScfOptions,
    restart_budget: usize,
    work: &mut CpuRootWork,
) -> Result<CpuRootCertificate> {
    if ![energy.total, energy.electronic, energy.pre_scf].iter().all(|v| v.is_finite()) {
        return Err(Error::Numerical(format!(
            "root SCF contains nonfinite energy after {} iterations: total={:e}, electronic={:e}, pre_scf={:e}",
            energy.convergence.iterations, energy.total, energy.electronic, energy.pre_scf)));
    }
    if !energy.convergence.converged {
        return Err(Error::Numerical(format!(
            "finite root SCF failed to converge after {} iterations: total={:.17e} Ha, required energy_change<{:e} Ha and Fock_rms<{:e} Ha",
            energy.convergence.iterations, energy.total, options.energy_threshold, options.density_threshold)));
    }
    let state = physical_checks(calc, options, work)?;
    let seed = calc
        .state()?
        .ok_or_else(|| Error::InvalidInput("missing qualified state".into()))?;
    work.restart_preparations += 1;
    let mut restart_calc = method.clone().prepare(calc.structure().clone())?;
    restart_calc.replace_state(seed.clone())?;
    let terminal = Arc::new(Mutex::new(None::<ScfProgress>));
    let capture = terminal.clone();
    let callback = options.scf_progress.clone();
    let mut controls = options.clone();
    controls.gxtb_periodic_pulay = None;
    controls.max_iterations = restart_budget.min(options.max_iterations);
    controls.scf_progress = Some(ScfProgressCallback::new(move |row| {
        *capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(row);
        if let Some(callback) = &callback {
            callback.emit(row);
        }
    }));
    let result = restart_calc.energy(&controls);
    let last = *terminal
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    work.restart_cycles += result
        .as_ref()
        .map(|v| v.convergence.iterations)
        .unwrap_or_else(|_| last.map_or(0, |v| v.iteration));
    let result = result?;
    let row =
        last.ok_or_else(|| Error::Numerical("restart lacks terminal convergence evidence".into()))?;
    let energy_error = (result.total - energy.total).abs();
    if !result.convergence.converged
        || !energy_error.is_finite()
        || energy_error > options.energy_threshold
        || !row.delta_e.is_finite()
        || row.delta_e.abs() >= options.energy_threshold
        || !row.density_rmsd.is_finite()
        || row.density_rmsd < 0.0
        || row.density_rmsd >= options.density_threshold
        || row.iteration != result.convergence.iterations
        || row.electronic_temperature != 0.0
        || row.energy.to_bits() != result.electronic.to_bits()
    {
        return Err(Error::Numerical(format!(
            "independent restart failed: energy_error={energy_error:e}, dE={:e}, Fock={:e}",
            row.delta_e, row.density_rmsd
        )));
    }
    let restart = physical_checks(&restart_calc, options, work)?;
    let repeated = restart_calc
        .state()?
        .ok_or_else(|| Error::InvalidInput("missing restart state".into()))?;
    if seed.nspin != repeated.nspin || seed.nel != repeated.nel || seed.focc != repeated.focc {
        return Err(Error::Numerical(
            "independent restart changed the population sector".into(),
        ));
    }
    let overlap = calc.overlap()?;
    let n = overlap.nrows();
    let s = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
    let l = s
        .cholesky()
        .ok_or_else(|| Error::Numerical("root overlap is not positive definite".into()))?
        .l();
    let mut density_error = 0.0_f64;
    for spin in 0..seed.nspin {
        let delta = DMatrix::from_fn(n, n, |i, j| {
            repeated.density[spin][[i, j]] - seed.density[spin][[i, j]]
        });
        let error = (l.transpose() * delta * &l).norm();
        if !error.is_finite() {
            return Err(Error::Numerical(
                "nonfinite restart density comparison".into(),
            ));
        }
        density_error = density_error.max(error);
    }
    if !density_error.is_finite() || density_error >= CPU_ROOT_PHYSICAL_TOLERANCE {
        return Err(Error::Numerical(format!(
            "restart left the qualified density branch: {density_error:e}"
        )));
    }
    Ok(CpuRootCertificate {
        energy_threshold: options.energy_threshold,
        fock_threshold: options.density_threshold,
        physical_tolerance: CPU_ROOT_PHYSICAL_TOLERANCE,
        real_stability: CpuRealStabilityStatus::NotAssessed,
        state,
        restart,
        restart_cycles: result.convergence.iterations,
        restart_energy_error: energy_error,
        restart_density_error: density_error,
        terminal_energy_change: row.delta_e.abs(),
        terminal_fock_rms: row.density_rmsd,
        sealed: (),
    })
}

// A spectral projector is unique only for an isolated eigenvalue cluster.
// When a zero-temperature Aufbau frontier cuts an unresolved degeneracy,
// the eigensolver may rotate its eigenvectors arbitrarily inside that cluster.
// Test the actual density projected into the degenerate eigenspace, while
// retaining the strict cross-cluster projector, physical commutator, density
// representation, and electron-count certificates.
fn spectral_occupation_projector_error(
    eigenvalues: &nalgebra::DVector<f64>,
    eigenvectors: &DMatrix<f64>,
    order: &[usize],
    occupation: &[f64],
    metric_density: &DMatrix<f64>,
    spectral_tolerance: f64,
) -> Result<f64> {
    let n = eigenvalues.len();
    if n == 0 || eigenvectors.shape() != (n, n)
        || metric_density.shape() != (n, n) || order.len() != n
        || occupation.len() != n || !spectral_tolerance.is_finite()
        || spectral_tolerance < 0.0
    {
        return Err(Error::InvalidInput("invalid degenerate frontier projector dimensions".into()));
    }
    let mut target = DMatrix::<f64>::zeros(n, n);
    let mut first = 0;
    while first < n {
        let mut end = first + 1;
        while end < n
            && (eigenvalues[order[end]] - eigenvalues[order[first]]).abs()
                <= spectral_tolerance
        {
            end += 1;
        }
        let mixed = (first + 1..end).any(|rank| {
            (occupation[rank] - occupation[first]).abs() > CPU_ROOT_PHYSICAL_TOLERANCE
        });
        if mixed {
            let block = DMatrix::from_fn(n, end - first, |row, col| {
                eigenvectors[(row, order[first + col])]
            });
            let density_in_block = block.transpose() * metric_density * &block;
            target += &block * density_in_block * block.transpose();
        } else {
            for rank in first..end {
                let column = eigenvectors.column(order[rank]);
                target += occupation[rank] * column * column.transpose();
            }
        }
        first = end;
    }
    let error = (target - metric_density).norm();
    if !error.is_finite() {
        return Err(Error::Numerical("nonfinite degenerate frontier projector".into()));
    }
    Ok(error)
}

pub(super) fn physical_checks(
    calc: &GxtbCalculation,
    options: &ScfOptions,
    work: &mut CpuRootWork,
) -> Result<Vec<CpuRootSpinCheck>> {
    let state = calc
        .state()?
        .ok_or_else(|| Error::InvalidInput("root has no density".into()))?;
    if state.kt != 0.0
        || !matches!(state.nspin, 1 | 2)
        || state.nel.len() != 2
        || state.nel.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(Error::InvalidInput(
            "invalid CPU root temperature or populations".into(),
        ));
    }
    work.physical_fock_checks += 1;
    let ledger = calc.fixed_density_full_ledger(state, options)?;
    let overlap = &ledger.matrices.overlap;
    let n = overlap.nrows();
    let focks = ledger
        .matrices
        .hamiltonian
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("physical root Fock is absent".into()))?;
    if n == 0
        || overlap.ncols() != n
        || overlap.iter().any(|v| !v.is_finite())
        || focks.len() != state.nspin
        || state.density.len() != state.nspin
        || state.coeff.len() != state.nspin
    {
        return Err(Error::InvalidInput(
            "invalid physical root matrix layout".into(),
        ));
    }
    let s = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
    let l = s
        .clone()
        .cholesky()
        .ok_or_else(|| Error::Numerical("root overlap is not positive definite".into()))?
        .l();
    let x = l
        .transpose()
        .try_inverse()
        .ok_or_else(|| Error::Numerical("root overlap factor is singular".into()))?;
    let mut checks = Vec::with_capacity(state.nspin);
    for spin in 0..state.nspin {
        let occ = state
            .logical_occupation(spin)
            .ok_or_else(|| Error::InvalidInput("missing logical root occupation channel".into()))?;
        for a in [&focks[spin], &state.density[spin], &state.coeff[spin]] {
            if a.dim() != (n, n) || a.iter().any(|v| !v.is_finite()) {
                return Err(Error::Numerical("invalid/nonfinite root matrices".into()));
            }
        }
        let max_occ = if state.nspin == 1 { 2.0 } else { 1.0 };
        if occ.len() != n
            || occ
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0 || *v > max_occ)
        {
            return Err(Error::Numerical("invalid root occupations".into()));
        }
        let f = DMatrix::from_fn(n, n, |i, j| focks[spin][[i, j]]);
        let p = DMatrix::from_fn(n, n, |i, j| state.density[spin][[i, j]]);
        let c = DMatrix::from_fn(n, n, |i, j| state.coeff[spin][[i, j]]);
        let whitened = x.transpose() * &f * &x;
        if whitened.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite whitened Fock".into()));
        }
        let eig = super::spectral::checked_spectrum(&whitened)?;
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        let minimum_frontier_gap = (1..n)
            .filter(|&rank| (occ[rank-1]-occ[rank]).abs() > CPU_ROOT_PHYSICAL_TOLERANCE)
            .map(|rank| eig.eigenvalues[order[rank]]-eig.eigenvalues[order[rank-1]])
            .fold(f64::INFINITY, f64::min);
        let mut represented = DMatrix::zeros(n, n);
        for rank in 0..n {
            if occ[rank] != 0.0 {
                let column = c.column(rank);
                represented += occ[rank] * column * column.transpose();
            }
        }
        let comm = &f * &p * &s - &s * &p * &f;
        if comm.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite physical commutator".into()));
        }
        let commutator_max = comm.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let spectral_tolerance = 8.0 * eig.residual_norm
            + 16.0 * f64::EPSILON * whitened.norm();
        let metric_density = l.transpose() * &p * &l;
        let projector_error = spectral_occupation_projector_error(
            &eig.eigenvalues, &eig.eigenvectors, &order,
            occ.as_slice().ok_or_else(|| Error::InvalidInput(
                "noncontiguous logical root occupation".into()))?,
            &metric_density, spectral_tolerance,
        )?;
        let representation_error = (l.transpose() * (represented - &p) * &l).norm();
        let target_electrons = if state.nspin == 1 {
            state.nel.iter().sum()
        } else {
            state.nel[spin]
        };
        let electron_error = ((&p * &s).trace() - target_electrons).abs();
        if [
            commutator_max,
            projector_error,
            representation_error,
            electron_error,
        ]
        .iter()
        .any(|v| !v.is_finite())
            || commutator_max >= CPU_ROOT_PHYSICAL_TOLERANCE
            || projector_error >= CPU_ROOT_PHYSICAL_TOLERANCE
            || representation_error >= CPU_ROOT_PHYSICAL_TOLERANCE
            || electron_error >= 1e-10
        {
            let metric_error = (c.transpose()*&s*&c-DMatrix::identity(n,n)).norm();
            let overlap_spectrum = super::spectral::checked_spectrum(&s)?.eigenvalues;
            let overlap_min = overlap_spectrum.min();
            let overlap_max = overlap_spectrum.max();
            return Err(Error::Numerical(format!("unqualified spin {spin}: commutator={commutator_max:e} projector={projector_error:e} representation={representation_error:e} particle={electron_error:e} minimum_frontier_gap_hartree={minimum_frontier_gap:e} coefficient_metric_error={metric_error:e} overlap_min={overlap_min:e} overlap_max={overlap_max:e}")));
        }
        checks.push(CpuRootSpinCheck {
            spin,
            commutator_max,
            projector_error,
            representation_error,
            electron_error,
        });
    }
    Ok(checks)
}

#[cfg(test)]
mod degenerate_frontier_tests {
    use super::*;
    use nalgebra::DVector;

    #[test]
    fn exactly_degenerate_frontier_is_rotation_invariant() {
        let values = DVector::from_vec(vec![-2.0, 0.0, 0.0, 1.0]);
        let orbitals = DMatrix::<f64>::identity(4, 4);
        let order = [0, 1, 2, 3];
        let occupation = [1.0, 1.0, 0.0, 0.0];
        let (co, si) = (0.37_f64.cos(), 0.37_f64.sin());
        let occupied = DVector::from_vec(vec![0.0, co, si, 0.0]);
        let ground = DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let density = &ground * ground.transpose() + &occupied * occupied.transpose();
        let error = spectral_occupation_projector_error(
            &values, &orbitals, &order, &occupation, &density, 1e-13,
        ).unwrap();
        assert!(error < 1e-14, "degenerate rotation error {error:e}");

        // The same rotation across a resolved gap remains unqualified.
        let split = DVector::from_vec(vec![-2.0, 0.0, 1e-5, 1.0]);
        let error = spectral_occupation_projector_error(
            &split, &orbitals, &order, &occupation, &density, 1e-13,
        ).unwrap();
        assert!(error > 0.1, "resolved frontier must reject the rotated density");

        // Adjacent gaps below tolerance cannot merge a wider resolved band.
        let staircase = DVector::from_vec(vec![-2.0, 0.0, 6e-6, 12e-6]);
        let across = DVector::from_vec(vec![0.0, co, 0.0, si]);
        let staircase_density = &ground * ground.transpose() + &across * across.transpose();
        let error = spectral_occupation_projector_error(
            &staircase, &orbitals, &order, &occupation, &staircase_density, 7e-6,
        ).unwrap();
        assert!(error > 0.1, "unresolved adjacent gaps must not merge a resolved interval");
    }

    #[test]
    fn projector_retains_cross_cluster_and_population_checks() {
        let values = DVector::from_vec(vec![-2.0, 0.0, 0.0, 1.0]);
        let orbitals = DMatrix::<f64>::identity(4, 4);
        let order = [0, 1, 2, 3];
        let occupation = [1.0, 1.0, 0.0, 0.0];
        let mut density = DMatrix::zeros(4, 4);
        density[(0, 0)] = 1.0;
        density[(1, 1)] = 1.0;
        density[(1, 3)] = 0.2;
        density[(3, 1)] = 0.2;
        let error = spectral_occupation_projector_error(
            &values, &orbitals, &order, &occupation, &density, 1e-13,
        ).unwrap();
        assert!(error > 0.25, "cross-gap coherence must remain visible");
        assert!(spectral_occupation_projector_error(
            &values, &orbitals, &order, &occupation, &density, f64::NAN,
        ).is_err());
    }
}
