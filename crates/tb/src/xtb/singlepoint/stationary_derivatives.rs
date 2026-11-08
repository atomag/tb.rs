// Immutable stationary-state derivative boundary.
// W = C f epsilon C^T = S^-1 F P at a stationary generalized eigenstate.
// Symmetrization removes only the checked residual-level antisymmetric part.
// This is the same energy-weighted density used by PySCF grad.rhf.make_rdm1e;
// no eigensolve, reoccupation or SCF extrapolation is needed here.
fn stationary_energy_weighted_density(
    overlap: &Array2<Real>,
    densities: &[Array2<Real>],
    focks: &[Array2<Real>],
) -> Result<Vec<Array2<Real>>> {
    use nalgebra::DMatrix;
    let n = overlap.nrows();
    if n == 0 || overlap.dim() != (n,n) || !matches!(densities.len(),1|2)
        || densities.len() != focks.len() || overlap.iter().any(|x|!x.is_finite()) {
        return Err(Error::InvalidInput("invalid stationary derivative matrix layout".into()));
    }
    let s = DMatrix::from_fn(n,n,|i,j|overlap[[i,j]]);
    if (&s-s.transpose()).norm() > 1e-12*s.norm().max(1.0) {
        return Err(Error::Numerical("stationary derivative overlap is asymmetric".into()));
    }
    let cholesky = s.cholesky().ok_or_else(|| Error::Numerical("stationary derivative overlap is not positive definite".into()))?;
    let mut result = Vec::with_capacity(densities.len());
    for (p,f) in densities.iter().zip(focks) {
        if p.dim()!=(n,n) || f.dim()!=(n,n) || p.iter().chain(f).any(|x|!x.is_finite()) {
            return Err(Error::InvalidInput("invalid stationary derivative density or Fock".into()));
        }
        let p = DMatrix::from_fn(n,n,|i,j|p[[i,j]]);
        let f = DMatrix::from_fn(n,n,|i,j|f[[i,j]]);
        if (&p-p.transpose()).norm()>1e-12*p.norm().max(1.0)
            || (&f-f.transpose()).norm()>1e-12*f.norm().max(1.0) {
            return Err(Error::Numerical("stationary derivative density or Fock is asymmetric".into()));
        }
        let weighted = cholesky.solve(&(f*p));
        let skew = (&weighted-weighted.transpose()).norm();
        if !skew.is_finite() || skew>=1e-8 {
            return Err(Error::Numerical(format!("density is nonstationary for energy-weighted derivative: skew={skew:e}")));
        }
        result.push(Array2::from_shape_fn((n,n),|(i,j)|0.5*(weighted[(i,j)]+weighted[(j,i)])));
    }
    Ok(result)
}

/// Run the normal derivative writers on a stationary density without running SCF.
/// The caller owns the root certificate and separately checks the scalar energy.
pub(crate) fn xtb_gxtb_stationary_derivatives(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    state: &ElectronicState,
    accuracy: &ScfOptions,
) -> Result<(Array2<Real>,Array2<Real>)> {
    if !calc.h0.is_gxtb() || !wavefunction_matches_system(state,&calc.basis,mol)
        || state.kt!=0.0 || calc.has_interactions() {
        return Err(Error::InvalidInput("stationary derivatives require the qualified zero-temperature native g-xTB state".into()));
    }
    let mut runtime = SinglepointExecutionRuntime::default();
    prepare_singlepoint_runtime(&mut runtime,mol,calc,true,accuracy.integral_cutoff,
        &accuracy.gxtb_execution,&accuracy.gxtb_adapter)?;
    let ledger = fixed_density_ledger_in_runtime(mol,calc,state,accuracy,true,&mut runtime)?;
    let focks = ledger.matrices.hamiltonian.as_ref().ok_or_else(|| Error::Numerical("missing stationary physical Fock".into()))?;
    let mut working = state.clone();
    working.xmat = stationary_energy_weighted_density(&ledger.matrices.overlap,&state.density,focks)?;
    working.ensure_derivative_buffers();
    let result = compute_final_derivatives(mol,calc,&working,
        H0FinalPotentialRef::Scratch(&ledger.scc_potential),accuracy,&mut runtime,false,None)?;
    if result.gradient.iter().chain(&result.sigma).any(|x| !x.is_finite()) {
        return Err(Error::Numerical("nonfinite stationary derivatives".into()));
    }
    Ok((result.gradient,result.sigma))
}

/// Evaluate analytical nuclear gradient `(natoms, 3)` and virial `(3, 3)` at a converged
/// native `g-xTB` electronic state without running SCF iterations.
pub(crate) fn xtb_gxtb_nuclear_derivatives_at_state(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    state: &ElectronicState,
    accuracy: &ScfOptions,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let mut runtime = SinglepointExecutionRuntime::default();
    xtb_gxtb_nuclear_derivatives_at_state_with_runtime(mol, calc, state, accuracy, &mut runtime)
}

/// Evaluate analytical nuclear gradient `(natoms, 3)` and virial `(3, 3)` at a converged
/// native `g-xTB` electronic state using a caller-supplied runtime.
pub(crate) fn xtb_gxtb_nuclear_derivatives_at_state_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    state: &ElectronicState,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if !calc.h0.is_gxtb()
        || !wavefunction_matches_system(state, &calc.basis, mol)
        || state.kt != 0.0
        || calc.has_interactions()
    {
        return Err(Error::InvalidInput(
            "nuclear derivatives require the zero-temperature native g-xTB state".into(),
        ));
    }
    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        true,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    let ledger = fixed_density_ledger_in_runtime(mol, calc, state, accuracy, true, runtime)?;
    let focks = ledger
        .matrices
        .hamiltonian
        .as_ref()
        .ok_or_else(|| Error::Numerical("missing stationary physical Fock".into()))?;
    let mut working = state.clone();
    if let Ok(xmat) =
        stationary_energy_weighted_density(&ledger.matrices.overlap, &state.density, focks)
    {
        working.xmat = xmat;
    } else {
        working.update_energy_weighted_density();
    }
    working.ensure_derivative_buffers();
    let result = compute_final_derivatives(
        mol,
        calc,
        &working,
        H0FinalPotentialRef::Scratch(&ledger.scc_potential),
        accuracy,
        runtime,
        false,
        None,
    )?;
    if result
        .gradient
        .iter()
        .chain(&result.sigma)
        .any(|x| !x.is_finite())
    {
        return Err(Error::Numerical("nonfinite nuclear derivatives".into()));
    }
    Ok((result.gradient, result.sigma))
}

#[cfg(test)]
mod stationary_derivative_tests {
    use super::*;
    use ndarray::array;
    #[test]
    fn stationary_weighted_density_matches_fractional_mo_formula_and_shift() {
        let l = array![[1.2,0.0],[0.2,0.9]];
        let s = l.dot(&l.t());
        let inv_transpose = array![[1.0/1.2,-0.2/(1.2*0.9)],[0.0,1.0/0.9]];
        let (si,co)=0.37_f64.sin_cos();
        let c=inv_transpose.dot(&array![[co,-si],[si,co]]);
        let eps=array![-0.4,0.7];
        let sc=s.dot(&c);
        let f=sc.dot(&Array2::from_diag(&eps)).dot(&sc.t());
        for occ in [array![2.0,0.0],array![1.0,0.0],array![0.8,0.2]] {
            let p=c.dot(&Array2::from_diag(&occ)).dot(&c.t());
            let expected=c.dot(&Array2::from_diag(&(&occ*&eps))).dot(&c.t());
            let got=stationary_energy_weighted_density(&s,&[p.clone()],&[f.clone()]).unwrap().remove(0);
            assert!((&got-&expected).iter().all(|x|x.abs()<1e-13));
            let shifted=stationary_energy_weighted_density(&s,&[p.clone()],&[&f+&s*0.3]).unwrap().remove(0);
            assert!((shifted-got-p*0.3).iter().all(|x|x.abs()<1e-13));
        }
    }
    #[test]
    fn stationary_weighted_density_rejects_invalid_and_nonstationary_inputs() {
        let s=Array2::eye(2);
        let p=array![[1.0,0.0],[0.0,0.0]];
        assert!(stationary_energy_weighted_density(&s,&[p.clone()],&[array![[0.0,0.1],[0.1,1.0]]]).is_err());
        assert!(stationary_energy_weighted_density(&Array2::zeros((2,2)),&[p.clone()],&[s.clone()]).is_err());
        assert!(stationary_energy_weighted_density(&s,&[p.clone()],&[]).is_err());
        assert!(stationary_energy_weighted_density(&s,&[p],&[array![[f64::NAN,0.0],[0.0,1.0]]]).is_err());
    }
}
