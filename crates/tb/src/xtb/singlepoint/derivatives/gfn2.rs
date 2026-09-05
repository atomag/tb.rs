use super::super::*;

pub(crate) fn apply_gfn2_shell_and_multipole(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    scf: &mut PreparedSinglepointScfState,
    scratch: &mut FinalDerivativeScratch,
    coord: &CoordinationDerivatives,
    timing: &mut Option<FinalDerivativeTimingSummary>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    let shell_started = timing.as_ref().map(|_| Instant::now());
    scratch.prepare_shell_coulomb_derivs(mol.natoms, calc.basis.nsh);
    let qsh = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput(
            "missing shell charge channel for shell Coulomb derivatives".to_string(),
        )
    })?;
    let coulomb = calc.gfn2_coulomb().ok_or_else(|| {
        Error::InvalidInput("GFN2 derivatives require the GFN2 shell-Coulomb owner".into())
    })?;
    shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
        coulomb,
        mol,
        &calc.basis,
        qsh,
        scf.shell_cache_mut(),
        &mut scratch.shell_dadr,
        &mut scratch.shell_dad_l,
        gradient,
        sigma,
    )?;
    if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
        stats.shell_coulomb_time += started.elapsed();
    }
    debug_print_gradient_snapshot("after_shell_coulomb", gradient);
    debug_print_sigma_snapshot("after_shell_coulomb", sigma);

    let nat = mol.natoms;
    if nat > 0 {
        let multipole_started = timing.as_ref().map(|_| Instant::now());
        let model = scf.multipole().ok_or_else(|| {
            Error::InvalidInput("missing cached GFN2 multipole runtime".to_string())
        })?;
        let inputs = scratch.multipole_input.prepare(wfn, nat, 0)?;
        model.gradient_sigma_into(
            mol,
            inputs.charges.as_ref(),
            inputs.dipoles,
            inputs.quadrupoles_fortran,
            Some(&coord.dcndr),
            Some(&coord.dcnd_l),
            gradient,
            sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), multipole_started) {
            stats.multipole_coulomb_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_multipole_coulomb", gradient);
        debug_print_sigma_snapshot("after_multipole_coulomb", sigma);
    }
    Ok(())
}
