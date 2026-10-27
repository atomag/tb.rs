use super::super::*;

pub(crate) fn apply_gxtb_tb_aes(
    mol: &Structure,
    wfn: &ElectronicState,
    scf: &mut PreparedSinglepointScfState,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<Option<GxtbTbAesFixedDensityResponse>> {
    let Some(gxtb) = scf.gxtb_runtime_mut() else {
        return Ok(None);
    };
    let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
        Error::InvalidInput(
            "normal g-xTB TB/AES derivative route is missing prepared components".to_string(),
        )
    })?;
    let atomic_charges = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput(
            "normal g-xTB TB/AES derivative route is missing accepted atomic charges".to_string(),
        )
    })?;
    let shell_charges = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput(
            "normal g-xTB TB/AES derivative route is missing accepted shell charges".to_string(),
        )
    })?;
    let dipoles = wfn.dpat.first().ok_or_else(|| {
        Error::InvalidInput(
            "normal g-xTB TB/AES derivative route is missing accepted dipoles".to_string(),
        )
    })?;
    let quadrupoles = wfn.qpat.first().ok_or_else(|| {
        Error::InvalidInput(
            "normal g-xTB TB/AES derivative route is missing accepted quadrupoles".to_string(),
        )
    })?;
    let response = gxtb_tb_aes_response_from_live_accepted_moments(
        mol,
        components,
        &mut gxtb.shell_tb_runtime,
        &gxtb.aes,
        atomic_charges,
        shell_charges,
        dipoles,
        quadrupoles,
    )?;
    let mut owners = vec![
        &response.aes_charge_dipole,
        &response.aes_dipole_dipole,
        &response.aes_charge_quadrupole,
    ];
    if mol.periodic != PeriodicBoundary::None {
        owners.splice(
            0..0,
            [&response.tb1, &response.tb2, &response.tb3, &response.tb4],
        );
    }
    for owner in owners {
        *gradient += &owner.gradient;
        *sigma += &owner.sigma;
    }
    for owner in [
        &response.aes_dipole_quadrupole,
        &response.aes_quadrupole_quadrupole,
    ] {
        *gradient += &owner.gradient;
        if mol.periodic == PeriodicBoundary::None {
            *sigma += &owner.sigma;
        } else {
            // The new SI 116 pair API returns the full affine covector dE/dA.
            // Normal H0 uses symmetric strain (ref/tblite/src/tblite/xtb/h0.f90
            // lines 450-452), as does the post-H0 anisotropy integration.
            // G:epsilon = sym(G):epsilon for symmetric epsilon. Convert here;
            // retain the physical fixed-moment affine API and its torque tests.
            for a in 0..3 {
                for b in 0..3 {
                    sigma[[a, b]] += 0.5 * (owner.sigma[[a, b]] + owner.sigma[[b, a]]);
                }
            }
        }
    }
    Ok((mol.periodic == PeriodicBoundary::None).then_some(response))
}
