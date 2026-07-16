fn mfx_pair_average_exponent(lhs: Real, rhs: Real) -> Result<Real> {
    if !lhs.is_finite() || !rhs.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponents must be finite, got {lhs} and {rhs}"
        )));
    }
    Ok(lhs.max(rhs))
}

fn arithmetic_average(lhs: Real, rhs: Real) -> Real {
    0.5 * (lhs + rhs)
}

fn geometric_average(lhs: Real, rhs: Real) -> Real {
    (lhs * rhs).sqrt()
}

fn gxtb_mfx_rvdw_scale(atomic_number: usize) -> Result<Real> {
    let z0 = gxtb_mfx_param_element_index(atomic_number).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB MFX pa_rvdw_scale table does not cover atomic number {atomic_number}"
        ))
    })?;
    gxtb_param_data::REP_RVDW_SCALE
        .get(z0)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX pa_rvdw_scale table index {z0} is out of bounds"
            ))
        })
}

fn gxtb_mfx_vdw_pair_radius(zi: usize, zj: usize) -> Result<Real> {
    let index = gxtb_mfx_vdw_pair_table_index(zi, zj).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB MFX vdW pair radius is not tabulated for atomic numbers {zi} and {zj}"
        ))
    })?;
    gxtb_param_data::VDW_RAD_PAIR
        .get(index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX vdW pair radius table index {index} is out of bounds"
            ))
        })
}

fn gxtb_mfx_vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

fn gxtb_mfx_param_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_mfx_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_mfx_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_mfx_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}
