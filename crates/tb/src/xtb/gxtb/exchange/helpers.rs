use super::*;
use crate::xtb::gxtb::support;

pub(crate) fn mfx_pair_average_exponent(lhs: Real, rhs: Real) -> Result<Real> {
    if !lhs.is_finite() || !rhs.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX averaging exponents must be finite, got {lhs} and {rhs}"
        )));
    }
    Ok(lhs.max(rhs))
}

pub(crate) fn arithmetic_average(lhs: Real, rhs: Real) -> Real {
    support::arithmetic_average(lhs, rhs)
}

pub(crate) fn geometric_average(lhs: Real, rhs: Real) -> Real {
    (lhs * rhs).sqrt()
}

pub(crate) fn gxtb_mfx_rvdw_scale(atomic_number: usize) -> Result<Real> {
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

pub(crate) fn gxtb_mfx_vdw_pair_radius(zi: usize, zj: usize) -> Result<Real> {
    support::vdw_pair_radius(zi, zj, "MFX")
}

pub(crate) fn gxtb_mfx_param_element_index(atomic_number: usize) -> Option<usize> {
    support::parameter_element_index(atomic_number)
}

pub(crate) fn gxtb_mfx_element_index(atomic_number: usize) -> Option<usize> {
    support::xtb_element_index(atomic_number)
}

pub(crate) fn gxtb_mfx_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    support::xtb_shell_index(atomic_number, shell)
}

pub(crate) fn shell_angular_from_ao_count(ao_count: usize, shell: usize) -> Result<usize> {
    support::shell_angular_from_ao_count(ao_count, shell, "OFX")
}

pub(crate) fn validate_dense_fock_input(
    input: DenseFockInput<'_>,
    fock_len: Option<usize>,
    operator_shape: (usize, usize),
    component: &str,
    operator_name: &str,
    shape_name: &str,
) -> Result<()> {
    let nao = operator_shape.0;
    if input.basis.nao() != nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB {component} {operator_name} has {nao} AOs but basis has {}",
            input.basis.nao()
        )));
    }
    if input.structure.natoms != input.basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {component} structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
            input.structure.natoms,
            input.basis.nsh_at.len()
        )));
    }
    if input.overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB {component} overlap shape {:?} does not match {shape_name} shape {:?}",
            input.overlap.dim(),
            operator_shape
        )));
    }
    if input.nspin > input.density.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {component} input requests {} spin channels but only {} density matrices are available",
            input.nspin,
            input.density.len()
        )));
    }
    if let Some(fock_len) = fock_len {
        if input.nspin > fock_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB {component} input requests {} spin channels but only {fock_len} Fock matrices are available",
                input.nspin
            )));
        }
    }
    for spin in 0..input.nspin {
        if input.density[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB {component} density channel {spin} shape {:?} does not match {shape_name} shape {:?}",
                input.density[spin].dim(),
                operator_shape
            )));
        }
    }
    Ok(())
}
