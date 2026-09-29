//! Shared internal primitives used by multiple g-xTB energy components.

use crate::error::{Error, Result};
use crate::xtb::{gxtb_param_data, gxtb_xtb_param_data};
use mctc::env::Real;

#[inline]
pub(crate) fn arithmetic_average(lhs: Real, rhs: Real) -> Real {
    0.5 * (lhs + rhs)
}

#[inline]
fn element_index(atomic_number: usize, max_element: usize) -> Option<usize> {
    (1..=max_element)
        .contains(&atomic_number)
        .then(|| atomic_number - 1)
}

#[inline]
pub(crate) fn xtb_element_index(atomic_number: usize) -> Option<usize> {
    element_index(atomic_number, gxtb_xtb_param_data::MAX_ELEM)
}

#[inline]
pub(crate) fn parameter_element_index(atomic_number: usize) -> Option<usize> {
    element_index(atomic_number, gxtb_param_data::MAX_ELEM)
}

#[inline]
pub(crate) fn xtb_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let element = xtb_element_index(atomic_number)?;
    (shell < gxtb_xtb_param_data::NSHELL[element] && shell < gxtb_xtb_param_data::MAX_SHELL)
        .then_some((element, shell))
}

#[inline]
pub(crate) fn shell_hardness_from_table(
    atomic_number: usize,
    shell: usize,
    shell_hubbard: &[[Real; gxtb_xtb_param_data::MAX_SHELL]; gxtb_xtb_param_data::MAX_ELEM],
) -> Option<Real> {
    let (element, shell) = xtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::HUBBARD_PARAMETER[element] * shell_hubbard[element][shell])
}

#[inline]
pub(crate) fn vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0 || zj == 0 || zi > gxtb_param_data::MAX_ELEM || zj > gxtb_param_data::MAX_ELEM {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

pub(crate) fn vdw_pair_radius(zi: usize, zj: usize, component: &str) -> Result<Real> {
    let index = vdw_pair_table_index(zi, zj).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB {component} vdW pair radius is not tabulated for atomic numbers {zi} and {zj}"
        ))
    })?;
    gxtb_param_data::VDW_RAD_PAIR
        .get(index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {component} vdW pair radius table index {index} is out of bounds"
            ))
        })
}

pub(crate) fn shell_angular_from_ao_count(
    ao_count: usize,
    shell: usize,
    component: &str,
) -> Result<usize> {
    if ao_count == 0 || ao_count % 2 == 0 {
        return Err(Error::InvalidInput(format!(
            "{component} shell {shell} has invalid spherical AO count {ao_count}"
        )));
    }
    Ok((ao_count - 1) / 2)
}

#[cfg(test)]
mod tests {
    use super::element_index;

    #[test]
    fn element_index_rejects_out_of_range_values_before_subtraction() {
        assert_eq!(element_index(0, 103), None);
        assert_eq!(element_index(1, 103), Some(0));
        assert_eq!(element_index(103, 103), Some(102));
        assert_eq!(element_index(104, 103), None);
        assert_eq!(element_index(usize::MAX, 103), None);
        assert_eq!(element_index(0, 0), None);
        assert_eq!(element_index(1, 0), None);
    }
}
