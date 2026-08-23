// GFN2/g-xTB parameter table ownership, validation, and public table adapters.
// Included into xtb::h0 to retain private, allocation-free boundaries.

struct H0ParameterTables<'a> {
    method: CoreMethod,
    selfenergy: &'a [Vec<Real>],
    kcn: &'a [Vec<Real>],
    kq1: &'a [Vec<Real>],
    kq2: &'a [Vec<Real>],
    hscale: &'a [Vec<Vec<Vec<Real>>>],
    shpoly: &'a [Vec<Real>],
    refocc: &'a [Vec<Real>],
    ksig: &'a [Vec<Real>],
    kpi: &'a [Vec<Real>],
    kdel: &'a [Vec<Real>],
    angular_shell_values: bool,
}

/// Caller-supplied H0 parameter tables for the g-xTB Hamiltonian shape.
///
/// This is intentionally table-only: real g-xTB defaults must come from the
/// extracted parameter source, not from synthetic placeholders.
#[derive(Debug, Clone, Copy)]
pub struct GxtbH0ParameterTables<'a> {
    pub selfenergy: &'a [Vec<Real>],
    pub kcn: &'a [Vec<Real>],
    pub kq1: &'a [Vec<Real>],
    pub kq2: &'a [Vec<Real>],
    pub hscale: &'a [Vec<Vec<Vec<Real>>>],
    pub shpoly: &'a [Vec<Real>],
    pub shpoly2: &'a [Vec<Real>],
    pub shpoly4: &'a [Vec<Real>],
    pub refocc: &'a [Vec<Real>],
    pub ksig: &'a [Vec<Real>],
    pub kpi: &'a [Vec<Real>],
    pub kdel: &'a [Vec<Real>],
    pub angular_shell_values: bool,
}

#[inline]
fn gxtb_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

#[inline]
fn gxtb_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}

/// Number of H0 shells in the compiled g-xTB parameter table for an element.
pub fn gxtb_h0_shell_count(atomic_number: usize) -> Option<usize> {
    gxtb_element_index(atomic_number).map(|z0| gxtb_xtb_param_data::NSHELL[z0])
}

/// g-xTB H0 shell self-energy table (`ps_h0_selfenergy`).
///
/// This is the shell level used by the extended-Hueckel-like H0 contribution in
/// g-xTB SI Sec. 1.7 before its CN/charge shifts are applied.
pub fn gxtb_h0_selfenergy(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_SELFENERGY[z0][shell])
}

/// g-xTB H0 CN shift table (`ps_h0_selfenergy_cn`).
pub fn gxtb_h0_cn_shift(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_CN_SHIFT[z0][shell])
}

/// g-xTB shell-wise reference occupation (`ps_reference_occ`).
pub fn gxtb_h0_reference_occ(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_REFERENCE_OCC[z0][shell])
}

/// g-xTB q-vSZP shell exponent scaling (`ps_h0_qvszp_exp_scal`).
pub fn gxtb_h0_qvszp_exp_scale(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[z0][shell])
}

/// g-xTB angular Wolfsberg scaling from `new_gxtb_h0spec`.
///
/// In the g-xTB SI Sec. 1.7.1, Eq. 64, the off-atom extended-Hueckel H0 entry
/// contains an angular-momentum dependent global Wolfsberg parameter `k_W`.
/// The x64 `new_gxtb_h0spec` constructor builds the 4x4 `s,p,d,f` matrix from
/// `pg_h0_kshell`: all pairs are arithmetic means of the diagonal entries,
/// except the d/f cross terms, which are multiplied by 1.5 after averaging.
pub fn gxtb_h0_angular_hscale(angular_i: usize, angular_j: usize) -> Option<Real> {
    if angular_i >= gxtb_xtb_param_data::MAX_SHELL || angular_j >= gxtb_xtb_param_data::MAX_SHELL {
        return None;
    }

    let base = 0.5
        * (gxtb_xtb_param_data::H0_KSHELL_GLOBAL[angular_i]
            + gxtb_xtb_param_data::H0_KSHELL_GLOBAL[angular_j]);
    if (angular_i == 2 && angular_j == 3) || (angular_i == 3 && angular_j == 2) {
        Some(1.5 * base)
    } else {
        Some(base)
    }
}

const GXTB_H0_SHPOLY4_SCALE: Real = 0.0804696812;
const GXTB_H0_RADIUS_H: Real = 0.7615595574470001;
const GXTB_H0_RADIUS_F: Real = 0.9448629745;
const GXTB_H0_RADIUS_NE: Real = 1.15273282889;
const GXTB_H0_COVALENT_AATOAU: Real = 1.889_725_949;
const MCTC_COVALENT_FULL_AATOAU: Real = 1.889_726_124_620_440_4;

/// g-xTB H0 radius from the decompiled `get_rad` accessor.
///
/// The live H0 object stores the Pyykko covalent radius for ordinary elements
/// with the older `aatoau` conversion used by the closed binary, and applies
/// explicit H/F/Ne overrides. These radii define the covalent-distance scale in
/// g-xTB SI Sec. 1.7 Eq. 67 for the H0 shell polynomial.
pub fn gxtb_h0_radius(atomic_number: usize) -> Option<Real> {
    gxtb_element_index(atomic_number)?;
    match atomic_number {
        1 => Some(GXTB_H0_RADIUS_H),
        9 => Some(GXTB_H0_RADIUS_F),
        10 => Some(GXTB_H0_RADIUS_NE),
        _ => Some(
            covalent_radius_full(atomic_number)
                * (GXTB_H0_COVALENT_AATOAU / MCTC_COVALENT_FULL_AATOAU),
        ),
    }
}

/// g-xTB H0 shell-polynomial coefficient from `get_shpoly2`.
///
/// The x64 accessor computes `2 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`, where
/// `l` is the angular momentum of the q-vSZP shell. Despite the compiled
/// accessor name, g-xTB SI Sec. 1.7 Eq. 67 uses this coefficient in a
/// first-order shell polynomial in `R_AB / R_AB^cov`.
pub fn gxtb_h0_shpoly2(atomic_number: usize, angular: usize) -> Option<Real> {
    let z0 = gxtb_element_index(atomic_number)?;
    if angular < gxtb_xtb_param_data::MAX_SHELL {
        Some(
            2.0 * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[z0]
                * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[angular],
        )
    } else {
        None
    }
}

/// g-xTB H0 shell-polynomial coefficient from the decompiled `get_shpoly4`.
///
/// The accessor does not read an independent table. It derives this slot from
/// the same element and angular tables as `get_shpoly2`, with the compiled scale
/// `0.0804696812`. The generic H0 object consumes both `shpoly2` and this slot;
/// keeping the accessor explicit prevents hiding that binary detail behind the
/// paper-level first-order notation in SI Eq. 67.
pub fn gxtb_h0_shpoly4(atomic_number: usize, angular: usize) -> Option<Real> {
    let z0 = gxtb_element_index(atomic_number)?;
    if angular < gxtb_xtb_param_data::MAX_SHELL {
        Some(
            GXTB_H0_SHPOLY4_SCALE
                * gxtb_xtb_param_data::H0_SHPOLY2_ATOM[z0]
                * gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[angular],
        )
    } else {
        None
    }
}
