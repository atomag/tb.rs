// Diatomic scaling and shell-table mapping for GFN2 and g-xTB.
// Included into xtb::h0; keep parameter mapping deterministic.

#[inline]
fn gxtb_diatomic_channel(bond_type: BondType) -> usize {
    match bond_type {
        BondType::Sigma => 0,
        BondType::Pi => 1,
        BondType::Delta => 2,
    }
}

#[inline]
fn harmonic_mean(lhs: Real, rhs: Real) -> Real {
    if lhs == 0.0 || rhs == 0.0 {
        0.0
    } else {
        2.0 / (1.0 / lhs + 1.0 / rhs)
    }
}

/// g-xTB H0 diatomic shell-pair scale from `get_diat_scale`.
///
/// The decompiled x64 accessor uses harmonic means of the element-wise
/// sigma/pi/delta entries in `ps_h0_diat_scale`, matching the SI H0 shell-pair
/// averaging behavior rather than arithmetic or geometric averaging.
pub fn gxtb_h0_diatomic_scale(
    atomic_number_i: usize,
    atomic_number_j: usize,
    bond_type: BondType,
) -> Option<Real> {
    let zi = gxtb_element_index(atomic_number_i)?;
    let zj = gxtb_element_index(atomic_number_j)?;
    let channel = gxtb_diatomic_channel(bond_type);
    let lhs = gxtb_xtb_param_data::H0_DIAT_SCALE[zi][channel];
    let rhs = gxtb_xtb_param_data::H0_DIAT_SCALE[zj][channel];
    Some(harmonic_mean(lhs, rhs))
}

fn shell_cutoff_radius(atomic_number: usize) -> Real {
    // Match the Fortran tb_h0spec default, which sources radii from get_atomic_rad.
    let radius = atomic_radius(atomic_number);
    if radius > 0.0 {
        radius
    } else {
        5.0
    }
}

#[inline]
fn h0_basis_shell_angular(
    basis: &BasisSet,
    ntyp: usize,
    type_idx: usize,
    shell: usize,
) -> Option<usize> {
    let idx = shell * ntyp + type_idx;
    basis
        .cgtos
        .get(idx)
        .and_then(|shells| shells.first())
        .map(|cgto| cgto.angular)
}

#[inline]
fn h0_shell_value_index(
    basis: &BasisSet,
    ntyp: usize,
    type_idx: usize,
    shell: usize,
    angular_shell_values: bool,
) -> Option<usize> {
    if angular_shell_values {
        if shell < basis.nsh_id[type_idx] {
            h0_basis_shell_angular(basis, ntyp, type_idx, shell)
        } else {
            None
        }
    } else {
        Some(shell)
    }
}

fn fill_h0_shell_table_from_parameter_values(
    basis: &BasisSet,
    element_map: &[Element],
    values: &[Vec<Real>],
    angular_shell_values: bool,
    target: &mut Array2<Real>,
) {
    let ntyp = element_map.len().max(1);
    let mshell = target.nrows();
    for (type_idx, &element) in element_map.iter().enumerate() {
        let z = element.atomic_number() as usize;
        if z >= values.len() {
            continue;
        }
        for shell in 0..mshell {
            if let Some(param_idx) =
                h0_shell_value_index(basis, ntyp, type_idx, shell, angular_shell_values)
            {
                if param_idx < values[z].len() {
                    target[[shell, type_idx]] = values[z][param_idx];
                }
            }
        }
    }
}

fn gxtb_h0_basis_type_elements(structure: &Structure, basis: &BasisSet) -> Result<Vec<Element>> {
    let ntyp = basis.nsh_id.len();
    if ntyp == 0 {
        return Err(Error::InvalidInput(
            "g-xTB H0 needs a q-vSZP basis with at least one basis type".to_string(),
        ));
    }
    if basis.atom_types.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 basis atom-type map length {} does not match atom count {}",
            basis.atom_types.len(),
            structure.natoms
        )));
    }

    let mut elements_by_type = vec![None; ntyp];
    for (iat, &element) in structure.elements.iter().enumerate() {
        let type_idx = basis.atom_types[iat];
        if type_idx >= ntyp {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0 basis atom {iat} references invalid basis type {type_idx}"
            )));
        }
        match elements_by_type[type_idx] {
            Some(existing) if existing != element => {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 basis type {type_idx} is assigned to both {existing:?} and {element:?}"
                )));
            }
            Some(_) => {}
            None => elements_by_type[type_idx] = Some(element),
        }
    }

    elements_by_type
        .into_iter()
        .enumerate()
        .map(|(type_idx, element)| {
            element.ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB H0 basis type {type_idx} is not assigned to any atom"
                ))
            })
        })
        .collect()
}

#[inline]
fn gfn2_h0_kdiag(l: usize) -> Real {
    if l == 0 {
        1.85
    } else {
        2.23
    }
}

#[inline]
fn gfn2_h0_kshell(k: usize, l: usize) -> Real {
    if (k == 2 && (l == 0 || l == 1)) || (l == 2 && (k == 0 || k == 1)) {
        2.0
    } else {
        (gfn2_h0_kdiag(l) + gfn2_h0_kdiag(k)) * 0.5
    }
}

#[inline]
fn gfn2_h0_hscale(iz: usize, jz: usize, ish: usize, jsh: usize) -> Real {
    if iz == 0
        || jz == 0
        || iz > parameters::basis::MAX_ELEM
        || jz > parameters::basis::MAX_ELEM
        || ish >= parameters::basis::NSHELL[iz]
        || jsh >= parameters::basis::NSHELL[jz]
    {
        return 0.0;
    }

    let il = parameters::basis::ANG_SHELL[iz][ish];
    let jl = parameters::basis::ANG_SHELL[jz][jsh];
    let zeta_i = parameters::basis::ZETA[iz][ish] as Real;
    let zeta_j = parameters::basis::ZETA[jz][jsh] as Real;
    let denom = zeta_i + zeta_j;
    if denom <= 0.0 {
        return 0.0;
    }

    let pref = 2.0 * (zeta_i * zeta_j).sqrt() / denom;
    let zij = pref.powf(0.5);
    let enp = 1.0 + 0.02 * (pauling_en(iz) - pauling_en(jz)).powi(2);
    zij * gfn2_h0_kshell(jl, il) * enp
}
