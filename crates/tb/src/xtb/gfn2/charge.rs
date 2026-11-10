//! GFN2 shell-charge parameter binding and third-order interactions.

pub(crate) mod shell;

use super::parameters::coulomb::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};
use super::parameters::{basis, coulomb};
use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::thirdorder::ThirdOrderInteraction;
use crate::error::{Error, Result};
use mctc::io::Structure;
use ndarray::Array4;

impl ChargeCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            cutoff: 40.0, // Bohr
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0, // Long-range cutoff (from Fortran: rcut=10.0_wp)
            gexp: 2.0,  // Coulomb kernel exponent
            hubbard_screening: None,
            hubbard: None, // 4D Hubbard array, populated later
            shell_hardness: None,
            atom_types: None,
        }
    }

    /// Build a compact GFN2 shell Hubbard tensor for only the elements in `structure`.
    pub fn set_gfn2_hubbard_for_structure(&mut self, structure: &Structure) {
        let mut unique_z = Vec::new();
        let mut atom_types = Vec::with_capacity(structure.natoms);
        for element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z == 0 || z > basis::MAX_ELEM {
                self.hubbard = None;
                self.atom_types = None;
                return;
            }
            let type_idx = match unique_z.iter().position(|&candidate| candidate == z) {
                Some(type_idx) => type_idx,
                None => {
                    unique_z.push(z);
                    unique_z.len() - 1
                }
            };
            atom_types.push(type_idx);
        }

        let mshell = basis::MAX_SHELL;
        let ntyp = unique_z.len().max(1);
        let mut shell_hardness = vec![vec![0.0; mshell]; ntyp];
        for (type_idx, &z) in unique_z.iter().enumerate() {
            let nsh = basis::NSHELL[z].min(mshell);
            for ish in 0..nsh {
                let l = basis::ANG_SHELL[z][ish].min(mshell - 1);
                shell_hardness[type_idx][ish] = coulomb::GFN2_HUBBARD_PARAMETER[z]
                    * (1.0 + coulomb::GFN2_SHELL_HUBBARD_DELTA[z][l]);
            }
        }

        let mut array = Array4::zeros((mshell, mshell, ntyp, ntyp));
        for (type_i, &zi) in unique_z.iter().enumerate() {
            let nsh_i = basis::NSHELL[zi].min(mshell);
            for (type_j, &zj) in unique_z.iter().enumerate() {
                let nsh_j = basis::NSHELL[zj].min(mshell);
                for ish in 0..nsh_i {
                    for jsh in 0..nsh_j {
                        array[[jsh, ish, type_j, type_i]] =
                            0.5 * (shell_hardness[type_i][ish] + shell_hardness[type_j][jsh]);
                    }
                }
            }
        }

        self.hubbard = Some(array);
        self.atom_types = Some(atom_types);
    }
}

impl EffectiveCoulomb {
    /// Create from GFN2 defaults using system-specific static tables.
    pub fn from_gfn2(structure: &Structure) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.set_gfn2_hubbard_for_structure(structure);
        Self {
            charge,
            multipole: None,
            uses_multipole_channels: true,
            multipole_cutoff: 15.0, // Bohr
            ewald: None,            // Initialize as None, set later if periodic
            wignerseitz: None,
        }
    }
}

pub(crate) fn shell_hubbard_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .ok_or_else(|| Error::InvalidInput("GFN2 needs a non-empty structure".to_string()))?;
    if mshell == 0 {
        return Err(Error::InvalidInput(
            "GFN2 needs at least one shell slot".to_string(),
        ));
    }
    if basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
        || basis.sh2type.len() != basis.nsh
    {
        return Err(Error::InvalidInput(
            "GFN2 basis atom and shell maps are inconsistent".to_string(),
        ));
    }

    let mut hubbard_derivs = vec![vec![0.0_f64; mshell]; max_z];
    let mut nshell_by_z = vec![0usize; max_z];
    let ntypes = basis.nsh_id.len();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let base = *GFN2_HUBBARD_DERIVS.get(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "GFN2 has no Hubbard derivative for atomic number {z}"
            ))
        })?;
        let is = basis.ish_at[iat];
        let nsh_local = basis.nsh_at[iat];
        if nsh_local == 0 || nsh_local > mshell || is + nsh_local > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "GFN2 basis has invalid shell range for atom {iat}: offset {is}, count {nsh_local}, \
                 basis shells {}, parameter slots {mshell}",
                basis.nsh
            )));
        }
        if nsh_local > 0 {
            let species_shells = &mut nshell_by_z[z - 1];
            if *species_shells != 0 && *species_shells != nsh_local {
                return Err(Error::InvalidInput(format!(
                    "GFN2 species {z} has inconsistent shell counts {} and {nsh_local}",
                    *species_shells
                )));
            }
            *species_shells = nsh_local;
        }

        for local_ish in 0..nsh_local {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish
                .checked_mul(ntypes)
                .and_then(|v| v.checked_add(shell_type))
                .ok_or_else(|| {
                    Error::InvalidInput("GFN2 shell basis index overflow".to_string())
                })?;
            let l = basis
                .cgtos
                .get(idx)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "GFN2 basis has no contracted shell for atom {iat}, local shell {local_ish}"
                    ))
                })?;
            let shell_factor = *GFN2_SHELL_HUBBARD_DERIVS.get(l).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "GFN2 has no shell Hubbard derivative for angular momentum {l}"
                ))
            })?;
            hubbard_derivs[z - 1][local_ish] = base * shell_factor;
        }
    }

    Ok((hubbard_derivs, nshell_by_z))
}

pub(crate) fn third_order_interaction(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<ThirdOrderInteraction> {
    let (hubbard_derivs, nshell_by_z) = shell_hubbard_derivatives(structure, basis, mshell)?;
    let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
        Some(nshell_by_z.as_slice())
    } else {
        None
    };
    Ok(ThirdOrderInteraction::new(
        structure,
        hubbard_derivs,
        nshell_opt,
    ))
}
