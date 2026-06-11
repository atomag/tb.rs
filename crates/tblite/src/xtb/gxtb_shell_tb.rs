//! g-xTB second-order shell-resolved Coulomb/TB interaction.
//!
//! The g-xTB SI Sec. 1.9.2 defines shell Mulliken populations and the
//! second-order shell interaction in Eqs. 98-106.  The closed x86_64
//! `tblite_xtb_gxtb::add_coulomb` slice instantiates this term through
//! `tblite_coulomb_charge_effective::new_effective_coulomb` with
//! `gexp = 1.0` and `tblite_utils_average::harmonic_average` (average id 2).
//! This module therefore builds the same effective-Coulomb tensor shape from
//! the real g-xTB shell-Hubbard tables while leaving SCF population/Fock
//! assembly to the existing shell Coulomb infrastructure.

use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::error::{Error, Result};
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array4};

/// Closed-binary constructor literal `__NLITPACK_25` passed to
/// `new_effective_coulomb` for the g-xTB second-order shell term.
pub const GXTB_TB2_GEXP: Real = 1.0;

/// Closed-binary `tblite_utils_average::average_id` selected by
/// `__NLITPACK_28`; id 2 dispatches to harmonic average.
pub const GXTB_TB2_AVERAGE_ID: i32 = 2;

/// Human-readable name for [`GXTB_TB2_AVERAGE_ID`].
pub const GXTB_TB2_AVERAGE_MODE: &str = "harmonic";

/// g-xTB second-order shell TB model backed by an `EffectiveCoulomb` operator.
#[derive(Debug, Clone)]
pub struct GxtbSecondOrderShellTb {
    effective_coulomb: EffectiveCoulomb,
    shell_hardness: Array2<Real>,
    atom_types: Vec<usize>,
}

impl GxtbSecondOrderShellTb {
    /// Build the g-xTB second-order shell Coulomb model from real binary tables.
    ///
    /// SI Eq. 102 scales each base shell Hubbard value by the atom-local
    /// coordination number, `U_lA = U_lA^0 * (1 + k_A^U CN_A)`.  The decompiled
    /// `get_shell_hardness` accessor gives `U_lA^0` as
    /// `pa_hubbard_parameter(A) * ps_tb2_shell_hubbard(l, A)`.
    ///
    /// The returned `EffectiveCoulomb` uses atom-local Hubbard types so atoms of
    /// the same element can retain different CN-scaled shell hardnesses.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        validate_tb2_inputs(structure, basis, coordination_numbers)?;

        let nat = structure.natoms;
        let mshell = gxtb_xtb_param_data::MAX_SHELL;
        let mut shell_hardness = Array2::zeros((mshell, nat));
        for iat in 0..nat {
            let z = structure.elements[iat].atomic_number() as usize;
            let nsh = basis.nsh_at[iat];
            for shell in 0..nsh {
                let hardness = gxtb_tb2_shell_hardness(z, shell, coordination_numbers[iat])
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB TB2 missing shell hardness for atomic number {z} shell {shell}"
                        ))
                    })?;
                if hardness <= 0.0 || !hardness.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB TB2 shell hardness for atom {iat} shell {shell} must be finite and positive, got {hardness}"
                    )));
                }
                shell_hardness[[shell, iat]] = hardness;
            }
        }

        let atom_types = (0..nat).collect::<Vec<_>>();
        let hubbard = build_harmonic_hubbard_tensor(structure, basis, &shell_hardness);

        let mut charge = ChargeCoulomb::from_gfn2();
        charge.gexp = GXTB_TB2_GEXP;
        charge.hubbard = Some(hubbard);
        charge.atom_types = Some(atom_types.clone());

        let effective_coulomb = EffectiveCoulomb {
            charge,
            multipole: None,
            uses_multipole_channels: false,
            multipole_cutoff: 15.0,
            ewald: None,
            wignerseitz: None,
        };

        Ok(Self {
            effective_coulomb,
            shell_hardness,
            atom_types,
        })
    }

    pub fn effective_coulomb(&self) -> &EffectiveCoulomb {
        &self.effective_coulomb
    }

    pub fn into_effective_coulomb(self) -> EffectiveCoulomb {
        self.effective_coulomb
    }

    pub fn shell_hardness(&self) -> &Array2<Real> {
        &self.shell_hardness
    }

    pub fn atom_types(&self) -> &[usize] {
        &self.atom_types
    }
}

pub fn gxtb_tb2_base_shell_hardness(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_tb2_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::HUBBARD_PARAMETER[z0]
            * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[z0][shell],
    )
}

pub fn gxtb_tb2_shell_hardness(
    atomic_number: usize,
    shell: usize,
    coordination_number: Real,
) -> Option<Real> {
    if !coordination_number.is_finite() {
        return None;
    }
    let (z0, _) = gxtb_tb2_shell_index(atomic_number, shell)?;
    let base = gxtb_tb2_base_shell_hardness(atomic_number, shell)?;
    Some(base * (1.0 + gxtb_xtb_param_data::TB2_HUBBARD_CN[z0] * coordination_number))
}

fn build_harmonic_hubbard_tensor(
    structure: &Structure,
    basis: &BasisSet,
    shell_hardness: &Array2<Real>,
) -> Array4<Real> {
    let nat = structure.natoms;
    let mshell = gxtb_xtb_param_data::MAX_SHELL;
    let mut hubbard = Array4::zeros((mshell, mshell, nat, nat));

    for iat in 0..nat {
        for jat in 0..nat {
            for ish in 0..basis.nsh_at[iat] {
                let ui = shell_hardness[[ish, iat]];
                for jsh in 0..basis.nsh_at[jat] {
                    let uj = shell_hardness[[jsh, jat]];
                    hubbard[[jsh, ish, jat, iat]] = harmonic_average(ui, uj);
                }
            }
        }
    }

    hubbard
}

fn validate_tb2_inputs(
    structure: &Structure,
    basis: &BasisSet,
    coordination_numbers: &[Real],
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB TB2 needs at least one atom".to_string(),
        ));
    }
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB2 needs {} coordination numbers, got {}",
            structure.natoms,
            coordination_numbers.len()
        )));
    }
    if basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
        || basis.atom_types.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB2 basis atom mapping length does not match atom count {}",
            structure.natoms
        )));
    }
    if basis.nsh != basis.nsh_at.iter().sum::<usize>() {
        return Err(Error::InvalidInput(
            "g-xTB TB2 basis shell count is inconsistent".to_string(),
        ));
    }

    for (iat, &cn) in coordination_numbers.iter().enumerate() {
        if !cn.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB2 coordination number for atom {iat} is not finite"
            )));
        }
        let z = structure.elements[iat].atomic_number() as usize;
        let z0 = gxtb_tb2_element_index(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB TB2 has no parameter table for atomic number {z}"
            ))
        })?;
        let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
        let actual_shells = basis.nsh_at[iat];
        if actual_shells != expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB2 needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {actual_shells}"
            )));
        }
        if actual_shells > gxtb_xtb_param_data::MAX_SHELL {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB2 atomic number {z} has {actual_shells} shells, exceeding MAX_SHELL"
            )));
        }
    }

    Ok(())
}

fn gxtb_tb2_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_tb2_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_tb2_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}

fn harmonic_average(lhs: Real, rhs: Real) -> Real {
    2.0 / (1.0 / lhs + 1.0 / rhs)
}
