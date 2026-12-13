// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB onsite spin-polarization term.
//!
//! The SI defines a shell-resolved onsite magnetization energy in Eq. 120:
//! `0.5 * sum_A sum_l,l' m_lA * m_l'A * W_l,l',A`.  Eq. 121 scales the
//! element/reference spin constants `W0_l,l',A` by the g-xTB element scale
//! `k_A^W`.  Eq. 124 gives the corresponding shell potential in the
//! magnetization channel.

use crate::basis::r#type::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::{gxtb_spin_data, gxtb_xtb_param_data};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

/// Environment flag used by the parity probe to emit g-xTB spin scalar/potential traces.
#[cfg(feature = "runtime-diagnostics")]
pub const GXTB_SPIN_TRACE_ENV: &str = "TB_DEBUG_GXTB_SPIN";

#[derive(Debug, Clone, PartialEq)]
pub struct Polarization {
    atom_shell_offsets: Vec<usize>,
    atom_wll: Vec<Array2<Real>>,
    total_shells: usize,
}

impl Polarization {
    /// Build the SI Eq. 121 onsite `W_l,l',A` matrices from the closed g-xTB
    /// WB97M-V spin constants and element-wise `pa_wll_scale` table.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        validate_spin_basis(structure, basis)?;

        let mut atom_shell_offsets = Vec::with_capacity(structure.natoms);
        let mut atom_wll = Vec::with_capacity(structure.natoms);

        for iat in 0..structure.natoms {
            let atomic_number = structure.elements[iat].atomic_number() as usize;
            let z0 = atomic_number - 1;
            let nsh = basis.nsh_at[iat];
            let shell_offset = basis.ish_at[iat];
            atom_shell_offsets.push(shell_offset);

            let mut wll = Array2::<Real>::zeros((nsh, nsh));
            for lhs in 0..nsh {
                let lhs_shell = shell_offset + lhs;
                let lhs_angular = shell_angular_from_ao_count(basis.nao_sh[lhs_shell], lhs_shell)?;
                for rhs in 0..nsh {
                    let rhs_shell = shell_offset + rhs;
                    let rhs_angular =
                        shell_angular_from_ao_count(basis.nao_sh[rhs_shell], rhs_shell)?;
                    let w0 =
                        gxtb_wb97mv_spin_constant(atomic_number, lhs_angular, rhs_angular)
                            .ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "g-xTB spin constants are missing Z={atomic_number}, l={lhs_angular}, l'={rhs_angular}"
                                ))
                            })?;
                    wll[[lhs, rhs]] = gxtb_xtb_param_data::WLL_SCALE[z0] * w0;
                }
            }
            atom_wll.push(wll);
        }

        Ok(Self {
            atom_shell_offsets,
            atom_wll,
            total_shells: basis.nsh,
        })
    }

    pub fn shell_count(&self) -> usize {
        self.total_shells
    }

    pub fn atom_wll(&self, atom: usize) -> Option<&Array2<Real>> {
        self.atom_wll.get(atom)
    }

    /// Evaluate SI Eq. 120 from a global shell magnetization vector.
    pub fn energy_from_shell_magnetizations(&self, shell_magnetizations: &[Real]) -> Result<Real> {
        self.validate_shell_vector(shell_magnetizations, "magnetization")?;

        let mut energy = 0.0;
        for (iat, wll) in self.atom_wll.iter().enumerate() {
            let offset = self.atom_shell_offsets[iat];
            let nsh = wll.nrows();
            for lhs in 0..nsh {
                let ml = shell_magnetizations[offset + lhs];
                for rhs in 0..nsh {
                    let mr = shell_magnetizations[offset + rhs];
                    energy += 0.5 * ml * mr * wll[[rhs, lhs]];
                }
            }
        }
        Ok(energy)
    }

    /// Evaluate the SI Eq. 124 shell potential in the magnetization channel.
    pub fn potential_from_shell_magnetizations(
        &self,
        shell_magnetizations: &[Real],
    ) -> Result<Vec<Real>> {
        self.validate_shell_vector(shell_magnetizations, "magnetization")?;

        let mut potential = vec![0.0; self.total_shells];
        for (iat, wll) in self.atom_wll.iter().enumerate() {
            let offset = self.atom_shell_offsets[iat];
            let nsh = wll.nrows();
            for lhs in 0..nsh {
                let mut value = 0.0;
                for rhs in 0..nsh {
                    value += shell_magnetizations[offset + rhs] * wll[[rhs, lhs]];
                }
                potential[offset + lhs] = value;
            }
        }
        Ok(potential)
    }

    /// Evaluate SI Eq. 120 from the wavefunction magnetization channel.
    pub fn energy(&self, wfn: &ElectronicState) -> Result<Real> {
        if wfn.nspin < 2 || wfn.qsh.len() < 2 {
            if diagnostic_env_var_os!(GXTB_SPIN_TRACE_ENV).is_some() {
                eprintln!("DBG_GXTB_SPIN energy=0.0000000000000000e0 magnetization_norm=0.0000000000000000e0 magnetization_max_abs=0.0000000000000000e0");
            }
            return Ok(0.0);
        }
        let magnetizations = wfn.qsh[1].as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB spin-polarization shell magnetization storage is not contiguous".to_string(),
            )
        })?;
        let energy = self.energy_from_shell_magnetizations(magnetizations)?;
        if diagnostic_env_var_os!(GXTB_SPIN_TRACE_ENV).is_some() {
            let norm = magnetizations
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt();
            let max_abs =
                magnetizations.iter().fold(
                    0.0,
                    |acc, value| {
                        if value.abs() > acc {
                            value.abs()
                        } else {
                            acc
                        }
                    },
                );
            eprintln!(
                "DBG_GXTB_SPIN energy={:.16e} magnetization_norm={:.16e} magnetization_max_abs={:.16e}",
                energy,
                norm,
                max_abs
            );
        }
        Ok(energy)
    }

    /// Add the SI Eq. 124 shell potential to the magnetization channel.
    pub fn add_potential_into(
        &self,
        wfn: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        if wfn.nspin < 2 || wfn.qsh.len() < 2 {
            return Ok(());
        }
        if potential.nspin < 2 || potential.vsh.ncols() < 2 {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization potential has {} spin channels, expected at least 2",
                potential.nspin
            )));
        }
        if potential.vsh.nrows() < self.total_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization shell potential has {} shells, expected at least {}",
                potential.vsh.nrows(),
                self.total_shells
            )));
        }
        let shifts =
            self.potential_from_shell_magnetizations(wfn.qsh[1].as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB spin-polarization shell magnetization storage is not contiguous"
                        .to_string(),
                )
            })?)?;
        if diagnostic_env_var_os!(GXTB_SPIN_TRACE_ENV).is_some() {
            let norm = shifts
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt();
            let max_abs =
                shifts.iter().fold(
                    0.0,
                    |acc, value| {
                        if value.abs() > acc {
                            value.abs()
                        } else {
                            acc
                        }
                    },
                );
            eprintln!(
                "DBG_GXTB_SPIN_POTENTIAL norm={:.16e} max_abs={:.16e} head={}",
                norm,
                max_abs,
                shifts
                    .iter()
                    .take(16)
                    .map(|value| format!("{value:.16e}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        for (ish, shift) in shifts.into_iter().enumerate() {
            potential.vsh[[ish, 1]] += shift;
        }
        Ok(())
    }

    /// Assemble the symmetric block-diagonal `(nsh, nsh)` spin-polarization shell kernel.
    pub fn shell_spin_hessian(&self) -> Array2<Real> {
        let mut h = Array2::<Real>::zeros((self.total_shells, self.total_shells));
        for (&offset, wll) in self.atom_shell_offsets.iter().zip(&self.atom_wll) {
            let n = wll.nrows();
            for i in 0..n {
                for j in 0..n {
                    h[[offset + i, offset + j]] = wll[[i, j]];
                }
            }
        }
        h
    }

    fn validate_shell_vector(&self, shell_values: &[Real], label: &str) -> Result<()> {
        if shell_values.len() != self.total_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization {label} vector has {} shells, expected {}",
                shell_values.len(),
                self.total_shells
            )));
        }
        if shell_values.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization {label} vector contains a non-finite value"
            )));
        }
        Ok(())
    }
}

pub fn gxtb_spin_channel(lhs_angular: usize, rhs_angular: usize) -> Option<usize> {
    if lhs_angular >= gxtb_spin_data::MAX_ANGULAR || rhs_angular >= gxtb_spin_data::MAX_ANGULAR {
        return None;
    }
    Some(gxtb_spin_data::LIDX[lhs_angular + gxtb_spin_data::MAX_ANGULAR * rhs_angular])
}

pub fn gxtb_wb97mv_spin_constant(
    atomic_number: usize,
    lhs_angular: usize,
    rhs_angular: usize,
) -> Option<Real> {
    if atomic_number == 0 || atomic_number > gxtb_spin_data::MAX_ELEM {
        return None;
    }
    let channel = gxtb_spin_channel(lhs_angular, rhs_angular)?;
    gxtb_spin_data::SPIN_CONSTANTS_WB97MV
        .get(atomic_number - 1)
        .and_then(|row| row.get(channel))
        .copied()
}

pub fn gxtb_scaled_spin_constant(
    atomic_number: usize,
    lhs_angular: usize,
    rhs_angular: usize,
) -> Option<Real> {
    let w0 = gxtb_wb97mv_spin_constant(atomic_number, lhs_angular, rhs_angular)?;
    let scale = gxtb_xtb_param_data::WLL_SCALE.get(atomic_number - 1)?;
    Some(*scale * w0)
}

fn validate_spin_basis(structure: &Structure, basis: &BasisSet) -> Result<()> {
    if structure.natoms != basis.nsh_at.len()
        || structure.natoms != basis.ish_at.len()
        || structure.natoms != basis.atomic_numbers.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB spin-polarization basis/structure atom count mismatch: natoms={}, nsh_at={}, ish_at={}, atomic_numbers={}",
            structure.natoms,
            basis.nsh_at.len(),
            basis.ish_at.len(),
            basis.atomic_numbers.len()
        )));
    }
    if basis.nao_sh.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB spin-polarization basis has {} shell AO counts, expected {}",
            basis.nao_sh.len(),
            basis.nsh
        )));
    }

    for iat in 0..structure.natoms {
        let atomic_number = structure.elements[iat].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > gxtb_spin_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization does not support atomic number {atomic_number}"
            )));
        }
        if basis.atomic_numbers[iat] != atomic_number {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization atom {iat} basis atomic number {} does not match structure atomic number {atomic_number}",
                basis.atomic_numbers[iat]
            )));
        }

        let shell_offset = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        if shell_offset + nsh > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB spin-polarization atom {iat} shell range {}..{} exceeds {} shells",
                shell_offset,
                shell_offset + nsh,
                basis.nsh
            )));
        }
        for local_shell in 0..nsh {
            let shell = shell_offset + local_shell;
            let angular = shell_angular_from_ao_count(basis.nao_sh[shell], shell)?;
            if angular >= gxtb_spin_data::MAX_ANGULAR {
                return Err(Error::InvalidInput(format!(
                    "g-xTB spin-polarization supports s/p/d/f shells; shell {shell} has l={angular}"
                )));
            }
        }
    }

    Ok(())
}

fn shell_angular_from_ao_count(ao_count: usize, shell: usize) -> Result<usize> {
    super::support::shell_angular_from_ao_count(ao_count, shell, "g-xTB spin-polarization")
}
