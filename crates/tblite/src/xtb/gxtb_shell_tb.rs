//! g-xTB first- and second-order shell-resolved tight-binding interactions.
//!
//! The g-xTB SI Sec. 1.9 defines shell Mulliken populations, first-order
//! shell IPEA shifts, and the second-order shell interaction.  The closed
//! x86_64 `tblite_xtb_gxtb::add_coulomb` slice supplies the same TB1/TB2
//! shell tables and binary literals used here.  Production Fock assembly still
//! flows through the existing atom/shell potential infrastructure.

use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::error::{Error, Result};
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array4, ArrayView1, ArrayViewMut1};

/// Closed-binary literal passed into `new_onsite_firstorder` as the erf scale.
pub const GXTB_TB1_ERF_SCALE: Real = 1.0;

/// Closed-binary literal passed into `new_onsite_firstorder` as the damping
/// strength for the discontinuity correction in SI Eq. 83b.
pub const GXTB_TB1_DAMPING_STRENGTH: Real = 0.025;

/// Closed-binary literal passed into `new_onsite_firstorder` as the charge
/// offset `k^(1),s` in SI Eq. 83b.
pub const GXTB_TB1_CHARGE_OFFSET: Real = 0.666666666;

const GXTB_TB1_TWO_OVER_SQRT_PI: Real = 1.1283791670955126;

/// Closed-binary constructor literal `__NLITPACK_25` passed to
/// `new_effective_coulomb` for the g-xTB second-order shell term.
pub const GXTB_TB2_GEXP: Real = 1.0;

/// Closed-binary `tblite_utils_average::average_id` selected by
/// `__NLITPACK_28`; id 2 dispatches to harmonic average.
pub const GXTB_TB2_AVERAGE_ID: i32 = 2;

/// Human-readable name for [`GXTB_TB2_AVERAGE_ID`].
pub const GXTB_TB2_AVERAGE_MODE: &str = "harmonic";

/// g-xTB first-order shell TB model.
///
/// SI Eq. 83 defines the onsite energy from shell charges, atom charges, and
/// CN-scaled shell chemical potentials.  SI Eq. 89 splits the corresponding
/// Fock shift into a shell-local part and an atom-wide derivative contribution.
/// The offsite fixed-reference term from SI Eq. 86 is exposed as a shell
/// potential helper so the SCF path can later feed it with the TB2 gamma cache.
#[derive(Debug, Clone)]
pub struct GxtbFirstOrderShellTb {
    onsite_chemical_potential: Array1<Real>,
    reference_shell_charge: Array1<Real>,
}

impl GxtbFirstOrderShellTb {
    /// Build the first-order shell model from decompiled g-xTB TB1 tables.
    ///
    /// SI Eq. 84 scales the base IPEA shift as
    /// `mu_lA^(1) = mu_lA^(1),0 * (1 + k_A^(1),CN CN_A)`.
    /// The effective reference shell charge for SI Eq. 86 follows the
    /// decompiled `get_reference_shell_charge` slice:
    /// `rho_ref,lA - Z_eff,lA`.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        validate_gxtb_shell_tb_inputs("TB1", structure, basis, coordination_numbers)?;

        let mut onsite_chemical_potential = Array1::zeros(basis.nsh);
        let mut reference_shell_charge = Array1::zeros(basis.nsh);

        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let start = basis.ish_at[iat];
            for shell in 0..basis.nsh_at[iat] {
                let ish = start + shell;
                onsite_chemical_potential[ish] =
                    gxtb_tb1_onsite_chemical_potential(z, shell, coordination_numbers[iat])
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "g-xTB TB1 missing shell IPEA for atomic number {z} shell {shell}"
                            ))
                        })?;
                reference_shell_charge[ish] =
                    gxtb_tb1_reference_shell_charge(z, shell).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB TB1 missing reference shell charge for atomic number {z} shell {shell}"
                        ))
                    })?;
            }
        }

        Ok(Self {
            onsite_chemical_potential,
            reference_shell_charge,
        })
    }

    pub fn onsite_chemical_potential(&self) -> &Array1<Real> {
        &self.onsite_chemical_potential
    }

    pub fn reference_shell_charge(&self) -> &Array1<Real> {
        &self.reference_shell_charge
    }

    /// Evaluate the SI Eq. 83 onsite first-order shell energy.
    pub fn onsite_energy(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        validate_tb1_charge_inputs(self, basis, atomic_charges, shell_charges)?;

        let mut energy = 0.0;
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            energy += self.onsite_chemical_potential[ish]
                * gxtb_tb1_discontinuity_switch(atomic_charges[iat])
                * shell_charges[ish];
        }
        Ok(energy)
    }

    /// Accumulate the SI Eq. 89 onsite first-order Fock potential.
    ///
    /// The shell-local `mu_lA f(q_A)` term is added to `shell_potential`; the
    /// atom-wide derivative term `sum_l mu_lA q_lA df/dq_A` is added to
    /// `atom_potential` and then spread over shells by the existing Fock
    /// preparation step.
    pub fn accumulate_onsite_potential_into(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        mut atom_potential: ArrayViewMut1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb1_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        if atom_potential.len() != atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 onsite atom potential needs {} entries, got {}",
                atomic_charges.len(),
                atom_potential.len()
            )));
        }
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 onsite shell potential needs {} entries, got {}",
                basis.nsh,
                shell_potential.len()
            )));
        }

        for iat in 0..atomic_charges.len() {
            let switch = gxtb_tb1_discontinuity_switch(atomic_charges[iat]);
            let derivative = gxtb_tb1_discontinuity_derivative(atomic_charges[iat]);
            let mut atom_derivative = 0.0;
            let start = basis.ish_at[iat];
            for shell in 0..basis.nsh_at[iat] {
                let ish = start + shell;
                let mu = self.onsite_chemical_potential[ish];
                shell_potential[ish] += mu * switch;
                atom_derivative += mu * shell_charges[ish] * derivative;
            }
            atom_potential[iat] += atom_derivative;
        }

        Ok(())
    }

    /// Build the SI Eq. 86 offsite fixed-reference shell potential.
    ///
    /// `kernel[jsh, ish]` is the shell-resolved gamma coupling from source
    /// shell `jsh` into target shell `ish`.  Same-atom shell pairs are skipped
    /// because Eq. 86 sums over `A != B`.
    pub fn offsite_potential_from_kernel(
        &self,
        basis: &BasisSet,
        kernel: &Array2<Real>,
    ) -> Result<Array1<Real>> {
        validate_tb1_model_basis(self, basis)?;
        if kernel.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 offsite kernel needs shape ({}, {}), got {:?}",
                basis.nsh,
                basis.nsh,
                kernel.dim()
            )));
        }

        let mut potential = Array1::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            for jsh in 0..basis.nsh {
                if basis.sh2at[jsh] != iat {
                    potential[ish] -= kernel[[jsh, ish]] * self.reference_shell_charge[jsh];
                }
            }
        }
        Ok(potential)
    }

    pub fn offsite_energy_from_potential(
        &self,
        shell_charges: ArrayView1<'_, Real>,
        offsite_potential: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        if shell_charges.len() != self.reference_shell_charge.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 offsite shell charges need {} entries, got {}",
                self.reference_shell_charge.len(),
                shell_charges.len()
            )));
        }
        if offsite_potential.len() != self.reference_shell_charge.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 offsite potential needs {} entries, got {}",
                self.reference_shell_charge.len(),
                offsite_potential.len()
            )));
        }
        Ok(shell_charges.dot(&offsite_potential))
    }
}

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
        validate_gxtb_shell_tb_inputs("TB2", structure, basis, coordination_numbers)?;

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

pub fn gxtb_tb1_onsite_chemical_potential(
    atomic_number: usize,
    shell: usize,
    coordination_number: Real,
) -> Option<Real> {
    if !coordination_number.is_finite() {
        return None;
    }
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::TB1_SHELL_IPEA[z0][shell]
            * (1.0 + gxtb_xtb_param_data::TB1_IPEA_CN[z0] * coordination_number),
    )
}

pub fn gxtb_tb1_reference_shell_charge(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::H0_REFERENCE_OCC[z0][shell]
            - gxtb_xtb_param_data::TB1_ZEFFSH[z0][shell],
    )
}

/// Discontinuity smoothing function `f^(1)(q_A)` from SI Eq. 83b.
pub fn gxtb_tb1_discontinuity_switch(charge: Real) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    1.0 + 0.5 * GXTB_TB1_DAMPING_STRENGTH * (libm::erf(minus) + libm::erf(plus))
}

/// Derivative `df^(1)(q_A)/dq_A` used by the atom-wide term in SI Eq. 89.
pub fn gxtb_tb1_discontinuity_derivative(charge: Real) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    0.5 * GXTB_TB1_DAMPING_STRENGTH
        * GXTB_TB1_ERF_SCALE
        * GXTB_TB1_TWO_OVER_SQRT_PI
        * ((-minus * minus).exp() + (-plus * plus).exp())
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

fn validate_gxtb_shell_tb_inputs(
    label: &str,
    structure: &Structure,
    basis: &BasisSet,
    coordination_numbers: &[Real],
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} needs at least one atom"
        )));
    }
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} needs {} coordination numbers, got {}",
            structure.natoms,
            coordination_numbers.len()
        )));
    }
    if basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
        || basis.atom_types.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} basis atom mapping length does not match atom count {}",
            structure.natoms
        )));
    }
    if basis.nsh != basis.nsh_at.iter().sum::<usize>() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} basis shell count is inconsistent"
        )));
    }
    if basis.sh2at.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} shell-to-atom mapping needs {} entries, got {}",
            basis.nsh,
            basis.sh2at.len()
        )));
    }

    for (iat, &cn) in coordination_numbers.iter().enumerate() {
        if !cn.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} coordination number for atom {iat} is not finite"
            )));
        }
        let z = structure.elements[iat].atomic_number() as usize;
        let z0 = gxtb_element_index(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {label} has no parameter table for atomic number {z}"
            ))
        })?;
        let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
        let actual_shells = basis.nsh_at[iat];
        if actual_shells != expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {actual_shells}"
            )));
        }
        if actual_shells > gxtb_xtb_param_data::MAX_SHELL {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} atomic number {z} has {actual_shells} shells, exceeding MAX_SHELL"
            )));
        }
        let start = basis.ish_at[iat];
        let end = start.checked_add(actual_shells).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} overflows usize"
            ))
        })?;
        if end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} exceeds shell count {}",
                basis.nsh
            )));
        }
        for ish in start..end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB {label} shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }

    Ok(())
}

fn validate_tb1_model_basis(model: &GxtbFirstOrderShellTb, basis: &BasisSet) -> Result<()> {
    if model.onsite_chemical_potential.len() != basis.nsh
        || model.reference_shell_charge.len() != basis.nsh
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 model needs {} shells, got potentials {} and references {}",
            basis.nsh,
            model.onsite_chemical_potential.len(),
            model.reference_shell_charge.len()
        )));
    }
    if basis.sh2at.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 basis shell-to-atom mapping needs {} entries, got {}",
            basis.nsh,
            basis.sh2at.len()
        )));
    }
    if basis.nsh_at.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 basis atom shell-count mapping has {} entries but shell-offset mapping has {}",
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }
    for iat in 0..basis.nsh_at.len() {
        let start = basis.ish_at[iat];
        let end = start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB TB1 shell range for atom {iat} overflows usize"
            ))
        })?;
        if end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 shell range for atom {iat} exceeds shell count {}",
                basis.nsh
            )));
        }
        for ish in start..end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB TB1 shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }
    Ok(())
}

fn validate_tb1_charge_inputs(
    model: &GxtbFirstOrderShellTb,
    basis: &BasisSet,
    atomic_charges: ArrayView1<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<()> {
    validate_tb1_model_basis(model, basis)?;
    if atomic_charges.len() != basis.nsh_at.len() || atomic_charges.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 atomic charges need {} entries, got {}",
            basis.nsh_at.len(),
            atomic_charges.len()
        )));
    }
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 shell charges need {} entries, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        if iat >= atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 shell {ish} maps to atom {iat}, outside {} charges",
                atomic_charges.len()
            )));
        }
    }
    Ok(())
}

fn gxtb_element_index(atomic_number: usize) -> Option<usize> {
    if (1..=gxtb_xtb_param_data::MAX_ELEM).contains(&atomic_number) {
        Some(atomic_number - 1)
    } else {
        None
    }
}

fn gxtb_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    let z0 = gxtb_element_index(atomic_number)?;
    if shell < gxtb_xtb_param_data::NSHELL[z0] && shell < gxtb_xtb_param_data::MAX_SHELL {
        Some((z0, shell))
    } else {
        None
    }
}

fn gxtb_tb2_shell_index(atomic_number: usize, shell: usize) -> Option<(usize, usize)> {
    gxtb_shell_index(atomic_number, shell)
}

fn harmonic_average(lhs: Real, rhs: Real) -> Real {
    2.0 / (1.0 / lhs + 1.0 / rhs)
}
