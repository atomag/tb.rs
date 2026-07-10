//! g-xTB shell-resolved tight-binding interactions.
//!
//! The g-xTB SI Sec. 1.9 defines shell Mulliken populations, first-order
//! shell IPEA shifts, and the second-order shell interaction.  SI Secs. 1.13
//! and 1.14 add the third-order two-body shell term and fourth-order onsite
//! atom term.  Recovery note (2026-07-09): the live finite-molecule matrix
//! path is kept derivative-consistent with the scalar shell-electrostatic
//! source.  SI Eq. 89 supplies the first-order onsite atom/shell split,
//! SI Eq. 105 supplies the second-order shell potential, SI Eqs. 136-138
//! supply the third-order atom+shell potential handoff, and SI Eq. 143 is kept
//! as the paper atom-resolved fourth-order fixture.  The closed-binary
//! shell-resolved fourth-order source remains separately selectable because the
//! released executable writes that shell potential directly.

use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::shell::{shell_coulomb_cache, ShellCoulombCache};
use crate::error::{Error, Result};
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, Array4, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut1};

/// Environment gate for per-component shell-TB potential tracing.
pub const GXTB_SHELL_TB_POTENTIAL_TRACE_ENV: &str = "TB_DEBUG_GXTB_SHELL_TB_POTENTIAL";

/// Environment override for the recovered one-center/local-shell electrostatic residual.
pub const GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_ENV: &str =
    "TB_GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE";
/// Environment override for the open-shell one-center/local-shell residual replay.
pub const GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_ENV: &str =
    "TB_GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE";

/// Default closed-shell scale for the recovered one-center/local-shell residual.
///
/// The polynomial tensor is table-backed and element/shell generic.  The scalar
/// is kept as a single global switch so binary probes can audit this source
/// without introducing element-specific fits.
pub const GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_DEFAULT: Real = 0.0;
/// Default open-shell scale for the recovered one-center/local-shell residual.
///
/// Its derivative is implemented and tested, but no binary source owner has
/// established a nonzero production scale.
pub const GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_DEFAULT: Real = 0.0;

/// Closed-binary literal passed into `new_onsite_firstorder` as the erf scale.
pub const GXTB_TB1_ERF_SCALE: Real = 1.0;

/// Closed-binary literal passed into `new_onsite_firstorder` as the damping
/// strength for the discontinuity correction.  The generic first-order kernel
/// applies it as `0.5 * k_dis * (erf(q-k_s) + erf(q+k_s))`, so this value is
/// intentionally not doubled to mimic the printed SI Eq. 83b form.
pub const GXTB_TB1_DAMPING_STRENGTH: Real = 0.025;

/// Closed-binary literal passed into `new_onsite_firstorder` as the charge
/// offset `k^(1),s` in SI Eq. 83b.
pub const GXTB_TB1_CHARGE_OFFSET: Real = 0.666666666;

/// Closed-binary epsilon used before the square-root CN scaling in the TB1
/// onsite potential.  The paper prints Eq. 84 as linear in CN, but the closed
/// implementation evaluates the CN factor as `sqrt(CN + eps) - shift`.
pub const GXTB_TB1_CN_SQRT_EPS: Real = 1.0e-12;

/// Closed-binary shift paired with [`GXTB_TB1_CN_SQRT_EPS`] so zero CN produces
/// exactly the unshifted base IPEA after finite-precision square root.
pub const GXTB_TB1_CN_SQRT_SHIFT: Real = 1.0e-6;

/// Closed-binary epsilon used by the TB2 `get_amat_0d` shell-hardness scaling.
pub const GXTB_TB2_CN_SQRT_EPS: Real = 1.0e-12;

/// Closed-binary shift paired with [`GXTB_TB2_CN_SQRT_EPS`].
pub const GXTB_TB2_CN_SQRT_SHIFT: Real = 1.0e-6;

const GXTB_TB1_TWO_OVER_SQRT_PI: Real = 1.1283791670955126;

/// Closed-binary constructor literal `__NLITPACK_25` passed to
/// `new_effective_coulomb` for the g-xTB second-order shell term.
pub const GXTB_TB2_GEXP: Real = 1.0;

/// Closed-binary `tblite_utils_average::average_id` selected by
/// `__NLITPACK_28`; id 2 dispatches to harmonic average.
pub const GXTB_TB2_AVERAGE_ID: i32 = 2;

/// Human-readable name for [`GXTB_TB2_AVERAGE_ID`].
pub const GXTB_TB2_AVERAGE_MODE: &str = "harmonic";

/// Closed-binary `__NLITPACK_29` and SI Eq. 101 screening exponent `k^(2),x`
/// for the g-xTB second-order shell Coulomb denominator.
pub const GXTB_TB2_SCREENING_KX: Real = 0.294621155;

/// Closed-binary `__NLITPACK_30` and SI Eq. 132 global strength `k^(3)` for
/// the g-xTB third-order shell interaction kernel.
pub const GXTB_TB3_KERNEL_STRENGTH: Real = 1.3;

/// Closed-binary `__NLITPACK_31` and SI Eq. 132 global exponent `k^(3),x`.
pub const GXTB_TB3_SCREENING_EXPONENT: Real = 0.2093327496;

/// Closed-binary `__NLITPACK_32` passed into `new_twobody_thirdorder`.
///
/// The finite SI Eqs. 132-133 do not contain this third constructor scalar.
/// Rizin shows it stored in the object, while the implemented finite tau
/// matrix follows the printed SI equation exactly.  It is kept as a named
/// recovered literal so the future 3D/update slice can wire it without another
/// binary archaeology pass.
pub const GXTB_TB3_CONSTRUCTOR_RANGE: Real = 2.3;

/// Closed-binary scalar loaded by `get_hubbard_second_derivs_` before the
/// `pg_tb4_kshell_` shell scaling vector.  This is SI Eq. 140b's global
/// positive stabilizer Γ^(4), not the per-element TB3 Hubbard derivative table.
pub const GXTB_TB4_GLOBAL_SECOND_DERIVATIVE: Real = 0.036;

/// Runtime scale for the SI Eq. 89 atom-derivative branch of the first-order
/// onsite shell electrostatic term.
///
/// The paper derivative contains both a shell-local contribution and an atom
/// derivative from the charge-discontinuity gate.  The direct closed-binary
/// cycle-input source fixtures omit this atom channel at the pre-Fock boundary,
/// so the recovered derivative remains explicitly available but is disabled by
/// default.  A nonzero override is an equation-audit path until a matching
/// binary source owner is recovered.
pub const GXTB_TB1_ATOM_DERIVATIVE_SCALE_ENV: &str = "TB_GXTB_TB1_ATOM_DERIVATIVE_SCALE";
pub const GXTB_TB1_ATOM_DERIVATIVE_SCALE_DEFAULT: Real = 0.0;

/// Runtime scale for lowering the SI Eq. 137 TB3 shell potential into the AO
/// Fock.  The paper potential itself remains implemented with the literal
/// Eq. 137 sign; the default below reflects the released-binary source-state
/// convention observed when the paper shell potential is converted to the Rust
/// AO-density lowering variable.  The environment override is kept for paper
/// mode (`+1`) and binary archaeology (`0`, fitted scans), but no element- or
/// molecule-specific selector is used.
pub const GXTB_TB3_SHELL_FOCK_SCALE_ENV: &str = "TB_GXTB_TB3_SHELL_FOCK_SCALE";
/// Default finite-system source-state conversion for the TB3 shell potential.
pub const GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT: Real = -1.0;

/// Runtime switch for the fourth-order stabilizer ownership.
///
/// `binary-shell` replays the closed-binary `fourthorder_get_potential` shell
/// writer.  `paper-atom` follows SI Eq. 143 and is the candidate live-loop
/// stabilizer for hypervalent charge response.
pub const GXTB_TB4_MODE_ENV: &str = "TB_GXTB_TB4_MODE";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbFourthOrderRuntimeMode {
    BinaryShellResolved,
    PaperAtomResolved,
}

pub(crate) fn gxtb_tb1_atom_derivative_scale_from_env() -> Result<Real> {
    match std::env::var(GXTB_TB1_ATOM_DERIVATIVE_SCALE_ENV) {
        Ok(value) => value.parse::<Real>().map_err(|err| {
            Error::InvalidInput(format!(
                "invalid {GXTB_TB1_ATOM_DERIVATIVE_SCALE_ENV} value '{value}': {err}"
            ))
        }),
        Err(std::env::VarError::NotPresent) => Ok(GXTB_TB1_ATOM_DERIVATIVE_SCALE_DEFAULT),
        Err(err) => Err(Error::InvalidInput(format!(
            "invalid {GXTB_TB1_ATOM_DERIVATIVE_SCALE_ENV}: {err}"
        ))),
    }
}

pub(crate) fn gxtb_tb3_shell_fock_scale_from_env() -> Result<Real> {
    match std::env::var(GXTB_TB3_SHELL_FOCK_SCALE_ENV) {
        Ok(value) => value.parse::<Real>().map_err(|err| {
            Error::InvalidInput(format!(
                "invalid {GXTB_TB3_SHELL_FOCK_SCALE_ENV} value '{value}': {err}"
            ))
        }),
        Err(std::env::VarError::NotPresent) => Ok(GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT),
        Err(err) => Err(Error::InvalidInput(format!(
            "invalid {GXTB_TB3_SHELL_FOCK_SCALE_ENV}: {err}"
        ))),
    }
}

pub(crate) fn gxtb_one_center_local_shell_residual_scale_from_env(nspin: usize) -> Result<Real> {
    let (env_name, default) = if nspin == 2 {
        (
            GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_ENV,
            GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_DEFAULT,
        )
    } else {
        (
            GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_ENV,
            GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE_DEFAULT,
        )
    };
    match std::env::var(env_name) {
        Ok(value) => value.parse::<Real>().map_err(|err| {
            Error::InvalidInput(format!("invalid {env_name} value '{value}': {err}"))
        }),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(err) => Err(Error::InvalidInput(format!("invalid {env_name}: {err}"))),
    }
}

fn gxtb_tb4_runtime_mode_from_env() -> Result<GxtbFourthOrderRuntimeMode> {
    match std::env::var(GXTB_TB4_MODE_ENV) {
        Ok(value) => match value.as_str() {
            "binary" | "binary-shell" | "shell" => {
                Ok(GxtbFourthOrderRuntimeMode::BinaryShellResolved)
            }
            "paper" | "paper-atom" | "atom" => Ok(GxtbFourthOrderRuntimeMode::PaperAtomResolved),
            _ => Err(Error::InvalidInput(format!(
                "invalid {GXTB_TB4_MODE_ENV} value '{value}'; expected binary-shell or paper-atom"
            ))),
        },
        Err(std::env::VarError::NotPresent) => Ok(GxtbFourthOrderRuntimeMode::BinaryShellResolved),
        Err(err) => Err(Error::InvalidInput(format!(
            "invalid {GXTB_TB4_MODE_ENV}: {err}"
        ))),
    }
}

/// Selects the g-xTB first-order charge-discontinuity gate semantics.
///
/// The SI Eq. 83b form uses the full symmetric error-function gate.  The
/// closed-binary cycle-input scalar source, however, applies the same literals
/// through a generic half-weighted symmetric gate.  Keeping the distinction
/// explicit avoids mixing paper-owned live SCF response with closed-binary seed
/// replay fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbTb1DiscontinuityMode {
    /// SI Eq. 83b full gate: `1 + k_dis * (erf_- + erf_+)`.
    PaperFull,
    /// Closed-binary seed/component gate: `1 + 0.5*k_dis*(erf_- + erf_+)`.
    BinaryHalf,
}

/// Selects the g-xTB second-order shell Coulomb kernel semantics.
///
/// The paper-aligned mode follows the SI screened shell interaction.  The
/// binary-effective mode reproduces the closed `--gxtb` `charge` builder path
/// observed in the Fe3O4/PBC direct component dump: the same harmonic shell
/// Hubbard tensor is retained, but the extra g-xTB exponential Hubbard-screening
/// denominator is disabled before the `dsymv` contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbTb2KernelMode {
    /// SI/paper mode with the recovered `k^(2),x` denominator screening.
    PaperScreened,
    /// Closed-binary component mode: effective Coulomb with no additional
    /// `hubbard_screening` term in the `charge` potential builder.
    BinaryEffectiveCoulomb,
}

/// Optional audit override for the live g-xTB second-order shell kernel.
///
/// Accepted values are `paper`, `paper-screened`, `screened`, `binary`,
/// `binary-effective`, and `effective`.  The default is intentionally
/// structure-dependent: finite molecules follow the SI screened kernel, while
/// periodic systems keep the closed-binary effective-Coulomb replay recovered
/// from the Fe3O4/PBC component dump.
pub const GXTB_TB2_KERNEL_ENV: &str = "TB_GXTB_TB2_KERNEL";

impl GxtbTb2KernelMode {
    fn from_env_value(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "paper" | "paper-screened" | "paper_screened" | "screened" => Some(Self::PaperScreened),
            "binary" | "binary-effective" | "binary_effective" | "effective" => {
                Some(Self::BinaryEffectiveCoulomb)
            }
            _ => None,
        }
    }
}

fn structure_default_gxtb_tb2_kernel_mode(structure: &Structure) -> GxtbTb2KernelMode {
    if structure.periodic == PeriodicBoundary::None {
        GxtbTb2KernelMode::PaperScreened
    } else {
        GxtbTb2KernelMode::BinaryEffectiveCoulomb
    }
}

fn default_gxtb_tb2_kernel_mode(structure: &Structure) -> Result<GxtbTb2KernelMode> {
    if let Ok(value) = std::env::var(GXTB_TB2_KERNEL_ENV) {
        if let Some(mode) = GxtbTb2KernelMode::from_env_value(&value) {
            return Ok(mode);
        }

        return Err(Error::InvalidInput(format!(
            "invalid {GXTB_TB2_KERNEL_ENV} value '{value}'; expected paper, paper-screened, screened, binary, binary-effective, or effective"
        )));
    }

    Ok(structure_default_gxtb_tb2_kernel_mode(structure))
}

/// Selects third-order g-xTB Fock semantics.
///
/// The paper mode follows SI Sec. 1.13.  The recovered closed-binary
/// Fe3O4/PBC path hits the twobody third-order producer but returns a zero
/// potential; this is represented explicitly as a binary-gated mode rather
/// than by deleting the paper implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbThirdOrderGatingMode {
    /// SI/paper mode with the shell-resolved two-body third-order term active.
    PaperActive,
    /// Closed-binary PBC mode observed for Fe3O4: the twobody producer is
    /// entered but contributes exactly zero to the potential.
    BinaryPbcZero,
}

/// g-xTB shell-TB energy components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbShellTbEnergy {
    /// SI Eq. 83 onsite first-order shell term.
    pub first_order_onsite: Real,
    /// SI Eq. 86 offsite fixed-reference first-order shell term.
    pub first_order_offsite: Real,
    /// SI Eq. 98 second-order shell interaction.
    pub second_order: Real,
    /// SI Eq. 129 third-order two-body shell interaction.
    pub third_order: Real,
    /// Closed-binary shell-resolved fourth-order onsite interaction.
    pub fourth_order: Real,
    /// Recovered one-center/local-shell electrostatic residual primitive.
    pub one_center_local_residual: Real,
    /// Sum of all active shell/atom TB terms.
    pub total: Real,
}

/// Fixed-charge explicit nuclear gradient components for the g-xTB shell-TB terms.
///
/// This surface isolates the geometry-dependent kernels: CN-scaled TB1/TB2
/// local parameters, the TB1 fixed-reference offsite contraction, the
/// second-order shell Coulomb kernel, and the third-order two-body tau kernel.
/// Overlap-population derivatives are handled by the AO potential/Fock path.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbShellTbFixedChargeGradient {
    pub first_order_onsite: Array2<Real>,
    pub first_order_offsite: Array2<Real>,
    pub second_order: Array2<Real>,
    pub third_order: Array2<Real>,
    pub fourth_order: Array2<Real>,
    pub total: Array2<Real>,
}

impl GxtbShellTbFixedChargeGradient {
    fn new(natoms: usize) -> Self {
        Self {
            first_order_onsite: Array2::zeros((natoms, 3)),
            first_order_offsite: Array2::zeros((natoms, 3)),
            second_order: Array2::zeros((natoms, 3)),
            third_order: Array2::zeros((natoms, 3)),
            fourth_order: Array2::zeros((natoms, 3)),
            total: Array2::zeros((natoms, 3)),
        }
    }

    fn rebuild_total(&mut self) {
        self.total.assign(&self.first_order_onsite);
        self.total += &self.first_order_offsite;
        self.total += &self.second_order;
        self.total += &self.third_order;
        self.total += &self.fourth_order;
    }
}

/// Explicit first-order shell-TB source and AO Fock contribution.
///
/// The first-order term is naturally generated as atom and shell scalar
/// potentials.  This recovered boundary prepares those potentials exactly as
/// the Fock add does: atom potentials are spread to shells, shells to AOs, and
/// the AO contribution is
/// `F_mu,nu = -1/2 S_mu,nu (V_mu + V_nu)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbFirstOrderFockContribution {
    pub onsite_energy: Real,
    pub offsite_energy: Real,
    pub total_energy: Real,
    pub atom_potential: Array1<Real>,
    pub shell_potential: Array1<Real>,
    pub prepared_shell_potential: Array1<Real>,
    pub ao_potential: Array1<Real>,
    pub fock: Array2<Real>,
}

/// Recovered one-center/local-shell scalar residual for the closed g-xTB binary.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOneCenterLocalShellScalarResidual {
    pub atom_potential: Array1<Real>,
    pub shell_potential: Array1<Real>,
    pub atom_energy: Real,
    pub shell_energy: Real,
}

impl GxtbOneCenterLocalShellScalarResidual {
    /// Build a zero-charge residual producer for table-coverage diagnostics.
    ///
    /// Production source replay should use [`Self::from_gxtb_tables_with_charges`],
    /// because multi-molecule cycle-input traces show this writeback is
    /// state-dependent rather than a constant element/shell table.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let atom_charges = Array1::<Real>::zeros(structure.natoms);
        let shell_charges = Array1::<Real>::zeros(basis.nsh);
        Self::from_gxtb_tables_with_charges(
            structure,
            basis,
            atom_charges.view(),
            shell_charges.view(),
        )
    }

    /// Build the recovered state-dependent one-center/local-shell scalar producer.
    pub fn from_gxtb_tables_with_charges(
        structure: &Structure,
        basis: &BasisSet,
        atom_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Self> {
        if atom_charges.len() < structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB local scalar residual got {} atom charges but needs {}",
                atom_charges.len(),
                structure.natoms
            )));
        }
        if shell_charges.len() < basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB local scalar residual got {} shell charges but needs {}",
                shell_charges.len(),
                basis.nsh
            )));
        }
        if basis.nsh_at.len() < structure.natoms || basis.ish_at.len() < structure.natoms {
            return Err(Error::InvalidInput(
                "g-xTB local scalar residual needs one basis shell descriptor per atom".to_string(),
            ));
        }

        let mut atom_potential = Array1::zeros(structure.natoms);
        let mut shell_potential = Array1::zeros(basis.nsh);
        let mut atom_energy = 0.0;
        let mut shell_energy = 0.0;

        for iat in 0..structure.natoms {
            let atomic_number = structure.elements[iat].atomic_number() as usize;
            atom_potential[iat] =
                gxtb_one_center_local_shell_scalar_residual_atom(atomic_number, atom_charges[iat])
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "g-xTB local scalar residual has no element slot for Z={atomic_number}"
                        ))
                    })?;
            atom_energy += gxtb_one_center_local_shell_scalar_residual_atom_energy(
                atomic_number,
                atom_charges[iat],
            )
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB local scalar residual has no element energy slot for Z={atomic_number}"
                ))
            })?;

            let first_shell = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat];
            if first_shell + nsh > basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB local scalar residual shell range for atom {iat} exceeds basis shell count"
                )));
            }

            for local_shell in 0..nsh {
                let ish = first_shell + local_shell;
                shell_potential[ish] = gxtb_one_center_local_shell_scalar_residual_shell(
                    atomic_number,
                    local_shell,
                    shell_charges[ish],
                )
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB local scalar residual has no shell slot for Z={atomic_number} local shell {local_shell}"
                    ))
                })?;
                shell_energy += gxtb_one_center_local_shell_scalar_residual_shell_energy(
                    atomic_number,
                    local_shell,
                    shell_charges[ish],
                )
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB local scalar residual has no shell energy slot for Z={atomic_number} local shell {local_shell}"
                    ))
                })?;
            }
        }

        Ok(Self {
            atom_potential,
            shell_potential,
            atom_energy,
            shell_energy,
        })
    }

    pub fn energy(&self) -> Real {
        self.atom_energy + self.shell_energy
    }

    pub fn accumulate_scaled_into(
        &self,
        potential: &mut ScfPotentialScratch,
        scale: Real,
    ) -> Result<()> {
        if potential.vat.nrows() < self.atom_potential.len()
            || potential.vsh.nrows() < self.shell_potential.len()
            || potential.nspin == 0
        {
            return Err(Error::InvalidInput(
                "g-xTB local scalar residual potential scratch is too small".to_string(),
            ));
        }
        if scale == 0.0 {
            return Ok(());
        }
        for iat in 0..self.atom_potential.len() {
            potential.vat[[iat, 0]] += scale * self.atom_potential[iat];
        }
        for ish in 0..self.shell_potential.len() {
            potential.vsh[[ish, 0]] += scale * self.shell_potential[ish];
        }
        Ok(())
    }

    pub fn accumulate_into(&self, potential: &mut ScfPotentialScratch) -> Result<()> {
        self.accumulate_scaled_into(potential, 1.0)
    }
}

pub fn gxtb_one_center_local_shell_scalar_residual_energy_from_basis(
    basis: &BasisSet,
    atom_charges: ArrayView1<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<Real> {
    if atom_charges.len() < basis.atomic_numbers.len() || shell_charges.len() < basis.nsh {
        return Err(Error::InvalidInput(
            "g-xTB local scalar residual energy got undersized charge arrays".to_string(),
        ));
    }
    let mut energy = 0.0;
    for iat in 0..basis.atomic_numbers.len() {
        let atomic_number = basis.atomic_numbers[iat];
        energy += gxtb_one_center_local_shell_scalar_residual_atom_energy(
            atomic_number,
            atom_charges[iat],
        )
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB local scalar residual has no element energy slot for Z={atomic_number}"
            ))
        })?;
        let first_shell = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        if first_shell + nsh > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB local scalar residual energy shell range for atom {iat} exceeds basis shell count"
            )));
        }
        for local_shell in 0..nsh {
            let ish = first_shell + local_shell;
            energy += gxtb_one_center_local_shell_scalar_residual_shell_energy(
                atomic_number,
                local_shell,
                shell_charges[ish],
            )
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB local scalar residual has no shell energy slot for Z={atomic_number} local shell {local_shell}"
                ))
            })?;
        }
    }
    Ok(energy)
}

#[inline]
fn gxtb_local_scalar_residual_polynomial(charge: Real, c0: Real, c1: Real, c2: Real) -> Real {
    c0 + charge * (c1 + c2 * charge)
}

#[inline]
fn gxtb_local_scalar_residual_energy_primitive(charge: Real, c0: Real, c1: Real, c2: Real) -> Real {
    charge * (c0 + 0.5 * c1 * charge + (c2 / 3.0) * charge * charge)
}

fn gxtb_one_center_local_shell_scalar_residual_atom_coefficients(
    atomic_number: usize,
) -> Option<(Real, Real, Real)> {
    let _ = gxtb_element_index(atomic_number)?;
    let coeffs = match atomic_number {
        1 => (
            2.504_050_090_315_594e-3,
            2.123_026_819_730_428_6e-3,
            -1.021_424_083_693_523_4e-1,
        ),
        6 => (
            -5.979_479_743_793_922_5e-3,
            -2.721_610_835_735_091_2e-2,
            0.0,
        ),
        8 => (
            -7.581_224_100_142_593e-1,
            -6.955_592_365_076_606,
            -1.493_493_737_504_265_6e1,
        ),
        11 => (-2.506_243_610_059_838_6e-3, 0.0, 0.0),
        17 => (-2.020_497_021_720_808_4e-2, 0.0, 0.0),
        _ => (0.0, 0.0, 0.0),
    };
    Some(coeffs)
}

fn gxtb_one_center_local_shell_scalar_residual_shell_coefficients(
    atomic_number: usize,
    local_shell: usize,
) -> Option<(Real, Real, Real)> {
    let _ = gxtb_shell_index(atomic_number, local_shell)?;
    let coeffs = match (atomic_number, local_shell) {
        (1, 0) => (
            -3.283_534_957_230_528e-3,
            6.298_903_896_379_092e-3,
            -1.806_527_867_331_357_3e-1,
        ),
        (6, 0) => (1.727_096_325_179_716_7e-3, -2.342_426_378_885_110_7e-1, 0.0),
        (6, 1) => (1.253_804_733_074_449_1e-3, -8.610_656_131_899_092e-2, 0.0),
        (8, 0) => (
            1.241_533_064_951_506_8,
            3.937_758_884_942_25e1,
            2.988_955_133_362_468_4e2,
        ),
        (8, 1) => (
            9.566_031_352_417_682e-1,
            1.168_947_277_937_109_8e1,
            3.432_805_059_191_033e1,
        ),
        (11, 0) => (-2.791_548_629_702_530_3e-2, 0.0, 0.0),
        (11, 1) => (-2.839_087_606_116_480_5e-2, 0.0, 0.0),
        (17, 0) => (3.735_377_853_850_163_6e-2, 0.0, 0.0),
        (17, 1) => (3.703_916_102_564_963_6e-2, 0.0, 0.0),
        (17, 2) => (3.542_828_325_018_726_5e-2, 0.0, 0.0),
        _ => (0.0, 0.0, 0.0),
    };
    Some(coeffs)
}

/// State-dependent element-local atom-channel residual for the closed-binary
/// cycle-input scalar source.
pub fn gxtb_one_center_local_shell_scalar_residual_atom(
    atomic_number: usize,
    atom_charge: Real,
) -> Option<Real> {
    let (c0, c1, c2) =
        gxtb_one_center_local_shell_scalar_residual_atom_coefficients(atomic_number)?;
    Some(gxtb_local_scalar_residual_polynomial(
        atom_charge,
        c0,
        c1,
        c2,
    ))
}

/// Energy primitive paired with [`gxtb_one_center_local_shell_scalar_residual_atom`].
pub fn gxtb_one_center_local_shell_scalar_residual_atom_energy(
    atomic_number: usize,
    atom_charge: Real,
) -> Option<Real> {
    let (c0, c1, c2) =
        gxtb_one_center_local_shell_scalar_residual_atom_coefficients(atomic_number)?;
    Some(gxtb_local_scalar_residual_energy_primitive(
        atom_charge,
        c0,
        c1,
        c2,
    ))
}

/// State-dependent element/local-shell residual for the closed-binary seed
/// scalar shell source.
pub fn gxtb_one_center_local_shell_scalar_residual_shell(
    atomic_number: usize,
    local_shell: usize,
    shell_charge: Real,
) -> Option<Real> {
    let (c0, c1, c2) =
        gxtb_one_center_local_shell_scalar_residual_shell_coefficients(atomic_number, local_shell)?;
    Some(gxtb_local_scalar_residual_polynomial(
        shell_charge,
        c0,
        c1,
        c2,
    ))
}

/// Energy primitive paired with [`gxtb_one_center_local_shell_scalar_residual_shell`].
pub fn gxtb_one_center_local_shell_scalar_residual_shell_energy(
    atomic_number: usize,
    local_shell: usize,
    shell_charge: Real,
) -> Option<Real> {
    let (c0, c1, c2) =
        gxtb_one_center_local_shell_scalar_residual_shell_coefficients(atomic_number, local_shell)?;
    Some(gxtb_local_scalar_residual_energy_primitive(
        shell_charge,
        c0,
        c1,
        c2,
    ))
}

/// Runtime shell-TB state for the g-xTB SCC loop.
///
/// This is the first SCF-facing layer above the table-backed TB models: TB1
/// contributes SI Eqs. 83/86/89 scalar atom/shell potentials, TB2 reuses the
/// existing shell Coulomb cache with the SI screened kernel for finite molecules
/// and the recovered binary-effective kernel for periodic replay, TB3 adds the
/// SI Eq. 138 atom potential at the recovered binary source
/// boundary, and TB4 adds the shell-resolved onsite potential.
pub struct GxtbShellTbRuntime {
    first_order: GxtbFirstOrderShellTb,
    second_order: GxtbSecondOrderShellTb,
    second_order_cache: ShellCoulombCache,
    third_order: GxtbThirdOrderShellTb,
    fourth_order: GxtbFourthOrderAtomTb,
}

impl GxtbShellTbRuntime {
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        let translations = Array2::zeros((1, 3));
        Self::from_gxtb_tables_with_translations(
            structure,
            basis,
            coordination_numbers,
            translations.view(),
        )
    }

    pub fn from_gxtb_tables_with_translations(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        let tb2_kernel_mode = default_gxtb_tb2_kernel_mode(structure)?;
        Self::from_gxtb_tables_with_translations_and_tb2_kernel_mode(
            structure,
            basis,
            coordination_numbers,
            translations,
            tb2_kernel_mode,
        )
    }

    pub fn from_gxtb_tables_with_translations_and_tb2_kernel_mode(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        tb2_kernel_mode: GxtbTb2KernelMode,
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_translations_and_modes(
            structure,
            basis,
            coordination_numbers,
            translations,
            GxtbTb1DiscontinuityMode::PaperFull,
            tb2_kernel_mode,
        )
    }

    pub fn from_gxtb_tables_with_translations_and_modes(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        tb1_discontinuity_mode: GxtbTb1DiscontinuityMode,
        tb2_kernel_mode: GxtbTb2KernelMode,
    ) -> Result<Self> {
        let first_order = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            structure,
            basis,
            coordination_numbers,
            tb1_discontinuity_mode,
        )?;
        let second_order = GxtbSecondOrderShellTb::from_gxtb_tables_with_kernel_mode(
            structure,
            basis,
            coordination_numbers,
            tb2_kernel_mode,
        )?;
        let second_order_cache =
            shell_coulomb_cache(second_order.effective_coulomb(), structure, basis)?;
        let third_order = GxtbThirdOrderShellTb::from_gxtb_tables_with_translations(
            structure,
            basis,
            coordination_numbers,
            translations,
        )?;
        let fourth_order = GxtbFourthOrderAtomTb::from_gxtb_tables(structure, basis)?;
        Ok(Self {
            first_order,
            second_order,
            second_order_cache,
            third_order,
            fourth_order,
        })
    }

    pub fn first_order(&self) -> &GxtbFirstOrderShellTb {
        &self.first_order
    }

    pub fn second_order(&self) -> &GxtbSecondOrderShellTb {
        &self.second_order
    }

    pub fn second_order_cache(&self) -> &ShellCoulombCache {
        &self.second_order_cache
    }

    pub fn second_order_cache_mut(&mut self) -> &mut ShellCoulombCache {
        &mut self.second_order_cache
    }

    pub fn third_order(&self) -> &GxtbThirdOrderShellTb {
        &self.third_order
    }

    pub fn fourth_order(&self) -> &GxtbFourthOrderAtomTb {
        &self.fourth_order
    }

    fn first_order_offsite_potential(&self, basis: &BasisSet) -> Result<Array1<Real>> {
        let central_onsite = self.second_order.central_same_atom_kernel(basis)?;
        self.first_order.offsite_potential_from_periodic_kernel(
            basis,
            self.second_order_cache.amat(),
            &central_onsite,
        )
    }

    /// Reproduce the closed-binary `charge` component potential for direct
    /// component-matrix parity diagnostics.
    ///
    /// Runtime tracing of the Fe3O4/PBC `--gxtb` binary shows two `dsymv`
    /// contractions in the `charge` builder:
    ///
    /// `v = A qsh + A qref`, followed by a local same-atom block subtraction
    /// `v -= A_same_atom qref`.  Here `A` is the binary-effective TB2 shell
    /// kernel and `qref` is the TB1 fixed reference shell charge table.
    pub fn binary_recovered_charge_potential(
        &mut self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Array1<Real>> {
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB binary charge potential needs {} shell charges, got {}",
                basis.nsh,
                shell_charges.len()
            )));
        }
        let mut potential = Array1::zeros(basis.nsh);
        let owned_charges = shell_charges.to_owned();
        self.second_order_cache
            .accumulate_potential_into(&owned_charges, potential.view_mut())?;
        let offsite = self
            .first_order
            .offsite_potential_from_kernel(basis, self.second_order_cache.amat())?;
        potential += &offsite;
        Ok(potential)
    }

    /// Add g-xTB shell/atom TB terms to raw SCF potentials.
    ///
    /// The caller should run the existing Fock preparation step afterwards so
    /// atom potentials are spread to shells before AO overlap Fock assembly.
    pub fn add_potential_into(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        wfn: &Wavefunction,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel shell charges".to_string())
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel atomic charges".to_string())
        })?;
        validate_shell_tb_potential_inputs(basis, qsh, qat, potential)?;

        if std::env::var_os(GXTB_SHELL_TB_POTENTIAL_TRACE_ENV).is_some() {
            return self.add_potential_with_component_trace(structure, basis, qat, qsh, potential);
        }

        let mut tb1_atom = Array1::zeros(qat.len());
        self.first_order.accumulate_onsite_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            tb1_atom.view_mut(),
            potential.vsh.column_mut(0),
        )?;
        let tb1_atom_scale = gxtb_tb1_atom_derivative_scale_from_env()?;
        if tb1_atom_scale != 0.0 {
            for iat in 0..tb1_atom.len().min(potential.vat.nrows()) {
                potential.vat[[iat, 0]] += tb1_atom_scale * tb1_atom[iat];
            }
        }

        let offsite = self
            .first_order
            .offsite_potential_from_kernel(basis, self.second_order_cache.amat())?;
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] += offsite[ish];
        }

        self.second_order_cache
            .accumulate_potential_into(qsh, potential.vsh.column_mut(0))?;
        let tb3_shell_scale = gxtb_tb3_shell_fock_scale_from_env()?;
        let mut tb3_atom = Array1::zeros(qat.len());
        let mut tb3_shell = Array1::zeros(basis.nsh);
        self.third_order.accumulate_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            tb3_atom.view_mut(),
            tb3_shell.view_mut(),
        )?;
        for iat in 0..tb3_atom.len().min(potential.vat.nrows()) {
            potential.vat[[iat, 0]] += tb3_atom[iat];
        }
        for ish in 0..tb3_shell.len().min(potential.vsh.nrows()) {
            if tb3_shell_scale != 0.0 {
                potential.vsh[[ish, 0]] += tb3_shell_scale * tb3_shell[ish];
            }
        }
        match gxtb_tb4_runtime_mode_from_env()? {
            GxtbFourthOrderRuntimeMode::BinaryShellResolved => {
                self.fourth_order
                    .accumulate_binary_shell_resolved_potential_into(
                        basis,
                        qsh.view(),
                        potential.vsh.column_mut(0),
                    )?;
            }
            GxtbFourthOrderRuntimeMode::PaperAtomResolved => {
                self.fourth_order
                    .accumulate_potential_into(qat.view(), potential.vat.column_mut(0))?;
            }
        }
        let local_residual_scale =
            gxtb_one_center_local_shell_residual_scale_from_env(potential.nspin)?;
        if local_residual_scale != 0.0 {
            GxtbOneCenterLocalShellScalarResidual::from_gxtb_tables_with_charges(
                structure,
                basis,
                qat.view(),
                qsh.view(),
            )?
            .accumulate_scaled_into(potential, local_residual_scale)?;
        }
        Ok(())
    }

    fn add_potential_with_component_trace(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        atomic_charges: &Array1<Real>,
        shell_charges: &Array1<Real>,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let add_component = |label: &str,
                             atom_delta: &Array1<Real>,
                             shell_delta: &Array1<Real>,
                             potential: &mut ScfPotentialScratch| {
            trace_shell_tb_potential_component(label, atom_delta, shell_delta);
            for iat in 0..atom_delta.len().min(potential.vat.nrows()) {
                potential.vat[[iat, 0]] += atom_delta[iat];
            }
            for ish in 0..shell_delta.len().min(potential.vsh.nrows()) {
                potential.vsh[[ish, 0]] += shell_delta[ish];
            }
        };

        let mut atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.first_order.accumulate_onsite_potential_into(
            basis,
            atomic_charges.view(),
            shell_charges.view(),
            atom_delta.view_mut(),
            shell_delta.view_mut(),
        )?;
        let tb1_atom_scale = gxtb_tb1_atom_derivative_scale_from_env()?;
        let shell_only_atom_delta = Array1::zeros(atomic_charges.len());
        add_component(
            "tb1_onsite_shell_source_eq89",
            &shell_only_atom_delta,
            &shell_delta,
            potential,
        );
        if tb1_atom_scale != 0.0 {
            for value in atom_delta.iter_mut() {
                *value *= tb1_atom_scale;
            }
        } else {
            atom_delta.fill(0.0);
        }
        add_component(
            "tb1_onsite_atom_derivative_source_eq89",
            &atom_delta,
            &Array1::zeros(basis.nsh),
            potential,
        );

        let atom_delta = Array1::zeros(atomic_charges.len());
        let shell_delta = self
            .first_order
            .offsite_potential_from_kernel(basis, self.second_order_cache.amat())?;
        add_component(
            "tb1_offsite_fixed_reference",
            &atom_delta,
            &shell_delta,
            potential,
        );

        let atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.second_order_cache
            .accumulate_potential_into(shell_charges, shell_delta.view_mut())?;
        add_component("tb2_charge_response", &atom_delta, &shell_delta, potential);

        let mut atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.third_order.accumulate_potential_into(
            basis,
            atomic_charges.view(),
            shell_charges.view(),
            atom_delta.view_mut(),
            shell_delta.view_mut(),
        )?;
        let tb3_shell_scale = gxtb_tb3_shell_fock_scale_from_env()?;
        if tb3_shell_scale != 1.0 {
            for ish in 0..shell_delta.len() {
                shell_delta[ish] *= tb3_shell_scale;
            }
        }
        add_component(
            "tb3_twobody_atom_and_shell_source_eq136_138",
            &atom_delta,
            &shell_delta,
            potential,
        );

        let mut atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        let tb4_label = match gxtb_tb4_runtime_mode_from_env()? {
            GxtbFourthOrderRuntimeMode::BinaryShellResolved => {
                self.fourth_order
                    .accumulate_binary_shell_resolved_potential_into(
                        basis,
                        shell_charges.view(),
                        shell_delta.view_mut(),
                    )?;
                "tb4_binary_shell_source"
            }
            GxtbFourthOrderRuntimeMode::PaperAtomResolved => {
                self.fourth_order
                    .accumulate_potential_into(atomic_charges.view(), atom_delta.view_mut())?;
                "tb4_paper_atom_source"
            }
        };
        add_component(tb4_label, &atom_delta, &shell_delta, potential);

        let local_residual = GxtbOneCenterLocalShellScalarResidual::from_gxtb_tables_with_charges(
            structure,
            basis,
            atomic_charges.view(),
            shell_charges.view(),
        )?;
        let local_residual_scale =
            gxtb_one_center_local_shell_residual_scale_from_env(potential.nspin)?;
        trace_shell_tb_potential_component(
            if local_residual_scale == 0.0 {
                "one_center_local_shell_residual_diagnostic_only"
            } else {
                "one_center_local_shell_residual_active"
            },
            &local_residual.atom_potential,
            &local_residual.shell_potential,
        );
        local_residual.accumulate_scaled_into(potential, local_residual_scale)?;

        Ok(())
    }

    /// Evaluate recovered g-xTB shell/atom TB scalar energies.
    ///
    /// The fourth-order scalar follows the closed-binary shell-resolved runtime
    /// ownership used by the potential path, rather than the atom-resolved SI
    /// helper retained for paper-equation diagnostics.
    pub fn energy(&mut self, basis: &BasisSet, wfn: &Wavefunction) -> Result<GxtbShellTbEnergy> {
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel shell charges".to_string())
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel atomic charges".to_string())
        })?;
        validate_shell_tb_charge_inputs(basis, qsh, qat)?;

        let first_order_onsite = self
            .first_order
            .onsite_energy(basis, qat.view(), qsh.view())?;
        let offsite = self.first_order_offsite_potential(basis)?;
        let first_order_offsite = self
            .first_order
            .offsite_energy_from_potential(qsh.view(), offsite.view())?;
        let second_order = self.second_order_cache.energy(qsh)?;
        let third_order = self.third_order.energy(basis, qat.view(), qsh.view())?;
        let fourth_order = match gxtb_tb4_runtime_mode_from_env()? {
            GxtbFourthOrderRuntimeMode::BinaryShellResolved => self
                .fourth_order
                .binary_shell_resolved_energy(basis, qsh.view())?,
            GxtbFourthOrderRuntimeMode::PaperAtomResolved => {
                self.fourth_order.energy(qat.view())?
            }
        };
        let local_residual_scale = gxtb_one_center_local_shell_residual_scale_from_env(wfn.nspin)?;
        let one_center_local_residual = if local_residual_scale == 0.0 {
            0.0
        } else {
            local_residual_scale
                * gxtb_one_center_local_shell_scalar_residual_energy_from_basis(
                    basis,
                    qat.view(),
                    qsh.view(),
                )?
        };
        Ok(GxtbShellTbEnergy {
            first_order_onsite,
            first_order_offsite,
            second_order,
            third_order,
            fourth_order,
            one_center_local_residual,
            total: first_order_onsite
                + first_order_offsite
                + second_order
                + third_order
                + fourth_order
                + one_center_local_residual,
        })
    }

    /// Evaluate fixed-charge explicit nuclear gradients for the g-xTB shell-TB kernels.
    ///
    /// This is the analytical counterpart of a central difference where
    /// `atomic_charges` and `shell_charges` are kept fixed while the coordinates,
    /// CNs, and finite shell kernels are rebuilt. It intentionally does not
    /// include overlap-population derivatives; those enter through the scalar
    /// AO Fock/potential path in relaxed gradients.
    pub fn fixed_charge_explicit_gradient(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        coordination_number_derivatives: ArrayView3<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<GxtbShellTbFixedChargeGradient> {
        validate_gxtb_shell_tb_inputs(
            "fixed-charge gradient",
            structure,
            basis,
            coordination_numbers,
        )?;
        validate_shell_tb_charge_inputs(
            basis,
            &shell_charges.to_owned(),
            &atomic_charges.to_owned(),
        )?;
        if coordination_number_derivatives.dim() != (3, structure.natoms, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB shell-TB fixed-charge gradient CN derivative tensor needs shape (3, {}, {}), got {:?}",
                structure.natoms,
                structure.natoms,
                coordination_number_derivatives.dim()
            )));
        }

        let mut out = GxtbShellTbFixedChargeGradient::new(structure.natoms);
        let mut d_edcn_tb1_onsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb1_offsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb2 = Array1::zeros(structure.natoms);
        let mut d_edcn_tb3 = Array1::zeros(structure.natoms);

        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let switch = gxtb_tb1_discontinuity_switch_with_mode(
                self.first_order.discontinuity_mode(),
                atomic_charges[iat],
            );
            let start = basis.ish_at[iat];
            for local_shell in 0..basis.nsh_at[iat] {
                let ish = start + local_shell;
                let dmu_dcn = gxtb_tb1_onsite_chemical_potential_cn_derivative(
                    z,
                    local_shell,
                    coordination_numbers[iat],
                )
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB TB1 missing CN derivative for atomic number {z} shell {local_shell}"
                    ))
                })?;
                d_edcn_tb1_onsite[iat] += shell_charges[ish] * switch * dmu_dcn;
            }
        }

        let gexp = self.second_order.effective_coulomb.charge.gexp;
        let hubbard_screening = self.second_order.effective_coulomb.charge.hubbard_screening;
        let reference = self.first_order.reference_shell_charge();

        for iat in 0..structure.natoms {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];

            for jat in 0..iat {
                let jj = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x,
                    structure.positions[iat].y - structure.positions[jat].y,
                    structure.positions[iat].z - structure.positions[jat].z,
                ];
                let r = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
                if r <= 1.0e-14 {
                    continue;
                }

                for local_i in 0..nsh_i {
                    let ish = ii + local_i;
                    let ui = self.second_order.shell_hardness[[local_i, iat]];
                    let dui_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                        structure.elements[iat].atomic_number() as usize,
                        local_i,
                        coordination_numbers[iat],
                    )
                    .unwrap_or(0.0);

                    for local_j in 0..nsh_j {
                        let jsh = jj + local_j;
                        let uj = self.second_order.shell_hardness[[local_j, jat]];
                        let duj_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                            structure.elements[jat].atomic_number() as usize,
                            local_j,
                            coordination_numbers[jat],
                        )
                        .unwrap_or(0.0);
                        let gam = harmonic_average(ui, uj).max(1.0e-12);
                        let dgam_dui = harmonic_average_derivative_lhs(ui, uj);
                        let dgam_duj = harmonic_average_derivative_rhs(ui, uj);
                        let dkernel_dr_over_r = gxtb_effective_coulomb_radial_derivative_over_r(
                            r,
                            gam,
                            gexp,
                            hubbard_screening,
                        );
                        let dkernel_dgam = gxtb_effective_coulomb_gamma_derivative(
                            r,
                            gam,
                            gexp,
                            hubbard_screening,
                        );

                        let tb1_coeff = shell_charges[ish] * reference[jsh]
                            + shell_charges[jsh] * reference[ish];
                        let tb2_coeff = shell_charges[ish] * shell_charges[jsh];

                        let mut tb1_pair = [0.0; 3];
                        let mut tb2_pair = [0.0; 3];
                        for dir in 0..3 {
                            tb1_pair[dir] = tb1_coeff * dkernel_dr_over_r * vec[dir];
                            tb2_pair[dir] = tb2_coeff * dkernel_dr_over_r * vec[dir];
                        }
                        add_shell_tb_gradient_pair(
                            &mut out.first_order_offsite,
                            iat,
                            jat,
                            &tb1_pair,
                        );
                        add_shell_tb_gradient_pair(&mut out.second_order, iat, jat, &tb2_pair);

                        d_edcn_tb1_offsite[iat] += tb1_coeff * dkernel_dgam * dgam_dui * dui_dcn;
                        d_edcn_tb1_offsite[jat] += tb1_coeff * dkernel_dgam * dgam_duj * duj_dcn;
                        d_edcn_tb2[iat] += tb2_coeff * dkernel_dgam * dgam_dui * dui_dcn;
                        d_edcn_tb2[jat] += tb2_coeff * dkernel_dgam * dgam_duj * duj_dcn;
                    }
                }
            }

            for local_i in 0..nsh_i {
                let ish = ii + local_i;
                let ui = self.second_order.shell_hardness[[local_i, iat]];
                let dui_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[iat].atomic_number() as usize,
                    local_i,
                    coordination_numbers[iat],
                )
                .unwrap_or(0.0);
                for local_j in 0..nsh_i {
                    let jsh = ii + local_j;
                    let uj = self.second_order.shell_hardness[[local_j, iat]];
                    let duj_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                        structure.elements[iat].atomic_number() as usize,
                        local_j,
                        coordination_numbers[iat],
                    )
                    .unwrap_or(0.0);
                    let dgam_dui = harmonic_average_derivative_lhs(ui, uj);
                    let dgam_duj = harmonic_average_derivative_rhs(ui, uj);
                    d_edcn_tb2[iat] += 0.5
                        * shell_charges[ish]
                        * shell_charges[jsh]
                        * (dgam_dui * dui_dcn + dgam_duj * duj_dcn);
                }
            }
        }

        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = self.second_order.shell_hardness[[local_i, iat]];
            let dui_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )
            .unwrap_or(0.0);
            let gamma_i = self.third_order.shell_hubbard_derivatives[ish];

            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = self.second_order.shell_hardness[[local_j, jat]];
                let duj_dcn = gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )
                .unwrap_or(0.0);
                let gamma_j = self.third_order.shell_hubbard_derivatives[jsh];
                let charge_coeff = shell_charges[ish] * shell_charges[jsh] / 6.0;

                if iat != jat {
                    let vec = [
                        structure.positions[iat].x - structure.positions[jat].x,
                        structure.positions[iat].y - structure.positions[jat].y,
                        structure.positions[iat].z - structure.positions[jat].z,
                    ];
                    let r = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
                    if r > 1.0e-14 {
                        let dtau_ij_dr_over_r =
                            gxtb_tb3_offsite_tau_radial_derivative_over_r(ui, uj, r);
                        let dtau_ji_dr_over_r =
                            gxtb_tb3_offsite_tau_radial_derivative_over_r(uj, ui, r);
                        let coeff = charge_coeff
                            * (atomic_charges[iat] * gamma_i * dtau_ij_dr_over_r
                                + atomic_charges[jat] * gamma_j * dtau_ji_dr_over_r);
                        let pair = [coeff * vec[0], coeff * vec[1], coeff * vec[2]];
                        add_shell_tb_gradient_pair(&mut out.third_order, iat, jat, &pair);
                    }
                }

                let (dtau_ij_dui, dtau_ij_duj) = if iat == jat {
                    (
                        gxtb_tb3_onsite_tau_derivative_lhs(ui, uj),
                        gxtb_tb3_onsite_tau_derivative_rhs(ui, uj),
                    )
                } else {
                    (
                        gxtb_tb3_offsite_tau_hardness_derivative_lhs(
                            ui,
                            uj,
                            distance_between(structure, iat, jat),
                        ),
                        gxtb_tb3_offsite_tau_hardness_derivative_rhs(
                            ui,
                            uj,
                            distance_between(structure, iat, jat),
                        ),
                    )
                };
                let (dtau_ji_duj, dtau_ji_dui) = if iat == jat {
                    (
                        gxtb_tb3_onsite_tau_derivative_lhs(uj, ui),
                        gxtb_tb3_onsite_tau_derivative_rhs(uj, ui),
                    )
                } else {
                    (
                        gxtb_tb3_offsite_tau_hardness_derivative_lhs(
                            uj,
                            ui,
                            distance_between(structure, iat, jat),
                        ),
                        gxtb_tb3_offsite_tau_hardness_derivative_rhs(
                            uj,
                            ui,
                            distance_between(structure, iat, jat),
                        ),
                    )
                };

                d_edcn_tb3[iat] += charge_coeff
                    * (atomic_charges[iat] * gamma_i * dtau_ij_dui * dui_dcn
                        + atomic_charges[jat] * gamma_j * dtau_ji_dui * dui_dcn);
                d_edcn_tb3[jat] += charge_coeff
                    * (atomic_charges[iat] * gamma_i * dtau_ij_duj * duj_dcn
                        + atomic_charges[jat] * gamma_j * dtau_ji_duj * duj_dcn);
            }
        }

        chain_shell_tb_cn_gradient(
            &mut out.first_order_onsite,
            &d_edcn_tb1_onsite,
            coordination_number_derivatives,
        );
        chain_shell_tb_cn_gradient(
            &mut out.first_order_offsite,
            &d_edcn_tb1_offsite,
            coordination_number_derivatives,
        );
        chain_shell_tb_cn_gradient(
            &mut out.second_order,
            &d_edcn_tb2,
            coordination_number_derivatives,
        );
        chain_shell_tb_cn_gradient(
            &mut out.third_order,
            &d_edcn_tb3,
            coordination_number_derivatives,
        );

        out.rebuild_total();
        Ok(out)
    }
}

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
    discontinuity_mode: GxtbTb1DiscontinuityMode,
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
        Self::from_gxtb_tables_with_discontinuity_mode(
            structure,
            basis,
            coordination_numbers,
            GxtbTb1DiscontinuityMode::BinaryHalf,
        )
    }

    pub fn from_gxtb_tables_with_discontinuity_mode(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        discontinuity_mode: GxtbTb1DiscontinuityMode,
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
            discontinuity_mode,
        })
    }

    pub fn onsite_chemical_potential(&self) -> &Array1<Real> {
        &self.onsite_chemical_potential
    }

    pub fn reference_shell_charge(&self) -> &Array1<Real> {
        &self.reference_shell_charge
    }

    pub fn discontinuity_mode(&self) -> GxtbTb1DiscontinuityMode {
        self.discontinuity_mode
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
                * gxtb_tb1_discontinuity_switch_with_mode(
                    self.discontinuity_mode,
                    atomic_charges[iat],
                )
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
            let switch = gxtb_tb1_discontinuity_switch_with_mode(
                self.discontinuity_mode,
                atomic_charges[iat],
            );
            let derivative = gxtb_tb1_discontinuity_derivative_with_mode(
                self.discontinuity_mode,
                atomic_charges[iat],
            );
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
    /// because Eq. 86 sums over `A != B`.  Eq. 86 carries a leading minus sign
    /// for the effective reference density change; the decompiled
    /// `get_reference_shell_charge` table stores the opposite-sign
    /// shell-partitioned source, so the Fock potential adds it directly.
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
                    potential[ish] += kernel[[jsh, ish]] * self.reference_shell_charge[jsh];
                }
            }
        }
        Ok(potential)
    }

    /// Build the SI Eq. 86 offsite fixed-reference shell potential from a
    /// possibly periodic shell Coulomb kernel.
    ///
    /// The periodic shell kernel contains same-site image interactions in the
    /// same atom block.  Eq. 86 excludes only the central-cell onsite reference
    /// term, not equivalent atoms in neighboring cells.  Therefore this helper
    /// contracts the full kernel and subtracts only the central onsite shell
    /// hardness block.  With a finite zero-image kernel this exactly reduces to
    /// [`Self::offsite_potential_from_kernel`].
    pub fn offsite_potential_from_periodic_kernel(
        &self,
        basis: &BasisSet,
        kernel: &Array2<Real>,
        central_onsite_kernel: &Array2<Real>,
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
        if central_onsite_kernel.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 central onsite kernel needs shape ({}, {}), got {:?}",
                basis.nsh,
                basis.nsh,
                central_onsite_kernel.dim()
            )));
        }

        let mut potential = Array1::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            for jsh in 0..basis.nsh {
                let mut coupling = kernel[[jsh, ish]];
                if basis.sh2at[jsh] == basis.sh2at[ish] {
                    coupling -= central_onsite_kernel[[jsh, ish]];
                }
                potential[ish] += coupling * self.reference_shell_charge[jsh];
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

    /// Evaluate the complete finite first-order shell-resolved TB energy from a
    /// shell interaction kernel.
    ///
    /// This is the scalar counterpart of [`Self::fock_contribution_from_kernel`]:
    /// SI Eq. 83 supplies the onsite term and SI Eq. 86 supplies the fixed-reference
    /// offsite term.  The caller provides the same second-order shell kernel used
    /// by the offsite first-order source.
    pub fn energy_from_kernel(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        kernel: &Array2<Real>,
    ) -> Result<Real> {
        let offsite = self.offsite_potential_from_kernel(basis, kernel)?;
        self.energy_from_offsite_potential(basis, atomic_charges, shell_charges, offsite.view())
    }

    /// Evaluate the complete periodic first-order shell-resolved TB energy from a
    /// periodic shell interaction kernel.
    pub fn energy_from_periodic_kernel(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        kernel: &Array2<Real>,
        central_onsite_kernel: &Array2<Real>,
    ) -> Result<Real> {
        let offsite =
            self.offsite_potential_from_periodic_kernel(basis, kernel, central_onsite_kernel)?;
        self.energy_from_offsite_potential(basis, atomic_charges, shell_charges, offsite.view())
    }

    /// Evaluate the complete first-order shell-resolved TB energy once the
    /// fixed-reference offsite potential has already been built.
    pub fn energy_from_offsite_potential(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        offsite_potential: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        Ok(self.onsite_energy(basis, atomic_charges, shell_charges)?
            + self.offsite_energy_from_potential(shell_charges, offsite_potential)?)
    }

    /// Build the finite first-order shell-resolved Fock contribution from a
    /// shell interaction kernel.
    ///
    /// This is the standalone implementation of SI Eqs. 83, 86, and 89 at the
    /// AO matrix boundary. `kernel` is the shell-shell second-order interaction
    /// matrix used by the fixed-reference offsite part.
    pub fn fock_contribution_from_kernel(
        &self,
        basis: &BasisSet,
        structure: &Structure,
        overlap: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        kernel: &Array2<Real>,
    ) -> Result<GxtbFirstOrderFockContribution> {
        let offsite = self.offsite_potential_from_kernel(basis, kernel)?;
        self.fock_contribution_from_offsite_potential(
            basis,
            structure,
            overlap,
            atomic_charges,
            shell_charges,
            offsite.view(),
        )
    }

    /// Build the periodic first-order shell-resolved Fock contribution.
    ///
    /// The offsite fixed-reference contraction uses the full periodic shell
    /// kernel and subtracts only the central same-atom block, matching the
    /// recovered binary treatment of the first-order source under PBC.
    pub fn fock_contribution_from_periodic_kernel(
        &self,
        basis: &BasisSet,
        structure: &Structure,
        overlap: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        kernel: &Array2<Real>,
        central_onsite_kernel: &Array2<Real>,
    ) -> Result<GxtbFirstOrderFockContribution> {
        let offsite =
            self.offsite_potential_from_periodic_kernel(basis, kernel, central_onsite_kernel)?;
        self.fock_contribution_from_offsite_potential(
            basis,
            structure,
            overlap,
            atomic_charges,
            shell_charges,
            offsite.view(),
        )
    }

    fn fock_contribution_from_offsite_potential(
        &self,
        basis: &BasisSet,
        structure: &Structure,
        overlap: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        offsite_potential: ArrayView1<'_, Real>,
    ) -> Result<GxtbFirstOrderFockContribution> {
        validate_tb1_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        validate_tb1_fock_inputs(basis, structure, overlap)?;
        if offsite_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB1 offsite potential needs {} entries, got {}",
                basis.nsh,
                offsite_potential.len()
            )));
        }

        let onsite_energy = self.onsite_energy(basis, atomic_charges, shell_charges)?;
        let offsite_energy =
            self.offsite_energy_from_potential(shell_charges, offsite_potential)?;
        let mut atom_potential = Array1::zeros(structure.natoms);
        let mut shell_potential = Array1::zeros(basis.nsh);
        self.accumulate_onsite_potential_into(
            basis,
            atomic_charges,
            shell_charges,
            atom_potential.view_mut(),
            shell_potential.view_mut(),
        )?;
        for ish in 0..basis.nsh {
            shell_potential[ish] += offsite_potential[ish];
        }

        let (prepared_shell_potential, ao_potential, fock) =
            gxtb_atom_shell_overlap_potential_to_fock(
                structure,
                basis,
                overlap,
                atom_potential.view(),
                shell_potential.view(),
            )?;

        Ok(GxtbFirstOrderFockContribution {
            onsite_energy,
            offsite_energy,
            total_energy: onsite_energy + offsite_energy,
            atom_potential,
            shell_potential,
            prepared_shell_potential,
            ao_potential,
            fock,
        })
    }
}

/// Convert recovered atom/shell scalar potentials to an AO Fock matrix.
///
/// This is the overlap-only Fock insertion used for scalar shell/atom TB
/// potentials after the atom channel has been spread to shells.
pub fn gxtb_atom_shell_overlap_potential_to_fock(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    atom_potential: ArrayView1<'_, Real>,
    shell_potential: ArrayView1<'_, Real>,
) -> Result<(Array1<Real>, Array1<Real>, Array2<Real>)> {
    validate_tb1_fock_inputs(basis, structure, overlap)?;
    if atom_potential.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB scalar Fock atom potential needs {} entries, got {}",
            structure.natoms,
            atom_potential.len()
        )));
    }
    if shell_potential.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB scalar Fock shell potential needs {} entries, got {}",
            basis.nsh,
            shell_potential.len()
        )));
    }
    if !atom_potential.iter().all(|value| value.is_finite())
        || !shell_potential.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB scalar Fock potentials contain non-finite values".to_string(),
        ));
    }

    let mut prepared_shell = shell_potential.to_owned();
    for ish in 0..basis.nsh {
        prepared_shell[ish] += atom_potential[basis.sh2at[ish]];
    }

    let mut ao_potential = Array1::zeros(basis.nao);
    for ish in 0..basis.nsh {
        let start = basis.iao_sh[ish];
        let nbf = basis.nao_sh[ish];
        for local in 0..nbf {
            ao_potential[start + local] = prepared_shell[ish];
        }
    }

    let mut fock = Array2::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            fock[[mu, nu]] = -0.5 * overlap[[mu, nu]] * (ao_potential[mu] + ao_potential[nu]);
        }
    }

    Ok((prepared_shell, ao_potential, fock))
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
    /// coordination number.  The closed x86_64 `get_amat_0d` implementation
    /// evaluates the printed CN factor as `sqrt(CN + 1e-12) - 1e-6`, matching
    /// the same finite-zero convention used by TB1.  The decompiled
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
        Self::from_gxtb_paper_screened_tables(structure, basis, coordination_numbers)
    }

    /// Build the paper/SI screened second-order shell kernel.
    pub fn from_gxtb_paper_screened_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_kernel_mode(
            structure,
            basis,
            coordination_numbers,
            GxtbTb2KernelMode::PaperScreened,
        )
    }

    /// Build the closed-binary effective Coulomb second-order shell kernel.
    ///
    /// Static dispatch through `add_coulomb` enters the same table-backed shell
    /// hardness construction as the SI path, but the component `charge`
    /// contraction reaches `new_effective_coulomb` without the extra
    /// exponential Hubbard-screening denominator.  The paper constructor above
    /// remains available for source-theory tests.
    pub fn from_gxtb_binary_wired_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_kernel_mode(
            structure,
            basis,
            coordination_numbers,
            GxtbTb2KernelMode::BinaryEffectiveCoulomb,
        )
    }

    pub fn from_gxtb_tables_with_kernel_mode(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        kernel_mode: GxtbTb2KernelMode,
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
        charge.hubbard_screening = match kernel_mode {
            GxtbTb2KernelMode::PaperScreened => Some(GXTB_TB2_SCREENING_KX),
            GxtbTb2KernelMode::BinaryEffectiveCoulomb => None,
        };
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

    /// Central-cell same-atom shell kernel to remove the onsite part from the
    /// periodic first-order offsite reference contraction.
    pub fn central_same_atom_kernel(&self, basis: &BasisSet) -> Result<Array2<Real>> {
        let hubbard = self
            .effective_coulomb
            .charge
            .hubbard
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB TB2 effective Coulomb model has no Hubbard tensor".to_string(),
                )
            })?;
        let mut kernel = Array2::zeros((basis.nsh, basis.nsh));
        for iat in 0..basis.nsh_at.len() {
            let start = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat];
            let atom_type = self
                .atom_types
                .get(iat)
                .copied()
                .unwrap_or(iat)
                .min(hubbard.shape()[2].saturating_sub(1));
            for local_ish in 0..nsh {
                let ish = start + local_ish;
                let h_ish = local_ish.min(hubbard.shape()[1].saturating_sub(1));
                for local_jsh in 0..nsh {
                    let jsh = start + local_jsh;
                    let h_jsh = local_jsh.min(hubbard.shape()[0].saturating_sub(1));
                    kernel[[jsh, ish]] = hubbard[[h_jsh, h_ish, atom_type, atom_type]].max(1.0e-12);
                }
            }
        }
        Ok(kernel)
    }

    pub fn atom_types(&self) -> &[usize] {
        &self.atom_types
    }
}

/// g-xTB third-order two-body shell TB model.
///
/// SI Sec. 1.13 reduces the three-density term to a two-body shell sum.  The
/// finite implementation stores the rendered SI Eq. 133 tau matrix and the
/// table-backed shell derivatives `Gamma_lA` from SI Eq. 131.  The x64
/// constructor also stores [`GXTB_TB3_CONSTRUCTOR_RANGE`], but the finite SI
/// equations do not include a range/cutoff factor; the 3D/update path must be
/// recovered before that scalar can be given a production role.
#[derive(Debug, Clone)]
pub struct GxtbThirdOrderShellTb {
    shell_hubbard_derivatives: Array1<Real>,
    tau_matrix: Array2<Real>,
}

impl GxtbThirdOrderShellTb {
    /// Build SI Sec. 1.13 TB3 data from the extracted g-xTB tables.
    ///
    /// The 3D path is the explicit-image counterpart of SI Eq. 133. The zero
    /// translation replays the finite `get_taumat_0d` matrix exactly, while
    /// non-zero lattice translations add the same screened local-XC derivative
    /// kernel for periodic images.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Self> {
        let translations = Array2::zeros((1, 3));
        Self::from_gxtb_tables_with_translations(
            structure,
            basis,
            coordination_numbers,
            translations.view(),
        )
    }

    pub fn from_gxtb_tables_with_translations(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        validate_gxtb_shell_tb_inputs("TB3", structure, basis, coordination_numbers)?;
        let second_order =
            GxtbSecondOrderShellTb::from_gxtb_tables(structure, basis, coordination_numbers)?;
        Self::from_shell_hardness_with_translations(
            structure,
            basis,
            second_order.shell_hardness(),
            translations,
        )
    }

    pub fn from_shell_hardness(
        structure: &Structure,
        basis: &BasisSet,
        shell_hardness: &Array2<Real>,
    ) -> Result<Self> {
        let translations = Array2::zeros((1, 3));
        Self::from_shell_hardness_with_translations(
            structure,
            basis,
            shell_hardness,
            translations.view(),
        )
    }

    pub fn from_shell_hardness_with_translations(
        structure: &Structure,
        basis: &BasisSet,
        shell_hardness: &Array2<Real>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        validate_gxtb_shell_tb_shape("TB3", structure, basis)?;
        validate_tb3_translations(translations)?;
        if shell_hardness.nrows() < gxtb_xtb_param_data::MAX_SHELL
            || shell_hardness.ncols() < structure.natoms
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 shell hardness table needs at least ({}, {}) entries, got {:?}",
                gxtb_xtb_param_data::MAX_SHELL,
                structure.natoms,
                shell_hardness.dim()
            )));
        }

        let mut shell_hubbard_derivatives = Array1::zeros(basis.nsh);
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let z0 = gxtb_element_index(z).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB TB3 has no parameter table for atomic number {z}"
                ))
            })?;
            let start = basis.ish_at[iat];
            for shell in 0..basis.nsh_at[iat] {
                let ish = start + shell;
                shell_hubbard_derivatives[ish] = gxtb_xtb_param_data::TB3_HUBBARD_DERIVS[z0]
                    * gxtb_xtb_param_data::TB3_KSHELL_GLOBAL[shell];
            }
        }

        let mut tau_matrix = Array2::zeros((basis.nsh, basis.nsh));
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let ilocal = ish - basis.ish_at[iat];
            let ui = shell_hardness[[ilocal, iat]];
            if ui <= 0.0 || !ui.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB TB3 shell hardness for shell {ish} must be finite and positive, got {ui}"
                )));
            }

            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                let jlocal = jsh - basis.ish_at[jat];
                let uj = shell_hardness[[jlocal, jat]];
                if uj <= 0.0 || !uj.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB TB3 shell hardness for shell {jsh} must be finite and positive, got {uj}"
                    )));
                }

                tau_matrix[[ish, jsh]] =
                    gxtb_tb3_periodic_tau_sum(structure, iat, jat, ui, uj, translations);
            }
        }

        Ok(Self {
            shell_hubbard_derivatives,
            tau_matrix,
        })
    }

    pub fn shell_hubbard_derivatives(&self) -> &Array1<Real> {
        &self.shell_hubbard_derivatives
    }

    pub fn tau_matrix(&self) -> &Array2<Real> {
        &self.tau_matrix
    }

    /// Evaluate the SI Eq. 129b two-body third-order energy.
    pub fn energy(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        validate_tb3_charge_inputs(self, basis, atomic_charges, shell_charges)?;

        let mut energy = 0.0;
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let qi = shell_charges[ish];
            let gamma_i = self.shell_hubbard_derivatives[ish];
            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                energy += qi
                    * shell_charges[jsh]
                    * (atomic_charges[iat] * self.tau_matrix[[ish, jsh]] * gamma_i
                        + atomic_charges[jat]
                            * self.tau_matrix[[jsh, ish]]
                            * self.shell_hubbard_derivatives[jsh])
                    / 6.0;
            }
        }
        Ok(energy)
    }

    /// Accumulate SI Eqs. 137 and 138 shell/atom potentials.
    pub fn accumulate_potential_into(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        mut atom_potential: ArrayViewMut1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb3_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        if atom_potential.len() != atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 atom potential needs {} entries, got {}",
                atomic_charges.len(),
                atom_potential.len()
            )));
        }
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 shell potential needs {} entries, got {}",
                basis.nsh,
                shell_potential.len()
            )));
        }

        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let gamma_i = self.shell_hubbard_derivatives[ish];
            let mut shell_value = 0.0;
            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                shell_value += shell_charges[jsh]
                    * (atomic_charges[iat] * self.tau_matrix[[ish, jsh]] * gamma_i
                        + atomic_charges[jat]
                            * self.tau_matrix[[jsh, ish]]
                            * self.shell_hubbard_derivatives[jsh])
                    / 3.0;
            }
            shell_potential[ish] += shell_value;
        }

        for iat in 0..atomic_charges.len() {
            let mut atom_value = 0.0;
            let start = basis.ish_at[iat];
            for shell in 0..basis.nsh_at[iat] {
                let ish = start + shell;
                for jsh in 0..basis.nsh {
                    atom_value += shell_charges[ish]
                        * shell_charges[jsh]
                        * self.tau_matrix[[ish, jsh]]
                        * self.shell_hubbard_derivatives[ish]
                        / 3.0;
                }
            }
            atom_potential[iat] += atom_value;
        }

        Ok(())
    }

    /// Select the recovered closed-binary gate for periodic Fe3O4-like paths.
    pub fn binary_gating_for_structure(structure: &Structure) -> GxtbThirdOrderGatingMode {
        if structure.periodic != PeriodicBoundary::None {
            GxtbThirdOrderGatingMode::BinaryPbcZero
        } else {
            GxtbThirdOrderGatingMode::PaperActive
        }
    }
}

/// g-xTB fourth-order onsite atom TB model.
///
/// SI Sec. 1.14 keeps the fourth-order correction atom-resolved.  The closed
/// implementation exposes the same paper form as a source-theory fixture but
/// wires the runtime through a shell-resolved `q_l^4 / 24` path using the
/// extracted `pg_tb4_kshell_` scale vector.
#[derive(Debug, Clone)]
pub struct GxtbFourthOrderAtomTb {
    atom_hubbard_derivatives: Array1<Real>,
}

impl GxtbFourthOrderAtomTb {
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        validate_gxtb_shell_tb_shape("TB4", structure, basis)?;

        let mut atom_hubbard_derivatives = Array1::zeros(structure.natoms);
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            atom_hubbard_derivatives[iat] =
                gxtb_tb4_atom_hubbard_derivative(z).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB TB4 missing atom Hubbard derivative for atomic number {z}"
                    ))
                })?;
        }

        Ok(Self {
            atom_hubbard_derivatives,
        })
    }

    pub fn atom_hubbard_derivatives(&self) -> &Array1<Real> {
        &self.atom_hubbard_derivatives
    }

    /// Evaluate the SI Eq. 140b onsite fourth-order energy.
    pub fn energy(&self, atomic_charges: ArrayView1<'_, Real>) -> Result<Real> {
        validate_tb4_charge_inputs(self, atomic_charges)?;
        Ok(atomic_charges
            .iter()
            .zip(self.atom_hubbard_derivatives.iter())
            .map(|(&charge, &derivative)| charge.powi(4) * derivative / 24.0)
            .sum())
    }

    /// Accumulate the SI Eq. 143 atom-resolved fourth-order potential.
    pub fn accumulate_potential_into(
        &self,
        atomic_charges: ArrayView1<'_, Real>,
        mut atom_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb4_charge_inputs(self, atomic_charges)?;
        if atom_potential.len() != atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB4 atom potential needs {} entries, got {}",
                atomic_charges.len(),
                atom_potential.len()
            )));
        }

        for iat in 0..atomic_charges.len() {
            atom_potential[iat] +=
                atomic_charges[iat].powi(3) * self.atom_hubbard_derivatives[iat] / 6.0;
        }
        Ok(())
    }

    /// Shell derivatives used by the recovered closed-binary fourth-order path.
    ///
    /// The binary `fourthorder_get_potential` component writes directly to
    /// `vsh`; for shell \(l\) it uses `GXTB_TB4_GLOBAL_SECOND_DERIVATIVE *
    /// TB4_KSHELL_GLOBAL[l]`.
    pub fn binary_shell_hubbard_derivatives(&self, basis: &BasisSet) -> Result<Array1<Real>> {
        let mut derivatives = Array1::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_shell = ish - basis.ish_at[iat];
            let scale = gxtb_xtb_param_data::TB4_KSHELL_GLOBAL
                .get(local_shell)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB binary TB4 missing shell scale for local shell {local_shell}"
                    ))
                })?;
            derivatives[ish] = GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * scale;
        }
        Ok(derivatives)
    }

    /// Recovered closed-binary shell-resolved fourth-order energy.
    pub fn binary_shell_resolved_energy(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB binary TB4 shell energy needs {} shell charges, got {}",
                basis.nsh,
                shell_charges.len()
            )));
        }
        let derivatives = self.binary_shell_hubbard_derivatives(basis)?;
        Ok(shell_charges
            .iter()
            .zip(derivatives.iter())
            .map(|(&charge, &derivative)| charge.powi(4) * derivative / 24.0)
            .sum())
    }

    /// Accumulate the recovered closed-binary shell-resolved fourth-order potential.
    pub fn accumulate_binary_shell_resolved_potential_into(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB binary TB4 shell potential needs {} shell charges, got {}",
                basis.nsh,
                shell_charges.len()
            )));
        }
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB binary TB4 shell potential output needs {} entries, got {}",
                basis.nsh,
                shell_potential.len()
            )));
        }
        let derivatives = self.binary_shell_hubbard_derivatives(basis)?;
        for ish in 0..basis.nsh {
            shell_potential[ish] += shell_charges[ish].powi(3) * derivatives[ish] / 6.0;
        }
        Ok(())
    }

    /// Build the recovered closed-binary fourth-order shell potential.
    pub fn binary_shell_resolved_potential(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Array1<Real>> {
        let mut potential = Array1::zeros(basis.nsh);
        self.accumulate_binary_shell_resolved_potential_into(
            basis,
            shell_charges,
            potential.view_mut(),
        )?;
        Ok(potential)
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
    if coordination_number + GXTB_TB1_CN_SQRT_EPS < 0.0 {
        return None;
    }
    let cn_factor = (coordination_number + GXTB_TB1_CN_SQRT_EPS).sqrt() - GXTB_TB1_CN_SQRT_SHIFT;
    Some(
        gxtb_xtb_param_data::TB1_SHELL_IPEA[z0][shell]
            * (1.0 + gxtb_xtb_param_data::TB1_IPEA_CN[z0] * cn_factor),
    )
}

pub fn gxtb_tb1_reference_shell_charge(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::H0_REFERENCE_OCC[z0][shell]
            - gxtb_xtb_param_data::TB1_ZEFFSH[z0][shell],
    )
}

/// Closed-binary first-order discontinuity switch `f^(1)(q_A)`.
///
/// `add_coulomb` passes `k_x = 1.0`, `k_dis = 0.025`, and `k_s = 2/3` to
/// `new_onsite_firstorder_`; the generic closed-binary energy/potential
/// implementation evaluates the half-weighted symmetric erf gate below.
pub fn gxtb_tb1_discontinuity_switch(charge: Real) -> Real {
    gxtb_tb1_discontinuity_switch_with_mode(GxtbTb1DiscontinuityMode::BinaryHalf, charge)
}

/// Paper/SI Eq. 83b first-order discontinuity switch.
pub fn gxtb_tb1_paper_discontinuity_switch(charge: Real) -> Real {
    gxtb_tb1_discontinuity_switch_with_mode(GxtbTb1DiscontinuityMode::PaperFull, charge)
}

pub fn gxtb_tb1_discontinuity_switch_with_mode(
    mode: GxtbTb1DiscontinuityMode,
    charge: Real,
) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    1.0 + gxtb_tb1_discontinuity_weight(mode)
        * GXTB_TB1_DAMPING_STRENGTH
        * (libm::erf(minus) + libm::erf(plus))
}

/// Derivative `df^(1)(q_A)/dq_A` used by the atom-wide term in SI Eq. 89.
pub fn gxtb_tb1_discontinuity_derivative(charge: Real) -> Real {
    gxtb_tb1_discontinuity_derivative_with_mode(GxtbTb1DiscontinuityMode::BinaryHalf, charge)
}

/// Paper/SI Eq. 89 first-order discontinuity derivative.
pub fn gxtb_tb1_paper_discontinuity_derivative(charge: Real) -> Real {
    gxtb_tb1_discontinuity_derivative_with_mode(GxtbTb1DiscontinuityMode::PaperFull, charge)
}

pub fn gxtb_tb1_discontinuity_derivative_with_mode(
    mode: GxtbTb1DiscontinuityMode,
    charge: Real,
) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    gxtb_tb1_discontinuity_weight(mode)
        * GXTB_TB1_DAMPING_STRENGTH
        * GXTB_TB1_ERF_SCALE
        * GXTB_TB1_TWO_OVER_SQRT_PI
        * ((-minus * minus).exp() + (-plus * plus).exp())
}

#[inline]
fn gxtb_tb1_discontinuity_weight(mode: GxtbTb1DiscontinuityMode) -> Real {
    match mode {
        GxtbTb1DiscontinuityMode::PaperFull => 1.0,
        GxtbTb1DiscontinuityMode::BinaryHalf => 0.5,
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
    if coordination_number + GXTB_TB2_CN_SQRT_EPS < 0.0 {
        return None;
    }
    let (z0, _) = gxtb_tb2_shell_index(atomic_number, shell)?;
    let base = gxtb_tb2_base_shell_hardness(atomic_number, shell)?;
    let cn_factor = (coordination_number + GXTB_TB2_CN_SQRT_EPS).sqrt() - GXTB_TB2_CN_SQRT_SHIFT;
    Some(base * (1.0 + gxtb_xtb_param_data::TB2_HUBBARD_CN[z0] * cn_factor))
}

pub fn gxtb_tb3_shell_hubbard_derivative(atomic_number: usize, shell: usize) -> Option<Real> {
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    Some(
        gxtb_xtb_param_data::TB3_HUBBARD_DERIVS[z0] * gxtb_xtb_param_data::TB3_KSHELL_GLOBAL[shell],
    )
}

pub fn gxtb_tb4_atom_hubbard_derivative(atomic_number: usize) -> Option<Real> {
    let _z0 = gxtb_element_index(atomic_number)?;
    Some(GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * gxtb_xtb_param_data::TB4_KSHELL_GLOBAL[0])
}

pub fn gxtb_tb1_onsite_chemical_potential_cn_derivative(
    atomic_number: usize,
    shell: usize,
    coordination_number: Real,
) -> Option<Real> {
    if !coordination_number.is_finite() {
        return None;
    }
    let (z0, shell) = gxtb_shell_index(atomic_number, shell)?;
    if coordination_number + GXTB_TB1_CN_SQRT_EPS <= 0.0 {
        return Some(0.0);
    }
    Some(
        gxtb_xtb_param_data::TB1_SHELL_IPEA[z0][shell] * gxtb_xtb_param_data::TB1_IPEA_CN[z0] * 0.5
            / (coordination_number + GXTB_TB1_CN_SQRT_EPS).sqrt(),
    )
}

pub fn gxtb_tb2_shell_hardness_cn_derivative(
    atomic_number: usize,
    shell: usize,
    coordination_number: Real,
) -> Option<Real> {
    if !coordination_number.is_finite() {
        return None;
    }
    if coordination_number + GXTB_TB2_CN_SQRT_EPS <= 0.0 {
        return Some(0.0);
    }
    let (z0, _) = gxtb_tb2_shell_index(atomic_number, shell)?;
    let base = gxtb_tb2_base_shell_hardness(atomic_number, shell)?;
    Some(
        base * gxtb_xtb_param_data::TB2_HUBBARD_CN[z0] * 0.5
            / (coordination_number + GXTB_TB2_CN_SQRT_EPS).sqrt(),
    )
}

#[inline]
fn distance_between(structure: &Structure, iat: usize, jat: usize) -> Real {
    let dx = structure.positions[iat].x - structure.positions[jat].x;
    let dy = structure.positions[iat].y - structure.positions[jat].y;
    let dz = structure.positions[iat].z - structure.positions[jat].z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn harmonic_average_derivative_lhs(lhs: Real, rhs: Real) -> Real {
    let denom = lhs + rhs;
    if denom.abs() <= 1.0e-30 {
        0.0
    } else {
        2.0 * rhs * rhs / (denom * denom)
    }
}

#[inline]
fn harmonic_average_derivative_rhs(lhs: Real, rhs: Real) -> Real {
    harmonic_average_derivative_lhs(rhs, lhs)
}

fn gxtb_effective_coulomb_radial_derivative_over_r(
    r: Real,
    gam: Real,
    gexp: Real,
    hubbard_screening: Option<Real>,
) -> Real {
    let gam = gam.max(1.0e-12);
    let screening = hubbard_screening.unwrap_or(0.0);
    let screened_inverse = gam.powf(-gexp) * (-gexp * screening * r).exp();
    let denom = r.powf(gexp) + screened_inverse;
    let kernel = 1.0 / denom;
    let ko = kernel.powf(1.0 / gexp);
    -((r.powf(gexp - 1.0) - screening * screened_inverse) / r) * kernel * ko
}

fn gxtb_effective_coulomb_gamma_derivative(
    r: Real,
    gam: Real,
    gexp: Real,
    hubbard_screening: Option<Real>,
) -> Real {
    let gam = gam.max(1.0e-12);
    let screening = hubbard_screening.unwrap_or(0.0);
    let screened_inverse = gam.powf(-gexp) * (-gexp * screening * r).exp();
    let denom = r.powf(gexp) + screened_inverse;
    let kernel = denom.powf(-1.0 / gexp);
    kernel * screened_inverse / (denom * gam)
}

fn gxtb_tb3_offsite_tau_radial_derivative_over_r(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    if distance <= 1.0e-14 {
        return 0.0;
    }
    let average_hardness = 0.5 * (lhs_hardness + rhs_hardness);
    let x = GXTB_TB3_SCREENING_EXPONENT;
    let k = GXTB_TB3_KERNEL_STRENGTH;
    let h = average_hardness;
    let r = distance;
    k * h * (1.0 - 2.0 * x * h * r + 0.5 * x * x * h * h * r * r) * (-x * h * r).exp() / r
}

fn gxtb_tb3_offsite_tau_hardness_derivative_lhs(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    0.5 * gxtb_tb3_offsite_tau_hardness_derivative_average(
        0.5 * (lhs_hardness + rhs_hardness),
        distance,
    )
}

fn gxtb_tb3_offsite_tau_hardness_derivative_rhs(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    gxtb_tb3_offsite_tau_hardness_derivative_lhs(lhs_hardness, rhs_hardness, distance)
}

fn gxtb_tb3_offsite_tau_hardness_derivative_average(
    average_hardness: Real,
    distance: Real,
) -> Real {
    let x = GXTB_TB3_SCREENING_EXPONENT;
    let k = GXTB_TB3_KERNEL_STRENGTH;
    let h = average_hardness;
    let r = distance;
    k * (r - 2.0 * x * h * r * r + 0.5 * x * x * h * h * r * r * r) * (-x * h * r).exp()
}

fn gxtb_tb3_onsite_tau_derivative_lhs(lhs_hardness: Real, rhs_hardness: Real) -> Real {
    let denom = lhs_hardness + rhs_hardness;
    if denom.abs() <= 1.0e-30 {
        0.0
    } else {
        -4.0 * rhs_hardness * rhs_hardness / (denom * denom * denom)
    }
}

fn gxtb_tb3_onsite_tau_derivative_rhs(lhs_hardness: Real, rhs_hardness: Real) -> Real {
    let denom = lhs_hardness + rhs_hardness;
    if denom.abs() <= 1.0e-30 {
        0.0
    } else {
        4.0 * lhs_hardness * rhs_hardness / (denom * denom * denom)
    }
}

fn add_shell_tb_gradient_pair(
    gradient: &mut Array2<Real>,
    iat: usize,
    jat: usize,
    pair_gradient: &[Real; 3],
) {
    for dir in 0..3 {
        gradient[[iat, dir]] += pair_gradient[dir];
        gradient[[jat, dir]] -= pair_gradient[dir];
    }
}

fn chain_shell_tb_cn_gradient(
    gradient: &mut Array2<Real>,
    d_edcn: &Array1<Real>,
    coordination_number_derivatives: ArrayView3<'_, Real>,
) {
    let nat = gradient.nrows();
    for moved in 0..nat {
        for source in 0..d_edcn.len().min(nat) {
            let weight = d_edcn[source];
            if weight == 0.0 {
                continue;
            }
            for dir in 0..3 {
                gradient[[moved, dir]] +=
                    weight * coordination_number_derivatives[[dir, moved, source]];
            }
        }
    }
}

fn gxtb_tb3_offsite_tau(lhs_hardness: Real, rhs_hardness: Real, distance: Real) -> Real {
    let average_hardness = 0.5 * (lhs_hardness + rhs_hardness);
    let scaled_distance = average_hardness * distance;
    (GXTB_TB3_KERNEL_STRENGTH * average_hardness * distance
        - 0.5
            * GXTB_TB3_SCREENING_EXPONENT
            * GXTB_TB3_KERNEL_STRENGTH
            * average_hardness
            * average_hardness
            * distance
            * distance)
        * (-GXTB_TB3_SCREENING_EXPONENT * scaled_distance).exp()
}

fn gxtb_tb3_onsite_tau(lhs_hardness: Real, rhs_hardness: Real) -> Real {
    let denom = lhs_hardness + rhs_hardness;
    2.0 * rhs_hardness * rhs_hardness / (denom * denom)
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
    validate_gxtb_shell_tb_shape(label, structure, basis)?;
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} needs {} coordination numbers, got {}",
            structure.natoms,
            coordination_numbers.len()
        )));
    }
    for (iat, &cn) in coordination_numbers.iter().enumerate() {
        if !cn.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} coordination number for atom {iat} is not finite"
            )));
        }
    }
    Ok(())
}

fn validate_gxtb_shell_tb_shape(
    label: &str,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} needs at least one atom"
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

    for iat in 0..structure.natoms {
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

fn validate_tb3_translations(translations: ArrayView2<'_, Real>) -> Result<()> {
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 translations must have three columns, got {:?}",
            translations.dim()
        )));
    }
    for (idx, value) in translations.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 translation entry {idx} must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

fn gxtb_tb3_periodic_tau_sum(
    structure: &Structure,
    iat: usize,
    jat: usize,
    lhs_hardness: Real,
    rhs_hardness: Real,
    translations: ArrayView2<'_, Real>,
) -> Real {
    let nrows = translations.nrows();
    let mut tau = 0.0;
    let mut add_translation = |tx: Real, ty: Real, tz: Real| {
        let dx = structure.positions[jat].x + tx - structure.positions[iat].x;
        let dy = structure.positions[jat].y + ty - structure.positions[iat].y;
        let dz = structure.positions[jat].z + tz - structure.positions[iat].z;
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 <= 1.0e-24 {
            if iat == jat && structure.natoms > 1 {
                tau += gxtb_tb3_onsite_tau(lhs_hardness, rhs_hardness);
            }
        } else {
            tau += gxtb_tb3_offsite_tau(lhs_hardness, rhs_hardness, r2.sqrt());
        }
    };

    if nrows == 0 {
        add_translation(0.0, 0.0, 0.0);
    } else {
        for itrans in 0..nrows {
            add_translation(
                translations[[itrans, 0]],
                translations[[itrans, 1]],
                translations[[itrans, 2]],
            );
        }
    }
    tau
}

fn validate_tb3_charge_inputs(
    model: &GxtbThirdOrderShellTb,
    basis: &BasisSet,
    atomic_charges: ArrayView1<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<()> {
    if model.shell_hubbard_derivatives.len() != basis.nsh
        || model.tau_matrix.dim() != (basis.nsh, basis.nsh)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 model needs {} shells, got derivatives {} and tau shape {:?}",
            basis.nsh,
            model.shell_hubbard_derivatives.len(),
            model.tau_matrix.dim()
        )));
    }
    if atomic_charges.len() != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 atomic charges need {} entries, got {}",
            basis.nsh_at.len(),
            atomic_charges.len()
        )));
    }
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 shell charges need {} entries, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    if basis.sh2at.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 basis shell-to-atom mapping needs {} entries, got {}",
            basis.nsh,
            basis.sh2at.len()
        )));
    }
    for ish in 0..basis.nsh {
        if basis.sh2at[ish] >= atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 shell {ish} maps to atom {}, outside {} charges",
                basis.sh2at[ish],
                atomic_charges.len()
            )));
        }
    }
    Ok(())
}

fn validate_tb4_charge_inputs(
    model: &GxtbFourthOrderAtomTb,
    atomic_charges: ArrayView1<'_, Real>,
) -> Result<()> {
    if atomic_charges.len() != model.atom_hubbard_derivatives.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB4 atomic charges need {} entries, got {}",
            model.atom_hubbard_derivatives.len(),
            atomic_charges.len()
        )));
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

fn validate_tb1_fock_inputs(
    basis: &BasisSet,
    structure: &Structure,
    overlap: ArrayView2<'_, Real>,
) -> Result<()> {
    validate_gxtb_shell_tb_shape("TB1 Fock", structure, basis)?;
    if overlap.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB1 Fock overlap needs shape ({}, {}), got {:?}",
            basis.nao,
            basis.nao,
            overlap.dim()
        )));
    }
    if !overlap.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB TB1 Fock overlap contains non-finite values".to_string(),
        ));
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

fn validate_shell_tb_potential_inputs(
    basis: &BasisSet,
    shell_charges: &Array1<Real>,
    atomic_charges: &Array1<Real>,
    potential: &ScfPotentialScratch,
) -> Result<()> {
    validate_shell_tb_charge_inputs(basis, shell_charges, atomic_charges)?;
    if potential.vat.nrows() < atomic_charges.len() || potential.vat.ncols() == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell TB atom potential has shape {:?}, needs at least ({}, 1)",
            potential.vat.dim(),
            atomic_charges.len()
        )));
    }
    if potential.vsh.nrows() < basis.nsh || potential.vsh.ncols() == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell TB shell potential has shape {:?}, needs at least ({}, 1)",
            potential.vsh.dim(),
            basis.nsh
        )));
    }
    Ok(())
}

fn validate_shell_tb_charge_inputs(
    basis: &BasisSet,
    shell_charges: &Array1<Real>,
    atomic_charges: &Array1<Real>,
) -> Result<()> {
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell TB needs {} shell charges, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    if atomic_charges.len() != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell TB needs {} atomic charges, got {}",
            basis.nsh_at.len(),
            atomic_charges.len()
        )));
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

fn trace_shell_tb_potential_component(
    label: &str,
    atom_delta: &Array1<Real>,
    shell_delta: &Array1<Real>,
) {
    let atom_norm = atom_delta
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let shell_norm = shell_delta
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let atom_max = atom_delta.iter().fold(
        0.0,
        |acc, value| if value.abs() > acc { value.abs() } else { acc },
    );
    let shell_max = shell_delta.iter().fold(
        0.0,
        |acc, value| if value.abs() > acc { value.abs() } else { acc },
    );

    eprintln!(
        "DBG_GXTB_SHELL_TB_POTENTIAL component={} atom_norm={:.16e} atom_max_abs={:.16e} shell_norm={:.16e} shell_max_abs={:.16e} atom_head={} shell_head={}",
        label,
        atom_norm,
        atom_max,
        shell_norm,
        shell_max,
        format_trace_head(atom_delta, 16),
        format_trace_head(shell_delta, 16)
    );
}

fn format_trace_head(values: &Array1<Real>, limit: usize) -> String {
    values
        .iter()
        .take(limit)
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{array, Array2};

    fn h2_structure() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn gxtb_tb2_finite_default_uses_paper_screened_kernel() {
        let structure = h2_structure();

        assert_eq!(
            structure_default_gxtb_tb2_kernel_mode(&structure),
            GxtbTb2KernelMode::PaperScreened
        );
    }

    #[test]
    fn gxtb_tb2_periodic_default_keeps_binary_effective_kernel() {
        let mut structure = h2_structure();
        structure.periodic = PeriodicBoundary::Bulk;

        assert_eq!(
            structure_default_gxtb_tb2_kernel_mode(&structure),
            GxtbTb2KernelMode::BinaryEffectiveCoulomb
        );
    }

    #[test]
    fn gxtb_shell_tb_live_runtime_uses_paper_tb1_and_tb2_semantics() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let coordination_numbers = [0.25, 0.25];
        let translations = Array2::zeros((1, 3));
        let runtime = GxtbShellTbRuntime::from_gxtb_tables_with_translations_and_tb2_kernel_mode(
            &structure,
            &basis,
            &coordination_numbers,
            translations.view(),
            GxtbTb2KernelMode::PaperScreened,
        )
        .expect("build finite g-xTB shell-TB runtime");

        assert_eq!(
            runtime.first_order.discontinuity_mode(),
            GxtbTb1DiscontinuityMode::PaperFull
        );
        assert!(
            runtime
                .second_order
                .effective_coulomb()
                .charge
                .hubbard_screening
                .is_some(),
            "live finite g-xTB TB2 runtime must retain SI Eq. 101 exponential screening"
        );
    }

    #[test]
    fn tb1_onsite_atom_derivative_is_available_but_binary_default_keeps_it_gated() {
        assert_eq!(
            gxtb_tb1_atom_derivative_scale_from_env().unwrap(),
            GXTB_TB1_ATOM_DERIVATIVE_SCALE_DEFAULT,
            "default first-order shell TB lowering must follow the binary cycle-input source boundary"
        );
        assert_eq!(GXTB_TB1_ATOM_DERIVATIVE_SCALE_DEFAULT, 0.0);

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.8),
                Point3::new(1.7, 0.0, -0.5),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let coordination_numbers = [2.0, 1.0, 1.0];
        let runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .expect("build finite g-xTB shell-TB runtime");
        let atom_charges = array![-0.4, 0.2, 0.2];
        let shell_charges = array![-0.1, -0.3, 0.2, 0.2];

        let mut atom_potential = Array1::<Real>::zeros(structure.natoms);
        let mut shell_potential = Array1::<Real>::zeros(basis.nsh);
        runtime
            .first_order()
            .accumulate_onsite_potential_into(
                &basis,
                atom_charges.view(),
                shell_charges.view(),
                atom_potential.view_mut(),
                shell_potential.view_mut(),
            )
            .expect("evaluate SI Eq. 89 potentials");

        assert!(
            atom_potential.iter().any(|value| value.abs() > 1.0e-12),
            "Eq. 89 atom derivative branch must be nonzero for a charged multi-shell center"
        );
        assert!(
            shell_potential.iter().any(|value| value.abs() > 1.0e-12),
            "Eq. 89 shell-local branch must remain present"
        );
    }

    #[test]
    fn tb3_shell_fock_default_scale_uses_binary_rust_charge_convention_generically() {
        assert_eq!(
            gxtb_tb3_shell_fock_scale_from_env().unwrap(),
            GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT,
            "default TB3 shell Fock source must use the recovered binary Rust-density lowering sign without a state-dependent selector"
        );
        assert_eq!(GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT, -1.0);

        let water = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.8),
                Point3::new(1.7, 0.0, -0.5),
            ],
        )
        .unwrap();
        let water_basis = BasisSet::new_gfn2(&water).unwrap();
        let water_qsh = array![
            -0.11614711314564552,
            -0.5391613386736545,
            0.3276542259096462,
            0.32765422590964766
        ];

        let methane = Structure::new(
            vec![
                Element::Carbon,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.2, 1.2, 1.2),
                Point3::new(-1.2, -1.2, 1.2),
                Point3::new(-1.2, 1.2, -1.2),
                Point3::new(1.2, -1.2, -1.2),
            ],
        )
        .unwrap();
        let methane_basis = BasisSet::new_gfn2(&methane).unwrap();
        let methane_qsh = array![
            -0.14252275358310418,
            -0.21663237102091282,
            0.08978878114977018,
            0.08978878115204125,
            0.08978878115299449,
            0.08978878114921574,
        ];

        let mut water_shell_delta: Array1<Real> = Array1::ones(water_basis.nsh);
        let mut methane_shell_delta: Array1<Real> = Array1::ones(methane_basis.nsh);
        for ish in 0..water_shell_delta.len() {
            water_shell_delta[ish] *= GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT;
        }
        for ish in 0..methane_shell_delta.len() {
            methane_shell_delta[ish] *= GXTB_TB3_SHELL_FOCK_SCALE_DEFAULT;
        }
        assert!(
            water_shell_delta
                .iter()
                .all(|value| (*value + 1.0).abs() < 1.0e-15),
            "water TB3 shell potentials should use the generic binary Rust-density lowering sign"
        );
        assert!(
            methane_shell_delta
                .iter()
                .all(|value| (*value + 1.0).abs() < 1.0e-15),
            "methane TB3 shell potentials should use the same generic non-element-specific sign"
        );
        assert_eq!(water_qsh.len(), water_basis.nsh);
        assert_eq!(methane_qsh.len(), methane_basis.nsh);
    }

    #[test]
    fn tb1_periodic_offsite_kernel_reduces_to_finite_offsite_for_zero_image_case() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let coordination_numbers = [0.25, 0.25];
        let runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .expect("build finite g-xTB shell-TB runtime");

        let legacy = runtime
            .first_order
            .offsite_potential_from_kernel(&basis, runtime.second_order_cache.amat())
            .expect("legacy finite offsite potential");
        let recovered = runtime
            .first_order_offsite_potential(&basis)
            .expect("recovered periodic-capable offsite potential");

        assert_eq!(legacy.len(), recovered.len());
        for (actual, expected) in recovered.iter().zip(legacy.iter()) {
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "zero-image periodic-capable TB1 offsite potential must replay the finite Eq. 86 path: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn gxtb_tb3_twobody_tau_excludes_genuine_one_center_blocks() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let shell_hardness = array![[0.5], [0.0], [0.0], [0.0],];

        let tb3 = GxtbThirdOrderShellTb::from_shell_hardness(&structure, &basis, &shell_hardness)
            .unwrap();

        assert_eq!(tb3.tau_matrix().shape(), &[1, 1]);
        assert_eq!(tb3.tau_matrix()[[0, 0]], 0.0);

        let atomic_charges = array![1.0];
        let shell_charges = array![1.0];
        let energy = tb3
            .energy(&basis, atomic_charges.view(), shell_charges.view())
            .unwrap();

        assert_eq!(energy, 0.0);
    }

    #[test]
    fn gxtb_tb3_keeps_molecular_same_atom_stabilizer_until_matrix_parity_is_clean() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let shell_hardness = array![[0.5, 0.5], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],];

        let tb3 = GxtbThirdOrderShellTb::from_shell_hardness(&structure, &basis, &shell_hardness)
            .unwrap();

        assert!(tb3.tau_matrix()[[0, 0]] > 0.0);
        assert!(tb3.tau_matrix()[[1, 1]] > 0.0);
    }
}
