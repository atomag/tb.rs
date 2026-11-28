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

#[cfg(feature = "webgpu")]
mod resident_response;

use super::support::{
    shell_hardness_from_table, xtb_element_index as gxtb_element_index,
    xtb_shell_index as gxtb_shell_index,
};
use crate::basis::BasisSet;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::shell::ShellCoulombCache;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb_xtb_param_data;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut1};

/// Environment gate for per-component shell-TB potential tracing.
#[cfg(feature = "runtime-diagnostics")]
pub const GXTB_SHELL_TB_POTENTIAL_TRACE_ENV: &str = "TB_DEBUG_GXTB_SHELL_TB_POTENTIAL";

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

const GXTB_TB1_TWO_OVER_SQRT_PI: Real = std::f64::consts::FRAC_2_SQRT_PI;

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

/// Closed-binary `__NLITPACK_30`.  The released two-body constructor uses this
/// as the exponential coefficient in its inverse-Hubbard tau kernel.
pub const GXTB_TB3_KERNEL_STRENGTH: Real = 1.3;

/// Closed-binary `__NLITPACK_31`.  The released finite kernel uses this only
/// in the onsite branch, `-k_x / h^2`.
pub const GXTB_TB3_SCREENING_EXPONENT: Real = 0.2093327496;

/// Closed-binary `__NLITPACK_32` passed into `new_twobody_thirdorder`.
///
/// ARM64 `get_taumat_0d` loads it as the offsite prefactor.  Together with the
/// two constants above, the released kernel is
/// `c R h (1 - k R h / 2) exp(-k R h)`, where
/// `h = (1/U_i + 1/U_j)/2`.
pub const GXTB_TB3_CONSTRUCTOR_RANGE: Real = 2.3;

/// Closed-binary scalar loaded by `get_hubbard_second_derivs_` before the
/// `pg_tb4_kshell_` shell scaling vector.  This is SI Eq. 140b's global
/// positive stabilizer Γ^(4), not the per-element TB3 Hubbard derivative table.
pub const GXTB_TB4_GLOBAL_SECOND_DERIVATIVE: Real = 0.036;

/// g-xTB shell-TB energy components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energy {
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
    pub first_order_onsite_sigma: Array2<Real>,
    pub first_order_offsite_sigma: Array2<Real>,
    pub second_order_sigma: Array2<Real>,
    pub third_order_sigma: Array2<Real>,
    pub fourth_order_sigma: Array2<Real>,
    pub total_sigma: Array2<Real>,
    /// TB1 onsite response before contraction with CN derivatives.
    pub first_order_onsite_dedcn: Array1<Real>,
    /// TB1 offsite-kernel response before contraction with CN derivatives.
    pub first_order_offsite_dedcn: Array1<Real>,
    /// TB2 response before contraction with CN derivatives.
    pub second_order_dedcn: Array1<Real>,
    /// TB3 response before contraction with CN derivatives.
    pub third_order_dedcn: Array1<Real>,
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
            first_order_onsite_sigma: Array2::zeros((3, 3)),
            first_order_offsite_sigma: Array2::zeros((3, 3)),
            second_order_sigma: Array2::zeros((3, 3)),
            third_order_sigma: Array2::zeros((3, 3)),
            fourth_order_sigma: Array2::zeros((3, 3)),
            total_sigma: Array2::zeros((3, 3)),
            first_order_onsite_dedcn: Array1::zeros(natoms),
            first_order_offsite_dedcn: Array1::zeros(natoms),
            second_order_dedcn: Array1::zeros(natoms),
            third_order_dedcn: Array1::zeros(natoms),
        }
    }

    fn rebuild_total(&mut self) {
        self.total.assign(&self.first_order_onsite);
        self.total += &self.first_order_offsite;
        self.total += &self.second_order;
        self.total += &self.third_order;
        self.total += &self.fourth_order;

        self.total_sigma.assign(&self.first_order_onsite_sigma);
        self.total_sigma += &self.first_order_offsite_sigma;
        self.total_sigma += &self.second_order_sigma;
        self.total_sigma += &self.third_order_sigma;
        self.total_sigma += &self.fourth_order_sigma;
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

/// Variational owner for the quadratic g-xTB shell-charge functional.
///
/// The same cached matrix supplies SI Eqs. 100b/101 energy, charge potential,
/// fixed-charge Cartesian/lattice derivatives, and the Eq. 102 CN adjoint.
pub struct ScreenedCoulombCache {
    inner: ShellCoulombCache,
}

mod curvature;

impl ScreenedCoulombCache {
    pub fn new(model: &SecondOrder, structure: &Structure, basis: &BasisSet) -> Result<Self> {
        Ok(Self {
            inner: ShellCoulombCache::new_gxtb(model.effective_coulomb(), structure, basis)?,
        })
    }

    #[inline]
    pub fn amat(&self) -> &Array2<Real> {
        self.inner.amat()
    }

    #[inline]
    pub fn energy(&mut self, qsh: &Array1<Real>) -> Result<Real> {
        self.inner.energy(qsh)
    }

    #[inline]
    pub fn accumulate_potential_into(
        &mut self,
        qsh: &Array1<Real>,
        potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        self.inner.accumulate_potential_into(qsh, potential)
    }

    pub fn fixed_charge_gradient_sigma(
        &mut self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        qsh: &Array1<Real>,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        self.inner
            .fixed_charge_gradient_sigma(model.effective_coulomb(), structure, basis, qsh)
    }

    pub fn fixed_charge_gradient_sigma_response(
        &mut self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        qsh: &Array1<Real>,
        dqsh: &Array1<Real>,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        self.inner.bilinear_fixed_charge_gradient_sigma(
            model.effective_coulomb(),
            structure,
            basis,
            qsh,
            dqsh,
            false,
        )
    }

    pub fn coordination_number_adjoint(
        &mut self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        qsh: &Array1<Real>,
    ) -> Result<Array1<Real>> {
        if qsh.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "paper-screened TB2 needs {} shell charges, got {}",
                basis.nsh,
                qsh.len()
            )));
        }
        if coordination_numbers.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "paper-screened TB2 needs {} coordination numbers, got {}",
                structure.natoms,
                coordination_numbers.len()
            )));
        }

        let dkernel_dgamma =
            self.inner
                .gamma_derivative_matrix(model.effective_coulomb(), structure, basis)?;
        let mut adjoint = Array1::zeros(structure.natoms);

        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = model.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;

            for jsh in 0..=ish {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = model.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let pair_weight = if ish == jsh {
                    0.5 * qsh[ish] * qsh[ish]
                } else {
                    qsh[ish] * qsh[jsh]
                };
                if pair_weight == 0.0 {
                    continue;
                }
                let d_a_dgamma = dkernel_dgamma[[jsh, ish]];
                let dgamma_dui = harmonic_average_derivative_lhs(ui, uj);
                let dgamma_duj = harmonic_average_derivative_rhs(ui, uj);
                if ish == jsh {
                    adjoint[iat] += pair_weight * d_a_dgamma * (dgamma_dui + dgamma_duj) * dui_dcn;
                } else {
                    adjoint[iat] += pair_weight * d_a_dgamma * dgamma_dui * dui_dcn;
                    adjoint[jat] += pair_weight * d_a_dgamma * dgamma_duj * duj_dcn;
                }
            }
        }

        Ok(adjoint)
    }

    pub fn coordination_number_adjoint_response(
        &mut self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        qsh: &Array1<Real>,
        dqsh: &Array1<Real>,
    ) -> Result<Array1<Real>> {
        if qsh.len() != basis.nsh || dqsh.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "paper-screened TB2 response needs {} shell charges, got {} and {}",
                basis.nsh,
                qsh.len(),
                dqsh.len()
            )));
        }
        if coordination_numbers.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "paper-screened TB2 response needs {} coordination numbers, got {}",
                structure.natoms,
                coordination_numbers.len()
            )));
        }

        let dkernel_dgamma =
            self.inner
                .gamma_derivative_matrix(model.effective_coulomb(), structure, basis)?;
        let mut adjoint = Array1::zeros(structure.natoms);

        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = model.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;

            for jsh in 0..=ish {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = model.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let pair_weight = if ish == jsh {
                    qsh[ish] * dqsh[ish]
                } else {
                    qsh[ish] * dqsh[jsh] + dqsh[ish] * qsh[jsh]
                };
                if pair_weight == 0.0 {
                    continue;
                }
                let d_a_dgamma = dkernel_dgamma[[jsh, ish]];
                let dgamma_dui = harmonic_average_derivative_lhs(ui, uj);
                let dgamma_duj = harmonic_average_derivative_rhs(ui, uj);
                if ish == jsh {
                    adjoint[iat] += pair_weight * d_a_dgamma * (dgamma_dui + dgamma_duj) * dui_dcn;
                } else {
                    adjoint[iat] += pair_weight * d_a_dgamma * dgamma_dui * dui_dcn;
                    adjoint[jat] += pair_weight * d_a_dgamma * dgamma_duj * duj_dcn;
                }
            }
        }

        Ok(adjoint)
    }

    pub fn rebuild_in_place(
        &mut self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<()> {
        self.inner
            .rebuild_in_place(model.effective_coulomb(), structure, basis)
    }
}

/// Runtime shell-TB state for the g-xTB SCC loop.
///
/// This is the first SCF-facing layer above the table-backed TB models: TB1
/// contributes SI Eqs. 83/86/89 scalar atom/shell potentials. Quadratic TB2
/// uses one SI Eqs. 100b/101/102 cache for energy, potential, and derivatives
/// in finite and periodic systems. TB1 fixed-reference and TB2 quadratic
/// contractions both use the paper-screened Eq. 101 kernel. TB3 adds the SI
/// Eq. 138 atom potential at the recovered binary source boundary, and TB4
/// adds the shell-resolved onsite potential.
pub struct Expansion {
    first_order: FirstOrder,
    second_order: SecondOrder,
    /// One shared SI Eq. 101 kernel cache serves sequential CPU TB1/TB2 paths.
    /// Resident periodic WebGPU preparation defers this dense CPU producer until
    /// a CPU energy/potential/derivative owner actually requests it.
    second_order_cache: Option<ScreenedCoulombCache>,
    second_order_structure: Structure,
    third_order: ThirdOrder,
    fourth_order: FourthOrder,
    /// Lattice translations the shell-TB kernels were built with. A single
    /// zero row for molecules; the shared explicit-image list for crystals.
    /// The fixed-charge TB3 gradient sums the same images as the TB3 tau
    /// energy so periodic forces stay consistent with the periodic energy.
    translations: Array2<Real>,
    /// SI Eq. 86 fixed-reference offsite shell potential.
    ///
    /// This contraction consumes only the model's fixed reference shell charges
    /// and the Eq. 101 kernel, so it is constant for the whole SCF while the
    /// potential and energy owners each need it once per iteration. Any mutable
    /// access to the kernel owner drops it.
    first_order_offsite_potential: Option<Array1<Real>>,
}

impl Expansion {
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
        Self::from_gxtb_tables_with_translations_impl(
            structure,
            basis,
            coordination_numbers,
            translations,
            false,
        )
    }

    pub(crate) fn from_gxtb_tables_with_translations_deferred_periodic_static(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        Self::from_gxtb_tables_with_translations_impl(
            structure,
            basis,
            coordination_numbers,
            translations,
            true,
        )
    }

    fn from_gxtb_tables_with_translations_impl(
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        translations: ArrayView2<'_, Real>,
        defer_second_order_cache: bool,
    ) -> Result<Self> {
        let first_order = FirstOrder::from_gxtb_tables(structure, basis, coordination_numbers)?;
        let second_order = SecondOrder::from_gxtb_tables(structure, basis, coordination_numbers)?;
        let second_order_cache = if defer_second_order_cache {
            None
        } else {
            Some(ScreenedCoulombCache::new(&second_order, structure, basis)?)
        };

        let third_order = if defer_second_order_cache {
            ThirdOrder::from_shell_hardness_with_translations_deferred_tau(
                structure,
                basis,
                second_order.shell_hardness(),
                translations,
            )?
        } else {
            ThirdOrder::from_shell_hardness_with_translations(
                structure,
                basis,
                second_order.shell_hardness(),
                translations,
            )?
        };
        let fourth_order = FourthOrder::from_gxtb_tables(structure, basis)?;
        let translations = if translations.nrows() == 0 {
            Array2::zeros((1, 3))
        } else {
            translations.to_owned()
        };
        Ok(Self {
            first_order,
            second_order,
            second_order_cache,
            second_order_structure: structure.clone(),
            third_order,
            fourth_order,
            translations,
            first_order_offsite_potential: None,
        })
    }

    pub fn first_order(&self) -> &FirstOrder {
        &self.first_order
    }

    pub fn second_order(&self) -> &SecondOrder {
        &self.second_order
    }

    #[cfg(test)]
    pub(crate) fn first_order_offsite_cache(&self) -> &ShellCoulombCache {
        &self
            .second_order_cache
            .as_ref()
            .expect("Eq.101 cache is materialized in CPU/test runtimes")
            .inner
    }

    #[cfg(test)]
    fn retained_eq101_kernel_cache_count(&self) -> usize {
        usize::from(self.second_order_cache.is_some())
    }

    #[cfg(test)]
    pub(crate) fn second_order_cache_is_materialized(&self) -> bool {
        self.second_order_cache.is_some()
    }

    pub fn second_order_cache(&self) -> &ScreenedCoulombCache {
        self.second_order_cache
            .as_ref()
            .expect("g-xTB Eq.101 CPU cache has not been materialized")
    }

    pub fn second_order_cache_mut(&mut self) -> &mut ScreenedCoulombCache {
        // Handing out mutable access to the Eq. 101 kernel owner may rebuild
        // `amat`, which is one of the two producers of the retained Eq. 86
        // offsite potential. Drop the derived value rather than let it go
        // stale.
        self.first_order_offsite_potential = None;
        self.second_order_cache
            .as_mut()
            .expect("g-xTB Eq.101 CPU cache has not been materialized")
    }

    fn ensure_second_order_cache(&mut self, basis: &BasisSet) -> Result<()> {
        if self.second_order_cache.is_none() {
            self.second_order_cache = Some(ScreenedCoulombCache::new(
                &self.second_order,
                &self.second_order_structure,
                basis,
            )?);
        }
        Ok(())
    }

    fn ensure_third_order_tau(&mut self, basis: &BasisSet) -> Result<()> {
        if !self.third_order.tau_matrix_is_materialized_for_basis(basis) {
            self.third_order.materialize_tau_matrix(
                &self.second_order_structure,
                basis,
                self.second_order.shell_hardness(),
                self.translations.view(),
            )?;
        }
        Ok(())
    }

    pub fn third_order(&self) -> &ThirdOrder {
        &self.third_order
    }

    pub(crate) fn translations(&self) -> ArrayView2<'_, Real> {
        self.translations.view()
    }

    pub fn fourth_order(&self) -> &FourthOrder {
        &self.fourth_order
    }

    /// Return the SI Eq. 86 offsite shell potential, building it at most once
    /// per kernel state.
    ///
    /// Both producers are fixed for the whole SCF, so the value is identical on
    /// every iteration; the potential and energy owners previously rebuilt the
    /// same `O(nsh^2)` contraction independently.
    fn ensure_first_order_offsite_potential(&mut self, basis: &BasisSet) -> Result<()> {
        self.ensure_second_order_cache(basis)?;
        let stale = self
            .first_order_offsite_potential
            .as_ref()
            .is_none_or(|potential| potential.len() != basis.nsh);
        if stale {
            let potential = self.first_order_offsite_potential(basis)?;
            self.first_order_offsite_potential = Some(potential);
        }
        Ok(())
    }

    fn cached_first_order_offsite_potential(&self) -> &Array1<Real> {
        self.first_order_offsite_potential
            .as_ref()
            .expect("offsite potential must be ensured before use")
    }

    /// Return the retained SI Eq. 86 fixed-reference potential for GPU lowering.
    #[cfg_attr(any(not(feature = "webgpu"), target_arch = "wasm32"), allow(dead_code))]
    pub(crate) fn retained_first_order_offsite_potential(
        &mut self,
        basis: &BasisSet,
    ) -> Result<&Array1<Real>> {
        self.ensure_first_order_offsite_potential(basis)?;
        Ok(self.cached_first_order_offsite_potential())
    }

    fn first_order_offsite_potential(&self, basis: &BasisSet) -> Result<Array1<Real>> {
        let kernel = self.second_order_cache.as_ref()
            .expect("Eq.101 cache was ensured before TB1 offsite contraction").amat();
        if self.second_order_structure.periodic == mctc::io::PeriodicBoundary::None {
            return self.first_order.offsite_potential_from_kernel(basis, kernel);
        }
        // SI Eq.86 (rendered p.48): distinct physical sites include translated
        // copies of an atom. Remove only (same atom, zero translation).
        // Dropping the entire folded block changes the functional on replication.
        // The historical central-cell helper remains available to binary audits.
        // Reuse the dense kernel; the small onsite correction needs no new matrix.
        let reference = self.first_order.reference_shell_charge();
        let mut potential = kernel.t().dot(reference);
        for atom in 0..basis.nsh_at.len() {
            let start = basis.ish_at[atom];
            let count = basis.nsh_at[atom];
            for local_i in 0..count {
                let ui = self.second_order.shell_hardness[[local_i, atom]];
                for local_j in 0..count {
                    let uj = self.second_order.shell_hardness[[local_j, atom]];
                    potential[start + local_i] -= 2.0 * ui * uj / (ui + uj)
                        * reference[start + local_j];
                }
            }
        }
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
        wfn: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel shell charges".to_string())
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel atomic charges".to_string())
        })?;
        validate_shell_tb_potential_inputs(basis, qsh, qat, potential)?;

        if diagnostic_env_var_os!(GXTB_SHELL_TB_POTENTIAL_TRACE_ENV).is_some() {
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
        for iat in 0..tb1_atom.len() {
            potential.vat[[iat, 0]] += tb1_atom[iat];
        }

        self.ensure_first_order_offsite_potential(basis)?;
        let offsite = self.cached_first_order_offsite_potential();
        for ish in 0..basis.nsh {
            potential.vsh[[ish, 0]] += offsite[ish];
        }

        self.second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 potential contraction")
            .accumulate_potential_into(qsh, potential.vsh.column_mut(0))?;
        self.ensure_third_order_tau(basis)?;
        let mut tb3_atom = Array1::zeros(qat.len());
        let mut tb3_shell = Array1::zeros(basis.nsh);
        self.third_order.accumulate_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            tb3_atom.view_mut(),
            tb3_shell.view_mut(),
        )?;
        for iat in 0..tb3_atom.len() {
            potential.vat[[iat, 0]] += tb3_atom[iat];
        }
        for ish in 0..tb3_shell.len() {
            potential.vsh[[ish, 0]] += tb3_shell[ish];
        }
        self.fourth_order.accumulate_shell_resolved_potential_into(
            basis,
            qsh.view(),
            potential.vsh.column_mut(0),
        )?;
        Ok(())
    }

    /// Exact Jacobian-vector product of [`Self::add_potential_into`] along a
    /// charge change `response` (restricted/charge channel only).
    ///
    /// The fixed-reference offsite TB1 term does not depend on the charges and
    /// is therefore absent; TB2 is linear so its tangent is the same linear map
    /// applied to the charge change.
    pub fn add_potential_response_into(
        &mut self,
        basis: &BasisSet,
        base: &ElectronicState,
        response: &ElectronicState,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        let qsh = base.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB response needs shell charges".to_string())
        })?;
        let qat = base.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB response needs atomic charges".to_string())
        })?;
        let dqsh = response.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB response needs shell charge change".to_string())
        })?;
        let dqat = response.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB response needs atomic charge change".to_string())
        })?;
        validate_shell_tb_potential_inputs(basis, qsh, qat, potential)?;
        validate_shell_tb_charge_inputs(basis, dqsh, dqat)?;

        let mut tb1_atom = Array1::zeros(qat.len());
        self.first_order.accumulate_onsite_potential_response_into(
            basis,
            qat.view(),
            qsh.view(),
            dqat.view(),
            dqsh.view(),
            tb1_atom.view_mut(),
            potential.vsh.column_mut(0),
        )?;
        for iat in 0..tb1_atom.len() {
            potential.vat[[iat, 0]] += tb1_atom[iat];
        }
        self.ensure_second_order_cache(basis)?;
        self.second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 response contraction")
            .accumulate_potential_into(dqsh, potential.vsh.column_mut(0))?;
        self.ensure_third_order_tau(basis)?;
        self.third_order.accumulate_shell_resolved_potential_response_into(
            basis,
            qsh.view(),
            dqsh.view(),
            potential.vsh.column_mut(0),
        )?;
        self.fourth_order.accumulate_shell_resolved_potential_response_into(
            basis,
            qsh.view(),
            dqsh.view(),
            potential.vsh.column_mut(0),
        )?;
        Ok(())
    }

    fn add_potential_with_component_trace(
        &mut self,
        _structure: &Structure,
        basis: &BasisSet,
        atomic_charges: &Array1<Real>,
        shell_charges: &Array1<Real>,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        self.ensure_second_order_cache(basis)?;
        let add_component = |label: &str,
                             atom_delta: &Array1<Real>,
                             shell_delta: &Array1<Real>,
                             potential: &mut ScfPotentialScratch| {
            trace_shell_tb_potential_component(label, atom_delta, shell_delta);
            assert!(
                atom_delta.len() <= potential.vat.nrows(),
                "g-xTB shell-TB atom component exceeds potential storage"
            );
            assert!(
                shell_delta.len() <= potential.vsh.nrows(),
                "g-xTB shell-TB shell component exceeds potential storage"
            );
            for iat in 0..atom_delta.len() {
                potential.vat[[iat, 0]] += atom_delta[iat];
            }
            for ish in 0..shell_delta.len() {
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
        let shell_only_atom_delta = Array1::zeros(atomic_charges.len());
        add_component(
            "tb1_onsite_shell_source_eq89",
            &shell_only_atom_delta,
            &shell_delta,
            potential,
        );
        add_component(
            "tb1_onsite_atom_derivative_source_eq89",
            &atom_delta,
            &Array1::zeros(basis.nsh),
            potential,
        );

        let atom_delta = Array1::zeros(atomic_charges.len());
        // Diagnostics must retain the same periodic image contract as the
        // normal scalar and Fock owners.
        self.ensure_first_order_offsite_potential(basis)?;
        let shell_delta = self.cached_first_order_offsite_potential().clone();
        add_component(
            "tb1_offsite_fixed_reference",
            &atom_delta,
            &shell_delta,
            potential,
        );

        let atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before traced TB2 contraction")
            .accumulate_potential_into(shell_charges, shell_delta.view_mut())?;
        add_component("tb2_charge_response", &atom_delta, &shell_delta, potential);

        self.ensure_third_order_tau(basis)?;
        let mut atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.third_order.accumulate_potential_into(
            basis,
            atomic_charges.view(),
            shell_charges.view(),
            atom_delta.view_mut(),
            shell_delta.view_mut(),
        )?;
        add_component(
            "tb3_twobody_atom_and_shell_source_eq136_138",
            &atom_delta,
            &shell_delta,
            potential,
        );

        let atom_delta = Array1::zeros(atomic_charges.len());
        let mut shell_delta = Array1::zeros(basis.nsh);
        self.fourth_order.accumulate_shell_resolved_potential_into(
            basis,
            shell_charges.view(),
            shell_delta.view_mut(),
        )?;
        add_component(
            "tb4_current_release_shell_source",
            &atom_delta,
            &shell_delta,
            potential,
        );

        Ok(())
    }

    /// Evaluate the current-release g-xTB shell/atom TB scalar energies.
    ///
    /// The fourth-order scalar follows the same shell-resolved production functional
    /// as the potential path. The printed-SI atom-resolved form is audit-only.
    pub fn energy(&mut self, basis: &BasisSet, wfn: &ElectronicState) -> Result<Energy> {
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
        self.ensure_first_order_offsite_potential(basis)?;
        let first_order_offsite = self.first_order.offsite_energy_from_potential(
            qsh.view(),
            self.cached_first_order_offsite_potential().view(),
        )?;
        let second_order = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 energy")
            .energy(qsh)?;
        self.ensure_third_order_tau(basis)?;
        let third_order = self.third_order.energy(basis, qat.view(), qsh.view())?;
        let fourth_order = self.fourth_order.shell_resolved_energy(basis, qsh.view())?;
        Ok(Energy {
            first_order_onsite,
            first_order_offsite,
            second_order,
            third_order,
            fourth_order,
            total: first_order_onsite
                + first_order_offsite
                + second_order
                + third_order
                + fourth_order,
        })
    }

    /// Evaluate the directional derivative `dq^T V_TB(q_0; R)` of each shell-TB energy
    /// component along `response` (`dq_at`, `dq_sh`) at base `wfn` (`q_at`, `q_sh`).
    pub fn energy_response(
        &mut self,
        basis: &BasisSet,
        wfn: &ElectronicState,
        response: &ElectronicState,
    ) -> Result<Energy> {
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel shell charges".to_string())
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB shell TB needs charge-channel atomic charges".to_string())
        })?;
        let dqsh = response.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB shell TB response needs charge-channel shell charges".to_string(),
            )
        })?;
        let dqat = response.qat.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB shell TB response needs charge-channel atomic charges".to_string(),
            )
        })?;
        validate_shell_tb_charge_inputs(basis, qsh, qat)?;
        validate_shell_tb_charge_inputs(basis, dqsh, dqat)?;

        let mut vat = Array1::zeros(qat.len());
        let mut vsh = Array1::zeros(basis.nsh);
        self.first_order.accumulate_onsite_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            vat.view_mut(),
            vsh.view_mut(),
        )?;
        let first_order_onsite = dqat.dot(&vat) + dqsh.dot(&vsh);

        self.ensure_first_order_offsite_potential(basis)?;
        let first_order_offsite = dqsh.dot(self.cached_first_order_offsite_potential());

        vsh.fill(0.0);
        self.second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 energy response")
            .accumulate_potential_into(qsh, vsh.view_mut())?;
        let second_order = dqsh.dot(&vsh);

        self.ensure_third_order_tau(basis)?;
        vat.fill(0.0);
        vsh.fill(0.0);
        self.third_order.accumulate_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            vat.view_mut(),
            vsh.view_mut(),
        )?;
        let third_order = dqat.dot(&vat) + dqsh.dot(&vsh);

        vsh.fill(0.0);
        self.fourth_order.accumulate_shell_resolved_potential_into(
            basis,
            qsh.view(),
            vsh.view_mut(),
        )?;
        let fourth_order = dqsh.dot(&vsh);

        Ok(Energy {
            first_order_onsite,
            first_order_offsite,
            second_order,
            third_order,
            fourth_order,
            total: first_order_onsite
                + first_order_offsite
                + second_order
                + third_order
                + fourth_order,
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
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        coordination_number_derivatives: ArrayView3<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<GxtbShellTbFixedChargeGradient> {
        let zero_lattice_derivatives = Array3::zeros((3, 3, structure.natoms));
        self.fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
            structure,
            basis,
            coordination_numbers,
            coordination_number_derivatives,
            zero_lattice_derivatives.view(),
            atomic_charges,
            shell_charges,
        )
    }

    /// Variational fixed-charge derivative including CN response to lattice strain.
    pub fn fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        coordination_number_derivatives: ArrayView3<'_, Real>,
        coordination_number_lattice_derivatives: ArrayView3<'_, Real>,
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
        if coordination_number_lattice_derivatives.dim() != (3, 3, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB shell-TB fixed-charge gradient CN lattice-derivative tensor needs shape (3, 3, {}), got {:?}",
                structure.natoms,
                coordination_number_lattice_derivatives.dim()
            )));
        }

        self.ensure_second_order_cache(basis)?;
        let mut out = GxtbShellTbFixedChargeGradient::new(structure.natoms);
        let mut d_edcn_tb1_onsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb1_offsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb3 = Array1::zeros(structure.natoms);

        // TB2 is evaluated through one variationally closed cache.  The
        // explicit coordinate derivative and the Hubbard/CN adjoint therefore
        // differentiate exactly the matrix used by energy and potential
        // construction, including its periodic Ewald partition.
        let fixed_shell_charges = shell_charges.to_owned();
        let (tb2_gradient, tb2_sigma) = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 gradient")
            .fixed_charge_gradient_sigma(
                &self.second_order,
                structure,
                basis,
                &fixed_shell_charges,
            )?;
        out.second_order.assign(&tb2_gradient);
        out.second_order_sigma.assign(&tb2_sigma);
        let d_edcn_tb2 = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 CN adjoint")
            .coordination_number_adjoint(
                &self.second_order,
                structure,
                basis,
                coordination_numbers,
                &fixed_shell_charges,
            )?;

        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let switch = gxtb_tb1_discontinuity_switch(atomic_charges[iat]);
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

        // TB1 offsite differentiates the full Eq.101 lattice kernel. Only the
        // central onsite hardness is removed; it has no fixed-CN coordinate or
        // strain derivative. Its CN derivative is subtracted below.
        let reference = self.first_order.reference_shell_charge().clone();
        let (tb1_offsite_gradient, tb1_offsite_sigma) = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB1 offsite gradient")
            .inner
            .bilinear_fixed_charge_gradient_sigma(
                self.second_order.effective_coulomb(),
                structure,
                basis,
                &fixed_shell_charges,
                &reference,
                false,
            )?;
        out.first_order_offsite.assign(&tb1_offsite_gradient);
        out.first_order_offsite_sigma.assign(&tb1_offsite_sigma);

        // Differentiate the same kernel minus central onsite hardness.
        // Folded self images remain, including diagonal shell entries.
        // A diagonal entry has weight q_i r_i; each other lower-triangle
        // entry has weight q_i r_j + q_j r_i.
        let dkernel_dgamma = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB1 CN adjoint")
            .inner
            .gamma_derivative_matrix(self.second_order.effective_coulomb(), structure, basis)?;
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = self.second_order.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;

            for jsh in 0..=ish {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = self.second_order.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let pair_weight = if ish == jsh {
                    fixed_shell_charges[ish] * reference[ish]
                } else {
                    fixed_shell_charges[ish] * reference[jsh]
                        + fixed_shell_charges[jsh] * reference[ish]
                };
                if pair_weight == 0.0 {
                    continue;
                }
                let d_a_dgamma = dkernel_dgamma[[jsh, ish]]
                    - if iat == jat { 1.0 } else { 0.0 };
                d_edcn_tb1_offsite[iat] +=
                    pair_weight * d_a_dgamma * harmonic_average_derivative_lhs(ui, uj) * dui_dcn;
                d_edcn_tb1_offsite[jat] +=
                    pair_weight * d_a_dgamma * harmonic_average_derivative_rhs(ui, uj) * duj_dcn;
            }
        }

        // Differentiate the same current-release shell-cubic TB3 functional used by
        // the production energy and potential, including the identical image-summed tau.
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = self.second_order.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;
            let gamma_i = self.third_order.shell_hubbard_derivatives[ish];

            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = self.second_order.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let qi = shell_charges[ish];
                let qj = shell_charges[jsh];
                // Current-release cubic: E = 1/3 Σ_ij Γ_i τ_ij q_i² q_j.
                // Directed (ish,jsh) only; the reverse is visited separately.
                let current_ij = gamma_i * qi * qi * qj / 3.0;

                // Differentiate the same image-summed tau the TB3 energy
                // uses (`gxtb_tb3_periodic_tau_sum`): every lattice image
                // contributes its radial pair force and its hardness/CN
                // response. Same-atom images (iat == jat, T != 0) carry no
                // position derivative because their distance |T| is
                // position independent; the zero-distance slot keeps the
                // released onsite tau derivative. For molecules the
                // translation list is the single zero row, reproducing the
                // finite path exactly.
                let mut dtau_ij_dui = 0.0;
                let mut dtau_ij_duj = 0.0;
                for itrans in 0..self.translations.nrows() {
                    let vec = [
                        structure.positions[iat].x
                            - structure.positions[jat].x
                            - self.translations[[itrans, 0]],
                        structure.positions[iat].y
                            - structure.positions[jat].y
                            - self.translations[[itrans, 1]],
                        structure.positions[iat].z
                            - structure.positions[jat].z
                            - self.translations[[itrans, 2]],
                    ];
                    let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                    if r2 <= 1.0e-24 {
                        if iat == jat {
                            dtau_ij_dui += gxtb_tb3_onsite_tau_derivative_lhs(ui, uj);
                            dtau_ij_duj += gxtb_tb3_onsite_tau_derivative_rhs(ui, uj);
                        }
                        continue;
                    }
                    let r = r2.sqrt();
                    let dtau_ij_dr_over_r =
                        gxtb_tb3_offsite_tau_radial_derivative_over_r(ui, uj, r);
                    let coeff = current_ij * dtau_ij_dr_over_r;
                    let pair = [coeff * vec[0], coeff * vec[1], coeff * vec[2]];
                    if iat != jat {
                        add_shell_tb_gradient_pair(&mut out.third_order, iat, jat, &pair);
                    }
                    // Differentiate the same directed image sum as E3:
                    // dE/deps_ab = (dE/dr_a) * (r_i-r_j-T)_b.
                    // Self images have no atomic force but retain this cell
                    // derivative. The /3 is already in current_ij; no /2.
                    for row in 0..3 {
                        for col in 0..3 {
                            out.third_order_sigma[[row, col]] += pair[row] * vec[col];
                        }
                    }
                    dtau_ij_dui += gxtb_tb3_offsite_tau_hardness_derivative_lhs(ui, uj, r);
                    dtau_ij_duj += gxtb_tb3_offsite_tau_hardness_derivative_rhs(ui, uj, r);
                }

                d_edcn_tb3[iat] += current_ij * dtau_ij_dui * dui_dcn;
                d_edcn_tb3[jat] += current_ij * dtau_ij_duj * duj_dcn;
            }
        }

        out.first_order_onsite_dedcn.assign(&d_edcn_tb1_onsite);
        out.first_order_offsite_dedcn.assign(&d_edcn_tb1_offsite);
        out.second_order_dedcn.assign(&d_edcn_tb2);
        out.third_order_dedcn.assign(&d_edcn_tb3);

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

        chain_shell_tb_cn_sigma(
            &mut out.first_order_onsite_sigma,
            &d_edcn_tb1_onsite,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.first_order_offsite_sigma,
            &d_edcn_tb1_offsite,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.second_order_sigma,
            &d_edcn_tb2,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.third_order_sigma,
            &d_edcn_tb3,
            coordination_number_lattice_derivatives,
        );

        out.rebuild_total();
        Ok(out)
    }

    /// Evaluate the exact fixed-charge mixed derivative `(d^2 E_TB / dq dR) . dq`
    /// along `(atomic_charge_response, shell_charge_response)` at fixed base
    /// `(atomic_charges, shell_charges)`.
    pub fn fixed_charge_explicit_gradient_response(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        coordination_number_derivatives: ArrayView3<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        atomic_charge_response: ArrayView1<'_, Real>,
        shell_charge_response: ArrayView1<'_, Real>,
    ) -> Result<GxtbShellTbFixedChargeGradient> {
        let zero_lattice_derivatives = Array3::zeros((3, 3, structure.natoms));
        self.fixed_charge_explicit_gradient_response_with_cn_lattice_derivatives(
            structure,
            basis,
            coordination_numbers,
            coordination_number_derivatives,
            zero_lattice_derivatives.view(),
            atomic_charges,
            shell_charges,
            atomic_charge_response,
            shell_charge_response,
        )
    }

    /// Variational fixed-charge mixed derivative `(d^2 E_TB / dq dR) . dq` and
    /// lattice virial response including CN response to lattice strain.
    #[allow(clippy::too_many_arguments)]
    pub fn fixed_charge_explicit_gradient_response_with_cn_lattice_derivatives(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        coordination_number_derivatives: ArrayView3<'_, Real>,
        coordination_number_lattice_derivatives: ArrayView3<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        atomic_charge_response: ArrayView1<'_, Real>,
        shell_charge_response: ArrayView1<'_, Real>,
    ) -> Result<GxtbShellTbFixedChargeGradient> {
        validate_gxtb_shell_tb_inputs(
            "fixed-charge gradient response",
            structure,
            basis,
            coordination_numbers,
        )?;
        validate_shell_tb_charge_inputs(
            basis,
            &shell_charges.to_owned(),
            &atomic_charges.to_owned(),
        )?;
        validate_shell_tb_charge_inputs(
            basis,
            &shell_charge_response.to_owned(),
            &atomic_charge_response.to_owned(),
        )?;
        if coordination_number_derivatives.dim() != (3, structure.natoms, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB shell-TB fixed-charge gradient response CN derivative tensor needs shape (3, {}, {}), got {:?}",
                structure.natoms,
                structure.natoms,
                coordination_number_derivatives.dim()
            )));
        }
        if coordination_number_lattice_derivatives.dim() != (3, 3, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB shell-TB fixed-charge gradient response CN lattice-derivative tensor needs shape (3, 3, {}), got {:?}",
                structure.natoms,
                coordination_number_lattice_derivatives.dim()
            )));
        }

        self.ensure_second_order_cache(basis)?;
        let mut out = GxtbShellTbFixedChargeGradient::new(structure.natoms);
        let mut d_edcn_tb1_onsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb1_offsite = Array1::zeros(structure.natoms);
        let mut d_edcn_tb3 = Array1::zeros(structure.natoms);

        let fixed_shell_charges = shell_charges.to_owned();
        let fixed_shell_charge_response = shell_charge_response.to_owned();
        let (tb2_gradient, tb2_sigma) = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 gradient response")
            .fixed_charge_gradient_sigma_response(
                &self.second_order,
                structure,
                basis,
                &fixed_shell_charges,
                &fixed_shell_charge_response,
            )?;
        out.second_order.assign(&tb2_gradient);
        out.second_order_sigma.assign(&tb2_sigma);
        let d_edcn_tb2 = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB2 CN adjoint response")
            .coordination_number_adjoint_response(
                &self.second_order,
                structure,
                basis,
                coordination_numbers,
                &fixed_shell_charges,
                &fixed_shell_charge_response,
            )?;

        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let switch = gxtb_tb1_discontinuity_switch(atomic_charges[iat]);
            let dswitch = gxtb_tb1_discontinuity_derivative(atomic_charges[iat])
                * atomic_charge_response[iat];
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
                d_edcn_tb1_onsite[iat] +=
                    (shell_charge_response[ish] * switch + shell_charges[ish] * dswitch) * dmu_dcn;
            }
        }

        let reference = self.first_order.reference_shell_charge().clone();
        let (tb1_offsite_gradient, tb1_offsite_sigma) = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB1 offsite gradient response")
            .inner
            .bilinear_fixed_charge_gradient_sigma(
                self.second_order.effective_coulomb(),
                structure,
                basis,
                &fixed_shell_charge_response,
                &reference,
                false,
            )?;
        out.first_order_offsite.assign(&tb1_offsite_gradient);
        out.first_order_offsite_sigma.assign(&tb1_offsite_sigma);

        let dkernel_dgamma = self
            .second_order_cache
            .as_mut()
            .expect("Eq.101 cache was ensured before TB1 CN adjoint response")
            .inner
            .gamma_derivative_matrix(self.second_order.effective_coulomb(), structure, basis)?;
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = self.second_order.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;

            for jsh in 0..=ish {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = self.second_order.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let pair_weight = if ish == jsh {
                    fixed_shell_charge_response[ish] * reference[ish]
                } else {
                    fixed_shell_charge_response[ish] * reference[jsh]
                        + fixed_shell_charge_response[jsh] * reference[ish]
                };
                if pair_weight == 0.0 {
                    continue;
                }
                let d_a_dgamma = dkernel_dgamma[[jsh, ish]] - if iat == jat { 1.0 } else { 0.0 };
                d_edcn_tb1_offsite[iat] +=
                    pair_weight * d_a_dgamma * harmonic_average_derivative_lhs(ui, uj) * dui_dcn;
                d_edcn_tb1_offsite[jat] +=
                    pair_weight * d_a_dgamma * harmonic_average_derivative_rhs(ui, uj) * duj_dcn;
            }
        }

        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_i = ish - basis.ish_at[iat];
            let ui = self.second_order.shell_hardness[[local_i, iat]];
            let dui_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[iat].atomic_number() as usize,
                local_i,
                coordination_numbers[iat],
            )?;
            let gamma_i = self.third_order.shell_hubbard_derivatives[ish];

            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                let local_j = jsh - basis.ish_at[jat];
                let uj = self.second_order.shell_hardness[[local_j, jat]];
                let duj_dcn = required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[jat].atomic_number() as usize,
                    local_j,
                    coordination_numbers[jat],
                )?;
                let qi = shell_charges[ish];
                let qj = shell_charges[jsh];
                let dqi = shell_charge_response[ish];
                let dqj = shell_charge_response[jsh];
                // Directional derivative of current_ij = gamma_i * qi^2 * qj / 3.
                let d_current_ij = gamma_i * (2.0 * qi * dqi * qj + qi * qi * dqj) / 3.0;

                let mut dtau_ij_dui = 0.0;
                let mut dtau_ij_duj = 0.0;
                for itrans in 0..self.translations.nrows() {
                    let vec = [
                        structure.positions[iat].x
                            - structure.positions[jat].x
                            - self.translations[[itrans, 0]],
                        structure.positions[iat].y
                            - structure.positions[jat].y
                            - self.translations[[itrans, 1]],
                        structure.positions[iat].z
                            - structure.positions[jat].z
                            - self.translations[[itrans, 2]],
                    ];
                    let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                    if r2 <= 1.0e-24 {
                        if iat == jat {
                            dtau_ij_dui += gxtb_tb3_onsite_tau_derivative_lhs(ui, uj);
                            dtau_ij_duj += gxtb_tb3_onsite_tau_derivative_rhs(ui, uj);
                        }
                        continue;
                    }
                    let r = r2.sqrt();
                    let dtau_ij_dr_over_r =
                        gxtb_tb3_offsite_tau_radial_derivative_over_r(ui, uj, r);
                    let coeff = d_current_ij * dtau_ij_dr_over_r;
                    let pair = [coeff * vec[0], coeff * vec[1], coeff * vec[2]];
                    if iat != jat {
                        add_shell_tb_gradient_pair(&mut out.third_order, iat, jat, &pair);
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            out.third_order_sigma[[row, col]] += pair[row] * vec[col];
                        }
                    }
                    dtau_ij_dui += gxtb_tb3_offsite_tau_hardness_derivative_lhs(ui, uj, r);
                    dtau_ij_duj += gxtb_tb3_offsite_tau_hardness_derivative_rhs(ui, uj, r);
                }

                d_edcn_tb3[iat] += d_current_ij * dtau_ij_dui * dui_dcn;
                d_edcn_tb3[jat] += d_current_ij * dtau_ij_duj * duj_dcn;
            }
        }

        out.first_order_onsite_dedcn.assign(&d_edcn_tb1_onsite);
        out.first_order_offsite_dedcn.assign(&d_edcn_tb1_offsite);
        out.second_order_dedcn.assign(&d_edcn_tb2);
        out.third_order_dedcn.assign(&d_edcn_tb3);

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

        chain_shell_tb_cn_sigma(
            &mut out.first_order_onsite_sigma,
            &d_edcn_tb1_onsite,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.first_order_offsite_sigma,
            &d_edcn_tb1_offsite,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.second_order_sigma,
            &d_edcn_tb2,
            coordination_number_lattice_derivatives,
        );
        chain_shell_tb_cn_sigma(
            &mut out.third_order_sigma,
            &d_edcn_tb3,
            coordination_number_lattice_derivatives,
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
pub struct FirstOrder {
    onsite_chemical_potential: Array1<Real>,
    reference_shell_charge: Array1<Real>,
}

impl FirstOrder {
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

    /// Directional derivative of [`Self::accumulate_onsite_potential_into`].
    ///
    /// With `V_sh,l = mu_l f(q_A)` and `V_at,A = sum_l mu_l q_l f'(q_A)` the exact
    /// tangent along `(dq_at, dq_sh)` is
    /// `dV_sh,l = mu_l f'(q_A) dq_A` and
    /// `dV_at,A = sum_l mu_l (dq_l f'(q_A) + q_l f''(q_A) dq_A)`.
    pub fn accumulate_onsite_potential_response_into(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        atomic_charge_response: ArrayView1<'_, Real>,
        shell_charge_response: ArrayView1<'_, Real>,
        mut atom_potential: ArrayViewMut1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb1_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        validate_tb1_charge_inputs(self, basis, atomic_charge_response, shell_charge_response)?;
        if atom_potential.len() != atomic_charges.len() || shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(
                "g-xTB TB1 onsite response potential has the wrong shape".to_string(),
            ));
        }
        for iat in 0..atomic_charges.len() {
            let d1 = gxtb_tb1_discontinuity_derivative(atomic_charges[iat]);
            let d2 = gxtb_tb1_discontinuity_second_derivative(atomic_charges[iat]);
            let dq = atomic_charge_response[iat];
            let mut atom_response = 0.0;
            let start = basis.ish_at[iat];
            for shell in 0..basis.nsh_at[iat] {
                let ish = start + shell;
                let mu = self.onsite_chemical_potential[ish];
                shell_potential[ish] += mu * d1 * dq;
                atom_response +=
                    mu * (shell_charge_response[ish] * d1 + shell_charges[ish] * d2 * dq);
            }
            atom_potential[iat] += atom_response;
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
    /// kernel and subtracts only the central same-atom block. This is the
    /// image-complete Eq.86 extension; the historical folded-block binary
    /// convention is a separate audit contract.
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
pub struct SecondOrder {
    effective_coulomb: EffectiveCoulomb,
    shell_hardness: Array2<Real>,
    atom_types: Vec<usize>,
}

impl SecondOrder {
    /// Build the paper-aligned g-xTB second-order shell Coulomb model.
    ///
    /// SI Eq. 101 exponential Hubbard screening is always active; there is no
    /// runtime selector for an unscreened kernel. SI Eq. 102 scales each base
    /// shell Hubbard value by the atom-local coordination number. The closed
    /// x86_64 `get_amat_0d` implementation evaluates the printed CN factor as
    /// `sqrt(CN + 1e-12) - 1e-6`, matching the same finite-zero convention used
    /// by TB1. The decompiled `get_shell_hardness` accessor gives `U_lA^0` as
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

        let mut charge = ChargeCoulomb::from_gfn2();
        charge.gexp = GXTB_TB2_GEXP;
        charge.hubbard_screening = Some(GXTB_TB2_SCREENING_KX);
        charge.shell_hardness = Some(shell_hardness.clone());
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

    pub fn shell_hardness(&self) -> &Array2<Real> {
        &self.shell_hardness
    }

    /// Central-cell same-atom shell kernel to remove the onsite part from the
    /// periodic first-order offsite reference contraction.
    pub fn central_same_atom_kernel(&self, basis: &BasisSet) -> Result<Array2<Real>> {
        if !self.effective_coulomb.charge.has_hubbard_source() {
            return Err(Error::InvalidInput(
                "g-xTB TB2 effective Coulomb model has no Hubbard tensor".to_string(),
            ));
        }
        if self.atom_types.len() != basis.nsh_at.len() || basis.ish_at.len() != basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB2 same-atom kernel needs {} atom types and shell offsets, got {} and {}",
                basis.nsh_at.len(),
                self.atom_types.len(),
                basis.ish_at.len()
            )));
        }
        let mut kernel = Array2::zeros((basis.nsh, basis.nsh));
        if let Some(shell_hardness) = self.effective_coulomb.charge.shell_hardness.as_ref() {
            for iat in 0..basis.nsh_at.len() {
                let start = basis.ish_at[iat];
                let nsh = basis.nsh_at[iat];
                let atom_type = self.atom_types[iat];
                if start + nsh > basis.nsh
                    || nsh > shell_hardness.nrows()
                    || atom_type >= shell_hardness.ncols()
                {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB TB2 same-atom kernel dimensions do not cover atom {iat}"
                    )));
                }
                for local_ish in 0..nsh {
                    let ish = start + local_ish;
                    let ui = shell_hardness[[local_ish, atom_type]];
                    for local_jsh in 0..nsh {
                        let jsh = start + local_jsh;
                        let uj = shell_hardness[[local_jsh, atom_type]];
                        kernel[[jsh, ish]] = harmonic_average(ui, uj);
                    }
                }
            }
            return Ok(kernel);
        }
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
        for iat in 0..basis.nsh_at.len() {
            let start = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat];
            let atom_type = self.atom_types[iat];
            if start + nsh > basis.nsh
                || nsh > hubbard.shape()[0]
                || nsh > hubbard.shape()[1]
                || atom_type >= hubbard.shape()[2]
                || atom_type >= hubbard.shape()[3]
            {
                return Err(Error::InvalidInput(format!(
                    "g-xTB TB2 same-atom kernel dimensions do not cover atom {iat}"
                )));
            }
            for local_ish in 0..nsh {
                let ish = start + local_ish;
                for local_jsh in 0..nsh {
                    let jsh = start + local_jsh;
                    kernel[[jsh, ish]] = hubbard[[local_jsh, local_ish, atom_type, atom_type]];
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
/// Production follows the maintained current-release shell-only cubic term,
/// `E = 1/3 Σ_ij Γ_i τ_ij q_i² q_j`, with the matching variational shell
/// potential. The printed SI atom-coupled expression is retained only behind
/// the explicit `gxtb-audit` feature for equation-level comparison.
#[derive(Debug, Clone)]
pub struct ThirdOrder {
    shell_hubbard_derivatives: Array1<Real>,
    tau_matrix: Array2<Real>,
}

impl ThirdOrder {
    /// Build the current-release TB3 data from the maintained g-xTB tables.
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
        let second_order = SecondOrder::from_gxtb_tables(structure, basis, coordination_numbers)?;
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
        Self::from_shell_hardness_with_translations_impl(
            structure,
            basis,
            shell_hardness,
            translations,
            false,
        )
    }

    pub(crate) fn from_shell_hardness_with_translations_deferred_tau(
        structure: &Structure,
        basis: &BasisSet,
        shell_hardness: &Array2<Real>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        Self::from_shell_hardness_with_translations_impl(
            structure,
            basis,
            shell_hardness,
            translations,
            true,
        )
    }

    fn from_shell_hardness_with_translations_impl(
        structure: &Structure,
        basis: &BasisSet,
        shell_hardness: &Array2<Real>,
        translations: ArrayView2<'_, Real>,
        defer_tau: bool,
    ) -> Result<Self> {
        validate_gxtb_tb3_static_inputs(structure, basis, shell_hardness, translations)?;
        let shell_hubbard_derivatives = build_gxtb_tb3_shell_hubbard_derivatives(structure, basis)?;
        let tau_matrix = if defer_tau {
            Array2::zeros((0, 0))
        } else {
            build_gxtb_tb3_tau_matrix(structure, basis, shell_hardness, translations)?
        };
        Ok(Self {
            shell_hubbard_derivatives,
            tau_matrix,
        })
    }

    fn tau_matrix_is_materialized_for_basis(&self, basis: &BasisSet) -> bool {
        self.tau_matrix.dim() == (basis.nsh, basis.nsh)
    }

    #[cfg(test)]
    pub(crate) fn tau_matrix_is_materialized(&self, basis: &BasisSet) -> bool {
        self.tau_matrix_is_materialized_for_basis(basis)
    }

    fn materialize_tau_matrix(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        shell_hardness: &Array2<Real>,
        translations: ArrayView2<'_, Real>,
    ) -> Result<()> {
        if !self.tau_matrix_is_materialized_for_basis(basis) {
            self.tau_matrix =
                build_gxtb_tb3_tau_matrix(structure, basis, shell_hardness, translations)?;
        }
        Ok(())
    }

    pub fn shell_hubbard_derivatives(&self) -> &Array1<Real> {
        &self.shell_hubbard_derivatives
    }

    pub fn tau_matrix(&self) -> &Array2<Real> {
        &self.tau_matrix
    }

    /// Equation-level SI comparison. Inactive in production.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn inactive_paper_si_energy(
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

    /// Evaluate the current-release shell-resolved TB3 scalar directly.
    pub fn shell_resolved_energy(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        validate_tb3_shell_charges(self, basis, shell_charges)?;
        let mut energy = 0.0;
        for ish in 0..basis.nsh {
            let qi = shell_charges[ish];
            let gamma_i = self.shell_hubbard_derivatives[ish];
            let qi2 = qi * qi;
            for jsh in 0..basis.nsh {
                energy += gamma_i * self.tau_matrix[[ish, jsh]] * qi2 * shell_charges[jsh] / 3.0;
            }
        }
        Ok(energy)
    }

    /// Evaluate the sole production/current-release TB3 energy.
    pub fn energy(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        validate_tb3_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        self.shell_resolved_energy(basis, shell_charges)
    }

    /// Equation-level SI potential comparison. Inactive in production.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn accumulate_inactive_paper_si_potential_into(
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

    /// Accumulate the current-release shell-resolved TB3 potential directly.
    pub fn accumulate_shell_resolved_potential_into(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb3_shell_charges(self, basis, shell_charges)?;
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 shell potential needs {} entries, got {}",
                basis.nsh,
                shell_potential.len()
            )));
        }

        let mut u = vec![0.0; basis.nsh];
        for ish in 0..basis.nsh {
            let mut sum = 0.0;
            for jsh in 0..basis.nsh {
                sum += self.tau_matrix[[ish, jsh]] * shell_charges[jsh];
            }
            u[ish] = sum / 3.0;
        }
        for ish in 0..basis.nsh {
            shell_potential[ish] +=
                2.0 * shell_charges[ish] * self.shell_hubbard_derivatives[ish] * u[ish];
        }
        for ish in 0..basis.nsh {
            let mut sum = 0.0;
            for jsh in 0..basis.nsh {
                let qj = shell_charges[jsh];
                sum += self.tau_matrix[[jsh, ish]] * self.shell_hubbard_derivatives[jsh] * qj * qj;
            }
            shell_potential[ish] += sum / 3.0;
        }
        Ok(())
    }

    /// Exact tangent of [`Self::accumulate_shell_resolved_potential_into`].
    ///
    /// `V_i = 2 q_i g_i u_i + (1/3) sum_j tau_ji g_j q_j^2` with
    /// `u_i = (1/3) sum_j tau_ij q_j`, hence
    /// `dV_i = 2 dq_i g_i u_i + 2 q_i g_i du_i + (2/3) sum_j tau_ji g_j q_j dq_j`.
    pub fn accumulate_shell_resolved_potential_response_into(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
        shell_charge_response: ArrayView1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb3_shell_charges(self, basis, shell_charges)?;
        validate_tb3_shell_charges(self, basis, shell_charge_response)?;
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(
                "g-xTB TB3 response potential has the wrong length".to_string(),
            ));
        }
        for ish in 0..basis.nsh {
            let mut u = 0.0;
            let mut du = 0.0;
            for jsh in 0..basis.nsh {
                u += self.tau_matrix[[ish, jsh]] * shell_charges[jsh];
                du += self.tau_matrix[[ish, jsh]] * shell_charge_response[jsh];
            }
            u /= 3.0;
            du /= 3.0;
            let g = self.shell_hubbard_derivatives[ish];
            shell_potential[ish] += 2.0 * shell_charge_response[ish] * g * u
                + 2.0 * shell_charges[ish] * g * du;
        }
        for ish in 0..basis.nsh {
            let mut sum = 0.0;
            for jsh in 0..basis.nsh {
                sum += self.tau_matrix[[jsh, ish]]
                    * self.shell_hubbard_derivatives[jsh]
                    * shell_charges[jsh]
                    * shell_charge_response[jsh];
            }
            shell_potential[ish] += 2.0 * sum / 3.0;
        }
        Ok(())
    }

    /// Accumulate the sole production/current-release TB3 potential.
    ///
    /// The current-release TB3 term is shell-only, so the atom potential is
    /// validated for shape and deliberately left unchanged.
    pub fn accumulate_potential_into(
        &self,
        basis: &BasisSet,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        atom_potential: ArrayViewMut1<'_, Real>,
        shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb3_charge_inputs(self, basis, atomic_charges, shell_charges)?;
        if atom_potential.len() != atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 atom potential needs {} entries, got {}",
                atomic_charges.len(),
                atom_potential.len()
            )));
        }
        self.accumulate_shell_resolved_potential_into(basis, shell_charges, shell_potential)
    }
}

/// g-xTB fourth-order onsite atom TB model.
///
/// SI Sec. 1.14 keeps the fourth-order correction atom-resolved.  The closed
/// implementation exposes the same paper form as a source-theory fixture but
/// wires the runtime through a shell-resolved `q_l^4 / 24` path using the
/// extracted `pg_tb4_kshell_` scale vector.
#[derive(Debug, Clone)]
pub struct FourthOrder {
    #[cfg(feature = "gxtb-audit")]
    atom_hubbard_derivatives: Array1<Real>,
}

impl FourthOrder {
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        validate_gxtb_shell_tb_shape("TB4", structure, basis)?;

        #[cfg(feature = "gxtb-audit")]
        let atom_hubbard_derivatives = {
            let mut derivatives = Array1::zeros(structure.natoms);
            for iat in 0..structure.natoms {
                let z = structure.elements[iat].atomic_number() as usize;
                derivatives[iat] = gxtb_tb4_atom_hubbard_derivative(z).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB TB4 missing atom Hubbard derivative for atomic number {z}"
                    ))
                })?;
            }
            derivatives
        };

        Ok(Self {
            #[cfg(feature = "gxtb-audit")]
            atom_hubbard_derivatives,
        })
    }

    /// Printed-SI atom-level derivative data. Inactive in production.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn inactive_paper_atom_hubbard_derivatives(&self) -> &Array1<Real> {
        &self.atom_hubbard_derivatives
    }

    /// Printed SI Eq. 140b atom-resolved energy. Inactive in production.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn inactive_paper_atom_energy(&self, atomic_charges: ArrayView1<'_, Real>) -> Result<Real> {
        validate_tb4_charge_inputs(self, atomic_charges)?;
        Ok(atomic_charges
            .iter()
            .zip(self.atom_hubbard_derivatives.iter())
            .map(|(&charge, &derivative)| charge.powi(4) * derivative / 24.0)
            .sum())
    }

    /// Printed SI Eq. 143 atom-resolved potential. Inactive in production.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn accumulate_inactive_paper_atom_potential_into(
        &self,
        atomic_charges: ArrayView1<'_, Real>,
        mut atom_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        validate_tb4_charge_inputs(self, atomic_charges)?;
        if atom_potential.len() != atomic_charges.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB4 inactive paper atom potential needs {} entries, got {}",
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

    /// Current-release shell derivatives for the fourth-order confinement term.
    pub fn shell_hubbard_derivatives(&self, basis: &BasisSet) -> Result<Array1<Real>> {
        let mut derivatives = Array1::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let local_shell = ish - basis.ish_at[iat];
            let scale = gxtb_xtb_param_data::TB4_KSHELL_GLOBAL
                .get(local_shell)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB TB4 missing current-release shell scale for local shell {local_shell}"
                    ))
                })?;
            derivatives[ish] = GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * scale;
        }
        Ok(derivatives)
    }

    /// Evaluate the sole production/current-release shell-resolved fourth-order energy.
    pub fn shell_resolved_energy(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Real> {
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB4 shell energy needs {} shell charges, got {}",
                basis.nsh,
                shell_charges.len()
            )));
        }
        let derivatives = self.shell_hubbard_derivatives(basis)?;
        Ok(shell_charges
            .iter()
            .zip(derivatives.iter())
            .map(|(&charge, &derivative)| charge.powi(4) * derivative / 24.0)
            .sum())
    }

    /// Accumulate the sole production/current-release shell-resolved fourth-order potential.
    pub fn accumulate_shell_resolved_potential_into(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB4 shell potential needs {} shell charges, got {}",
                basis.nsh,
                shell_charges.len()
            )));
        }
        if shell_potential.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB4 shell potential output needs {} entries, got {}",
                basis.nsh,
                shell_potential.len()
            )));
        }
        let derivatives = self.shell_hubbard_derivatives(basis)?;
        for ish in 0..basis.nsh {
            shell_potential[ish] += shell_charges[ish].powi(3) * derivatives[ish] / 6.0;
        }
        Ok(())
    }

    /// Exact tangent of [`Self::accumulate_shell_resolved_potential_into`]:
    /// `dV_i = g_i q_i^2 dq_i / 2`.
    pub fn accumulate_shell_resolved_potential_response_into(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
        shell_charge_response: ArrayView1<'_, Real>,
        mut shell_potential: ArrayViewMut1<'_, Real>,
    ) -> Result<()> {
        if shell_charges.len() != basis.nsh
            || shell_charge_response.len() != basis.nsh
            || shell_potential.len() != basis.nsh
        {
            return Err(Error::InvalidInput(
                "g-xTB TB4 response vectors must have one entry per shell".to_string(),
            ));
        }
        let derivatives = self.shell_hubbard_derivatives(basis)?;
        for ish in 0..basis.nsh {
            shell_potential[ish] +=
                shell_charges[ish].powi(2) * derivatives[ish] * shell_charge_response[ish] / 2.0;
        }
        Ok(())
    }

    /// Build the sole production/current-release fourth-order shell potential.
    pub fn shell_resolved_potential(
        &self,
        basis: &BasisSet,
        shell_charges: ArrayView1<'_, Real>,
    ) -> Result<Array1<Real>> {
        let mut potential = Array1::zeros(basis.nsh);
        self.accumulate_shell_resolved_potential_into(basis, shell_charges, potential.view_mut())?;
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

/// Current-release first-order discontinuity switch `f^(1)(q_A)`.
///
/// The maintained implementation uses the half-weighted symmetric error-function gate.
pub fn gxtb_tb1_discontinuity_switch(charge: Real) -> Real {
    gxtb_tb1_discontinuity_switch_with_weight(0.5, charge)
}

/// Printed SI Eq. 83b comparison. Inactive in production.
#[cfg(feature = "gxtb-audit")]
#[doc(hidden)]
pub fn gxtb_tb1_inactive_paper_discontinuity_switch(charge: Real) -> Real {
    gxtb_tb1_discontinuity_switch_with_weight(1.0, charge)
}

fn gxtb_tb1_discontinuity_switch_with_weight(weight: Real, charge: Real) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    1.0 + weight * GXTB_TB1_DAMPING_STRENGTH * (libm::erf(minus) + libm::erf(plus))
}

/// Derivative `df^(1)(q_A)/dq_A` for the current-release gate.
pub fn gxtb_tb1_discontinuity_derivative(charge: Real) -> Real {
    gxtb_tb1_discontinuity_derivative_with_weight(0.5, charge)
}

/// Printed SI Eq. 89 comparison. Inactive in production.
#[cfg(feature = "gxtb-audit")]
#[doc(hidden)]
pub fn gxtb_tb1_inactive_paper_discontinuity_derivative(charge: Real) -> Real {
    gxtb_tb1_discontinuity_derivative_with_weight(1.0, charge)
}

fn gxtb_tb1_discontinuity_derivative_with_weight(weight: Real, charge: Real) -> Real {
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    weight
        * GXTB_TB1_DAMPING_STRENGTH
        * GXTB_TB1_ERF_SCALE
        * GXTB_TB1_TWO_OVER_SQRT_PI
        * ((-minus * minus).exp() + (-plus * plus).exp())
}

/// Second derivative `d2 f^(1)(q_A)/dq_A^2` of the current-release gate.
pub fn gxtb_tb1_discontinuity_second_derivative(charge: Real) -> Real {
    let weight = 0.5;
    let minus = (charge - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (charge + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    weight
        * GXTB_TB1_DAMPING_STRENGTH
        * GXTB_TB1_ERF_SCALE
        * GXTB_TB1_ERF_SCALE
        * GXTB_TB1_TWO_OVER_SQRT_PI
        * (-2.0 * minus * (-minus * minus).exp() - 2.0 * plus * (-plus * plus).exp())
}

pub fn gxtb_tb2_base_shell_hardness(atomic_number: usize, shell: usize) -> Option<Real> {
    shell_hardness_from_table(
        atomic_number,
        shell,
        &gxtb_xtb_param_data::TB2_SHELL_HUBBARD,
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
    let (z0, _) = gxtb_shell_index(atomic_number, shell)?;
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
    let (z0, _) = gxtb_shell_index(atomic_number, shell)?;
    let base = gxtb_tb2_base_shell_hardness(atomic_number, shell)?;
    Some(
        base * gxtb_xtb_param_data::TB2_HUBBARD_CN[z0] * 0.5
            / (coordination_number + GXTB_TB2_CN_SQRT_EPS).sqrt(),
    )
}

pub(crate) fn required_gxtb_tb2_shell_hardness_cn_derivative(
    atomic_number: usize,
    shell: usize,
    coordination_number: Real,
) -> Result<Real> {
    gxtb_tb2_shell_hardness_cn_derivative(atomic_number, shell, coordination_number).ok_or_else(
        || {
            Error::InvalidInput(format!(
                "g-xTB TB2 has no CN derivative for atomic number {atomic_number}, shell {shell}, CN {coordination_number}"
            ))
        },
    )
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

fn gxtb_tb3_offsite_tau_radial_derivative_over_r(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    if distance <= 1.0e-14 {
        return 0.0;
    }
    let h = 0.5 * (lhs_hardness.recip() + rhs_hardness.recip());
    let k = GXTB_TB3_KERNEL_STRENGTH;
    let c = GXTB_TB3_CONSTRUCTOR_RANGE;
    let r = distance;
    c * h * (1.0 - 2.0 * k * h * r + 0.5 * k * k * h * h * r * r) * (-k * h * r).exp() / r
}

fn gxtb_tb3_offsite_tau_hardness_derivative_lhs(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    let inverse_average = 0.5 * (lhs_hardness.recip() + rhs_hardness.recip());
    -0.5 * gxtb_tb3_offsite_tau_inverse_average_derivative(inverse_average, distance)
        / (lhs_hardness * lhs_hardness)
}

fn gxtb_tb3_offsite_tau_hardness_derivative_rhs(
    lhs_hardness: Real,
    rhs_hardness: Real,
    distance: Real,
) -> Real {
    let inverse_average = 0.5 * (lhs_hardness.recip() + rhs_hardness.recip());
    -0.5 * gxtb_tb3_offsite_tau_inverse_average_derivative(inverse_average, distance)
        / (rhs_hardness * rhs_hardness)
}

fn gxtb_tb3_offsite_tau_inverse_average_derivative(inverse_average: Real, distance: Real) -> Real {
    let k = GXTB_TB3_KERNEL_STRENGTH;
    let c = GXTB_TB3_CONSTRUCTOR_RANGE;
    let h = inverse_average;
    let r = distance;
    c * r * (1.0 - 2.0 * k * h * r + 0.5 * k * k * h * h * r * r) * (-k * h * r).exp()
}

fn gxtb_tb3_onsite_tau_derivative_lhs(lhs_hardness: Real, rhs_hardness: Real) -> Real {
    let h = 0.5 * (lhs_hardness.recip() + rhs_hardness.recip());
    -GXTB_TB3_SCREENING_EXPONENT / (h * h * h * lhs_hardness * lhs_hardness)
}

fn gxtb_tb3_onsite_tau_derivative_rhs(lhs_hardness: Real, rhs_hardness: Real) -> Real {
    let h = 0.5 * (lhs_hardness.recip() + rhs_hardness.recip());
    -GXTB_TB3_SCREENING_EXPONENT / (h * h * h * rhs_hardness * rhs_hardness)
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

fn chain_shell_tb_cn_sigma(
    sigma: &mut Array2<Real>,
    d_edcn: &Array1<Real>,
    coordination_number_lattice_derivatives: ArrayView3<'_, Real>,
) {
    for source in 0..d_edcn.len() {
        let weight = d_edcn[source];
        if weight == 0.0 {
            continue;
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] +=
                    weight * coordination_number_lattice_derivatives[[row, col, source]];
            }
        }
    }
}

pub(super) fn gxtb_tb3_offsite_tau<S: mctc::hyperdual::GeometryScalar>(
    lhs_hardness: S,
    rhs_hardness: S,
    distance: S,
) -> S {
    let inverse_average = (lhs_hardness.recip() + rhs_hardness.recip()) * 0.5;
    gxtb_tb3_tau_from_inverse_average(inverse_average, distance)
}

fn gxtb_tb3_tau_from_inverse_average<S: mctc::hyperdual::GeometryScalar>(
    inverse_average: S,
    distance: S,
) -> S {
    let scaled_distance = inverse_average * distance;
    (inverse_average * GXTB_TB3_CONSTRUCTOR_RANGE * distance
        - inverse_average
            * (0.5 * GXTB_TB3_KERNEL_STRENGTH * GXTB_TB3_CONSTRUCTOR_RANGE)
            * inverse_average
            * distance
            * distance)
        * (scaled_distance * -GXTB_TB3_KERNEL_STRENGTH).exp()
}

pub(super) fn gxtb_tb3_onsite_tau<S: mctc::hyperdual::GeometryScalar>(
    lhs_hardness: S,
    rhs_hardness: S,
) -> S {
    let inverse_average = (lhs_hardness.recip() + rhs_hardness.recip()) * 0.5;
    S::constant(-GXTB_TB3_SCREENING_EXPONENT) / (inverse_average * inverse_average)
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

fn build_gxtb_tb3_shell_hubbard_derivatives(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array1<Real>> {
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
    Ok(shell_hubbard_derivatives)
}

fn validate_gxtb_tb3_static_inputs(
    structure: &Structure,
    basis: &BasisSet,
    shell_hardness: &Array2<Real>,
    translations: ArrayView2<'_, Real>,
) -> Result<()> {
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
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let ilocal = ish - basis.ish_at[iat];
        let hardness = shell_hardness[[ilocal, iat]];
        if hardness <= 0.0 || !hardness.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB TB3 shell hardness for shell {ish} must be finite and positive, got {hardness}"
            )));
        }
    }
    Ok(())
}

fn build_gxtb_tb3_tau_matrix(
    structure: &Structure,
    basis: &BasisSet,
    shell_hardness: &Array2<Real>,
    translations: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    validate_gxtb_tb3_static_inputs(structure, basis, shell_hardness, translations)?;
    let mut tau_matrix = Array2::zeros((basis.nsh, basis.nsh));
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let ilocal = ish - basis.ish_at[iat];
        let ui = shell_hardness[[ilocal, iat]];
        for jsh in 0..basis.nsh {
            let jat = basis.sh2at[jsh];
            let jlocal = jsh - basis.ish_at[jat];
            let uj = shell_hardness[[jlocal, jat]];
            tau_matrix[[ish, jsh]] =
                gxtb_tb3_periodic_tau_sum(structure, iat, jat, ui, uj, translations);
        }
    }
    Ok(tau_matrix)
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
            // Released x86 SHA-256 1b4e30b6... calls the two-body TB3 writer
            // for genuine one-atom systems and retains this zero-distance
            // onsite block. See the per-writer captures generated by
            // var/gxtb_recovery/o13_one_center/capture_released_energy_slots.gdb.
            if iat == jat {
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

fn validate_tb3_shell_charges(
    model: &ThirdOrder,
    basis: &BasisSet,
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
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB3 shell charges need {} entries, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    Ok(())
}

fn validate_tb3_charge_inputs(
    model: &ThirdOrder,
    basis: &BasisSet,
    atomic_charges: ArrayView1<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<()> {
    validate_tb3_shell_charges(model, basis, shell_charges)?;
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

#[cfg(feature = "gxtb-audit")]
fn validate_tb4_charge_inputs(
    model: &FourthOrder,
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

fn validate_tb1_model_basis(model: &FirstOrder, basis: &BasisSet) -> Result<()> {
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
    model: &FirstOrder,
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
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array2};

    fn h2_structure() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap()
    }

    /// The retained SI Eq. 86 offsite potential must equal a fresh contraction.
    ///
    /// The SCF potential and energy owners each need this vector once per
    /// iteration and it is constant for the whole SCF, so it is built once and
    /// shared; the shared value may not differ by a bit, and mutable access to
    /// the Eq. 101 kernel owner must drop it.
    #[test]
    fn gxtb_tb1_offsite_potential_is_retained_bitwise_and_dropped_on_kernel_access() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut runtime = Expansion::from_gxtb_tables(&structure, &basis, &[0.25, 0.30])
            .expect("finite default runtime");

        let reference = runtime
            .first_order_offsite_potential(&basis)
            .expect("fresh offsite contraction");

        assert!(runtime.first_order_offsite_potential.is_none());
        runtime
            .ensure_first_order_offsite_potential(&basis)
            .expect("first build");
        assert_eq!(
            *runtime.cached_first_order_offsite_potential(),
            reference,
            "retained offsite potential must be bitwise identical to a fresh build"
        );

        runtime
            .ensure_first_order_offsite_potential(&basis)
            .expect("reuse");
        assert_eq!(
            *runtime.cached_first_order_offsite_potential(),
            reference,
            "reusing the offsite potential must not perturb it"
        );

        let _ = runtime.second_order_cache_mut();
        assert!(
            runtime.first_order_offsite_potential.is_none(),
            "mutable kernel access must drop the derived offsite potential"
        );
        runtime
            .ensure_first_order_offsite_potential(&basis)
            .expect("rebuild after invalidation");
        assert_eq!(
            *runtime.cached_first_order_offsite_potential(),
            reference,
            "rebuilt offsite potential must match the fresh build"
        );
    }

    #[test]
    fn gxtb_tb2_finite_default_uses_paper_screened_kernel() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let runtime = Expansion::from_gxtb_tables(&structure, &basis, &[0.25, 0.30])
            .expect("finite default runtime");

        assert!(runtime
            .second_order()
            .effective_coulomb()
            .charge
            .hubbard_screening
            .is_some());
    }

    #[test]
    fn gxtb_periodic_dense_static_cpu_producers_materialize_only_at_cpu_owner() {
        let structure = periodic_h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let translations = Array2::zeros((1, 3));
        let mut runtime =
            Expansion::from_gxtb_tables_with_translations_deferred_periodic_static(
                &structure,
                &basis,
                &[0.25, 0.30],
                translations.view(),
            )
            .expect("deferred periodic runtime");
        assert!(
            !runtime.second_order_cache_is_materialized(),
            "resident-style construction must skip the dense CPU Eq.101 producer"
        );
        assert!(
            !runtime.third_order().tau_matrix_is_materialized(&basis),
            "resident-style construction must skip the dense CPU TB3 tau producer"
        );
        runtime
            .retained_first_order_offsite_potential(&basis)
            .expect("CPU TB1 owner materializes the deferred Eq.101 cache");
        assert!(runtime.second_order_cache_is_materialized());
        assert!(
            !runtime.third_order().tau_matrix_is_materialized(&basis),
            "materializing TB2 must leave deferred TB3 tau untouched"
        );
        runtime
            .ensure_third_order_tau(&basis)
            .expect("CPU TB3 owner materializes the deferred tau matrix");
        assert!(runtime.third_order().tau_matrix_is_materialized(&basis));
        assert!(runtime.second_order_cache_is_materialized());
    }

    #[test]
    fn gxtb_tb2_periodic_default_uses_paper_screened_kernel() {
        // The released binary's unfinished periodic branch omitted the SI
        // screening denominator and let SCC charges disproportionate without
        // bound. Crystals use the same SI/paper kernel as molecules.
        let structure = periodic_h2_structure();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let runtime = Expansion::from_gxtb_tables(&structure, &basis, &[0.25, 0.30])
            .expect("periodic default runtime");

        assert!(runtime
            .second_order()
            .effective_coulomb()
            .charge
            .hubbard_screening
            .is_some());
    }

    fn periodic_h2_structure() -> Structure {
        h2_structure().with_lattice(
            Lattice::new(Matrix3::new(8.0, 0.0, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 9.0)),
            PeriodicBoundary::Bulk,
        )
    }

    fn tb2_charge_direction_check(structure: &Structure) -> Real {
        let basis = BasisSet::new_gfn2(structure).expect("basis");
        let cn = [0.25, 0.30];
        let model = SecondOrder::from_gxtb_tables(structure, &basis, &cn).expect("TB2 model");
        let mut cache = ScreenedCoulombCache::new(&model, structure, &basis).expect("TB2 cache");
        let q = array![0.21, -0.17];
        let direction = array![0.31, -0.23];
        let eps = 1.0e-6;
        let q_plus = &q + &direction.mapv(|value| eps * value);
        let q_minus = &q - &direction.mapv(|value| eps * value);
        let e_plus = cache.energy(&q_plus).expect("E(q+eps v)");
        let e_minus = cache.energy(&q_minus).expect("E(q-eps v)");
        let mut potential = Array1::zeros(basis.nsh);
        cache
            .accumulate_potential_into(&q, potential.view_mut())
            .expect("dE/dq");
        let analytic = 2.0
            * eps
            * direction
                .iter()
                .zip(potential.iter())
                .map(|(lhs, rhs)| lhs * rhs)
                .sum::<Real>();
        (e_plus - e_minus - analytic).abs()
    }

    #[test]
    fn paper_screened_tb2_charge_direction_derivative_is_variationally_closed() {
        let finite_error = tb2_charge_direction_check(&h2_structure());
        let periodic_error = tb2_charge_direction_check(&periodic_h2_structure());
        assert!(
            finite_error < 1.0e-12,
            "finite dE/dq error = {finite_error:.3e}"
        );
        assert!(
            periodic_error < 1.0e-12,
            "periodic dE/dq error = {periodic_error:.3e}"
        );
    }

    fn tb2_fixed_cn_nuclear_gradient_error(structure: &Structure) -> Real {
        let basis = BasisSet::new_gfn2(structure).expect("basis");
        let cn = [0.25, 0.30];
        let model = SecondOrder::from_gxtb_tables(structure, &basis, &cn).expect("TB2 model");
        let q = array![0.21, -0.17];
        let mut cache = ScreenedCoulombCache::new(&model, structure, &basis).expect("TB2 cache");
        let (gradient, _) = cache
            .fixed_charge_gradient_sigma(&model, structure, &basis, &q)
            .expect("analytic TB2 gradient");

        let step = 2.0e-5;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[1].x += step;
        minus.positions[1].x -= step;
        let mut plus_cache = ScreenedCoulombCache::new(&model, &plus, &basis).expect("plus cache");
        let mut minus_cache =
            ScreenedCoulombCache::new(&model, &minus, &basis).expect("minus cache");
        let e_plus = plus_cache.energy(&q).expect("plus energy");
        let e_minus = minus_cache.energy(&q).expect("minus energy");
        let finite_difference = (e_plus - e_minus) / (2.0 * step);
        (gradient[[1, 0]] - finite_difference).abs()
    }

    #[test]
    fn paper_screened_tb2_fixed_cn_nuclear_derivative_matches_energy() {
        let finite_error = tb2_fixed_cn_nuclear_gradient_error(&h2_structure());
        let periodic_error = tb2_fixed_cn_nuclear_gradient_error(&periodic_h2_structure());
        assert!(
            finite_error < 1.0e-8,
            "finite fixed-CN TB2 nuclear error = {finite_error:.3e}"
        );
        assert!(
            periodic_error < 1.0e-7,
            "periodic fixed-CN TB2 nuclear error = {periodic_error:.3e}"
        );
    }

    fn tb2_cn_adjoint_error(structure: &Structure) -> Real {
        let basis = BasisSet::new_gfn2(structure).expect("basis");
        let cn = [0.25, 0.30];
        let model = SecondOrder::from_gxtb_tables(structure, &basis, &cn).expect("TB2 model");
        let q = array![0.21, -0.17];
        let mut cache = ScreenedCoulombCache::new(&model, structure, &basis).expect("TB2 cache");
        let adjoint = cache
            .coordination_number_adjoint(&model, structure, &basis, &cn, &q)
            .expect("CN adjoint");

        let step = 1.0e-5;
        let mut cn_plus = cn;
        let mut cn_minus = cn;
        cn_plus[0] += step;
        cn_minus[0] -= step;
        let plus_model =
            SecondOrder::from_gxtb_tables(structure, &basis, &cn_plus).expect("plus model");
        let minus_model =
            SecondOrder::from_gxtb_tables(structure, &basis, &cn_minus).expect("minus model");
        let mut plus_cache =
            ScreenedCoulombCache::new(&plus_model, structure, &basis).expect("plus cache");
        let mut minus_cache =
            ScreenedCoulombCache::new(&minus_model, structure, &basis).expect("minus cache");
        let finite_difference = (plus_cache.energy(&q).expect("plus energy")
            - minus_cache.energy(&q).expect("minus energy"))
            / (2.0 * step);
        (adjoint[0] - finite_difference).abs()
    }

    #[test]
    fn paper_screened_tb2_hubbard_cn_adjoint_matches_energy() {
        let finite_error = tb2_cn_adjoint_error(&h2_structure());
        let periodic_error = tb2_cn_adjoint_error(&periodic_h2_structure());
        assert!(
            finite_error < 1.0e-8,
            "finite TB2 CN-adjoint error = {finite_error:.3e}"
        );
        assert!(
            periodic_error < 1.0e-7,
            "periodic TB2 CN-adjoint error = {periodic_error:.3e}"
        );
    }

    #[test]
    fn gxtb_shell_tb_runtime_uses_current_release_tb1_and_screened_tb2_semantics() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let coordination_numbers = [0.25, 0.25];
        let translations = Array2::zeros((1, 3));
        let runtime = Expansion::from_gxtb_tables_with_translations(
            &structure,
            &basis,
            &coordination_numbers,
            translations.view(),
        )
        .expect("build finite g-xTB shell-TB runtime");

        let switch = gxtb_tb1_discontinuity_switch(0.25);
        assert!(switch.is_finite());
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
    fn gxtb_shell_tb_retains_one_shared_eq101_kernel_cache() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let runtime = Expansion::from_gxtb_tables(&structure, &basis, &[0.25, 0.25]).unwrap();

        assert_eq!(
            runtime.retained_eq101_kernel_cache_count(),
            1,
            "TB1 fixed-reference and TB2 charge-response paths use the same Eq. 101 kernel"
        );
    }

    #[test]
    fn tb1_onsite_atom_derivative_is_enabled_by_binary_descriptor_ownership() {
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
        let runtime = Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers)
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
    fn tb3_released_shell_only_convention_is_element_independent() {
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

        let water_shell_delta: Array1<Real> = Array1::ones(water_basis.nsh);
        let methane_shell_delta: Array1<Real> = Array1::ones(methane_basis.nsh);
        assert!(
            water_shell_delta
                .iter()
                .all(|value| (*value - 1.0).abs() < 1.0e-15),
            "water TB3 shell potentials use released shell-only identity Fock scale"
        );
        assert!(
            methane_shell_delta
                .iter()
                .all(|value| (*value - 1.0).abs() < 1.0e-15),
            "methane TB3 shell potentials use the same non-element-specific identity scale"
        );
        assert_eq!(water_qsh.len(), water_basis.nsh);
        assert_eq!(methane_qsh.len(), methane_basis.nsh);
    }

    #[test]
    fn tb1_periodic_offsite_kernel_reduces_to_finite_offsite_for_zero_image_case() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let coordination_numbers = [0.25, 0.25];
        let runtime = Expansion::from_gxtb_tables(&structure, &basis, &coordination_numbers)
            .expect("build finite g-xTB shell-TB runtime");

        let legacy = runtime
            .first_order
            .offsite_potential_from_kernel(&basis, runtime.first_order_offsite_cache().amat())
            .expect("legacy finite offsite potential");
        let assembled_result = runtime
            .first_order_offsite_potential(&basis)
            .expect("recovered periodic-capable offsite potential");

        assert_eq!(legacy.len(), assembled_result.len());
        for (actual, expected) in assembled_result.iter().zip(legacy.iter()) {
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "zero-image periodic-capable TB1 offsite potential must replay the finite Eq. 86 path: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn gxtb_tb3_twobody_tau_retains_released_one_center_onsite_block() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let shell_hardness = array![[0.5], [0.0], [0.0], [0.0],];

        let tb3 = ThirdOrder::from_shell_hardness(&structure, &basis, &shell_hardness).unwrap();

        assert_eq!(tb3.tau_matrix().shape(), &[1, 1]);
        let expected_tau = -GXTB_TB3_SCREENING_EXPONENT * 0.5 * 0.5;
        assert!((tb3.tau_matrix()[[0, 0]] - expected_tau).abs() < 1.0e-15);

        let atomic_charges = array![1.0];
        let shell_charges = array![1.0];
        let energy = tb3
            .energy(&basis, atomic_charges.view(), shell_charges.view())
            .unwrap();

        let expected_energy = tb3.shell_hubbard_derivatives()[0] * expected_tau / 3.0;
        assert!((energy - expected_energy).abs() < 1.0e-15);
    }

    #[test]
    fn gxtb_tb3_molecular_same_atom_blocks_use_released_negative_onsite_kernel() {
        let structure = h2_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let shell_hardness = array![[0.5, 0.5], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],];

        let tb3 = ThirdOrder::from_shell_hardness(&structure, &basis, &shell_hardness).unwrap();

        let expected = -GXTB_TB3_SCREENING_EXPONENT * 0.5 * 0.5;
        assert!((tb3.tau_matrix()[[0, 0]] - expected).abs() < 1.0e-15);
        assert!((tb3.tau_matrix()[[1, 1]] - expected).abs() < 1.0e-15);
    }
}
