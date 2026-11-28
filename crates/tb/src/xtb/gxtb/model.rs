// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB model wiring.
//!
//! The public API uses `gxtb`; binary symbol names with `new_gxtb_*` stay only in
//! analysis documents and decompiler artifacts.

#[cfg(feature = "gxtb-audit")]
use super::audit::fixed_density::{ComponentFockAssembly, ComponentSources, FockReplay};
#[cfg(feature = "gxtb-audit")]
use super::audit::replay::{
    OneElectronResponse, OneElectronResponseSource, QvszpH0GeneratorOutput,
};
use super::charge::{gxtb_atom_shell_overlap_potential_to_fock, Energy as ChargeEnergy, Expansion};
use super::exchange::mulliken::{Fock as MullikenFock, Kernel as MullikenKernel};
use super::exchange::onsite::Fock as OnsiteFock;
use super::exchange::{gxtb_apply_exchange_sources_to_spin_fock, Fock as ExchangeFock};
use super::multipole::Electrostatics;
use super::spin::Polarization;
use crate::basis::BasisSet;
#[cfg(feature = "gxtb-audit")]
use crate::container::ContainerCache;
#[cfg(feature = "gxtb-audit")]
use crate::disp::d4::D4Dispersion;
use crate::electronic::integrals::{
    HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
};
use crate::error::{Error, Result};
use crate::multicharge::eeqbc2025::{
    Eeqbc2025Cache, Eeqbc2025ChargeDerivatives, Eeqbc2025ContractedChargeDerivatives,
    Eeqbc2025Input, Eeqbc2025Model, Eeqbc2025Parameters,
    Eeqbc2025PeriodicSolveInput, Eeqbc2025SolveInput,
};
use crate::multicharge::{EeqbcFragmentModel, EeqbcFragmentSpec};
use crate::repulsion::gxtb::{
    repulsion_charge_potential, repulsion_charge_potential_response, repulsion_energy, repulsion_energy_atomwise,
    repulsion_gradient_sigma_response_with_convention, repulsion_gradient_sigma_with_convention,
    update_repulsion_cache_with_convention,
    GxtbRepulsionCache, GxtbRepulsionChargeLaw, GxtbRepulsionDamping,
    GxtbRepulsionDerivativeConvention, GxtbRepulsionImageConvention,
    GxtbRepulsionInverseKernel, GxtbRepulsionPairParameters, GxtbRepulsionParameters,
};
#[cfg(feature = "gxtb-audit")]
use crate::scf::coulomb_boundary::uses_generic_shell_coulomb_for_structure;
use crate::scf::fock::{
    build_restricted_fock_upper_from_scratch_integrals_cached, prepare_shell_potential_for_fock,
};
use crate::scf::geometry::{
    build_integral_bundle_and_local_centered_vector_matrix_for_structure,
    build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers,
    build_integral_bundle_for_structure, build_integral_bundle_for_structure_with_workers,
};
#[cfg(feature = "gxtb-audit")]
use crate::scf::guess::initial_guess_gxtb_eeqbc_seed;
use crate::scf::guess::{reference_electron_count, reference_electron_occupation};
use crate::scf::spin::validate_spin_occupation_model;
#[cfg(feature = "runtime-diagnostics")]
use crate::time::Instant;
use crate::xtb::acp::{AcpModel, AcpParameters, AcpProjectorSource, GxtbPbcAcpContraction};
#[cfg(feature = "gxtb-audit")]
use crate::xtb::gfn2::charge::shell;
use crate::xtb::h0::{
    apply_gxtb_h0_local_centered_anisotropy_field, gxtb_h0_anisotropy_field, CoreHamiltonian,
};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charges, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers_with_translations,
    qvszp_effective_charges, QvszpBasisTable, QvszpEffectiveChargeParameters,
};
use crate::{electronic::ElectronicState, scf::potential::ScfPotentialScratch};
use mctc::data::{covalent_radius_full, electronegativity};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::lattice_translations_for_cutoff;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use std::sync::Arc;

const DEFAULT_REPULSION_CUTOFF: Real = 25.0;
const REPULSION_PRIMARY_EXPONENT: Real = 1.5;
// Live g-xTB repulsion object slots from the ARM64 binary:
// 0x238 secondary weight, 0x240 secondary alpha scale, 0x248 secondary exponent.
// Keep these separate from INTERNAL_CN_KCN=2.068, which belongs to the internal
// coordination-number model and not to the secondary repulsion damping term.
const REPULSION_SECONDARY_EXPONENT: Real = 2.0;
const REPULSION_SECONDARY_ALPHA_SCALE: Real = 0.73;
const REPULSION_SECONDARY_WEIGHT: Real = 0.0046511298;
const REPULSION_SECOND_ORDER_LIGHT: Real = 0.012098131381864387;
const REPULSION_SECOND_ORDER_HEAVY: Real = 0.008544252691968662;
const REPULSION_THIRD_ORDER: Real = 0.011095539524126988;
const REPULSION_FOURTH_ORDER: Real = 0.011607795128002491;
pub(super) const INTERNAL_CN_KCN: Real = 2.068;
pub(super) const INTERNAL_CN_CUTOFF: Real = 25.0;
const INTERNAL_CN_EPSILON: Real = 1.0e-12;
pub(crate) const D4S_REV_CN_CUTOFF: Real = 30.0;
const D4S_REV_CN_RADIUS_SCALE: Real = 4.0 / 3.0;
const D4S_REV_CN_MAX_ATOMIC_NUMBER: usize = 103;

/// Atom indexing used by the g-xTB model for a fixed element sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomMap {
    atomic_numbers: Vec<usize>,
    unique_atomic_numbers: Vec<usize>,
    element_ids: Vec<usize>,
}

impl AtomMap {
    pub fn from_structure(structure: &Structure) -> Result<Self> {
        if structure.natoms != structure.elements.len() {
            return Err(Error::InvalidInput(
                "g-xTB structure atom count does not match element count".to_string(),
            ));
        }

        let atomic_numbers = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .collect::<Vec<_>>();
        let mut unique_atomic_numbers = Vec::new();
        for &atomic_number in &atomic_numbers {
            if atomic_number == 0 {
                return Err(Error::InvalidInput(
                    "g-xTB atom map requires one-based atomic numbers".to_string(),
                ));
            }
            if !unique_atomic_numbers.contains(&atomic_number) {
                unique_atomic_numbers.push(atomic_number);
            }
        }
        let mut element_ids = Vec::with_capacity(atomic_numbers.len());
        for &atomic_number in &atomic_numbers {
            let element_id = unique_atomic_numbers
                .iter()
                .position(|value| *value == atomic_number)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB atom map lost atomic number {atomic_number}"
                    ))
                })?;
            element_ids.push(element_id);
        }

        Ok(Self {
            atomic_numbers,
            unique_atomic_numbers,
            element_ids,
        })
    }

    pub fn natoms(&self) -> usize {
        self.atomic_numbers.len()
    }

    pub fn ntypes(&self) -> usize {
        self.unique_atomic_numbers.len()
    }

    pub fn atomic_numbers(&self) -> &[usize] {
        &self.atomic_numbers
    }

    pub fn unique_atomic_numbers(&self) -> &[usize] {
        &self.unique_atomic_numbers
    }

    pub fn element_ids(&self) -> &[usize] {
        &self.element_ids
    }

    fn validate_structure(&self, structure: &Structure) -> Result<()> {
        if structure.natoms != self.natoms() || structure.positions.len() != self.natoms() {
            return Err(Error::InvalidInput(format!(
                "g-xTB structure has {} atoms/{} positions but the model was built for {} atoms",
                structure.natoms,
                structure.positions.len(),
                self.natoms()
            )));
        }
        for (iat, (&expected, element)) in self
            .atomic_numbers
            .iter()
            .zip(structure.elements.iter())
            .enumerate()
        {
            let actual = element.atomic_number() as usize;
            if actual != expected {
                return Err(Error::InvalidInput(format!(
                    "g-xTB structure element changed at atom {iat}: expected Z={expected}, got Z={actual}"
                )));
            }
        }
        Ok(())
    }
}

/// Atom-wise g-xTB repulsion parameters indexed by `Z - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementRepulsionParameters {
    pub rep_alpha: Vec<Real>,
    pub rep_cn: Vec<Real>,
    pub rep_zeff: Vec<Real>,
    pub rep_q: Vec<Real>,
    pub rep_roffset: Vec<Real>,
    pub rep_k1: Vec<Real>,
    pub rep_rvdw_scale: Vec<Real>,
}

impl ElementRepulsionParameters {
    pub fn from_gxtb_tables() -> Self {
        Self {
            rep_alpha: crate::xtb::gxtb_param_data::REP_ALPHA.to_vec(),
            rep_cn: crate::xtb::gxtb_param_data::REP_CN.to_vec(),
            rep_zeff: crate::xtb::gxtb_param_data::REP_ZEFF.to_vec(),
            rep_q: crate::xtb::gxtb_param_data::REP_Q.to_vec(),
            rep_roffset: crate::xtb::gxtb_param_data::REP_ROFFSET.to_vec(),
            rep_k1: crate::xtb::gxtb_param_data::REP_K1.to_vec(),
            rep_rvdw_scale: crate::xtb::gxtb_param_data::REP_RVDW_SCALE.to_vec(),
        }
    }

    pub fn new(
        rep_alpha: Vec<Real>,
        rep_cn: Vec<Real>,
        rep_zeff: Vec<Real>,
        rep_q: Vec<Real>,
    ) -> Result<Self> {
        let len = rep_alpha.len();
        if len == 0 || rep_cn.len() != len || rep_zeff.len() != len || rep_q.len() != len {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion element parameter lengths differ: alpha={}, cn={}, zeff={}, q={}",
                rep_alpha.len(),
                rep_cn.len(),
                rep_zeff.len(),
                rep_q.len()
            )));
        }

        Ok(Self {
            rep_alpha,
            rep_cn,
            rep_zeff,
            rep_q,
            rep_roffset: Vec::new(),
            rep_k1: Vec::new(),
            rep_rvdw_scale: Vec::new(),
        })
    }

    fn charge_law(&self) -> GxtbRepulsionChargeLaw<'_> {
        GxtbRepulsionChargeLaw::linear(self.rep_zeff.as_slice(), self.rep_q.as_slice())
    }

    fn validate_atomic_numbers(&self, atomic_numbers: &[usize]) -> Result<()> {
        for &atomic_number in atomic_numbers {
            if atomic_number == 0 || atomic_number > self.rep_alpha.len() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB repulsion parameters do not cover atomic number {atomic_number}"
                )));
            }
        }
        Ok(())
    }

    fn validate_pair_atomic_numbers(&self, atomic_numbers: &[usize]) -> Result<()> {
        for &atomic_number in atomic_numbers {
            if atomic_number == 0
                || atomic_number > self.rep_roffset.len()
                || atomic_number > self.rep_k1.len()
                || atomic_number > self.rep_rvdw_scale.len()
                || atomic_number > crate::xtb::gxtb_param_data::MAX_ELEM
            {
                return Err(Error::InvalidInput(format!(
                    "g-xTB repulsion pair parameters do not cover atomic number {atomic_number}"
                )));
            }
        }
        Ok(())
    }

    fn pair_parameters_for_elements(
        &self,
        unique_atomic_numbers: &[usize],
        cutoff: Real,
    ) -> Result<GxtbRepulsionParameters> {
        if unique_atomic_numbers.is_empty() {
            return Err(Error::InvalidInput(
                "g-xTB repulsion needs at least one element type".to_string(),
            ));
        }
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion cutoff must be positive and finite, got {cutoff}"
            )));
        }
        self.validate_pair_atomic_numbers(unique_atomic_numbers)?;

        let ntypes = unique_atomic_numbers.len();
        let mut pairs = Array2::from_elem(
            (ntypes, ntypes),
            GxtbRepulsionPairParameters {
                r_offset: 0.0,
                inverse: GxtbRepulsionInverseKernel {
                    first_order: 0.0,
                    scale: 0.0,
                    second_order: 0.0,
                    third_order: REPULSION_THIRD_ORDER,
                    fourth_order: REPULSION_FOURTH_ORDER,
                },
                damping: GxtbRepulsionDamping {
                    primary_exponent: REPULSION_PRIMARY_EXPONENT,
                    secondary_exponent: REPULSION_SECONDARY_EXPONENT,
                    secondary_alpha_scale: REPULSION_SECONDARY_ALPHA_SCALE,
                    secondary_weight: REPULSION_SECONDARY_WEIGHT,
                },
            },
        );

        for (itype, &zi) in unique_atomic_numbers.iter().enumerate() {
            let ei = zi - 1;
            for (jtype, &zj) in unique_atomic_numbers.iter().enumerate() {
                let ej = zj - 1;
                let second_i = if zi > 2 {
                    REPULSION_SECOND_ORDER_HEAVY
                } else {
                    REPULSION_SECOND_ORDER_LIGHT
                };
                let second_j = if zj > 2 {
                    REPULSION_SECOND_ORDER_HEAVY
                } else {
                    REPULSION_SECOND_ORDER_LIGHT
                };
                let vdw_radius = vdw_pair_radius(zi, zj)?;
                pairs[[itype, jtype]] = GxtbRepulsionPairParameters {
                    r_offset: (self.rep_roffset[ei] * self.rep_roffset[ej]).sqrt(),
                    inverse: GxtbRepulsionInverseKernel {
                        first_order: 0.5 * (self.rep_k1[ei] + self.rep_k1[ej]),
                        scale: vdw_radius
                            * 0.5
                            * (self.rep_rvdw_scale[ei] + self.rep_rvdw_scale[ej]),
                        second_order: 0.5 * (second_i + second_j),
                        third_order: REPULSION_THIRD_ORDER,
                        fourth_order: REPULSION_FOURTH_ORDER,
                    },
                    damping: GxtbRepulsionDamping {
                        primary_exponent: REPULSION_PRIMARY_EXPONENT,
                        secondary_exponent: REPULSION_SECONDARY_EXPONENT,
                        secondary_alpha_scale: REPULSION_SECONDARY_ALPHA_SCALE,
                        secondary_weight: REPULSION_SECONDARY_WEIGHT,
                    },
                };
            }
        }

        Ok(GxtbRepulsionParameters { pairs, cutoff })
    }
}

fn vdw_pair_table_index(zi: usize, zj: usize) -> Option<usize> {
    if zi == 0
        || zj == 0
        || zi > crate::xtb::gxtb_param_data::MAX_ELEM
        || zj > crate::xtb::gxtb_param_data::MAX_ELEM
    {
        return None;
    }
    let (large, small) = if zi > zj { (zi, zj) } else { (zj, zi) };
    Some(small + large * (large - 1) / 2 - 1)
}

fn vdw_pair_radius(zi: usize, zj: usize) -> Result<Real> {
    let index = vdw_pair_table_index(zi, zj).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB vdW pair radius is not tabulated for atomic numbers {zi} and {zj}"
        ))
    })?;
    crate::xtb::gxtb_param_data::VDW_RAD_PAIR
        .get(index)
        .copied()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB vdW pair radius table index {index} is out of bounds"
            ))
        })
}

/// g-xTB repulsion component assembled from decompiled/generated formulas.
#[derive(Debug, Clone, PartialEq)]
pub struct RepulsionModel {
    pub element: ElementRepulsionParameters,
    pub parameters: GxtbRepulsionParameters,
}

impl RepulsionModel {
    pub fn new(element: ElementRepulsionParameters, parameters: GxtbRepulsionParameters) -> Self {
        Self {
            element,
            parameters,
        }
    }

    pub fn from_gxtb_tables_for_elements(unique_atomic_numbers: &[usize]) -> Result<Self> {
        let element = ElementRepulsionParameters::from_gxtb_tables();
        let parameters = element
            .pair_parameters_for_elements(unique_atomic_numbers, DEFAULT_REPULSION_CUTOFF)?;
        Ok(Self::new(element, parameters))
    }

    fn validate_atom_map(&self, atom_map: &AtomMap) -> Result<()> {
        self.element
            .validate_atomic_numbers(atom_map.atomic_numbers())?;
        let (nrows, ncols) = self.parameters.pairs.dim();
        if nrows < atom_map.ntypes() || ncols < atom_map.ntypes() {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion pair table is {nrows}x{ncols}, but the structure needs {} element types",
                atom_map.ntypes()
            )));
        }
        if !self.parameters.cutoff.is_finite() || self.parameters.cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion cutoff must be positive and finite, got {}",
                self.parameters.cutoff
            )));
        }
        Ok(())
    }
}

/// Runtime state required by the currently implemented non-gradient repulsion path.
#[derive(Debug, Clone, Copy)]
pub struct RepulsionInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: &'a [Real],
    pub charges: &'a [Real],
}

/// Array-level input for solving the g-xTB EEQBC charge-equilibration state.
#[derive(Debug, Clone, Copy)]
pub struct ChargeEquilibrationInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub external_potential: Option<&'a [Real]>,
    pub total_charge: Real,
}

/// Borrowed g-xTB CN channels used to build an owned pre-SCF state.
///
/// The g-xTB SI Sec. 1.4 explicitly uses different error-function CN
/// parametrizations for EEQBC, q-vSZP, D4S-rev, and the internal
/// H0/repulsion/TB/Mulliken-Fock terms. Keeping these channels named prevents
/// the pre-SCF layer from silently feeding an EEQBC CN into a q-vSZP or H0 path.
#[derive(Debug, Clone, Copy)]
pub struct CoordinationView<'a> {
    pub eeqbc: &'a [Real],
    pub qvszp: &'a [Real],
    pub internal: &'a [Real],
    pub d4s_rev: &'a [Real],
}

impl<'a> CoordinationView<'a> {
    /// Coordination channel consumed by q-vSZP basis adaptation.
    #[inline]
    pub const fn basis(self) -> &'a [Real] {
        self.qvszp
    }

    /// Coordination channel consumed by EEQBC charge equilibration.
    #[inline]
    pub const fn charge_equilibration(self) -> &'a [Real] {
        self.eeqbc
    }

    /// Coordination channel consumed by H0, charge expansion, repulsion, and MFX.
    #[inline]
    pub const fn hamiltonian(self) -> &'a [Real] {
        self.internal
    }

    /// Coordination channel consumed by revD4 dispersion.
    #[inline]
    pub const fn dispersion(self) -> &'a [Real] {
        self.d4s_rev
    }
}

/// Owned g-xTB CN state with one array per paper-defined CN parametrization.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinationChannels {
    eeqbc: Array1<Real>,
    qvszp: Array1<Real>,
    internal: Arc<Array1<Real>>,
    d4s_rev: Array1<Real>,
}

impl CoordinationChannels {
    fn from_input_with_internal_owner(
        input: CoordinationView<'_>,
        natoms: usize,
        internal_owner: Option<Arc<Array1<Real>>>,
    ) -> Result<Self> {
        validate_cn_channel("EEQBC coordination numbers", input.eeqbc, natoms)?;
        validate_cn_channel("q-vSZP coordination numbers", input.qvszp, natoms)?;
        validate_cn_channel(
            "internal g-xTB coordination numbers",
            input.internal,
            natoms,
        )?;
        validate_cn_channel("D4S-rev coordination numbers", input.d4s_rev, natoms)?;
        Ok(Self {
            eeqbc: Array1::from_vec(input.eeqbc.to_vec()),
            qvszp: Array1::from_vec(input.qvszp.to_vec()),
            internal: internal_owner
                .unwrap_or_else(|| Arc::new(Array1::from_vec(input.internal.to_vec()))),
            d4s_rev: Array1::from_vec(input.d4s_rev.to_vec()),
        })
    }

    pub fn eeqbc(&self) -> &[Real] {
        self.eeqbc
            .as_slice()
            .expect("owned EEQBC CN array is contiguous")
    }

    pub fn qvszp(&self) -> &[Real] {
        self.qvszp
            .as_slice()
            .expect("owned q-vSZP CN array is contiguous")
    }

    pub fn internal(&self) -> &[Real] {
        self.internal
            .as_slice()
            .expect("owned internal g-xTB CN array is contiguous")
    }

    pub fn d4s_rev(&self) -> &[Real] {
        self.d4s_rev
            .as_slice()
            .expect("owned D4S-rev CN array is contiguous")
    }

    /// Coordination channel consumed by q-vSZP basis adaptation.
    #[inline]
    pub fn basis(&self) -> &[Real] {
        self.qvszp()
    }

    /// Coordination channel consumed by EEQBC charge equilibration.
    #[inline]
    pub fn charge_equilibration(&self) -> &[Real] {
        self.eeqbc()
    }

    /// Coordination channel consumed by H0, charge expansion, repulsion, and MFX.
    #[inline]
    pub fn hamiltonian(&self) -> &[Real] {
        self.internal()
    }

    /// Coordination channel consumed by revD4 dispersion.
    #[inline]
    pub fn dispersion(&self) -> &[Real] {
        self.d4s_rev()
    }
}

/// Borrowed channels for constructing an owned atomic environment.
#[derive(Debug, Clone, Copy)]
pub struct AtomicEnvironmentInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: CoordinationView<'a>,
    pub qvszp_charges: &'a [Real],
    pub eeqbc_charges: &'a [Real],
    pub qvszp_effective_charge_parameters: &'a [QvszpEffectiveChargeParameters],
}

/// Owned pre-SCF state shared by g-xTB pre-H0 components.
///
/// This is intentionally a component boundary rather than a calculator: it
/// stores the paper-defined charge/CN descriptors that feed q-vSZP, H0, ACP,
/// repulsion, D4S-rev, and the later SCF terms.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomicEnvironment {
    atomic_numbers: Vec<usize>,
    positions: Array2<Real>,
    translations: Array2<Real>,
    coordination_numbers: CoordinationChannels,
    qvszp_charges: Array1<Real>,
    eeqbc_charges: Array1<Real>,
    qvszp_effective_charges: Array1<Real>,
    h0_qvszp_effective_charges: Array1<Real>,
}

impl AtomicEnvironment {
    pub fn atomic_numbers(&self) -> &[usize] {
        &self.atomic_numbers
    }

    pub fn positions(&self) -> ArrayView2<'_, Real> {
        self.positions.view()
    }

    pub fn translations(&self) -> ArrayView2<'_, Real> {
        self.translations.view()
    }

    pub fn coordination_numbers(&self) -> &CoordinationChannels {
        &self.coordination_numbers
    }

    pub fn qvszp_charges(&self) -> &[Real] {
        self.qvszp_charges
            .as_slice()
            .expect("owned q-vSZP charge array is contiguous")
    }

    pub fn eeqbc_charges(&self) -> &[Real] {
        self.eeqbc_charges
            .as_slice()
            .expect("owned EEQBC charge array is contiguous")
    }

    pub fn qvszp_effective_charges(&self) -> &[Real] {
        self.qvszp_effective_charges
            .as_slice()
            .expect("owned q-vSZP effective-charge array is contiguous")
    }

    pub fn h0_qvszp_effective_charges(&self) -> &[Real] {
        self.h0_qvszp_effective_charges
            .as_slice()
            .expect("owned H0 q-vSZP effective-charge array is contiguous")
    }

    pub fn repulsion_input(&self) -> RepulsionInput<'_> {
        RepulsionInput {
            positions: self.positions(),
            translations: self.translations(),
            coordination_numbers: self.coordination_numbers.internal(),
            charges: self.eeqbc_charges(),
        }
    }
}

fn validate_cn_channel(label: &str, values: &[Real], natoms: usize) -> Result<()> {
    if values.len() != natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} must have length {natoms}, got {}",
            values.len()
        )));
    }
    for (iat, &value) in values.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} for atom {iat} must be finite and non-negative, got {value}"
            )));
        }
    }
    Ok(())
}

fn validate_atom_vector(label: &str, values: &[Real], natoms: usize) -> Result<()> {
    if values.len() != natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} must have length {natoms}, got {}",
            values.len()
        )));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} contains non-finite values"
        )));
    }
    Ok(())
}

/// Construct explicit lattice translations for g-xTB periodic pre-SCF components.
///
/// The returned image set always starts with the central cell.  For non-periodic
/// structures this is the only image.  For periodic structures, the image set is
/// generated from the supplied lattice repetition box for `cutoff` in bohr. This is
/// intentionally a shared pre-SCF policy: EEQBC, q-vSZP CN, internal g-xTB CN,
/// D4S-rev CN, MFX source tables, and repulsion must see the same translation
/// list to avoid mixing finite and periodic descriptors.
pub fn gxtb_lattice_translations(structure: &Structure, cutoff: Real) -> Result<Array2<Real>> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB lattice translation cutoff must be positive and finite, got {cutoff}"
        )));
    }

    if structure.periodic == PeriodicBoundary::None {
        let mut translations = Array2::zeros((1, 3));
        translations[[0, 0]] = 0.0;
        translations[[0, 1]] = 0.0;
        translations[[0, 2]] = 0.0;
        return Ok(translations);
    }

    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB periodic pre-SCF preparation requires lattice vectors".to_string(),
        )
    })?;
    let vectors = &lattice.vectors;
    let column_norm = |col: usize| -> Real {
        (vectors[(0, col)] * vectors[(0, col)]
            + vectors[(1, col)] * vectors[(1, col)]
            + vectors[(2, col)] * vectors[(2, col)])
            .sqrt()
    };
    let a_len = column_norm(0);
    let b_len = column_norm(1);
    let c_len = column_norm(2);
    for (label, value) in [("a", a_len), ("b", b_len), ("c", c_len)] {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB periodic pre-SCF lattice vector {label} has invalid norm {value}"
            )));
        }
    }

    // Source: ref/tblite/src/tblite/cutoff.f90 repetition box and
    // adjlist.f90::generate: the cutoff applies to R_i - R_j - T, never
    // to T alone. Long cell vectors can connect atoms on opposite faces.
    // Individual descriptor/pair producers retain their own radial cutoff.
    let mut rows = lattice_translations_for_cutoff(structure, cutoff)?;
    let cutoff2 = cutoff * cutoff;
    // Hoist the source adjacency predicate over images: an image with no
    // qualifying atom pair contributes to none of the downstream producers.
    // `retain` preserves the source ordering and inversion-paired translations.
    rows.retain(|translation| {
        structure.positions.iter().any(|left| {
            structure.positions.iter().any(|right| {
                let x = left.x - right.x - translation[0];
                let y = left.y - right.y - translation[1];
                let z = left.z - right.z - translation[2];
                x * x + y * y + z * z <= cutoff2
            })
        })
    });
    Ok(Array2::from_shape_fn((rows.len(), 3), |(row, axis)| {
        rows[row][axis]
    }))
}

/// Convert the structure lattice vectors into the ndarray layout used by
/// multicharge and q-vSZP periodic producers.
pub fn gxtb_lattice_matrix(structure: &Structure) -> Result<Array2<Real>> {
    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("g-xTB periodic producer requires lattice vectors".to_string())
    })?;
    let mut matrix = Array2::zeros((3, 3));
    for row in 0..3 {
        for col in 0..3 {
            matrix[[row, col]] = lattice.vectors[(row, col)];
        }
    }
    if !matrix.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB periodic lattice contains non-finite values".to_string(),
        ));
    }
    Ok(matrix)
}

/// Periodicity flags for lattice-point producers using mctc's array API.
pub fn gxtb_periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

/// Internal g-xTB coordination numbers for H0/repulsion/TB/Mulliken-Fock terms.
///
/// g-xTB SI Sec. 1.4, Eq. 47 defines an error-function CN channel distinct
/// from EEQBC, q-vSZP, and D4S-rev. The closed g-xTB `mctc_ncoord` object for
/// the H0/TB/repulsion/Mulliken-Fock channel exposes `kcn = 2.068`,
/// `cutoff = 25 bohr`, and no maximum-CN cut; the water LLDB fixture at
/// `tmp/gxtb_h0_dump/lldb/water_mctc_ncoord_state.json` pins this against the
/// H0 shell-level diagonal. The radii are the extracted g-xTB `CN_RCOV` table
/// indexed by `Z - 1`. Rendered SI Eq. 47 prints the opposite sign from the
/// closed executable; this production path follows the recovered executable
/// convention where the count decreases with increasing distance.
pub fn gxtb_internal_coordination_numbers(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB internal CN needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB internal CN translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB internal CN translations contain non-finite values".to_string(),
        ));
    }

    let mut radii = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let atomic_number = element.atomic_number() as usize;
        let radius = crate::xtb::gxtb_xtb_param_data::CN_RCOV
            .get(atomic_number.checked_sub(1).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB internal CN requires one-based atomic numbers, got {atomic_number} at atom {iat}"
                ))
            })?)
            .copied()
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB internal CN does not cover atom {iat} with atomic number {atomic_number}"
                ))
            })?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB internal CN covalent radius for atom {iat} with Z={atomic_number} is invalid: {radius}"
            )));
        }
        radii.push(radius);
    }
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB internal CN position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let cutoff2 = INTERNAL_CN_CUTOFF * INTERNAL_CN_CUTOFF;
    let mut coordination_numbers = Array1::zeros(structure.natoms);
    let ntranslations = translations.nrows().max(1);

    for iat in 0..structure.natoms {
        let position_i = structure.positions[iat];
        for jat in 0..=iat {
            let position_j = structure.positions[jat];
            let covalent_radius = radii[iat] + radii[jat];
            for itr in 0..ntranslations {
                let translation = if translations.nrows() == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [
                        translations[[itr, 0]],
                        translations[[itr, 1]],
                        translations[[itr, 2]],
                    ]
                };
                let dx = position_i.x - position_j.x - translation[0];
                let dy = position_i.y - position_j.y - translation[1];
                let dz = position_i.z - position_j.z - translation[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < INTERNAL_CN_EPSILON {
                    continue;
                }

                let count = gxtb_internal_erf_count(r2.sqrt(), covalent_radius);
                coordination_numbers[iat] += count;
                if iat != jat {
                    coordination_numbers[jat] += count;
                }
            }
        }
    }

    Ok(coordination_numbers)
}

/// Internal g-xTB coordination numbers and their Cartesian/strain derivatives.
///
/// This is the derivative companion to [`gxtb_internal_coordination_numbers`].
/// It follows the same recovered executable convention and the same
/// `(3, nat, nat)`/`(3, 3, nat)` derivative layout used by the tblite final
/// derivative chain rule.
pub fn gxtb_internal_coordination_numbers_with_derivatives(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<(Vec<Real>, Array3<Real>, Array3<Real>)> {
    let bundle = gxtb_internal_coordination_derivative_bundle(structure, translations)?;
    Ok((
        bundle.coordination_numbers().to_vec(),
        bundle.cartesian_derivatives,
        bundle.lattice_derivatives,
    ))
}

pub(crate) fn gxtb_internal_coordination_derivative_bundle(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<CoordinationDerivatives> {
    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB internal CN derivative needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB internal CN derivative translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB internal CN derivative translations contain non-finite values".to_string(),
        ));
    }

    let mut radii = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let atomic_number = element.atomic_number() as usize;
        let radius = crate::xtb::gxtb_xtb_param_data::CN_RCOV
            .get(atomic_number.checked_sub(1).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB internal CN derivative requires one-based atomic numbers, got {atomic_number} at atom {iat}"
                ))
            })?)
            .copied()
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB internal CN derivative does not cover atom {iat} with atomic number {atomic_number}"
                ))
            })?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB internal CN derivative covalent radius for atom {iat} with Z={atomic_number} is invalid: {radius}"
            )));
        }
        radii.push(radius);
    }
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB internal CN derivative position for atom {iat} contains a non-finite value"
            )));
        }
    }

    let n = structure.natoms;
    let cutoff2 = INTERNAL_CN_CUTOFF * INTERNAL_CN_CUTOFF;
    let ntranslations = translations.nrows().max(1);
    let mut cn = Array1::zeros(n);
    let mut dcndr = Array3::zeros((3, n, n));
    let mut dcnd_l = Array3::zeros((3, 3, n));

    for iat in 0..n {
        let position_i = structure.positions[iat];
        for jat in 0..=iat {
            let position_j = structure.positions[jat];
            let covalent_radius = radii[iat] + radii[jat];
            for itr in 0..ntranslations {
                let translation = if translations.nrows() == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [
                        translations[[itr, 0]],
                        translations[[itr, 1]],
                        translations[[itr, 2]],
                    ]
                };
                let dx = position_i.x - position_j.x - translation[0];
                let dy = position_i.y - position_j.y - translation[1];
                let dz = position_i.z - position_j.z - translation[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < INTERNAL_CN_EPSILON {
                    continue;
                }

                let r = r2.sqrt();
                let count = gxtb_internal_erf_count(r, covalent_radius);
                let dcn_dr = gxtb_internal_erf_count_derivative(r, covalent_radius);
                let countd = if r > 1.0e-10 {
                    [dcn_dr * dx / r, dcn_dr * dy / r, dcn_dr * dz / r]
                } else {
                    [0.0; 3]
                };

                cn[iat] += count;
                if iat != jat {
                    cn[jat] += count;
                }

                for cart in 0..3 {
                    dcndr[[cart, iat, iat]] += countd[cart];
                    dcndr[[cart, jat, jat]] -= countd[cart];
                    dcndr[[cart, iat, jat]] += countd[cart];
                    dcndr[[cart, jat, iat]] -= countd[cart];
                }

                let rij = [dx, dy, dz];
                for row in 0..3 {
                    for col in 0..3 {
                        let sigma = countd[row] * rij[col];
                        dcnd_l[[row, col, iat]] += sigma;
                        if iat != jat {
                            dcnd_l[[row, col, jat]] += sigma;
                        }
                    }
                }
            }
        }
    }

    Ok(CoordinationDerivatives {
        coordination_numbers: Arc::new(cn),
        cartesian_derivatives: dcndr,
        lattice_derivatives: dcnd_l,
    })
}

#[inline]
pub(super) fn gxtb_internal_erf_count(distance: Real, covalent_radius: Real) -> Real {
    0.5 * (1.0 + libm::erf(-INTERNAL_CN_KCN * (distance - covalent_radius) / covalent_radius))
}

#[inline]
pub(super) fn gxtb_internal_erf_count_derivative(distance: Real, covalent_radius: Real) -> Real {
    let argument = -INTERNAL_CN_KCN * (distance - covalent_radius) / covalent_radius;
    -INTERNAL_CN_KCN / (core::f64::consts::PI.sqrt() * covalent_radius)
        * libm::exp(-(argument * argument))
}

/// D4S-rev coordination numbers for self-consistent DFT-revD4.
///
/// g-xTB SI Sec. 1.17 states that DFT-revD4 uses a modified Eq. 47 CN with a
/// unique steepness and the sum of scaled Pyykko covalent radii. The closed x64
/// `new_d4srev_dispersion` constructor initializes the D4S-rev CN cutoff to
/// `30 bohr`, and dispatches through the same D4 `erf` CN kernel with
/// Head-Gordon electronegativity weighting used by D4S. The D4S-rev reference
/// model tables extracted from the x64 objects cover elements `Z = 1..103`, so
/// this producer rejects later elements instead of silently falling back to the
/// generic D4 tables.
pub fn gxtb_d4s_rev_coordination_numbers(
    structure: &Structure,
    translations: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if structure.natoms != structure.elements.len() || structure.natoms != structure.positions.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB D4S-rev CN needs matching atom/element/position counts: natoms={}, elements={}, positions={}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB D4S-rev CN translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB D4S-rev CN translations contain non-finite values".to_string(),
        ));
    }

    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    let max_atomic_number = atomic_numbers.iter().copied().max().ok_or_else(|| {
        Error::InvalidInput("g-xTB D4S-rev CN needs a non-empty structure".to_string())
    })?;
    let mut rcov = vec![0.0; max_atomic_number + 1];
    let mut en = vec![0.0; max_atomic_number + 1];

    for (iat, &atomic_number) in atomic_numbers.iter().enumerate() {
        if atomic_number == 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4S-rev CN requires one-based atomic numbers, got {atomic_number} at atom {iat}"
            )));
        }
        if atomic_number > D4S_REV_CN_MAX_ATOMIC_NUMBER {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4S-rev CN tables cover elements 1..={D4S_REV_CN_MAX_ATOMIC_NUMBER}, got Z={atomic_number} at atom {iat}"
            )));
        }

        let radius = D4S_REV_CN_RADIUS_SCALE * covalent_radius_full(atomic_number);
        let en_value = electronegativity(atomic_number);
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4S-rev covalent radius for atom {iat} with Z={atomic_number} is invalid: {radius}"
            )));
        }
        if !en_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4S-rev electronegativity for atom {iat} with Z={atomic_number} is invalid: {en_value}"
            )));
        }
        rcov[atomic_number] = radius;
        en[atomic_number] = en_value;
    }

    let mut xyz = Array2::zeros((3, structure.natoms));
    for (iat, position) in structure.positions.iter().enumerate() {
        if !position.x.is_finite() || !position.y.is_finite() || !position.z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4S-rev CN position for atom {iat} contains a non-finite value"
            )));
        }
        xyz[[0, iat]] = position.x;
        xyz[[1, iat]] = position.y;
        xyz[[2, iat]] = position.z;
    }

    let ntranslations = translations.nrows().max(1);
    let mut trans = Array2::zeros((3, ntranslations));
    for itr in 0..translations.nrows() {
        trans[[0, itr]] = translations[[itr, 0]];
        trans[[1, itr]] = translations[[itr, 1]];
        trans[[2, itr]] = translations[[itr, 2]];
    }

    let mut coordination_numbers = Array1::zeros(structure.natoms);
    crate::disp::d4::get_coordination_number(
        structure.natoms,
        &atomic_numbers,
        &xyz,
        &trans,
        D4S_REV_CN_CUTOFF,
        &rcov,
        &en,
        &mut coordination_numbers,
        None,
        None,
    );

    if !coordination_numbers.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "g-xTB D4S-rev CN produced non-finite values".to_string(),
        ));
    }
    Ok(coordination_numbers)
}

/// Geometry-sized working storage for g-xTB model components.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeCache {
    pub eeqbc2025: Eeqbc2025Cache,
    pub repulsion: GxtbRepulsionCache,
}

impl RuntimeCache {
    pub fn new(natoms: usize) -> Self {
        Self {
            eeqbc2025: Eeqbc2025Cache::new(natoms),
            repulsion: GxtbRepulsionCache::new(natoms),
        }
    }
}

/// Paper-level one-electron g-xTB Hamiltonian components.
///
/// SI Eq. 15 separates `E_EHT` and `E_ACP`, while SI Eq. 62 states that the
/// one-electron reference operator is represented by `Tr(H0 o P) ~= E_EHT +
/// E_ACP`.  Earlier recovery kept an H0 vector-loop `addanisotropich1_`
/// specialization visible here for audit.  The actual two `scf_` call sites
/// recovered from the released binary now map to the AES `setvsdq_`
/// scalar/vector/tensor buffers and are applied in the loop Fock builder.
/// `h_h1_anisotropy` therefore remains an explicit diagnostic slot rather than
/// a promoted live source by default.
#[derive(Debug, Clone, PartialEq)]
pub struct Hamiltonian {
    /// Extended-Hueckel reference Hamiltonian from SI Sec. 1.7 Eq. 64.
    pub h_eht: Array2<Real>,
    /// Recovered binary `addanisotropich1_` one-electron H0 anisotropy matrix.
    pub h_h1_anisotropy: Array2<Real>,
    /// Atomic correction potential from SI Sec. 1.8 Eqs. 75c and 78c.
    pub h_acp: Array2<Real>,
    /// Combined one-electron matrix `H_EHT + H_H1_aniso + H_ACP`.
    pub hamiltonian: Array2<Real>,
}

impl Hamiltonian {
    /// Neutral accessor for the recovered H1 correction plane.
    ///
    /// The direct one-to-one paper mapping of this plane remains unresolved, so
    /// production-facing code uses the conservative `h1_correction` vocabulary.
    #[inline]
    pub fn h1_correction(&self) -> ArrayView2<'_, Real> {
        self.h_h1_anisotropy.view()
    }

    /// Evaluate the single normal-runtime H0/ACP owner at explicit density
    /// channels.
    ///
    /// The combined matrix is the released one-electron boundary
    /// `H_EHT + H_H1_static + H_ACP`; alpha and beta channels both contract
    /// against that same operator.
    pub fn h0_acp_energy_for_density_channels(&self, density: &[Array2<Real>]) -> Result<Real> {
        let nao = self.hamiltonian.nrows();
        if self.hamiltonian.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0/ACP owner matrix must be square, got {:?}",
                self.hamiltonian.dim()
            )));
        }
        if !(1..=2).contains(&density.len()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0/ACP owner needs one or two density channels, got {}",
                density.len()
            )));
        }
        let total_density = gxtb_total_density(density, nao)?;
        gxtb_matrix_dot(&self.hamiltonian, &total_density)
    }

    /// Return the density derivative of the combined H0/ACP energy for every
    /// active spin channel.
    pub fn h0_acp_density_derivative_focks(&self, nspin: usize) -> Result<Vec<Array2<Real>>> {
        if !(1..=2).contains(&nspin) {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0/ACP owner needs one or two spin channels, got {nspin}"
            )));
        }
        if self.hamiltonian.nrows() != self.hamiltonian.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB H0/ACP owner matrix must be square, got {:?}",
                self.hamiltonian.dim()
            )));
        }
        Ok((0..nspin).map(|_| self.hamiltonian.clone()).collect())
    }
}

/// Nuclear-derivative products retained by g-xTB pre-SCF preparation.
///
/// Both variants assemble the same paper-defined forward Hamiltonian and
/// energy. `NuclearDerivatives` also retains the finite ACP projector
/// derivatives used by the analytic Cartesian response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseLevel {
    Energy,
    Gradient,
}

/// Select which pre-SCF planes are constructed and retained.
///
/// Public model/audit APIs keep the full component ledger. Normal calculator
/// ownership needs only the final one-electron matrix and the normal q-vSZP SCF
/// integrals, so it must avoid producing H0 multipoles and diagnostic matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreparationScope {
    FullLedger,
    RuntimeCompact,
    RuntimeDeviceOneElectronRequired,
    RuntimeDeviceOneElectronCrossover,
}

impl PreparationScope {
    const fn retains_diagnostic_planes(self) -> bool {
        matches!(self, Self::FullLedger)
    }

    const fn skips_host_one_electron(self, nao: usize, periodic: PeriodicBoundary) -> bool {
        if !matches!(periodic, PeriodicBoundary::None) {
            return false;
        }
        match self {
            Self::RuntimeDeviceOneElectronRequired => true,
            Self::RuntimeDeviceOneElectronCrossover => {
                nao >= super::scf::WEBGPU_CROSSOVER_NAO
            }
            Self::FullLedger | Self::RuntimeCompact => false,
        }
    }
}

/// One immutable owner for the internal g-xTB CN values and both nuclear
/// derivative tensors.
///
/// Derivative-capable preparation installs the same CN allocation in
/// [`AtomicEnvironment`], so SCF and final response consumers do not retain a
/// second value vector or repeat the geometry traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinationDerivatives {
    coordination_numbers: Arc<Array1<Real>>,
    cartesian_derivatives: Array3<Real>,
    lattice_derivatives: Array3<Real>,
}

impl CoordinationDerivatives {
    pub fn coordination_numbers(&self) -> &[Real] {
        self.coordination_numbers
            .as_slice()
            .expect("owned internal g-xTB CN array is contiguous")
    }

    pub fn cartesian_derivatives(&self) -> ArrayView3<'_, Real> {
        self.cartesian_derivatives.view()
    }

    pub fn lattice_derivatives(&self) -> ArrayView3<'_, Real> {
        self.lattice_derivatives.view()
    }

    fn shared_coordination_numbers(&self) -> Arc<Array1<Real>> {
        Arc::clone(&self.coordination_numbers)
    }
}

#[allow(non_upper_case_globals)]
impl ResponseLevel {
    /// Compatibility name for callers compiled against the former capability enum.
    #[doc(hidden)]
    pub const EnergyOnly: Self = Self::Energy;
    /// Compatibility name for callers compiled against the former capability enum.
    #[doc(hidden)]
    pub const NuclearDerivatives: Self = Self::Gradient;

    /// Return whether this prepared response level serves `requested`.
    pub const fn supports(self, requested: Self) -> bool {
        matches!(
            (self, requested),
            (Self::Gradient, _) | (Self::Energy, Self::Energy)
        )
    }

    pub const fn for_nuclear_derivatives(required: bool) -> Self {
        if required {
            Self::Gradient
        } else {
            Self::Energy
        }
    }
}

/// Prepared finite-molecule g-xTB pre-SCF components.
///
/// This is the substrate for a public `gxtb` calculator path: it keeps SI
/// Eq. 15 components explicit while avoiding any GFN-style repulsion or
/// dispersion stand-in. Periodic/image-aware variants should use a separate
/// constructor because the finite route deliberately uses the zero translation
/// image for all source-backed CN channels.
#[derive(Debug, Clone)]
pub struct PreparedSystem {
    /// Immutable asymptotic charge sectors for the selected EEQBC-Fragment source.
    /// `None` retains the released EEQBC2025 preprocessing definition.
    pub eeqbc_fragment_spec: Option<EeqbcFragmentSpec>,
    /// Explicit fixed atomic angular-response residual table, retained for all rebuilds.
    pub local_response_table: Option<super::LocalResponseTable>,
    /// Fixed Gamma exchange radii retained by geometry and response rebuilds.
    pub gamma_exchange_truncation: Option<super::GammaExchangeTruncation>,
    /// Derivative products retained while constructing this prepared graph.
    pub derivative_capability: ResponseLevel,
    /// Shared internal-CN values and derivatives for derivative-capable
    /// production preparation.
    pub internal_coordination_derivatives: Option<CoordinationDerivatives>,
    /// Solved EEQBC charge state plus all SI Sec. 1.4 CN channels.
    pub state: AtomicEnvironment,
    /// H0-adapted q-vSZP AO basis for SI Sec. 1.7 EHT/H0 assembly.
    pub h0_basis: BasisSet,
    /// Normal descriptor q-vSZP AO basis used by the recovered ACP call.
    pub acp_basis: BasisSet,
    /// H0-basis one-electron integrals used to assemble `H_EHT`.
    pub integrals: HamiltonianIntegrals,
    /// Normal q-vSZP SCF integrals used by every density-dependent Fock owner.
    pub scf_integrals: HamiltonianIntegrals,
    /// Immutable finite ACP projector source used by both forward H0 assembly
    /// and the post-SCF ACP/q-vSZP derivative writers. Periodic binary-stub
    /// calculations keep this absent.
    pub acp_source: Option<AcpProjectorSource>,
    /// Paper-level `H_EHT + H_H1_aniso + H_ACP` component matrix.
    pub one_electron: Hamiltonian,
    #[cfg(feature = "webgpu")]
    pub(crate) device_one_electron: Option<crate::scf::f32_native::GxtbOneElectronResident>,
    /// Atom-resolved main-text Eq. 13 / SI Eq. 15 frozen-core increments.
    pub atomic_increment_energies: Array1<Real>,
    /// Retained atom-resolved SI Sec. 1.6 pre-SCF repulsion reference.
    /// Resident preparation leaves this absent; live SCF repulsion is device-owned.
    pub repulsion_energies: Option<Array1<Real>>,
    /// Main-text Eq. 13 / SI Eq. 15 frozen-core atomic increment sum.
    pub atomic_increment_energy: Real,
    /// Retained SI Sec. 1.6 repulsion sum from the pre-SCF EEQBC state.
    /// Explicit component queries evaluate this reference when it was not retained.
    pub repulsion_energy: Option<Real>,
}

/// AO-space contribution for one named fixed-density electronic component.
///
/// The scalar `atom_potential` and `shell_potential` fields are the raw
/// pre-Fock source channels. `prepared_shell_potential` is after atom-to-shell
/// spreading, and `ao_potential` is the shell potential lifted to the AO basis.
/// Multipole and dense-exchange components leave the scalar arrays zero unless
/// the corresponding source channel is part of that component. `fock` contains
/// the actual per-spin AO Fock matrices inserted into the SCF equation; for an
/// unrestricted up/down calculation charge-like components are therefore stored
/// with the same half-scaling used by the production Fock builder.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbFixedDensityAoComponent {
    pub energy: Real,
    pub atom_potential: Array1<Real>,
    pub shell_potential: Array1<Real>,
    pub prepared_shell_potential: Array1<Real>,
    pub ao_potential: Array1<Real>,
    pub dipole_potential: Array2<Real>,
    pub quadrupole_potential_internal: Array2<Real>,
    pub fock: Vec<Array2<Real>>,
}

impl GxtbFixedDensityAoComponent {
    fn zero(structure: &Structure, basis: &BasisSet, nspin: usize) -> Self {
        let spin_channels = nspin.max(1);
        Self {
            energy: 0.0,
            atom_potential: Array1::zeros(structure.natoms),
            shell_potential: Array1::zeros(basis.nsh),
            prepared_shell_potential: Array1::zeros(basis.nsh),
            ao_potential: Array1::zeros(basis.nao()),
            dipole_potential: Array2::zeros((3, structure.natoms)),
            quadrupole_potential_internal: Array2::zeros((6, structure.natoms)),
            fock: (0..spin_channels)
                .map(|_| Array2::zeros((basis.nao(), basis.nao())))
                .collect(),
        }
    }
}

/// Isolated fixed-density owner set for the released TB1–TB4 scalar families.
///
/// The released writer boundary assigns the onsite first-order term to `e1`
/// and assigns the linear fixed-reference offsite contraction together with
/// the quadratic charge response to `e2`. This is an ownership split, not a
/// change to the paper-level sum.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbFixedDensityShellTbComponentSet {
    pub e1: GxtbFixedDensityAoComponent,
    pub e2: GxtbFixedDensityAoComponent,
    pub e3: GxtbFixedDensityAoComponent,
    pub e4: GxtbFixedDensityAoComponent,
}

/// Isolated fixed-density exchange owner set.
///
/// `ekfock` is the single released runtime owner. `emfx` and `eofx` remain
/// zero-weight diagnostic alternatives and cannot be combined with it.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbFixedDensityExchangeComponentSet {
    pub emfx: GxtbFixedDensityAoComponent,
    pub eofx: GxtbFixedDensityAoComponent,
    pub ekfock: GxtbFixedDensityAoComponent,
}

/// Fully split fixed-density electronic g-xTB component set.
///
/// This is the fixed-density comparison surface for SI Eq. 15 with revD4
/// deliberately excluded: EEHT, EACP, E1, E2, Espin, EAES, E3, E4, EMFX,
/// EOFX, and the released KFOCK owner are exposed with their energies, source
/// potentials and AO Fock matrices.
/// The recovered binary `get_kfock` Hadamard branch is exposed separately as
/// `ekfock`, because the released implementation inserts it at the dense KAO
/// Fock handoff rather than through a shell-potential channel.  `total_energy`
/// and `total_fock` now include the same recovered dense-exchange source; the
/// paper-only scalar subtotal remains available as
/// `total_energy_without_combined_exchange`. Local TB source ownership follows the recovered
/// runtime boundary: first-order finite source is shell-lowered, third-order
/// finite source is atom-lowered, and fourth-order scalar/potential are
/// shell-resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbFixedDensityElectronicComponentSet {
    pub eeht: GxtbFixedDensityAoComponent,
    /// Static local-centered H1 matrix returned by the released H0 owner.
    pub eh1_static: GxtbFixedDensityAoComponent,
    pub eacp: GxtbFixedDensityAoComponent,
    pub e1: GxtbFixedDensityAoComponent,
    pub e2: GxtbFixedDensityAoComponent,
    pub espin: GxtbFixedDensityAoComponent,
    pub eaes: GxtbFixedDensityAoComponent,
    pub e3: GxtbFixedDensityAoComponent,
    pub e4: GxtbFixedDensityAoComponent,
    pub emfx: GxtbFixedDensityAoComponent,
    pub eofx: GxtbFixedDensityAoComponent,
    pub ekfock: GxtbFixedDensityAoComponent,
    pub total_energy_without_combined_exchange: Real,
    pub total_energy: Real,
    pub total_fock: Vec<Array2<Real>>,
}

/// Named finite g-xTB classical energy subtotal.
///
/// Main-text Eq. 13 / SI Eq. 15 separates the frozen atomic increment and
/// charge-dependent repulsion from the density-dependent SCF terms. The public
/// calculator also evaluates only non-SCF dispersion/interactions at this
/// boundary; the accepted-density D4 summary is recovered separately from the
/// wavefunction state. Keeping the scalars named prevents fixture tests from
/// inferring component meaning from one anonymous subtotal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbClassicalEnergyComponents {
    /// Main-text Eq. 13 / SI Eq. 15 frozen-core atomic increment.
    pub atomic_increment_energy: Real,
    /// SI Sec. 1.6 charge-dependent g-xTB repulsion from the finite pre-SCF
    /// charge state. This is not the later SCF `wfn%qat` charge-state
    /// contribution captured by the isolated binary `get_energy` fixture.
    pub repulsion_energy: Real,
    /// Non-SCF D4 hook contribution. In g-xTB this is the charge-independent
    /// ATM path; the full printed D4 summary replays the accepted-density pair
    /// term separately.
    pub dispersion_energy: Real,
    /// Additional calculator-owned non-SCF interaction contribution.
    pub interaction_energy: Real,
    /// Sum of the named finite classical components.
    pub total_energy: Real,
}

impl GxtbClassicalEnergyComponents {
    pub fn new(
        atomic_increment_energy: Real,
        repulsion_energy: Real,
        dispersion_energy: Real,
        interaction_energy: Real,
    ) -> Result<Self> {
        for (label, value) in [
            ("atomic increment", atomic_increment_energy),
            ("repulsion", repulsion_energy),
            ("dispersion", dispersion_energy),
            ("interaction", interaction_energy),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB classical {label} energy is non-finite: {value}"
                )));
            }
        }
        let total_energy =
            atomic_increment_energy + repulsion_energy + dispersion_energy + interaction_energy;
        if !total_energy.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB classical total energy is non-finite: {total_energy}"
            )));
        }

        Ok(Self {
            atomic_increment_energy,
            repulsion_energy,
            dispersion_energy,
            interaction_energy,
            total_energy,
        })
    }
}

/// Energy components from contracting the paper-level one-electron matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneElectronEnergy {
    /// `E_EHT = Tr(H_EHT o P)` from SI Sec. 1.7 Eq. 63.
    pub e_eht: Real,
    /// `E_H1_aniso = Tr(H_H1_aniso o P)` from the recovered binary H0 addend.
    pub e_h1_anisotropy: Real,
    /// `E_ACP = Tr(H_ACP o P)` from SI Sec. 1.8 Eq. 75c.
    pub e_acp: Real,
    /// Combined one-electron contribution `E_EHT + E_H1_aniso + E_ACP`.
    pub total: Real,
}

impl Hamiltonian {
    /// Contract `H_EHT`, recovered H1-anisotropy, and `H_ACP` with an AO density matrix.
    ///
    /// The SI writes one-electron energies as Hadamard trace contractions,
    /// `Tr(H o P)`.  This helper keeps the Eq. 15 components and the recovered
    /// binary-only H0 anisotropy surface visible while returning their combined
    /// one-electron contribution for later SCF wiring.
    pub fn energy(&self, density: ArrayView2<'_, Real>) -> Result<OneElectronEnergy> {
        if self.h_eht.dim() != self.hamiltonian.dim()
            || self.h_h1_anisotropy.dim() != self.hamiltonian.dim()
            || self.h_acp.dim() != self.hamiltonian.dim()
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron component dimensions H_EHT={:?}, H_H1_aniso={:?}, H_ACP={:?} do not match Hamiltonian dimensions {:?}",
                self.h_eht.dim(),
                self.h_h1_anisotropy.dim(),
                self.h_acp.dim(),
                self.hamiltonian.dim()
            )));
        }
        if density.dim() != self.hamiltonian.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron density dimensions {:?} do not match Hamiltonian dimensions {:?}",
                density.dim(),
                self.hamiltonian.dim()
            )));
        }
        if !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB one-electron density contains non-finite values".to_string(),
            ));
        }

        let e_eht = hadamard_trace(self.h_eht.view(), density);
        let e_h1_anisotropy = hadamard_trace(self.h_h1_anisotropy.view(), density);
        let e_acp = hadamard_trace(self.h_acp.view(), density);
        Ok(OneElectronEnergy {
            e_eht,
            e_h1_anisotropy,
            e_acp,
            total: e_eht + e_h1_anisotropy + e_acp,
        })
    }
}

fn hadamard_trace(matrix: ArrayView2<'_, Real>, density: ArrayView2<'_, Real>) -> Real {
    matrix
        .iter()
        .zip(density.iter())
        .map(|(matrix, density)| matrix * density)
        .sum()
}

/// g-xTB model shell for a fixed element sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    atom_map: AtomMap,
    eeqbc2025: Eeqbc2025Model,
    eeqbc2025_parameters: Eeqbc2025Parameters,
    eeqbc_fragment: Option<EeqbcFragmentModel>,
    local_response: Option<super::LocalResponseTable>,
    gamma_exchange_truncation: Option<super::GammaExchangeTruncation>,
    repulsion: RepulsionModel,
}

/// Shape-checked wrapper around [`hadamard_trace`] for the fixed-density
/// component boundary, where the operand shapes are caller-supplied.
fn gxtb_matrix_dot(lhs: &Array2<Real>, rhs: &Array2<Real>) -> Result<Real> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-density matrix dot shape mismatch: lhs {:?}, rhs {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }
    Ok(hadamard_trace(lhs.view(), rhs.view()))
}

fn gxtb_total_density(density: &[Array2<Real>], nao: usize) -> Result<Array2<Real>> {
    if density.is_empty() {
        return Err(Error::InvalidInput(
            "g-xTB fixed-density component set needs at least one density channel".to_string(),
        ));
    }
    let mut total = Array2::<Real>::zeros((nao, nao));
    for (ich, channel) in density.iter().enumerate() {
        if channel.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density channel {ich} has shape {:?}, expected ({nao}, {nao})",
                channel.dim()
            )));
        }
        total += channel;
    }
    Ok(total)
}

fn gxtb_actual_charge_focks(charge_fock: &Array2<Real>, nspin: usize) -> Vec<Array2<Real>> {
    if nspin >= 2 {
        // Final/exposed component Focks are density derivatives with respect to
        // each spin density, not the half-scaled pre-diagonalization matrices
        // used by the unrestricted eigensolver staging.
        vec![charge_fock.clone(), charge_fock.clone()]
    } else {
        vec![charge_fock.clone()]
    }
}

fn gxtb_actual_magnetization_focks(
    magnetization_fock: &Array2<Real>,
    nspin: usize,
) -> Vec<Array2<Real>> {
    if nspin >= 2 {
        // Rust stores the magnetization channel as charge magnetization,
        // m = q_alpha - q_beta = population_beta - population_alpha.
        // Therefore dE/dP_alpha is the overlap-lowered magnetization Fock and
        // dE/dP_beta has the opposite sign.  No extra 1/2 belongs here; the
        // 1/2 appears only in the solver's charge/magnet pre-diagonalization
        // staging and is compensated at the eigenvalue boundary.
        vec![
            magnetization_fock.clone(),
            magnetization_fock.mapv(|value| -value),
        ]
    } else {
        vec![Array2::zeros(magnetization_fock.dim())]
    }
}

fn gxtb_actual_one_electron_focks(matrix: &Array2<Real>, nspin: usize) -> Vec<Array2<Real>> {
    if nspin >= 2 {
        vec![matrix.clone(), matrix.clone()]
    } else {
        vec![matrix.clone()]
    }
}

fn gxtb_lift_shell_potential_to_ao(
    basis: &BasisSet,
    prepared_shell: &Array1<Real>,
) -> Array1<Real> {
    assert_eq!(
        prepared_shell.len(),
        basis.nsh,
        "g-xTB prepared shell potential length mismatch"
    );
    assert_eq!(
        basis.iao_sh.len(),
        basis.nsh,
        "g-xTB shell AO-offset map length mismatch"
    );
    assert_eq!(
        basis.nao_sh.len(),
        basis.nsh,
        "g-xTB shell AO-count map length mismatch"
    );
    let mut ao_potential = Array1::<Real>::zeros(basis.nao());
    for ish in 0..basis.nsh {
        let start = basis.iao_sh[ish];
        let nbf = basis.nao_sh[ish];
        assert!(
            start + nbf <= ao_potential.len(),
            "g-xTB shell {ish} AO range {start}..{} exceeds {} basis functions",
            start + nbf,
            ao_potential.len()
        );
        for local in 0..nbf {
            let iao = start + local;
            ao_potential[iao] = prepared_shell[ish];
        }
    }
    ao_potential
}

fn gxtb_mirror_upper_to_lower(matrix: &mut Array2<Real>) {
    let (rows, cols) = matrix.dim();
    assert_eq!(rows, cols, "g-xTB Fock matrix must be square");
    for row in 0..rows {
        for col in row + 1..rows {
            matrix[[col, row]] = matrix[[row, col]];
        }
    }
}

fn gxtb_component_fock_from_scratch(
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    potential: &ScfPotentialScratch,
    ispin: usize,
) -> Array2<Real> {
    let nao = basis.nao();
    let mut prepared = potential.clone();
    prepare_shell_potential_for_fock(&mut prepared, basis, structure);
    let zero_h0 = Array2::<Real>::zeros((nao, nao));
    let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
    let mut fock = Array2::<Real>::zeros((nao, nao));
    build_restricted_fock_upper_from_scratch_integrals_cached(
        &mut fock,
        &zero_h0,
        &integrals.overlap,
        &prepared,
        basis,
        ispin,
        1.0,
        integrals,
        &sparse_cache,
    );
    gxtb_mirror_upper_to_lower(&mut fock);
    fock
}

fn gxtb_scalar_component(
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    energy: Real,
    atom_potential: Array1<Real>,
    shell_potential: Array1<Real>,
    nspin: usize,
) -> Result<GxtbFixedDensityAoComponent> {
    let (prepared_shell_potential, ao_potential, charge_fock) =
        gxtb_atom_shell_overlap_potential_to_fock(
            structure,
            basis,
            integrals.overlap.view(),
            atom_potential.view(),
            shell_potential.view(),
        )?;
    Ok(GxtbFixedDensityAoComponent {
        energy,
        atom_potential,
        shell_potential,
        prepared_shell_potential,
        ao_potential,
        dipole_potential: Array2::zeros((3, structure.natoms)),
        quadrupole_potential_internal: Array2::zeros((6, structure.natoms)),
        fock: gxtb_actual_charge_focks(&charge_fock, nspin),
    })
}

fn gxtb_component_from_scratch(
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    energy: Real,
    potential: &ScfPotentialScratch,
    ispin: usize,
    nspin: usize,
    charge_like: bool,
) -> GxtbFixedDensityAoComponent {
    let mut prepared = potential.clone();
    prepare_shell_potential_for_fock(&mut prepared, basis, structure);
    let raw_shell = potential.vsh.column(ispin).to_owned();
    let prepared_shell = prepared.vsh.column(ispin).to_owned();
    let ao_potential = gxtb_lift_shell_potential_to_ao(basis, &prepared_shell);
    let base_fock = gxtb_component_fock_from_scratch(structure, basis, integrals, potential, ispin);
    let fock = if charge_like {
        gxtb_actual_charge_focks(&base_fock, nspin)
    } else {
        gxtb_actual_magnetization_focks(&base_fock, nspin)
    };
    GxtbFixedDensityAoComponent {
        energy,
        atom_potential: potential.vat.column(ispin).to_owned(),
        shell_potential: raw_shell,
        prepared_shell_potential: prepared_shell,
        ao_potential,
        dipole_potential: potential.vdp.index_axis(ndarray::Axis(2), ispin).to_owned(),
        quadrupole_potential_internal: potential.vqp.index_axis(ndarray::Axis(2), ispin).to_owned(),
        fock,
    }
}

fn gxtb_fock_only_component(
    structure: &Structure,
    basis: &BasisSet,
    energy: Real,
    fock: Vec<Array2<Real>>,
) -> GxtbFixedDensityAoComponent {
    GxtbFixedDensityAoComponent {
        energy,
        atom_potential: Array1::zeros(structure.natoms),
        shell_potential: Array1::zeros(basis.nsh),
        prepared_shell_potential: Array1::zeros(basis.nsh),
        ao_potential: Array1::zeros(basis.nao()),
        dipole_potential: Array2::zeros((3, structure.natoms)),
        quadrupole_potential_internal: Array2::zeros((6, structure.natoms)),
        fock,
    }
}

fn gxtb_sum_component_focks(
    components: &[&GxtbFixedDensityAoComponent],
    nspin: usize,
    nao: usize,
) -> Vec<Array2<Real>> {
    let spin_channels = nspin.max(1);
    let mut total = (0..spin_channels)
        .map(|_| Array2::<Real>::zeros((nao, nao)))
        .collect::<Vec<_>>();
    for component in components {
        assert_eq!(
            component.fock.len(),
            spin_channels,
            "g-xTB component has the wrong number of Fock spin channels"
        );
        for ispin in 0..spin_channels {
            total[ispin] += &component.fock[ispin];
        }
    }
    total
}

impl Model {
    pub fn from_gxtb_tables(structure: &Structure) -> Result<Self> {
        // Production g-xTB binary parity uses the closed ARM64/x64 EEQBC2025
        // scalar helper tables (`gxtb_2025`). Live LLDB water probes feed
        // q-vSZP with O/H charges ≈ −0.3334 / +0.1667, which reproduce the
        // binary normal/H0 `get_qeff` callbacks and the frozen Molden / get_kfock
        // SCF overlap. Open `multicharge_2025` (upstream `.eeq` multicharge table)
        // remains available via `from_gxtb_tables_with_eeqbc_parameters` for
        // multicharge-reference tests only — it is not the binary SCF S owner.
        Self::from_gxtb_tables_with_eeqbc_parameters(structure, Eeqbc2025Parameters::gxtb_2025())
    }

    /// Build the g-xTB model with an explicit EEQBC parameter producer.
    ///
    /// This is a recovery/diagnostic constructor, not a new theory variant:
    /// the one-electron H0/ACP objects are unchanged, but the pre-SCF
    /// q-vSZP/H0/ACP handoff depends on the EEQBC charge producer.  Use
    /// `Eeqbc2025Parameters::multicharge_2025()` only for open multicharge
    /// reference parity; production binary S/H0 qeff fixtures require
    /// `gxtb_2025()`.
    pub fn from_gxtb_tables_with_eeqbc_parameters(
        structure: &Structure,
        eeqbc2025_parameters: Eeqbc2025Parameters,
    ) -> Result<Self> {
        let atom_map = AtomMap::from_structure(structure)?;
        let eeqbc2025 = Eeqbc2025Model::from_structure(structure)?;
        let repulsion =
            RepulsionModel::from_gxtb_tables_for_elements(atom_map.unique_atomic_numbers())?;
        repulsion.validate_atom_map(&atom_map)?;
        Ok(Self {
            atom_map,
            eeqbc2025,
            eeqbc2025_parameters,
            eeqbc_fragment: None,
            local_response: None,
            gamma_exchange_truncation: None,
            repulsion,
        })
    }

    /// Select the continuous EEQBC-Fragment preprocessing prototype.
    ///
    /// The supplied sectors define integer isolated-fragment charge states.
    /// Charge exchange between sectors follows the geometry-dependent capacity
    /// graph. All basis, one-electron, SCF and response products retain this source.
    pub fn from_gxtb_tables_with_eeqbc_fragment(
        structure: &Structure,
        spec: EeqbcFragmentSpec,
    ) -> Result<Self> {
        let mut model = Self::from_gxtb_tables(structure)?;
        model.eeqbc_fragment = Some(EeqbcFragmentModel::from_structure(structure, spec)?);
        Ok(model)
    }

    /// Reconstruct the charge producer retained by an immutable prepared graph.
    pub(crate) fn from_prepared_source(
        structure: &Structure,
        prepared: &PreparedSystem,
    ) -> Result<Self> {
        let mut model = match prepared.eeqbc_fragment_spec.as_ref() {
            Some(spec) => Self::from_gxtb_tables_with_eeqbc_fragment(structure, spec.clone())?,
            None => Self::from_gxtb_tables(structure)?,
        };
        model.local_response = prepared.local_response_table.clone();
        model.gamma_exchange_truncation = prepared.gamma_exchange_truncation;
        Ok(model)
    }

    /// Select a fixed atom-local angular residual on this model. Basis and
    /// element compatibility are checked when the density owner is prepared.
    pub fn with_local_response(mut self, table: super::LocalResponseTable) -> Self {
        self.local_response = Some(table);
        self
    }

    pub(crate) fn set_local_response(&mut self, table: Option<super::LocalResponseTable>) {
        self.local_response = table;
    }

    #[cfg(feature="webgpu")]
    pub(crate) fn exchange_truncation(&self)->Option<super::GammaExchangeTruncation> { self.gamma_exchange_truncation }

    pub(crate) fn set_gamma_exchange_truncation(&mut self, radii: Option<super::GammaExchangeTruncation>) {
        self.gamma_exchange_truncation = radii;
    }

    pub fn from_repulsion_model(structure: &Structure, repulsion: RepulsionModel) -> Result<Self> {
        let atom_map = AtomMap::from_structure(structure)?;
        let eeqbc2025 = Eeqbc2025Model::from_structure(structure)?;
        repulsion.validate_atom_map(&atom_map)?;
        Ok(Self {
            atom_map,
            eeqbc2025,
            // Match production binary qeff / SCF-S ownership; see `from_gxtb_tables`.
            eeqbc2025_parameters: Eeqbc2025Parameters::gxtb_2025(),
            eeqbc_fragment: None,
            local_response: None,
            gamma_exchange_truncation: None,
            repulsion,
        })
    }

    pub fn new_cache(&self) -> RuntimeCache {
        RuntimeCache::new(self.atom_map.natoms())
    }

    /// Prepare g-xTB pre-SCF components with production defaults.
    ///
    /// This is the public component boundary for both finite and explicit-image
    /// periodic calculations.  The sequence follows the paper-defined dependency
    /// graph rather than a decompiler shortcut:
    ///
    /// 1. build a shared lattice-image policy;
    /// 2. solve EEQBC2025 charges for the requested total charge;
    /// 3. compute the q-vSZP, internal H0/TB/repulsion/MFX, and D4S-rev CN
    ///    channels from their dedicated source-backed producers;
    /// 4. lower separate H0-adapted and ACP-descriptor q-vSZP bases;
    /// 5. assemble SI Eq. 15 one-electron components `H_EHT + H_ACP`;
    /// 6. evaluate the SI Eq. 15 atomic increment and SI Sec. 1.6 g-xTB
    ///    charge-dependent repulsion from the solved EEQBC state.
    pub fn prepare_pre_scf_components_with_gxtb_defaults(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            structure,
            total_charge,
            ResponseLevel::NuclearDerivatives,
        )
    }

    /// Prepare g-xTB pre-SCF components with an explicit derivative capability.
    pub fn prepare_pre_scf_components_with_gxtb_defaults_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: ResponseLevel,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
            structure,
            total_charge,
            derivative_capability,
            PreparationScope::FullLedger,
        )
    }

    /// Build only the q-vSZP descriptor basis for a structure without assembling
    /// H0, ACP, or SCF integrals.
    pub(crate) fn descriptor_basis_for_structure(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<BasisSet> {
        self.atom_map.validate_structure(structure)?;
        let translations = if structure.periodic == PeriodicBoundary::None {
            Array2::zeros((1, 3))
        } else {
            gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?
        };
        let positions = self.positions_from_structure(structure)?;
        let mut cache = self.new_cache();
        self.solve_eeqbc2025_for_structure(
            structure,
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge,
            },
            &mut cache,
        )?;
        let (state, _) = self.pre_scf_state_from_solved_eeqbc_with_derivative_capability(
            structure,
            translations.view(),
            &cache,
            ResponseLevel::Energy,
        )?;
        self.qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &state)
    }

    /// Prepare only the quantities owned by the live calculator/SCF runtime.
    pub(crate) fn prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: ResponseLevel,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
            structure,
            total_charge,
            derivative_capability,
            PreparationScope::RuntimeCompact,
        )
    }

    /// Prepare runtime pre-SCF components according to the active execution policy.
    ///
    /// When finite WebGPU one-electron preparation (`WebGpuF32Required`) is paired with
    /// a WebGPU SCF policy, the host-side `H_EHT`, `H_H1`, and `H_ACP` matrices are
    /// skipped during `prepare()`, avoiding redundant $O(N_{\text{AO}}^3)$ CPU work and
    /// $24 N_{\text{AO}}^2$ bytes of temporary host RAM.
    pub(crate) fn prepare_runtime_pre_scf_components_for_execution(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: ResponseLevel,
        execution: &super::scf::ExecutionPolicy,
    ) -> Result<PreparedSystem> {
        let retention = if cfg!(feature = "webgpu")
            && structure.periodic == PeriodicBoundary::None
            && execution.one_electron == super::scf::OneElectronPolicy::WebGpuF32Required
            && execution.scf != super::scf::IterationPolicy::CpuF64
            && execution.scf != super::scf::IterationPolicy::WebGpuF32WithCpuFallback
        {
            if execution.scf == super::scf::IterationPolicy::MeasuredCrossover {
                PreparationScope::RuntimeDeviceOneElectronCrossover
            } else {
                PreparationScope::RuntimeDeviceOneElectronRequired
            }
        } else if cfg!(feature = "webgpu")
            && structure.periodic == PeriodicBoundary::None
            && execution.one_electron == super::scf::OneElectronPolicy::MeasuredCrossover
            && matches!(
                execution.scf,
                super::scf::IterationPolicy::WebGpuF32Required
                    | super::scf::IterationPolicy::WebGpuF32FusedHybridRequired
                    | super::scf::IterationPolicy::WebGpuF32FusedHybridOverlapRequired
                    | super::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired
                    | super::scf::IterationPolicy::WebGpuF32ResidentScfRequired
                    | super::scf::IterationPolicy::MeasuredCrossover
            )
        {
            PreparationScope::RuntimeDeviceOneElectronCrossover
        } else {
            PreparationScope::RuntimeCompact
        };
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
            structure,
            total_charge,
            derivative_capability,
            retention,
        )
    }

    fn prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: ResponseLevel,
        retention: PreparationScope,
    ) -> Result<PreparedSystem> {
        if let Some(radii) = self.gamma_exchange_truncation {
            radii.validate_cell(structure)?;
        }
        let translations = if structure.periodic == PeriodicBoundary::None {
            Array2::zeros((1, 3))
        } else {
            gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?
        };
        self.prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
            structure,
            total_charge,
            translations.view(),
            derivative_capability,
            retention,
            #[cfg(feature = "webgpu")]
            None,
        )
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn prepare_resident_pre_scf_components(
        &self,
        structure: &Structure,
        derivative_capability: ResponseLevel,
        context: &crate::scf::f32_native::WebGpuContext,
    ) -> Result<PreparedSystem> {
        if self.eeqbc_fragment.is_some() {
            return Err(Error::InvalidInput(
                "EEQBC-Fragment preparation currently requires CPU f64; the resident GPU charge-response source is unavailable".into(),
            ));
        }
        let translations = match structure.periodic {
            PeriodicBoundary::None => Array2::zeros((1, 3)),
            PeriodicBoundary::Bulk => {
                self.gamma_exchange_truncation.ok_or_else(|| Error::InvalidInput(
                    "resident Gamma preparation requires explicit fixed exchange radii".into(),
                ))?.validate_cell(structure)?;
                // Descriptor sums use the same image support as the CPU owner.
                // Integral and ACP producers retain their complete Gaussian
                // image support before contracting matrix products.
                gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?
            }
            _ => return Err(Error::InvalidInput(
                "resident preparation supports finite or bulk Gamma-point structures".into(),
            )),
        };
        self.prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
            structure,
            structure.total_charge,
            translations.view(),
            derivative_capability,
            PreparationScope::RuntimeCompact,
            Some(context),
        )
    }

    /// Prepare finite-molecule pre-SCF g-xTB components with production defaults.
    ///
    /// This compatibility wrapper remains strict: it rejects periodic structures
    /// so callers cannot accidentally use a zero-only image set for a periodic
    /// system.  Use [`Self::prepare_pre_scf_components_with_gxtb_defaults`] or
    /// [`Self::prepare_periodic_pre_scf_components_with_gxtb_defaults`] for PBC.
    pub fn prepare_finite_pre_scf_components_with_gxtb_defaults(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<PreparedSystem> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic != PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "finite g-xTB pre-SCF preparation cannot be used for periodic structures; use the periodic/default explicit-image constructor".to_string(),
            ));
        }
        let translations = Array2::zeros((1, 3));
        self.prepare_pre_scf_components_with_explicit_translations(
            structure,
            total_charge,
            translations.view(),
        )
    }

    /// Prepare periodic g-xTB pre-SCF components with production defaults.
    ///
    /// This is the periodic unrestricted calculator substrate requested by the
    /// recovery checklist: it routes one explicit lattice-image set through
    /// EEQBC, q-vSZP CN, internal CN, D4S-rev CN, repulsion, q-vSZP basis
    /// lowering, ACP, EHT, and later spin/MFX consumers.
    pub fn prepare_periodic_pre_scf_components_with_gxtb_defaults(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<PreparedSystem> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "periodic g-xTB pre-SCF preparation requires a periodic structure".to_string(),
            ));
        }
        let translations = gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?;
        self.prepare_pre_scf_components_with_explicit_translations(
            structure,
            total_charge,
            translations.view(),
        )
    }

    /// Recover the q-vSZP/H0 source generator with production defaults.
    ///
    /// This wraps the binary-relevant pre-SCF dependency graph into one explicit
    /// object: EEQBC charges, separate q-vSZP/internal CN channels, normal and
    /// H0-scaled effective charges, H0-adapted q-vSZP basis construction, the
    /// CN-shifted shell energies, and the `H_EHT + H_ACP` AO matrix boundary.
    #[cfg(feature = "gxtb-audit")]
    pub fn qvszp_h0_source_generator_with_gxtb_defaults(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<QvszpH0GeneratorOutput> {
        let translations = if structure.periodic == PeriodicBoundary::None {
            Array2::zeros((1, 3))
        } else {
            gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?
        };
        self.qvszp_h0_source_generator_with_explicit_translations(
            structure,
            total_charge,
            translations.view(),
        )
    }

    /// Recover the q-vSZP/H0 source generator for a caller-supplied image set.
    #[cfg(feature = "gxtb-audit")]
    pub fn qvszp_h0_source_generator_with_explicit_translations(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
    ) -> Result<QvszpH0GeneratorOutput> {
        let prepared = self.prepare_pre_scf_components_with_explicit_translations(
            structure,
            total_charge,
            translations,
        )?;
        let qvszp_basis =
            self.qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &prepared.state)?;
        let h0 = CoreHamiltonian::new_gxtb(structure, &prepared.h0_basis)?;
        let h0_shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(
            &h0,
            &prepared.h0_basis,
            structure,
            &prepared.state,
        )?;

        Ok(QvszpH0GeneratorOutput {
            state: prepared.state,
            qvszp_basis,
            h0_basis: prepared.h0_basis,
            acp_basis: prepared.acp_basis,
            integrals: prepared.integrals,
            scf_integrals: prepared.scf_integrals,
            h0_shell_selfenergy,
            one_electron: prepared.one_electron,
        })
    }

    /// Replay the one-electron q-vSZP/H0/ACP source at fixed geometry and CNs.
    ///
    /// The live calculator builds `H_EHT + H_ACP` from the pre-SCF EEQBC state.
    /// Static x64 call-path recovery confirms that `scf_` initializes q-vSZP,
    /// overlap/H0, and ACP before the SCF loop and then iterates Fock/potential
    /// updates without calling the one-electron producers again.  Therefore this
    /// helper is a fixed-source replay surface, not a live dynamic-basis update.
    ///
    /// The two charge vectors are intentionally separate: SI Sec. 1.2 Eq. 28 has
    /// an ordinary q-vSZP charge channel `q_A` and a `q_A^EEQBC` CN-charge product
    /// channel.  The production binary feeds the solved EEQBC vector to both;
    /// accepted-density audits can now vary each source independently.
    #[cfg(feature = "gxtb-audit")]
    pub fn one_electron_response_replay_from_charge_sources(
        &self,
        structure: &Structure,
        template_state: &AtomicEnvironment,
        qvszp_charges: &[Real],
        eeqbc_descriptor_charges: &[Real],
        source: OneElectronResponseSource,
    ) -> Result<OneElectronResponse> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(template_state)?;
        validate_atom_vector(
            "one-electron response q-vSZP q_A charges",
            qvszp_charges,
            self.atom_map.natoms(),
        )?;
        validate_atom_vector(
            "one-electron response q_A^EEQBC descriptor charges",
            eeqbc_descriptor_charges,
            self.atom_map.natoms(),
        )?;

        let state = self.pre_scf_state(
            template_state.positions(),
            template_state.translations(),
            CoordinationView {
                eeqbc: template_state.coordination_numbers().eeqbc(),
                qvszp: template_state.coordination_numbers().qvszp(),
                internal: template_state.coordination_numbers().internal(),
                d4s_rev: template_state.coordination_numbers().d4s_rev(),
            },
            qvszp_charges,
            eeqbc_descriptor_charges,
        )?;
        let h0_basis =
            self.h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &state)?;
        let acp_basis = self
            .qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &state)?;
        let integrals = build_integral_bundle_for_structure(&h0_basis, structure)?;
        let scf_integrals = build_integral_bundle_for_structure(&acp_basis, structure)?;
        let translations = state.translations().to_owned();
        let one_electron = self.hamiltonian_with_images(
            structure,
            &h0_basis,
            integrals.clone(),
            &acp_basis,
            &state,
            translations.view(),
        )?;

        Ok(OneElectronResponse {
            source,
            state,
            h0_basis,
            acp_basis,
            integrals,
            scf_integrals,
            one_electron,
        })
    }

    /// Replay the one-electron source by feeding the same atom-charge vector to
    /// both q-vSZP descriptor charge channels.
    #[cfg(feature = "gxtb-audit")]
    pub fn one_electron_response_replay_from_atom_charges(
        &self,
        structure: &Structure,
        template_state: &AtomicEnvironment,
        atom_charges: &[Real],
        source: OneElectronResponseSource,
    ) -> Result<OneElectronResponse> {
        self.one_electron_response_replay_from_charge_sources(
            structure,
            template_state,
            atom_charges,
            atom_charges,
            source,
        )
    }

    /// Replay the one-electron source using the accepted SCF atom-charge vector.
    #[cfg(feature = "gxtb-audit")]
    pub fn one_electron_response_replay_from_wavefunction(
        &self,
        structure: &Structure,
        template_state: &AtomicEnvironment,
        wfn: &ElectronicState,
    ) -> Result<OneElectronResponse> {
        let atom_charges = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB accepted-density one-electron replay requires atom charges".to_string(),
            )
        })?;
        let atom_charges = atom_charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB accepted atom-charge array is not contiguous".to_string())
        })?;
        self.one_electron_response_replay_from_atom_charges(
            structure,
            template_state,
            atom_charges,
            OneElectronResponseSource::AcceptedDensityMullikenAtomCharges,
        )
    }

    /// Replay q-vSZP one-electron response with separate `q_A` and
    /// `q_A^EEQBC` accepted-density substitutions.
    ///
    /// This is the source-split comparison requested after dynamic rebasing was
    /// rejected by the binary call path.  The returned order is stable:
    /// q-vSZP charge only, EEQBC descriptor charge only, then both channels.
    #[cfg(feature = "gxtb-audit")]
    pub fn one_electron_response_replay_charge_source_split_from_wavefunction(
        &self,
        structure: &Structure,
        template_state: &AtomicEnvironment,
        wfn: &ElectronicState,
    ) -> Result<Vec<OneElectronResponse>> {
        let atom_charges = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB accepted-density one-electron source split requires atom charges"
                    .to_string(),
            )
        })?;
        let atom_charges = atom_charges.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB accepted atom-charge array is not contiguous for source split".to_string(),
            )
        })?;

        Ok(vec![
            self.one_electron_response_replay_from_charge_sources(
                structure,
                template_state,
                atom_charges,
                template_state.eeqbc_charges(),
                OneElectronResponseSource::AcceptedDensityQvszpChargeOnly,
            )?,
            self.one_electron_response_replay_from_charge_sources(
                structure,
                template_state,
                template_state.qvszp_charges(),
                atom_charges,
                OneElectronResponseSource::AcceptedDensityEeqbcDescriptorChargeOnly,
            )?,
            self.one_electron_response_replay_from_charge_sources(
                structure,
                template_state,
                atom_charges,
                atom_charges,
                OneElectronResponseSource::AcceptedDensityMullikenAtomCharges,
            )?,
        ])
    }

    /// Prepare g-xTB pre-SCF components for a caller-supplied image set.
    ///
    /// The caller owns the periodic truncation policy; this method only enforces
    /// that every paper-defined pre-SCF producer receives the same translations.
    pub fn prepare_pre_scf_components_with_explicit_translations(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_explicit_translations_for_capability(
            structure,
            total_charge,
            translations,
            ResponseLevel::NuclearDerivatives,
        )
    }

    /// Prepare g-xTB pre-SCF components for an image set and derivative capability.
    pub fn prepare_pre_scf_components_with_explicit_translations_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
        derivative_capability: ResponseLevel,
    ) -> Result<PreparedSystem> {
        self.prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
            structure,
            total_charge,
            translations,
            derivative_capability,
            PreparationScope::FullLedger,
            #[cfg(feature = "webgpu")]
            None,
        )
    }

    fn prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
        derivative_capability: ResponseLevel,
        retention: PreparationScope,
        #[cfg(feature = "webgpu")] webgpu: Option<
            &crate::scf::f32_native::WebGpuContext,
        >,
    ) -> Result<PreparedSystem> {
        #[cfg(feature = "runtime-diagnostics")]
        let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_PRESCF_TIMING").is_some();
        #[cfg(feature = "runtime-diagnostics")]
        let total_started = collect_timing.then(Instant::now);
        #[cfg(feature = "runtime-diagnostics")]
        let mut stage_started = collect_timing.then(Instant::now);
        #[cfg(feature = "runtime-diagnostics")]
        macro_rules! mark_stage {
            ($name:literal) => {
                if let Some(started) = stage_started.replace(Instant::now()) {
                    eprintln!(
                        "DBG_GXTB_PRESCF_TIMING name={} total_ms={:.3}",
                        $name,
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
            };
        }
        #[cfg(not(feature = "runtime-diagnostics"))]
        macro_rules! mark_stage {
            ($name:literal) => {};
        }
        self.atom_map.validate_structure(structure)?;
        if !total_charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB pre-SCF total charge must be finite, got {total_charge}"
            )));
        }
        if translations.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB pre-SCF translations must have 3 columns, got {}",
                translations.ncols()
            )));
        }
        if !translations.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB pre-SCF translations contain non-finite values".to_string(),
            ));
        }

        let positions = self.positions_from_structure(structure)?;
        let translations = translations.to_owned();
        let mut cache = self.new_cache();
        self.solve_eeqbc2025_for_structure(
            structure,
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge,
            },
            &mut cache,
        )?;
        mark_stage!("eeqbc");
        let (state, internal_coordination_derivatives) = self
            .pre_scf_state_from_solved_eeqbc_with_derivative_capability(
                structure,
                translations.view(),
                &cache,
                derivative_capability,
            )?;
        mark_stage!("descriptor_state");
        let h0_basis =
            self.h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &state)?;
        let acp_basis = self
            .qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(structure, &state)?;
        mark_stage!("dual_bases");
        #[cfg(feature = "webgpu")]
        let mut device_one_electron = None;
        #[cfg(feature = "webgpu")]
        let device_acp_source = if webgpu.is_some() {
            // Only derivative consumers require the host ACP source. The
            // forward H0 and all SCF integrals remain GPU-produced.
            if derivative_capability != ResponseLevel::Energy {
                Some(
                    AcpModel::new(AcpParameters::from_gxtb_tables())?.projector_source(
                        structure,
                        &acp_basis,
                        state.coordination_numbers().internal(),
                    )?,
                )
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(not(feature = "webgpu"))]
        let device_acp_source = None;
        let device_geometry: Option<()> = {
            #[cfg(feature = "webgpu")]
            {
                if let Some(context) = webgpu {
                    let buffers = if structure.periodic == PeriodicBoundary::Bulk {
                        context.prepare_periodic_one_electron_f32(self, structure, &state, &h0_basis, &acp_basis)?
                    } else {
                        context.gxtb_prepared_one_electron_buffers_f32(structure, &state, &h0_basis, &acp_basis)?
                    };
                    device_one_electron = Some(buffers);
                    Some(())
                } else {
                    None
                }
            }
            #[cfg(not(feature = "webgpu"))]
            {
                None
            }
        };
        let (integrals, scf_integrals, acp_source, one_electron) = if device_geometry.is_some() {
            let acp_source = device_acp_source;
            mark_stage!("device_one_electron");
            // Host matrix storage is materialized only for explicit CPU consumers.
            (
                HamiltonianIntegrals::empty(),
                HamiltonianIntegrals::empty(),
                acp_source,
                Hamiltonian {
                    h_eht: Array2::zeros((0, 0)),
                    h_h1_anisotropy: Array2::zeros((0, 0)),
                    h_acp: Array2::zeros((0, 0)),
                    hamiltonian: Array2::zeros((0, 0)),
                },
            )
        } else if retention.skips_host_one_electron(acp_basis.nao(), structure.periodic) {
            let scf_integrals = build_integral_bundle_for_structure(&acp_basis, structure)?;
            mark_stage!("scf_integrals");
            let acp_source = Some(
                AcpModel::new(AcpParameters::from_gxtb_tables())?.projector_source(
                    structure,
                    &acp_basis,
                    state.coordination_numbers().internal(),
                )?,
            );
            mark_stage!("acp_source");
            (
                HamiltonianIntegrals::empty(),
                scf_integrals,
                acp_source,
                Hamiltonian {
                    h_eht: Array2::zeros((0, 0)),
                    h_h1_anisotropy: Array2::zeros((0, 0)),
                    h_acp: Array2::zeros((0, 0)),
                    hamiltonian: Array2::zeros((0, 0)),
                },
            )
        } else {
            // H_EHT and its H0 overlap share one canonical producer. Public audit
            // preparation retains the full periodic H0 multipole ledger. Runtime
            // preparation owns only H_EHT, so evaluating H0-basis dipole and
            // quadrupole recurrences there would be dead work.
            let h0 = CoreHamiltonian::new_gxtb(structure, &h0_basis)?;
            let shell_selfenergy =
                gxtb_h0_shell_selfenergy_from_internal_cn(&h0, &h0_basis, structure, &state)?;

            // The normal-basis traversal owns the SCF overlap/multipoles and the
            // image-local H1 contraction. After the descriptor state and both bases
            // exist, it has no dependency on the H0 overlap/EHT traversal.
            let ((integrals, prepared_h_eht), (scf_integrals, prepared_h1_anisotropy)) = {
                let field = gxtb_h0_anisotropy_field(structure)?;
                // Checked-in tblite constructs the periodic adjacency boundary
                // from the normal calculator basis and passes it into H0.
                let integral_cutoff = if structure.periodic == PeriodicBoundary::None {
                    h0_basis.realspace_cutoff(None)
                } else {
                    acp_basis.realspace_cutoff(None)
                };
                match retention {
                    PreparationScope::FullLedger => {
                        let h0_result = if structure.periodic == PeriodicBoundary::None {
                            h0.build_gxtb_overlap_and_hamiltonian_fused(
                                structure,
                                &h0_basis,
                                &shell_selfenergy,
                            )?
                        } else {
                            h0.build_integrals_and_hamiltonian_fused_at_cutoff(
                                structure,
                                &h0_basis,
                                Some(&shell_selfenergy),
                                integral_cutoff,
                                None,
                            )?
                        };
                        mark_stage!("h0_integrals_and_eht");
                        let scf_result = if structure.periodic == PeriodicBoundary::None {
                            let scf_integrals =
                                build_integral_bundle_for_structure(&acp_basis, structure)?;
                            let mut h1 = Array2::zeros((acp_basis.nao, acp_basis.nao));
                            apply_gxtb_h0_local_centered_anisotropy_field(
                                &mut h1,
                                &acp_basis,
                                structure,
                                field.view(),
                                &scf_integrals,
                            )?;
                            (scf_integrals, h1)
                        } else {
                            build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                                &acp_basis,
                                structure,
                                field.view(),
                            )?
                        };
                        mark_stage!("scf_integrals_and_h1");
                        (h0_result, scf_result)
                    }
                    PreparationScope::RuntimeCompact
                    | PreparationScope::RuntimeDeviceOneElectronRequired
                    | PreparationScope::RuntimeDeviceOneElectronCrossover => {
                        let thread_budget =
                            crate::parallel::requested_thread_budget().unwrap_or(1);
                        if thread_budget < 2 {
                            let h0_result = (
                                HamiltonianIntegrals::empty(),
                                h0.build_gxtb_hamiltonian_only_at_cutoff(
                                    structure,
                                    &h0_basis,
                                    &shell_selfenergy,
                                    integral_cutoff,
                                )?,
                            );
                            mark_stage!("h0_integrals_and_eht");
                            let scf_result = if structure.periodic == PeriodicBoundary::None {
                                let scf_integrals =
                                    build_integral_bundle_for_structure(&acp_basis, structure)?;
                                let mut h1 = Array2::zeros((acp_basis.nao, acp_basis.nao));
                                apply_gxtb_h0_local_centered_anisotropy_field(
                                    &mut h1,
                                    &acp_basis,
                                    structure,
                                    field.view(),
                                    &scf_integrals,
                                )?;
                                (scf_integrals, h1)
                            } else {
                                build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                                    &acp_basis,
                                    structure,
                                    field.view(),
                                )?
                            };
                            mark_stage!("scf_integrals_and_h1");
                            (h0_result, scf_result)
                        } else {
                            let normal_workers = thread_budget.saturating_sub(1).max(1);
                            let joined = std::thread::scope(|scope| -> Result<_> {
                                let h0_task = scope.spawn(|| {
                                    h0.build_gxtb_hamiltonian_only_at_cutoff(
                                        structure,
                                        &h0_basis,
                                        &shell_selfenergy,
                                        integral_cutoff,
                                    )
                                });
                                let scf_result = if structure.periodic == PeriodicBoundary::None {
                                    build_integral_bundle_for_structure_with_workers(
                                        &acp_basis,
                                        structure,
                                        normal_workers,
                                    )
                                    .and_then(|scf_integrals| {
                                        let mut h1 = Array2::zeros((acp_basis.nao, acp_basis.nao));
                                        apply_gxtb_h0_local_centered_anisotropy_field(
                                            &mut h1,
                                            &acp_basis,
                                            structure,
                                            field.view(),
                                            &scf_integrals,
                                        )?;
                                        Ok((scf_integrals, h1))
                                    })
                                } else {
                                    build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers(
                                        &acp_basis,
                                        structure,
                                        field.view(),
                                        normal_workers,
                                    )
                                };
                                let h_eht = h0_task.join().map_err(|_| {
                                    Error::InvalidInput(
                                        "g-xTB H0 preparation task panicked".into(),
                                    )
                                })??;
                                Ok(((HamiltonianIntegrals::empty(), h_eht), scf_result?))
                            })?;
                            mark_stage!("h0_and_scf_integrals");
                            joined
                        }
                    }
                }
            };
            let acp_contraction = GxtbPbcAcpContraction::for_structure(structure);
            // Both finite and periodic responses consume this exact forward
            // projector. Its signed levels and basis remain unchanged across SCF.
            let acp_source = Some(AcpModel::new(AcpParameters::from_gxtb_tables())?
                .projector_source(structure, &acp_basis,
                    state.coordination_numbers().internal())?);
            mark_stage!("acp_source");
            let one_electron = self.assemble_hamiltonian(
                structure,
                &h0_basis,
                &integrals,
                &acp_basis,
                &state,
                translations.view(),
                acp_contraction,
                acp_source.as_ref(),
                Some(prepared_h_eht),
                Some(prepared_h1_anisotropy),
                retention.retains_diagnostic_planes(),
            )?;
            mark_stage!("one_electron");
            (integrals, scf_integrals, acp_source, one_electron)
        };
        let integrals = if retention.retains_diagnostic_planes() {
            integrals
        } else {
            HamiltonianIntegrals::empty()
        };
        let atomic_increment_energies = self.atomic_increment_energies()?;
        let atomic_increment_energy = atomic_increment_energies.sum();
        // The released SCF repulsion uses current Mulliken charges. Its EEQBC
        // pre-SCF reference is only needed by explicit component queries.
        let repulsion_energies = if device_geometry.is_some() {
            None
        } else {
            let mut energies = Array1::zeros(structure.natoms);
            self.repulsion_energy_atomwise(
                state.repulsion_input(),
                &mut cache,
                energies
                    .as_slice_mut()
                    .expect("owned g-xTB repulsion energy array is contiguous"),
            )?;
            Some(energies)
        };
        let repulsion_energy = repulsion_energies.as_ref().map(|energies| energies.sum());
        mark_stage!("atomic_repulsion");

        #[cfg(feature = "runtime-diagnostics")]
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_PRESCF_TIMING name=total total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }

        Ok(PreparedSystem {
            eeqbc_fragment_spec: self.eeqbc_fragment_spec().cloned(),
            local_response_table: self.local_response.clone(),
            gamma_exchange_truncation: self.gamma_exchange_truncation,
            derivative_capability,
            internal_coordination_derivatives,
            state,
            h0_basis,
            acp_basis,
            integrals,
            scf_integrals,
            acp_source,
            one_electron,
            #[cfg(feature = "webgpu")]
            device_one_electron,
            atomic_increment_energies,
            repulsion_energies,
            atomic_increment_energy,
            repulsion_energy,
        })
    }

    pub fn atomic_numbers(&self) -> &[usize] {
        self.atom_map.atomic_numbers()
    }

    pub fn unique_atomic_numbers(&self) -> &[usize] {
        self.atom_map.unique_atomic_numbers()
    }

    pub fn element_ids(&self) -> &[usize] {
        self.atom_map.element_ids()
    }

    pub fn repulsion(&self) -> &RepulsionModel {
        &self.repulsion
    }

    pub fn eeqbc2025(&self) -> &Eeqbc2025Model {
        &self.eeqbc2025
    }

    pub fn eeqbc2025_parameters(&self) -> &Eeqbc2025Parameters {
        &self.eeqbc2025_parameters
    }

    /// Integer isolated-fragment sectors retained by the selected charge producer.
    pub fn eeqbc_fragment_spec(&self) -> Option<&EeqbcFragmentSpec> {
        self.eeqbc_fragment.as_ref().map(EeqbcFragmentModel::spec)
    }

    /// Atomic frozen-core increment from the g-xTB zeroth-order energy.
    ///
    /// Main-text Eq. 13 defines `E_incr = sum_A Delta E_A^incr`, and SI Eq. 15
    /// makes this the first component of the total g-xTB energy. The recovered
    /// x64 xTB-module table supplies the element increments as `pa_increment`.
    pub fn atomic_increment_energies(&self) -> Result<Array1<Real>> {
        let mut energies = Array1::zeros(self.atom_map.natoms());
        for (iat, &atomic_number) in self.atom_map.atomic_numbers().iter().enumerate() {
            let index = atomic_number.checked_sub(1).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB atomic increment needs one-based atomic number at atom {iat}, got {atomic_number}"
                ))
            })?;
            let value = crate::xtb::gxtb_xtb_param_data::SHELL_INCREMENT
                .get(index)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB atomic increment table does not cover atom {iat} with Z={atomic_number}"
                    ))
                })?;
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB atomic increment table value for atom {iat} with Z={atomic_number} is not finite: {value}"
                )));
            }
            energies[iat] = value;
        }
        Ok(energies)
    }

    pub fn atomic_increment_energy(&self) -> Result<Real> {
        Ok(self.atomic_increment_energies()?.sum())
    }

    pub fn positions_from_structure(&self, structure: &Structure) -> Result<Array2<Real>> {
        self.atom_map.validate_structure(structure)?;
        let mut positions = Array2::zeros((self.atom_map.natoms(), 3));
        for (iat, position) in structure.positions.iter().enumerate() {
            positions[[iat, 0]] = position.x;
            positions[[iat, 1]] = position.y;
            positions[[iat, 2]] = position.z;
        }
        Ok(positions)
    }

    pub fn update_eeqbc2025(
        &self,
        input: Eeqbc2025Input<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<()> {
        if self.eeqbc_fragment.is_some() {
            return Err(Error::InvalidInput(
                "EEQBC-Fragment requires its geometry-driven solve; explicit-CN legacy preprocessing is unsupported".into(),
            ));
        }
        self.eeqbc2025.preprocess(input, &mut cache.eeqbc2025)
    }

    pub fn solve_eeqbc2025(
        &self,
        input: ChargeEquilibrationInput<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<()> {
        let input = Eeqbc2025SolveInput {
            positions: input.positions,
            translations: input.translations,
            external_potential: input.external_potential,
            total_charge: input.total_charge,
        };
        match self.eeqbc_fragment.as_ref() {
            Some(model) => model.solve_charges(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
            None => self.eeqbc2025.solve_charges(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
        }
    }

    /// Solve the g-xTB EEQBC2025 basis-producing charge model using the
    /// structure-appropriate finite or periodic path.
    ///
    /// For periodic structures this intentionally enters the recovered
    /// Wigner-Seitz-weighted EEQBC route instead of approximating the charge
    /// solve with the shared explicit-image descriptor list.  The latter is
    /// still threaded through q-vSZP/internal/D4S descriptors, EHT, ACP, and
    /// shell-TB image consumers, but the binary EEQBC producer owns its own
    /// lattice-point policy and periodic matrix assembly.
    pub fn solve_eeqbc2025_for_structure(
        &self,
        structure: &Structure,
        input: ChargeEquilibrationInput<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<()> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            return self.solve_eeqbc2025(input, cache);
        }

        let positions = input.positions.to_owned();
        let lattice = gxtb_lattice_matrix(structure)?;
        let external_potential = input.external_potential.map(|values| values.to_vec());
        let input = Eeqbc2025PeriodicSolveInput {
            positions: positions.view(),
            lattice: lattice.view(),
            periodic: gxtb_periodic_flags(structure.periodic),
            external_potential: external_potential.as_deref(),
            total_charge: input.total_charge,
        };
        match self.eeqbc_fragment.as_ref() {
            Some(model) => model.solve_charges_periodic(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
            None => self.eeqbc2025.solve_charges_periodic(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
        }
    }

    /// Differentiate the same finite or periodic charge source used in preparation.
    pub fn solve_eeqbc_with_derivatives_for_structure(
        &self,
        structure: &Structure,
        input: ChargeEquilibrationInput<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<Eeqbc2025ChargeDerivatives> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            let input = Eeqbc2025SolveInput {
                positions: input.positions,
                translations: input.translations,
                external_potential: input.external_potential,
                total_charge: input.total_charge,
            };
            return match self.eeqbc_fragment.as_ref() {
                Some(model) => model.solve_charges_with_derivatives(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
                None => self.eeqbc2025.solve_charges_with_derivatives(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
            };
        }
        let lattice = gxtb_lattice_matrix(structure)?;
        let input = Eeqbc2025PeriodicSolveInput {
            positions: input.positions,
            lattice: lattice.view(),
            periodic: gxtb_periodic_flags(structure.periodic),
            external_potential: input.external_potential,
            total_charge: input.total_charge,
        };
        match self.eeqbc_fragment.as_ref() {
            Some(model) => model.solve_charges_periodic_with_derivatives(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
            None => self.eeqbc2025.solve_charges_periodic_with_derivatives(input, &self.eeqbc2025_parameters, &mut cache.eeqbc2025),
        }
    }

    /// Contract a charge adjoint through the selected preprocessing model.
    pub fn solve_eeqbc_with_contracted_derivatives_for_structure(
        &self,
        structure: &Structure,
        input: ChargeEquilibrationInput<'_>,
        charge_adjoint: ArrayView1<'_, Real>,
        cache: &mut RuntimeCache,
    ) -> Result<Eeqbc2025ContractedChargeDerivatives> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            let input = Eeqbc2025SolveInput {
                positions: input.positions,
                translations: input.translations,
                external_potential: input.external_potential,
                total_charge: input.total_charge,
            };
            return match self.eeqbc_fragment.as_ref() {
                Some(model) => model.solve_charges_with_contracted_derivatives(input, &self.eeqbc2025_parameters, charge_adjoint, &mut cache.eeqbc2025),
                None => self.eeqbc2025.solve_charges_with_contracted_derivatives(input, &self.eeqbc2025_parameters, charge_adjoint, &mut cache.eeqbc2025),
            };
        }
        let lattice = gxtb_lattice_matrix(structure)?;
        let input = Eeqbc2025PeriodicSolveInput {
            positions: input.positions,
            lattice: lattice.view(),
            periodic: gxtb_periodic_flags(structure.periodic),
            external_potential: input.external_potential,
            total_charge: input.total_charge,
        };
        match self.eeqbc_fragment.as_ref() {
            Some(model) => model.solve_charges_periodic_with_contracted_derivatives(input, &self.eeqbc2025_parameters, charge_adjoint, &mut cache.eeqbc2025),
            None => self.eeqbc2025.solve_charges_periodic_with_contracted_derivatives(input, &self.eeqbc2025_parameters, charge_adjoint, &mut cache.eeqbc2025),
        }
    }

    pub fn pre_scf_state(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_numbers: CoordinationView<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
    ) -> Result<AtomicEnvironment> {
        let qvszp_parameters = gxtb_qvszp_effective_charge_parameters();
        self.pre_scf_state_from_parts(
            positions,
            translations,
            coordination_numbers,
            qvszp_charges,
            eeqbc_charges,
            &qvszp_parameters,
        )
    }

    pub fn pre_scf_state_from_input(
        &self,
        input: AtomicEnvironmentInput<'_>,
    ) -> Result<AtomicEnvironment> {
        self.pre_scf_state_from_parts(
            input.positions,
            input.translations,
            input.coordination_numbers,
            input.qvszp_charges,
            input.eeqbc_charges,
            input.qvszp_effective_charge_parameters,
        )
    }

    /// Build the g-xTB pre-SCF state from a solved EEQBC cache.
    ///
    /// g-xTB SI Sec. 1.2 states that the q-vSZP charge input is predicted by
    /// EEQBC.  Production binary parity solves the closed `gxtb_2025` EEQBC2025
    /// tables recovered from the modern `xtb --gxtb` binary helpers, then feeds
    /// that `q` column into both `q_A` and `q_A^EEQBC` of the q-vSZP descriptor.
    /// The older standalone `ref/g-xtb/parameters/.eeq` / open `multicharge_2025`
    /// route is retained only for multicharge-reference tests — it is not the
    /// binary SCF-S / `get_qeff` owner.  The other CN channels remain explicit
    /// because SI Sec. 1.4 defines separate q-vSZP, internal, and D4S-rev
    /// parametrizations; reusing the EEQBC CN for them would hide missing
    /// producer work.
    pub fn pre_scf_state_from_solved_eeqbc(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        qvszp_coordination_numbers: &[Real],
        internal_coordination_numbers: &[Real],
        d4s_rev_coordination_numbers: &[Real],
        cache: &RuntimeCache,
    ) -> Result<AtomicEnvironment> {
        let eeqbc_coordination_numbers = cache
            .eeqbc2025
            .coordination_numbers
            .as_slice()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB cached EEQBC coordination numbers are not contiguous".into(),
                )
            })?;
        let eeqbc_charges = cache.eeqbc2025.charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB cached EEQBC charges are not contiguous".into())
        })?;

        self.pre_scf_state(
            positions,
            translations,
            CoordinationView {
                eeqbc: eeqbc_coordination_numbers,
                qvszp: qvszp_coordination_numbers,
                internal: internal_coordination_numbers,
                d4s_rev: d4s_rev_coordination_numbers,
            },
            eeqbc_charges,
            eeqbc_charges,
        )
    }

    /// Build the g-xTB pre-SCF state with source-backed q-vSZP CN production.
    ///
    /// This is the preferred finite-molecule path when EEQBC has already been
    /// solved: q-vSZP CNs are computed with the `ref/qvSZP::ncoord_basq`
    /// formula, while the internal H0/TB/repulsion/MFX and D4S-rev CN channels
    /// stay explicit until their own SI Sec. 1.4 producers are implemented.
    pub fn pre_scf_state_from_solved_eeqbc_with_source_qvszp_cn(
        &self,
        structure: &Structure,
        translations: ArrayView2<'_, Real>,
        internal_coordination_numbers: &[Real],
        d4s_rev_coordination_numbers: &[Real],
        cache: &RuntimeCache,
    ) -> Result<AtomicEnvironment> {
        let positions = self.positions_from_structure(structure)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers_with_translations(structure, translations)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB q-vSZP coordination numbers are not contiguous".into())
            })?;

        self.pre_scf_state_from_solved_eeqbc(
            positions.view(),
            translations,
            qvszp_coordination_numbers,
            internal_coordination_numbers,
            d4s_rev_coordination_numbers,
            cache,
        )
    }

    /// Build the g-xTB pre-SCF state with source-backed q-vSZP and internal CNs.
    ///
    /// q-vSZP CNs follow `ref/qvSZP::ncoord_basq`; internal CNs follow the
    /// mctc `erf` channel used for the g-xTB H0, repulsion, TB, and
    /// Mulliken-Fock terms. D4S-rev stays explicit until its dedicated CN
    /// producer is wired.
    pub fn pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
        &self,
        structure: &Structure,
        translations: ArrayView2<'_, Real>,
        d4s_rev_coordination_numbers: &[Real],
        cache: &RuntimeCache,
    ) -> Result<AtomicEnvironment> {
        let positions = self.positions_from_structure(structure)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers_with_translations(structure, translations)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB q-vSZP coordination numbers are not contiguous".into())
            })?;
        let internal_coordination_numbers =
            gxtb_internal_coordination_numbers(structure, translations)?;
        let internal_coordination_numbers =
            internal_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB internal coordination numbers are not contiguous".into())
            })?;

        self.pre_scf_state_from_solved_eeqbc(
            positions.view(),
            translations,
            qvszp_coordination_numbers,
            internal_coordination_numbers,
            d4s_rev_coordination_numbers,
            cache,
        )
    }

    /// Build the g-xTB pre-SCF state with all source-backed CN channels.
    ///
    /// SI Sec. 1.4 separates the q-vSZP, EEQBC, DFT-revD4, and internal
    /// H0/TB/repulsion/Mulliken-Fock CN parametrizations. This helper consumes
    /// solved EEQBC charges from the cache and computes the remaining three
    /// geometry-derived channels with their dedicated producers, making it the
    /// production pre-SCF boundary for finite and explicit-image inputs.
    pub fn pre_scf_state_from_solved_eeqbc_with_source_coordination_numbers(
        &self,
        structure: &Structure,
        translations: ArrayView2<'_, Real>,
        cache: &RuntimeCache,
    ) -> Result<AtomicEnvironment> {
        let positions = self.positions_from_structure(structure)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers_with_translations(structure, translations)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB q-vSZP coordination numbers are not contiguous".into())
            })?;
        let internal_coordination_numbers =
            gxtb_internal_coordination_numbers(structure, translations)?;
        let internal_coordination_numbers =
            internal_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB internal coordination numbers are not contiguous".into())
            })?;
        let d4s_rev_coordination_numbers =
            gxtb_d4s_rev_coordination_numbers(structure, translations)?;
        let d4s_rev_coordination_numbers =
            d4s_rev_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB D4S-rev coordination numbers are not contiguous".into())
            })?;

        self.pre_scf_state_from_solved_eeqbc(
            positions.view(),
            translations,
            qvszp_coordination_numbers,
            internal_coordination_numbers,
            d4s_rev_coordination_numbers,
            cache,
        )
    }

    fn pre_scf_state_from_solved_eeqbc_with_derivative_capability(
        &self,
        structure: &Structure,
        translations: ArrayView2<'_, Real>,
        cache: &RuntimeCache,
        derivative_capability: ResponseLevel,
    ) -> Result<(AtomicEnvironment, Option<CoordinationDerivatives>)> {
        let positions = self.positions_from_structure(structure)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers_with_translations(structure, translations)?;
        let d4s_rev_coordination_numbers =
            gxtb_d4s_rev_coordination_numbers(structure, translations)?;
        let internal_derivatives = match derivative_capability {
            ResponseLevel::EnergyOnly => None,
            ResponseLevel::NuclearDerivatives => Some(
                gxtb_internal_coordination_derivative_bundle(structure, translations)?,
            ),
        };
        let scalar_internal;
        let internal_coordination_numbers = if let Some(bundle) = internal_derivatives.as_ref() {
            bundle.coordination_numbers()
        } else {
            scalar_internal = gxtb_internal_coordination_numbers(structure, translations)?;
            scalar_internal.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB internal coordination numbers are not contiguous".into())
            })?
        };
        let eeqbc_coordination_numbers = cache
            .eeqbc2025
            .coordination_numbers
            .as_slice()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB cached EEQBC coordination numbers are not contiguous".into(),
                )
            })?;
        let eeqbc_charges = cache.eeqbc2025.charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB cached EEQBC charges are not contiguous".into())
        })?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB q-vSZP coordination numbers are not contiguous".into())
            })?;
        let d4s_rev_coordination_numbers =
            d4s_rev_coordination_numbers.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB D4S-rev coordination numbers are not contiguous".into())
            })?;
        let qvszp_parameters = gxtb_qvszp_effective_charge_parameters();
        let state = self.pre_scf_state_from_parts_with_internal_owner(
            positions.view(),
            translations,
            CoordinationView {
                eeqbc: eeqbc_coordination_numbers,
                qvszp: qvszp_coordination_numbers,
                internal: internal_coordination_numbers,
                d4s_rev: d4s_rev_coordination_numbers,
            },
            eeqbc_charges,
            eeqbc_charges,
            &qvszp_parameters,
            internal_derivatives
                .as_ref()
                .map(CoordinationDerivatives::shared_coordination_numbers),
        )?;
        Ok((state, internal_derivatives))
    }

    fn pre_scf_state_from_parts(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_number_input: CoordinationView<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
        qvszp_effective_charge_parameters: &[QvszpEffectiveChargeParameters],
    ) -> Result<AtomicEnvironment> {
        self.pre_scf_state_from_parts_with_internal_owner(
            positions,
            translations,
            coordination_number_input,
            qvszp_charges,
            eeqbc_charges,
            qvszp_effective_charge_parameters,
            None,
        )
    }

    fn pre_scf_state_from_parts_with_internal_owner(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_number_input: CoordinationView<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
        qvszp_effective_charge_parameters: &[QvszpEffectiveChargeParameters],
        internal_owner: Option<Arc<Array1<Real>>>,
    ) -> Result<AtomicEnvironment> {
        let natoms = self.atom_map.natoms();
        if positions.nrows() != natoms || positions.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB pre-SCF positions must be {natoms}x3, got {}x{}",
                positions.nrows(),
                positions.ncols()
            )));
        }
        if translations.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB pre-SCF translations must have 3 columns, got {}",
                translations.ncols()
            )));
        }
        if !positions.iter().all(|value| value.is_finite())
            || !translations.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "g-xTB pre-SCF geometry contains non-finite values".to_string(),
            ));
        }

        let coordination_numbers = CoordinationChannels::from_input_with_internal_owner(
            coordination_number_input,
            natoms,
            internal_owner,
        )?;
        validate_atom_vector("q-vSZP charges", qvszp_charges, natoms)?;
        validate_atom_vector("EEQBC charges", eeqbc_charges, natoms)?;

        let qvszp_effective_charges = qvszp_effective_charges(
            self.atom_map.atomic_numbers(),
            qvszp_charges,
            coordination_numbers.qvszp(),
            eeqbc_charges,
            qvszp_effective_charge_parameters,
        )?;
        let h0_qvszp_effective_charges = gxtb_h0_qvszp_effective_charges(
            self.atom_map.atomic_numbers(),
            qvszp_charges,
            coordination_numbers.qvszp(),
            eeqbc_charges,
            qvszp_effective_charge_parameters,
        )?;

        Ok(AtomicEnvironment {
            atomic_numbers: self.atom_map.atomic_numbers().to_vec(),
            positions: positions.to_owned(),
            translations: translations.to_owned(),
            coordination_numbers,
            qvszp_charges: Array1::from_vec(qvszp_charges.to_vec()),
            eeqbc_charges: Array1::from_vec(eeqbc_charges.to_vec()),
            qvszp_effective_charges,
            h0_qvszp_effective_charges,
        })
    }

    pub fn update_repulsion(
        &self,
        input: RepulsionInput<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<()> {
        self.validate_repulsion_input(&input)?;
        // Use the same unordered periodic pair sum for scalar, charge
        // potential, and derivatives. Released double-diagonal behavior is
        // retained by the separately named low-level audit convention.
        update_repulsion_cache_with_convention(
            input.positions,
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            input.coordination_numbers,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            input.translations,
            &self.repulsion.parameters,
            &mut cache.repulsion,
            GxtbRepulsionImageConvention::PeriodicPairs,
        );
        Ok(())
    }

    pub fn repulsion_energy_atomwise(
        &self,
        input: RepulsionInput<'_>,
        cache: &mut RuntimeCache,
        energies: &mut [Real],
    ) -> Result<()> {
        self.update_repulsion(input, cache)?;
        repulsion_energy_atomwise(
            self.atom_map.atomic_numbers(),
            self.repulsion.element.charge_law(),
            input.charges,
            &mut cache.repulsion,
            energies,
        );
        Ok(())
    }

    pub fn repulsion_energy(
        &self,
        input: RepulsionInput<'_>,
        cache: &mut RuntimeCache,
    ) -> Result<Real> {
        self.update_repulsion(input, cache)?;
        Ok(repulsion_energy(
            self.atom_map.atomic_numbers(),
            self.repulsion.element.charge_law(),
            input.charges,
            &mut cache.repulsion,
        ))
    }

    pub fn repulsion_energy_from_eeqbc_state(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        cache: &mut RuntimeCache,
    ) -> Result<Real> {
        let RuntimeCache {
            eeqbc2025,
            repulsion,
        } = cache;
        let coordination_numbers = eeqbc2025.coordination_numbers.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB cached EEQBC coordination numbers are not contiguous".into())
        })?;
        let eeqbc_charges = eeqbc2025.charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB cached EEQBC charges are not contiguous".into())
        })?;
        self.validate_repulsion_parts(
            positions,
            translations,
            coordination_numbers,
            eeqbc_charges,
        )?;
        update_repulsion_cache_with_convention(
            positions,
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            coordination_numbers,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            translations,
            &self.repulsion.parameters,
            repulsion,
            GxtbRepulsionImageConvention::PeriodicPairs,
        );
        Ok(repulsion_energy(
            self.atom_map.atomic_numbers(),
            self.repulsion.element.charge_law(),
            eeqbc_charges,
            repulsion,
        ))
    }

    pub fn repulsion_energy_from_pre_scf_state(
        &self,
        state: &AtomicEnvironment,
        cache: &mut RuntimeCache,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_energy(state.repulsion_input(), cache)
    }

    pub fn repulsion_energy_from_pre_scf_state_with_charges(
        &self,
        state: &AtomicEnvironment,
        charges: &[Real],
        cache: &mut RuntimeCache,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_energy(
            RepulsionInput {
                positions: state.positions(),
                translations: state.translations(),
                coordination_numbers: state.coordination_numbers().internal(),
                charges,
            },
            cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
        &self,
        state: &AtomicEnvironment,
        coordination_derivatives: ArrayView3<'_, Real>,
        coordination_strain_derivatives: ArrayView3<'_, Real>,
        charges: &[Real],
        cache: &mut RuntimeCache,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        let natoms = self.atom_map.natoms();
        let zero_charge_derivatives = Array3::<Real>::zeros((3, natoms, natoms));
        let zero_charge_strain_derivatives = Array3::<Real>::zeros((3, 3, natoms));
        Ok(repulsion_gradient_sigma_with_convention(
            state.positions(),
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            state.coordination_numbers().internal(),
            coordination_derivatives,
            coordination_strain_derivatives,
            charges,
            zero_charge_derivatives.view(),
            zero_charge_strain_derivatives.view(),
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            self.repulsion.element.charge_law(),
            state.translations(),
            &self.repulsion.parameters,
            &mut cache.repulsion,
            gradient,
            sigma,
            GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repulsion_gradient_sigma_response_from_pre_scf_state_fixed_charges(
        &self,
        state: &AtomicEnvironment,
        coordination_derivatives: ArrayView3<'_, Real>,
        coordination_strain_derivatives: ArrayView3<'_, Real>,
        charges: &[Real],
        charge_response: &[Real],
        cache: &mut RuntimeCache,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        self.validate_repulsion_parts(
            state.positions(),
            state.translations(),
            state.coordination_numbers().internal(),
            charges,
        )?;
        if charge_response.len() != self.atom_map.natoms() {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion charge response length {} does not match atom count {}",
                charge_response.len(),
                self.atom_map.natoms()
            )));
        }
        if charge_response.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB repulsion charge response contains non-finite values".into(),
            ));
        }
        Ok(repulsion_gradient_sigma_response_with_convention(
            state.positions(),
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            state.coordination_numbers().internal(),
            coordination_derivatives,
            coordination_strain_derivatives,
            charges,
            charge_response,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            self.repulsion.element.charge_law(),
            state.translations(),
            &self.repulsion.parameters,
            &mut cache.repulsion,
            gradient,
            sigma,
            GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repulsion_gradient_sigma_from_pre_scf_state_with_derivatives(
        &self,
        state: &AtomicEnvironment,
        coordination_derivatives: ArrayView3<'_, Real>,
        coordination_strain_derivatives: ArrayView3<'_, Real>,
        charge_derivatives: ArrayView3<'_, Real>,
        charge_strain_derivatives: ArrayView3<'_, Real>,
        cache: &mut RuntimeCache,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        Ok(repulsion_gradient_sigma_with_convention(
            state.positions(),
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            state.coordination_numbers().internal(),
            coordination_derivatives,
            coordination_strain_derivatives,
            state.eeqbc_charges(),
            charge_derivatives,
            charge_strain_derivatives,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            self.repulsion.element.charge_law(),
            state.translations(),
            &self.repulsion.parameters,
            &mut cache.repulsion,
            gradient,
            sigma,
            GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
        ))
    }

    /// Add the g-xTB repulsion charge potential using pre-SCF geometry/CN state.
    ///
    /// The closed `get_potential` path uses the same internal CN channel as
    /// non-gradient repulsion energy, but the charges come from the current SCF
    /// wavefunction (`wfn%qat`), not from the pre-SCF EEQBC seed.
    /// Tangent of the SCF repulsion charge potential (pre-SCF geometry/CN state).
    pub fn repulsion_charge_potential_response_from_pre_scf_state_with_charges(
        &self,
        state: &AtomicEnvironment,
        charges: &[Real],
        charge_response: &[Real],
        cache: &mut RuntimeCache,
        potential: &mut [Real],
    ) -> Result<()> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_charge_potential_response(
            RepulsionInput {
                positions: state.positions(),
                translations: state.translations(),
                coordination_numbers: state.coordination_numbers().internal(),
                charges,
            },
            charge_response,
            cache,
            potential,
        )
    }

    pub fn repulsion_charge_potential_from_pre_scf_state_with_charges(
        &self,
        state: &AtomicEnvironment,
        charges: &[Real],
        cache: &mut RuntimeCache,
        potential: &mut [Real],
    ) -> Result<()> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_charge_potential(
            RepulsionInput {
                positions: state.positions(),
                translations: state.translations(),
                coordination_numbers: state.coordination_numbers().internal(),
                charges,
            },
            cache,
            potential,
        )
    }

    pub fn qvszp_basis_set_from_pre_scf_state(
        &self,
        structure: &Structure,
        table: &QvszpBasisTable,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        table.gxtb_basis_set(structure, state.qvszp_effective_charges())
    }

    /// Lower the normal g-xTB q-vSZP basis from the generated `basisq_gxtb`
    /// table.
    ///
    /// This is the production path for source-backed q-vSZP basis construction;
    /// the explicit-table overload remains available for tests and reference
    /// comparisons.
    pub fn qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        let table = gxtb_qvszp_basis_table();
        self.qvszp_basis_set_from_pre_scf_state(structure, &table, state)
    }

    /// Lower the normal q-vSZP descriptor basis used by ACP `get_acp`.
    ///
    /// The ARM64 ACP parity probe shows the one-electron ACP path materializes
    /// normal q-vSZP callback states (`qeff`, descriptor self-normalization),
    /// not the H0-scaled q-vSZP state used by `H_EHT`.
    pub fn qvszp_descriptor_basis_set_from_pre_scf_state(
        &self,
        structure: &Structure,
        table: &QvszpBasisTable,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        table.gxtb_descriptor_basis_set(structure, state.qvszp_effective_charges())
    }

    /// Lower the normal q-vSZP descriptor basis used by ACP from the generated
    /// `basisq_gxtb` table.
    pub fn qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        let table = gxtb_qvszp_basis_table();
        self.qvszp_descriptor_basis_set_from_pre_scf_state(structure, &table, state)
    }

    pub fn h0_qvszp_basis_set_from_pre_scf_state(
        &self,
        structure: &Structure,
        table: &QvszpBasisTable,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        table.gxtb_h0_basis_set(structure, state.h0_qvszp_effective_charges())
    }

    /// Lower the H0-adapted q-vSZP basis from the generated `basisq_gxtb`
    /// table and extracted g-xTB H0 scale tables.
    pub fn h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        state: &AtomicEnvironment,
    ) -> Result<BasisSet> {
        let table = gxtb_qvszp_basis_table();
        self.h0_qvszp_basis_set_from_pre_scf_state(structure, &table, state)
    }

    /// Build the first SCC-facing g-xTB shell-TB runtime from pre-SCF state.
    ///
    /// SI Sec. 1.4 assigns the first-/second-order TB and Mulliken-Fock terms
    /// to the internal g-xTB CN channel, not the EEQBC, q-vSZP, or D4S-rev CN
    /// channels. The runtime owns the TB2 shell Coulomb cache so SCC iterations
    /// can contract the current shell Mulliken charges without rebuilding the
    /// kernel.
    pub fn shell_tb_runtime_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<Expansion> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        Expansion::from_gxtb_tables_with_translations(
            structure,
            basis,
            state.coordination_numbers().internal(),
            state.translations(),
        )
    }

    /// Build the SI Eq. 116/117 anisotropic electrostatics model from the
    /// recovered g-xTB tables.
    ///
    /// AES is an electronic Eq. 15 component. The current g-xTB defaults keep
    /// all SI Eq. 116 energy terms active, while Fock construction follows
    /// SI Sec. 1.11.2 with explicit zero weights for the DQ/QQ potential terms.
    pub fn aes_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        state: &AtomicEnvironment,
    ) -> Result<Electrostatics> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        Electrostatics::from_gxtb_tables_with_coordination_numbers(
            structure,
            state.coordination_numbers().internal(),
        )
    }

    /// Build the dense range-separated Mulliken Fock exchange contribution.
    ///
    /// SI Sec. 1.15 defines the MFX kernel from shell Hubbard values, generalized
    /// averaging exponents, and `R0_AB` reference distances. The recovered x64
    /// `add_exchange` caller confirms that g-xTB constructs these arrays after
    /// the q-vSZP basis exists and before SCC iteration. This method keeps the
    /// currently decompile-sensitive global constants and `R0_AB` source
    /// explicit, while binding construction to the validated pre-SCF state.
    pub fn mfx_dense_fock_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        reference_distances: ArrayView2<'_, Real>,
        parameters: MullikenKernel,
    ) -> Result<MullikenFock> {
        if self.gamma_exchange_truncation.is_some() {
            return Err(Error::InvalidInput(
                "Gamma exchange truncation requires the recovered g-xTB kernel defaults".into(),
            ));
        }
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        MullikenFock::from_gxtb_tables(structure, basis, reference_distances, parameters)
    }

    /// Build the dense MFX contribution with recovered g-xTB defaults.
    ///
    /// This is the default pre-SCF route for SI Sec. 1.15: the model validates
    /// atom order and pre-SCF state consistency, then the exchange object builds
    /// its own x64-recovered `R0_AB` matrix and Eq. 149 kernel defaults.
    pub fn mfx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<MullikenFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        if let Some(radii) = self.gamma_exchange_truncation {
            return MullikenFock::from_ao_gamma(super::exchange::periodic::ao_gamma_with_truncation(
                structure, basis, Some(radii),
            )?);
        }
        MullikenFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
    }

    /// Build the dense onsite Fock-exchange correction contribution.
    ///
    /// SI Sec. 1.16 defines the alpha-scaled one-center `Lambda` integrals and
    /// SI Eq. 159 defines the corresponding Fock matrix. The recovered x64
    /// `tblite_data_onecxints` table supplies the integral values; this method
    /// keeps `alpha` explicit for parity experiments while binding construction
    /// to the validated pre-SCF state.
    pub fn ofx_dense_fock_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        fock_exchange_fraction: Real,
    ) -> Result<OnsiteFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        OnsiteFock::from_gxtb_tables(structure, basis, fock_exchange_fraction)
    }

    /// Build the dense OFX contribution with recovered g-xTB defaults.
    ///
    /// The x64 `add_exchange` constructor passes `alpha = 0.15`; that scalar is
    /// used to scale the recovered one-center `Lambda` table.
    pub fn ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<OnsiteFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        OnsiteFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
    }

    /// Build the verified dense g-xTB exchange contribution.
    ///
    /// This composes SI Sec. 1.15 MFX and SI Sec. 1.16 OFX through the same
    /// dense-Fock hook. Table-backed constructors also attach the recovered
    /// finite `get_kfock` Hadamard runtime, whose source-stage tensors are
    /// refreshed from live shell charges when the recovered branch is active.
    pub fn mfx_ofx_dense_fock_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        reference_distances: ArrayView2<'_, Real>,
        parameters: MullikenKernel,
        fock_exchange_fraction: Real,
    ) -> Result<ExchangeFock> {
        if self.gamma_exchange_truncation.is_some() {
            return Err(Error::InvalidInput(
                "Gamma exchange truncation requires the recovered g-xTB kernel defaults".into(),
            ));
        }
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        ExchangeFock::from_gxtb_tables(
            structure,
            basis,
            reference_distances,
            parameters,
            fock_exchange_fraction,
        )?.with_local_response(self.local_response.as_ref(), basis, structure, state.qvszp_effective_charges())
    }

    /// Build the verified dense g-xTB exchange contribution with defaults.
    ///
    /// This is the current production-ready D4-off exchange constructor for the
    /// recovered paper terms: MFX uses the x64-recovered default kernel and
    /// reference-distance route, OFX uses the recovered one-center table scaled
    /// by `alpha = 0.15`, and the recovered finite `get_kfock` Hadamard branch
    /// is attached with binary-parity weights and live shell-charge source
    /// refresh.
    pub fn mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<ExchangeFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        ExchangeFock::from_gxtb_tables_with_gxtb_defaults_and_truncation(structure, basis, self.gamma_exchange_truncation)?
            .with_local_response(self.local_response.as_ref(), basis, structure, state.qvszp_effective_charges())
    }

    pub(crate) fn fixed_density_wavefunction_from_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        density: ArrayView2<'_, Real>,
    ) -> Result<ElectronicState> {
        let nao = basis.nao();
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density source density has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
        let target_electrons = reference_electron_count(&h0, basis, structure);
        let target_occupation = reference_electron_occupation(&h0, basis, structure);
        let mut wfn = ElectronicState::new(basis, structure)?;
        wfn.initialize_occupation(target_electrons, 1);
        wfn.set_fractional_electron_occupation(target_occupation);
        crate::scf::guess::initialize_reference_occupations(&mut wfn, &h0, basis, structure);
        wfn.density[0].assign(&density);
        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let projection_cache =
            MullikenProjectionCache::from_basis(basis, basis.nsh(), structure.natoms);
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            &sparse_cache,
            &projection_cache,
        );
        Ok(wfn)
    }

    /// Reconstruct the production Mulliken charge/multipole state from fixed
    /// restricted or alpha/beta AO-density channels and the SCF integral bundle.
    pub fn fixed_density_wavefunction_from_density_channels(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        density: &[Array2<Real>],
    ) -> Result<ElectronicState> {
        let nao = basis.nao();
        if density.is_empty() || density.len() > 2 {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density spin channel count must be one or two, got {}",
                density.len()
            )));
        }
        for (ispin, channel) in density.iter().enumerate() {
            if channel.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fixed-density channel {ispin} has shape {:?}, expected ({nao}, {nao})",
                    channel.dim()
                )));
            }
        }

        let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
        let target_electrons = reference_electron_count(&h0, basis, structure);
        let target_occupation = reference_electron_occupation(&h0, basis, structure);
        let mut wfn = ElectronicState::new(basis, structure)?;
        if density.len() == 2 {
            let spin = validate_spin_occupation_model(structure, target_electrons, true)?;
            wfn.nuhf = spin.nuhf as Real;
            wfn.initialize_occupation(target_electrons, 2);
            wfn.nel = vec![spin.nalpha as Real, spin.nbeta as Real];
        } else {
            wfn.initialize_occupation(target_electrons, 1);
        }
        wfn.set_fractional_electron_occupation(target_occupation);
        crate::scf::guess::initialize_reference_occupations(&mut wfn, &h0, basis, structure);
        for (ispin, channel) in density.iter().enumerate() {
            wfn.density[ispin].assign(channel);
        }

        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let projection_cache =
            MullikenProjectionCache::from_basis(basis, basis.nsh(), structure.natoms);
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            &sparse_cache,
            &projection_cache,
        );
        Ok(wfn)
    }

    /// Build the full paper-level fixed-density electronic component set.
    ///
    /// revD4, classical increment/repulsion and container interactions are not
    /// included. The returned components expose the comparison surface requested
    /// for g-xTB recovery: `EEHT + EACP + E1 + E2 + Espin + EAES + E3 + E4 +
    /// EMFX + EOFX + EKFOCK`, each with source potentials and AO Fock matrices.
    /// The exclusive-owner weights make the paper MFX/OFX pair diagnostic-only
    /// when the released KFOCK owner is active.
    pub fn fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        one_electron: &Hamiltonian,
        wfn: &ElectronicState,
    ) -> Result<GxtbFixedDensityElectronicComponentSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;

        let nao = basis.nao();
        let nspin = wfn.nspin.max(1);
        if nspin > 2 {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density component set supports one or two spin channels, got {nspin}",
            )));
        }
        if wfn.density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density component set needs {nspin} density channels, got {}",
                wfn.density.len()
            )));
        }
        let density_total = gxtb_total_density(&wfn.density[..nspin], nao)?;
        if one_electron.h_eht.dim() != (nao, nao)
            || one_electron.h_acp.dim() != (nao, nao)
            || one_electron.hamiltonian.dim() != (nao, nao)
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron matrices must have shape ({nao}, {nao})"
            )));
        }

        let eeht = gxtb_fock_only_component(
            structure,
            basis,
            gxtb_matrix_dot(&one_electron.h_eht, &density_total)?,
            gxtb_actual_one_electron_focks(&one_electron.h_eht, nspin),
        );
        let eh1_static = gxtb_fock_only_component(
            structure,
            basis,
            gxtb_matrix_dot(&one_electron.h_h1_anisotropy, &density_total)?,
            gxtb_actual_one_electron_focks(&one_electron.h_h1_anisotropy, nspin),
        );
        let eacp = gxtb_fock_only_component(
            structure,
            basis,
            gxtb_matrix_dot(&one_electron.h_acp, &density_total)?,
            gxtb_actual_one_electron_focks(&one_electron.h_acp, nspin),
        );

        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB component set needs charge-channel shell charges".to_string(),
            )
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB component set needs charge-channel atomic charges".to_string(),
            )
        })?;
        if qsh.len() != basis.nsh || qat.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB component charge dimensions are qat={}, qsh={}, expected nat={}, nsh={}",
                qat.len(),
                qsh.len(),
                structure.natoms,
                basis.nsh
            )));
        }

        let shell_tb = self.fixed_density_shell_tb_components_from_wavefunction_pre_scf_state(
            structure, basis, integrals, state, wfn,
        )?;
        let GxtbFixedDensityShellTbComponentSet { e1, e2, e3, e4 } = shell_tb;

        let mut spin_potential = ScfPotentialScratch::new(structure, basis, nspin.max(2));
        let spin = Polarization::from_gxtb_tables(structure, basis)?;
        spin.add_potential_into(wfn, &mut spin_potential)?;
        let espin = if nspin >= 2 {
            gxtb_component_from_scratch(
                structure,
                basis,
                integrals,
                spin.energy(wfn)?,
                &spin_potential,
                1,
                nspin,
                false,
            )
        } else {
            let mut component = GxtbFixedDensityAoComponent::zero(structure, basis, nspin);
            component.energy = spin.energy(wfn)?;
            component
        };

        let charges = qat.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB component atomic charges are not contiguous".to_string())
        })?;
        let aes = self.aes_from_pre_scf_state_with_gxtb_defaults(structure, state)?;
        let mut aes_potential = ScfPotentialScratch::new(structure, basis, nspin);
        let aes_energy = aes.energy(structure, charges, &wfn.dpat[0], &wfn.qpat[0])?;
        aes.accumulate_potential_into(
            structure,
            charges,
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut aes_potential,
            0,
        )?;
        let eaes = gxtb_component_from_scratch(
            structure,
            basis,
            integrals,
            aes_energy,
            &aes_potential,
            0,
            nspin,
            true,
        );

        let exchange = self.fixed_density_exchange_components_from_wavefunction_pre_scf_state(
            structure, basis, integrals, state, wfn,
        )?;
        let GxtbFixedDensityExchangeComponentSet { emfx, eofx, ekfock } = exchange;

        let total_energy_without_combined_exchange = eeht.energy
            + eh1_static.energy
            + eacp.energy
            + e1.energy
            + e2.energy
            + espin.energy
            + eaes.energy
            + e3.energy
            + e4.energy
            + emfx.energy
            + eofx.energy;
        let total_energy = total_energy_without_combined_exchange + ekfock.energy;
        let total_fock = gxtb_sum_component_focks(
            &[
                &eeht,
                &eh1_static,
                &eacp,
                &e1,
                &e2,
                &espin,
                &eaes,
                &e3,
                &e4,
                &emfx,
                &eofx,
                &ekfock,
            ],
            nspin,
            nao,
        );

        Ok(GxtbFixedDensityElectronicComponentSet {
            eeht,
            eh1_static,
            eacp,
            e1,
            e2,
            espin,
            eaes,
            e3,
            e4,
            emfx,
            eofx,
            ekfock,
            total_energy_without_combined_exchange,
            total_energy,
            total_fock,
        })
    }

    /// Convenience wrapper for a restricted fixed-density matrix.
    pub fn fixed_density_electronic_component_set_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        one_electron: &Hamiltonian,
        density: ArrayView2<'_, Real>,
    ) -> Result<GxtbFixedDensityElectronicComponentSet> {
        let wfn =
            self.fixed_density_wavefunction_from_density(structure, basis, integrals, density)?;
        self.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            structure,
            basis,
            integrals,
            state,
            one_electron,
            &wfn,
        )
    }

    /// Convenience wrapper for an unrestricted alpha/beta fixed-density pair.
    pub fn fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        one_electron: &Hamiltonian,
        density: &[Array2<Real>],
    ) -> Result<GxtbFixedDensityElectronicComponentSet> {
        let wfn = self.fixed_density_wavefunction_from_density_channels(
            structure, basis, integrals, density,
        )?;
        self.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            structure,
            basis,
            integrals,
            state,
            one_electron,
            &wfn,
        )
    }

    /// Build only the released TB1–TB4 fixed-density owner rows from one or
    /// two AO-density channels.
    pub fn fixed_density_shell_tb_components_from_spin_densities_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        density: &[Array2<Real>],
    ) -> Result<GxtbFixedDensityShellTbComponentSet> {
        let wfn = self.fixed_density_wavefunction_from_density_channels(
            structure, basis, integrals, density,
        )?;
        self.fixed_density_shell_tb_components_from_wavefunction_pre_scf_state(
            structure, basis, integrals, state, &wfn,
        )
    }

    fn fixed_density_shell_tb_components_from_wavefunction_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        wfn: &ElectronicState,
    ) -> Result<GxtbFixedDensityShellTbComponentSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        let nspin = wfn.nspin.max(1);
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB shell-TB component set needs charge-channel shell charges".to_string(),
            )
        })?;
        let qat = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB shell-TB component set needs charge-channel atomic charges".to_string(),
            )
        })?;
        if qsh.len() != basis.nsh || qat.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB shell-TB component charge dimensions are qat={}, qsh={}, expected nat={}, nsh={}",
                qat.len(),
                qsh.len(),
                structure.natoms,
                basis.nsh
            )));
        }

        let mut runtime = self.shell_tb_runtime_from_pre_scf_state(structure, basis, state)?;

        let mut e1_atom_potential = Array1::<Real>::zeros(structure.natoms);
        let mut e1_shell_potential = Array1::<Real>::zeros(basis.nsh);
        runtime.first_order().accumulate_onsite_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            e1_atom_potential.view_mut(),
            e1_shell_potential.view_mut(),
        )?;
        // The released scalar writers split the linear fixed-reference term
        // differently from the paper equation labels: the first-order object
        // owns only its onsite energy/source, while the charge object owns the
        // offsite fixed-reference contraction together with the quadratic
        // second-order response.  Keep the isolated O8 rows aligned with those
        // actual writers; their sum is unchanged.
        let e1_energy = runtime
            .first_order()
            .onsite_energy(basis, qat.view(), qsh.view())?;
        let e1 = gxtb_scalar_component(
            structure,
            basis,
            integrals,
            e1_energy,
            e1_atom_potential,
            e1_shell_potential,
            nspin,
        )?;

        let e1_offsite = runtime
            .retained_first_order_offsite_potential(basis)?
            .clone();
        let e1_offsite_energy = runtime
            .first_order()
            .offsite_energy_from_potential(qsh.view(), e1_offsite.view())?;
        let mut e2_shell_potential = e1_offsite;
        runtime
            .second_order_cache_mut()
            .accumulate_potential_into(qsh, e2_shell_potential.view_mut())?;
        let e2_energy = e1_offsite_energy + runtime.second_order_cache_mut().energy(qsh)?;
        let e2 = gxtb_scalar_component(
            structure,
            basis,
            integrals,
            e2_energy,
            Array1::zeros(structure.natoms),
            e2_shell_potential,
            nspin,
        )?;

        let mut e3_atom_potential = Array1::<Real>::zeros(structure.natoms);
        let mut e3_shell_potential = Array1::<Real>::zeros(basis.nsh);
        runtime.third_order().accumulate_potential_into(
            basis,
            qat.view(),
            qsh.view(),
            e3_atom_potential.view_mut(),
            e3_shell_potential.view_mut(),
        )?;
        let e3_energy = runtime
            .third_order()
            .energy(basis, qat.view(), qsh.view())?;
        let e3 = gxtb_scalar_component(
            structure,
            basis,
            integrals,
            e3_energy,
            e3_atom_potential,
            e3_shell_potential,
            nspin,
        )?;

        let mut e4_shell_potential = Array1::<Real>::zeros(basis.nsh);
        runtime
            .fourth_order()
            .accumulate_shell_resolved_potential_into(
                basis,
                qsh.view(),
                e4_shell_potential.view_mut(),
            )?;
        let e4_energy = runtime
            .fourth_order()
            .shell_resolved_energy(basis, qsh.view())?;
        let e4 = gxtb_scalar_component(
            structure,
            basis,
            integrals,
            e4_energy,
            Array1::zeros(structure.natoms),
            e4_shell_potential,
            nspin,
        )?;

        Ok(GxtbFixedDensityShellTbComponentSet { e1, e2, e3, e4 })
    }

    /// Build the single released exchange owner and its mutually exclusive
    /// paper diagnostics from one or two AO-density channels.
    pub fn fixed_density_exchange_component_from_spin_densities_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        density: &[Array2<Real>],
    ) -> Result<GxtbFixedDensityExchangeComponentSet> {
        let wfn = self.fixed_density_wavefunction_from_density_channels(
            structure, basis, integrals, density,
        )?;
        self.fixed_density_exchange_components_from_wavefunction_pre_scf_state(
            structure, basis, integrals, state, &wfn,
        )
    }

    fn fixed_density_exchange_components_from_wavefunction_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        wfn: &ElectronicState,
    ) -> Result<GxtbFixedDensityExchangeComponentSet> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        let nspin = wfn.nspin.max(1);
        if wfn.density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "g-xTB released exchange component needs {nspin} density channels, got {}",
                wfn.density.len()
            )));
        }
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB released exchange component needs charge-channel shell charges".to_string(),
            )
        })?;
        if qsh.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB released exchange shell-charge extent {}, expected {}",
                qsh.len(),
                basis.nsh
            )));
        }

        let mut exchange =
            self.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(structure, basis, state)?;
        let exchange_energy = exchange.component_energy_for_density_with_shell_charges(
            structure,
            basis,
            &integrals.overlap,
            &wfn.density[..nspin],
            nspin,
            Some(qsh.view()),
        )?;
        let exchange_source = exchange.source_generator_for_density_with_shell_charges(
            structure,
            basis,
            &integrals.overlap,
            &wfn.density[..nspin],
            nspin,
            Some(qsh.view()),
        )?;
        let exchange_weights = exchange.term_weights();
        let emfx_fock = if exchange_weights.mfx == 0.0 {
            (0..nspin)
                .map(|_| Array2::<Real>::zeros((basis.nao(), basis.nao())))
                .collect::<Vec<_>>()
        } else {
            exchange_source
                .mfx_assemblies
                .iter()
                .map(|assembly| assembly.fock.mapv(|value| exchange_weights.mfx * value))
                .collect::<Vec<_>>()
        };
        let eofx_fock = if exchange_weights.ofx == 0.0 {
            (0..nspin)
                .map(|_| Array2::<Real>::zeros((basis.nao(), basis.nao())))
                .collect::<Vec<_>>()
        } else {
            exchange_source
                .ofx_assemblies
                .iter()
                .map(|assembly| assembly.fock.mapv(|value| exchange_weights.ofx * value))
                .collect::<Vec<_>>()
        };
        let mut ekfock_fock = (0..nspin)
            .map(|_| Array2::<Real>::zeros((basis.nao(), basis.nao())))
            .collect::<Vec<_>>();
        gxtb_apply_exchange_sources_to_spin_fock(
            basis,
            &integrals.overlap,
            &exchange_source,
            &mut ekfock_fock,
            nspin,
        )?;
        let emfx = gxtb_fock_only_component(
            structure,
            basis,
            exchange_weights.mfx * exchange_energy.mfx,
            emfx_fock,
        );
        let eofx = gxtb_fock_only_component(
            structure,
            basis,
            exchange_weights.ofx * exchange_energy.ofx,
            eofx_fock,
        );
        let ekfock = gxtb_fock_only_component(
            structure,
            basis,
            exchange_weights.combined_exchange * exchange_energy.combined_exchange,
            ekfock_fock,
        );
        Ok(GxtbFixedDensityExchangeComponentSet { emfx, eofx, ekfock })
    }

    /// Build only the AES fixed-density component from one or two AO-density channels.
    ///
    /// This is the isolated energy/Fock ownership boundary used to verify that
    /// the production Mulliken charge/dipole/quadrupole projection and the
    /// released full-Eq.-116 AES potential are exact density duals.
    pub fn fixed_density_aes_component_from_spin_densities_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        density: &[Array2<Real>],
    ) -> Result<GxtbFixedDensityAoComponent> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        let wfn = self.fixed_density_wavefunction_from_density_channels(
            structure, basis, integrals, density,
        )?;
        let nspin = wfn.nspin.max(1);
        let charges = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("g-xTB AES component needs atomic charge channel 0".to_string())
        })?;
        if charges.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB AES atomic-charge extent {}, expected {}",
                charges.len(),
                structure.natoms
            )));
        }
        let aes = self.aes_from_pre_scf_state_with_gxtb_defaults(structure, state)?;
        let mut potential = ScfPotentialScratch::new(structure, basis, nspin);
        let energy = aes.energy(
            structure,
            charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB AES atomic charges are not contiguous".to_string())
            })?,
            &wfn.dpat[0],
            &wfn.qpat[0],
        )?;
        aes.accumulate_potential_into(
            structure,
            charges.as_slice().ok_or_else(|| {
                Error::InvalidInput("g-xTB AES atomic charges are not contiguous".to_string())
            })?,
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut potential,
            0,
        )?;
        Ok(gxtb_component_from_scratch(
            structure, basis, integrals, energy, &potential, 0, nspin, true,
        ))
    }

    #[cfg(feature = "gxtb-audit")]
    fn fixed_density_component_sources_from_wavefunction_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        wfn: &ElectronicState,
        include_generic_shell_coulomb_scalar: bool,
        include_repulsion_scalar: bool,
        include_aes_scalar: bool,
        include_dispersion_potential: bool,
    ) -> Result<ComponentSources> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;

        let mut potential = ScfPotentialScratch::new(structure, basis, 1);
        if include_generic_shell_coulomb_scalar {
            let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
            if uses_generic_shell_coulomb_for_structure(&h0, structure) {
                let generic_shell_coulomb = shell::potential(structure, basis, wfn);
                for ish in 0..basis.nsh.min(generic_shell_coulomb.len()) {
                    potential.vsh[[ish, 0]] += generic_shell_coulomb[ish];
                }
            }
        }
        let mut shell_tb_runtime =
            self.shell_tb_runtime_from_pre_scf_state(structure, basis, state)?;
        shell_tb_runtime.add_potential_into(structure, basis, wfn, &mut potential)?;

        let charges = wfn.qat[0].as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB fixed-density atom charges are not contiguous".to_string())
        })?;
        if include_repulsion_scalar {
            let mut repulsion_cache = self.new_cache();
            let mut vat = potential.vat.column_mut(0);
            self.repulsion_charge_potential_from_pre_scf_state_with_charges(
                state,
                charges,
                &mut repulsion_cache,
                vat.as_slice_mut().ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB fixed-density atom potential is not contiguous".to_string(),
                    )
                })?,
            )?;
        }

        let aes = self.aes_from_pre_scf_state_with_gxtb_defaults(structure, state)?;
        let mut aes_potential = ScfPotentialScratch::new(structure, basis, 1);
        aes.accumulate_potential_into(
            structure,
            charges,
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut aes_potential,
            0,
        )?;
        if include_aes_scalar {
            potential.vat += &aes_potential.vat;
            potential.vsh += &aes_potential.vsh;
        }
        potential.vdp.assign(&aes_potential.vdp);
        potential.vqp.assign(&aes_potential.vqp);

        if include_dispersion_potential {
            let d4 = D4Dispersion::from_inactive_released_binary_audit(structure);
            let mut d4_cache = ContainerCache::new();
            d4.update(structure, &mut d4_cache)?;
            let mut d4_atom_potential = Array1::<Real>::zeros(structure.natoms);
            d4.accumulate_scf_potential(structure, &mut d4_cache, wfn, &mut d4_atom_potential)?;
            for (iat, value) in d4_atom_potential.iter().copied().enumerate() {
                potential.vat[[iat, 0]] += value;
            }
        }

        let mut exchange =
            self.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(structure, basis, state)?;
        let exchange_source = exchange.source_generator_for_density_with_shell_charges(
            structure,
            basis,
            &integrals.overlap,
            &wfn.density,
            1,
            wfn.qsh.first().map(|charges| charges.view()),
        )?;
        let exchange_fock = exchange_source
            .kao_exchange
            .first()
            .cloned()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB exchange source produced no charge-channel Fock matrix".to_string(),
                )
            })?;

        let scalar_atom_potential = potential.vat.column(0).to_owned();
        let scalar_shell_potential_before_atom_spread = potential.vsh.column(0).to_owned();
        let mut prepared = potential.clone();
        prepare_shell_potential_for_fock(&mut prepared, basis, structure);
        let scalar_shell_potential_after_atom_spread = prepared.vsh.column(0).to_owned();

        Ok(ComponentSources {
            atomic_charges: wfn.qat[0].clone(),
            shell_charges: wfn.qsh[0].clone(),
            dipoles: wfn.dpat[0].clone(),
            quadrupoles_fortran: wfn.qpat[0].clone(),
            scalar_atom_potential,
            scalar_shell_potential_before_atom_spread,
            scalar_shell_potential_after_atom_spread,
            dipole_potential: potential.vdp.index_axis(ndarray::Axis(2), 0).to_owned(),
            quadrupole_potential_internal: potential.vqp.index_axis(ndarray::Axis(2), 0).to_owned(),
            exchange_source,
            exchange_fock,
        })
    }

    /// Produce the closed-binary cycle-input component sources from the recovered
    /// pre-SCF EEQBC seed state.
    #[cfg(feature = "gxtb-audit")]
    pub fn fixed_density_component_sources_from_pre_scf_seed_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<ComponentSources> {
        let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
        let target_electrons = reference_electron_count(&h0, basis, structure);
        let spin = validate_spin_occupation_model(structure, target_electrons, true)?;
        let wfn = initial_guess_gxtb_eeqbc_seed(
            &h0,
            basis,
            structure,
            spin,
            target_electrons,
            state.eeqbc_charges(),
        )?;
        let integrals = build_integral_bundle_for_structure(basis, structure)?;
        self.fixed_density_component_sources_from_wavefunction_source_state(
            structure, basis, &integrals, state, &wfn, false, false, false, false,
        )
    }

    #[cfg(feature = "gxtb-audit")]
    pub fn fixed_density_component_sources_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        density: ArrayView2<'_, Real>,
    ) -> Result<ComponentSources> {
        let wfn =
            self.fixed_density_wavefunction_from_density(structure, basis, integrals, density)?;
        self.fixed_density_component_sources_from_wavefunction_source_state(
            structure, basis, integrals, state, &wfn, true, true, true, true,
        )
    }

    #[cfg(feature = "gxtb-audit")]
    pub fn fixed_density_component_sources_from_pre_scf_mixed_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        density: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        dipoles: ArrayView2<'_, Real>,
        quadrupoles_fortran: ArrayView2<'_, Real>,
    ) -> Result<ComponentSources> {
        if atomic_charges.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB mixed source atom charges have length {}, expected {}",
                atomic_charges.len(),
                structure.natoms
            )));
        }
        if shell_charges.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB mixed source shell charges have length {}, expected {}",
                shell_charges.len(),
                basis.nsh
            )));
        }
        if dipoles.dim() != (3, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB mixed source dipoles have shape {:?}, expected (3, {})",
                dipoles.dim(),
                structure.natoms
            )));
        }
        if quadrupoles_fortran.dim() != (6, structure.natoms) {
            return Err(Error::InvalidInput(format!(
                "g-xTB mixed source quadrupoles have shape {:?}, expected (6, {})",
                quadrupoles_fortran.dim(),
                structure.natoms
            )));
        }

        let mut wfn =
            self.fixed_density_wavefunction_from_density(structure, basis, integrals, density)?;
        wfn.qat[0].assign(&atomic_charges);
        wfn.qsh[0].assign(&shell_charges);
        wfn.dpat[0].assign(&dipoles);
        wfn.qpat[0].assign(&quadrupoles_fortran);

        self.fixed_density_component_sources_from_wavefunction_source_state(
            structure, basis, integrals, state, &wfn, true, true, true, true,
        )
    }

    #[cfg(feature = "gxtb-audit")]
    pub fn fixed_density_fock_from_mixed_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &AtomicEnvironment,
        one_electron: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        dipoles: ArrayView2<'_, Real>,
        quadrupoles_fortran: ArrayView2<'_, Real>,
    ) -> Result<FockReplay> {
        let sources = self.fixed_density_component_sources_from_pre_scf_mixed_source_state(
            structure,
            basis,
            integrals,
            state,
            density,
            atomic_charges,
            shell_charges,
            dipoles,
            quadrupoles_fortran,
        )?;

        let nao = basis.nao();
        if one_electron.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB mixed-source one-electron matrix has shape {:?}, expected ({nao}, {nao})",
                one_electron.dim()
            )));
        }

        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let build_stage = |with_dipole: bool, with_quadrupole: bool| -> Result<Array2<Real>> {
            let mut scratch = ScfPotentialScratch::new(structure, basis, 1);
            for iat in 0..structure.natoms {
                scratch.vat[[iat, 0]] = sources.scalar_atom_potential[iat];
            }
            for ish in 0..basis.nsh {
                scratch.vsh[[ish, 0]] = sources.scalar_shell_potential_before_atom_spread[ish];
            }
            if with_dipole {
                for ic in 0..3 {
                    for iat in 0..structure.natoms {
                        scratch.vdp[[ic, iat, 0]] = sources.dipole_potential[[ic, iat]];
                    }
                }
            }
            if with_quadrupole {
                for ic in 0..6 {
                    for iat in 0..structure.natoms {
                        scratch.vqp[[ic, iat, 0]] =
                            sources.quadrupole_potential_internal[[ic, iat]];
                    }
                }
            }
            prepare_shell_potential_for_fock(&mut scratch, basis, structure);
            let mut fock = Array2::zeros((nao, nao));
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut fock,
                &one_electron.to_owned(),
                &integrals.overlap,
                &scratch,
                basis,
                0,
                1.0,
                integrals,
                &sparse_cache,
            );
            for row in 0..nao {
                for col in row + 1..nao {
                    fock[[col, row]] = fock[[row, col]];
                }
            }
            Ok(fock)
        };

        let after_scalar_overlap = build_stage(false, false)?;
        let after_dipole = build_stage(true, false)?;
        let after_quadrupole = build_stage(true, true)?;
        let exchange_fock = sources.exchange_fock.clone();
        let total = &after_quadrupole + &exchange_fock;

        Ok(FockReplay {
            sources,
            assembly: ComponentFockAssembly {
                one_electron: one_electron.to_owned(),
                after_scalar_overlap,
                after_dipole,
                after_quadrupole,
                exchange_fock,
                total,
            },
        })
    }

    /// Add first- and second-order g-xTB shell-TB potentials to SCC scratch.
    ///
    /// This writes the raw atom/shell channels (`vat`, `vsh`). The existing SCF
    /// Fock preparation step is still responsible for spreading atom potentials
    /// to shells before AO overlap matrix assembly.
    pub fn add_shell_tb_potential_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        wfn: &ElectronicState,
        runtime: &mut Expansion,
        potential: &mut ScfPotentialScratch,
    ) -> Result<()> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        runtime.add_potential_into(structure, basis, wfn, potential)
    }

    /// Evaluate first- and second-order g-xTB shell-TB energies from SCC charges.
    pub fn shell_tb_energy_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        wfn: &ElectronicState,
        runtime: &mut Expansion,
    ) -> Result<ChargeEnergy> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        runtime.energy(basis, wfn)
    }

    /// Build the g-xTB atomic correction potential matrix for an AO basis.
    ///
    /// The closed binary `get_acp` adds the one-electron ACP matrix into an
    /// existing H0 accumulator. SI Sec. 1.8 Eq. 78c defines the reduced overlap
    /// product, and the x64 object realizes it as
    /// `S_ACP diag(c_ACP) S_ACP^T` so signed ACP levels are preserved. SI
    /// Sec. 1.4 routes ACP through the same internal CN channel used by H0,
    /// repulsion, TB, and Mulliken-Fock terms.
    pub fn acp_hamiltonian_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<Array2<Real>> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        Ok(
            AcpModel::new(AcpParameters::from_gxtb_tables())?.hamiltonian(
                structure,
                basis,
                state.coordination_numbers().internal(),
            )?,
        )
    }

    /// Build the g-xTB ACP matrix with a caller-supplied CN coefficient source.
    ///
    /// Recovery ledger, 2026-07:
    /// ACP owns two fixed-source one-electron surfaces after the binary dynamic
    /// rebase check: the q-vSZP descriptor basis that supplies the AO/projector
    /// overlaps, and the SI Sec. 1.8 Eq. 80 CN coefficient scaling.  This helper
    /// varies only the CN coefficient source while holding the descriptor basis
    /// fixed, so parity probes can distinguish ACP-basis response from ACP-CN
    /// response without modifying live SCF semantics.
    pub fn acp_hamiltonian_from_basis_and_coordination_numbers(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
    ) -> Result<Array2<Real>> {
        self.atom_map.validate_structure(structure)?;
        validate_cn_channel(
            "ACP coefficient coordination numbers",
            coordination_numbers,
            self.atom_map.natoms(),
        )?;
        Ok(
            AcpModel::new(AcpParameters::from_gxtb_tables())?.hamiltonian(
                structure,
                basis,
                coordination_numbers,
            )?,
        )
    }

    /// Build the g-xTB ACP matrix using a caller-supplied periodic image set.
    ///
    /// This public binary-facing route keeps finite molecules on the SI Eq. 78c
    /// source product and gates periodic ACP to zero where the recovered xTB
    /// `--gxtb` binary does so.
    pub fn acp_hamiltonian_from_pre_scf_state_with_translations(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            structure,
            basis,
            state,
            translations,
            GxtbPbcAcpContraction::for_structure(structure),
        )
    }

    /// Build the g-xTB ACP matrix using an explicit PBC contraction policy.
    ///
    /// Use `ZeroPeriodicContribution` only for xtb-binary parity recovery. The explicit
    /// `SumOverlapThenContract` policy remains the paper-aligned Gamma-point
    /// extension of the SI Eq. 78c auxiliary-overlap product.
    pub fn acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &AtomicEnvironment,
        translations: ArrayView2<'_, Real>,
        contraction: GxtbPbcAcpContraction,
    ) -> Result<Array2<Real>> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        Ok(AcpModel::new(AcpParameters::from_gxtb_tables())?
            .hamiltonian_with_translations_and_contraction(
                structure,
                basis,
                state.coordination_numbers().internal(),
                translations,
                contraction,
            )?)
    }

    /// Build `H_EHT + H_ACP`, the first paper-level g-xTB one-electron matrix.
    ///
    /// This follows SI Eq. 15 and SI Eq. 62 without introducing SCC terms yet:
    /// H0/EHT uses the H0-adapted q-vSZP basis and internal CN-shifted shell
    /// energies from SI Sec. 1.7 Eq. 65, then ACP is added from SI Sec. 1.8
    /// Eqs. 75c and 78c using the same internal CN channel from SI Sec. 1.4.
    /// Binary parity for ACP requires
    /// [`Self::hamiltonian_with_basis`] with the
    /// normal q-vSZP descriptor basis.
    pub fn hamiltonian(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        state: &AtomicEnvironment,
    ) -> Result<Hamiltonian> {
        self.hamiltonian_with_basis(structure, basis, integrals, basis, state)
    }

    /// Build `H_EHT + H_ACP` with separate binary-observed AO bases.
    ///
    /// The recovered `get_acp` call uses the normal q-vSZP descriptor callback
    /// basis for ACP, while H0/EHT uses the H0-adapted q-vSZP basis. The two
    /// matrices are added only after their AO dimensions are checked.
    pub fn hamiltonian_with_basis(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &AtomicEnvironment,
    ) -> Result<Hamiltonian> {
        let translations = gxtb_lattice_translations(structure, h0_basis.realspace_cutoff(None))?;
        self.hamiltonian_with_images(
            structure,
            h0_basis,
            integrals,
            acp_basis,
            state,
            translations.view(),
        )
    }

    /// Build `H_EHT + H_ACP` with separate binary-observed AO bases and
    /// caller-supplied periodic images.

    /// The default ACP contraction sums projector overlaps before contraction.
    /// The historical periodic zero stub is available only through an explicit
    /// [`Self::hamiltonian_with_acp`] audit selection.
    pub fn hamiltonian_with_images(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &AtomicEnvironment,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Hamiltonian> {
        self.hamiltonian_with_acp(
            structure,
            h0_basis,
            integrals,
            acp_basis,
            state,
            translations,
            GxtbPbcAcpContraction::for_structure(structure),
        )
    }

    /// Build `H_EHT + H_ACP` with explicit images and an ACP contraction policy.
    ///
    /// Coordinates and image vectors are in Bohr; images have shape `(nimages, 3)`.
    /// H0 and ACP bases must have matching AO dimensions and ordering. The returned
    /// Hamiltonian owns its matrix in Hartree. The supplied environment and bases
    /// remain borrowed; the integral argument transfers ownership into this call.
    /// The released periodic zero-ACP gate and the paper/Gamma contraction are
    /// distinct choices, never inferred from numerical data.
    pub fn hamiltonian_with_acp(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &AtomicEnvironment,
        translations: ArrayView2<'_, Real>,
        acp_contraction: GxtbPbcAcpContraction,
    ) -> Result<Hamiltonian> {
        self.assemble_hamiltonian(
            structure,
            h0_basis,
            &integrals,
            acp_basis,
            state,
            translations,
            acp_contraction,
            None,
            None,
            None,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_hamiltonian(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &AtomicEnvironment,
        translations: ArrayView2<'_, Real>,
        acp_contraction: GxtbPbcAcpContraction,
        prepared_finite_acp_source: Option<&AcpProjectorSource>,
        prepared_h_eht: Option<Array2<Real>>,
        prepared_h1_anisotropy: Option<Array2<Real>>,
        retain_component_planes: bool,
    ) -> Result<Hamiltonian> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        if translations.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron translations must have 3 columns, got {}",
                translations.ncols()
            )));
        }
        if !translations.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "g-xTB one-electron translations contain non-finite values".to_string(),
            ));
        }

        let translations = translations.to_owned();
        // The released periodic `tblite_xtb_h0::get_hamiltonian` producer owns
        // overlap integrals and H_EHT in one adjacency traversal.  Dynamic x86
        // write capture proves the H0-adapted q-vSZP state at every write, and
        // the fused Rust traversal reproduces the complete NaCl cycle-1 raw
        // Fock to 1.9984e-15.  The formerly split traversal differs by
        // 3.8359e-4 and is not a valid normal-runtime owner.
        //
        // Do not silently discard a caller's image list: the released periodic
        // route consumes the translations frozen in the accepted pre-SCF
        // state.  Alternative image contractions remain explicit diagnostic
        // calls through the non-binary ACP modes below.
        // Fused periodic H0 ownership is independent of the ACP operator.
        let periodic_exchange_owner = structure.periodic != PeriodicBoundary::None;
        if periodic_exchange_owner {
            let state_translations = state.translations();
            let same_translations = translations.dim() == state_translations.dim()
                && translations
                    .iter()
                    .zip(state_translations.iter())
                    .all(|(actual, accepted)| actual.to_bits() == accepted.to_bits());
            if !same_translations {
                return Err(Error::InvalidInput(
                    "released periodic g-xTB H0 requires the accepted pre-SCF translation list"
                        .to_string(),
                ));
            }
        }
        let h_eht = if let Some(prepared) = prepared_h_eht {
            if structure.periodic != PeriodicBoundary::None && !periodic_exchange_owner {
                return Err(Error::InvalidInput(
                    "prepared periodic H_EHT requires the released periodic H0 owner".to_string(),
                ));
            }
            if prepared.dim() != (h0_basis.nao(), h0_basis.nao()) {
                return Err(Error::InvalidInput(format!(
                    "prepared H_EHT dimensions {:?} do not match H0 basis {}x{}",
                    prepared.dim(),
                    h0_basis.nao(),
                    h0_basis.nao()
                )));
            }
            prepared
        } else if periodic_exchange_owner {
            let h0 = CoreHamiltonian::new_gxtb(structure, h0_basis)?;
            let shell_selfenergy =
                gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, structure, state)?;
            // The released singlepoint owner constructs one periodic integral
            // boundary from the normal calculator/q-vSZP basis, then passes
            // that adjacency list into H0. H0-adapted exponents affect each
            // retained overlap block but do not define a wider image list.
            // The named MnO2 x86 boundary records 8,100 diat_trafo calls at
            // 32.620584907954 bohr; deriving this from `h0_basis` made 8,704
            // calls and accounted for the entire final H0 residual.
            let integral_cutoff = acp_basis.realspace_cutoff(None);
            let (_fused_integrals, h_eht) = h0.build_integrals_and_hamiltonian_fused_at_cutoff(
                structure,
                h0_basis,
                Some(&shell_selfenergy),
                integral_cutoff,
                None,
            )?;
            h_eht
        } else {
            let h0 = CoreHamiltonian::new_gxtb(structure, h0_basis)?;
            let shell_selfenergy =
                gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, structure, state)?;
            h0.assemble_hamiltonian_with_shell_selfenergy_ref_with_translations(
                None,
                integrals,
                structure,
                h0_basis,
                Some(&shell_selfenergy),
                translations.view(),
            )?
            .hamiltonian
        };
        // The released H0 producer receives this atom-vector field as its x7
        // descriptor and contracts it with normal q-vSZP multipoles before the
        // scaled-overlap EHT writeback. The x86 worker performs the contraction
        // per explicit image, so it must remain inside the normal-basis fused
        // multipole traversal; a dense post-pass loses each image's local
        // origin shift.
        let h_h1_anisotropy = if let Some(prepared) = prepared_h1_anisotropy {
            if prepared.dim() != (acp_basis.nao(), acp_basis.nao()) {
                return Err(Error::InvalidInput(format!(
                    "prepared H1 anisotropy dimensions {:?} do not match normal basis {}x{}",
                    prepared.dim(),
                    acp_basis.nao(),
                    acp_basis.nao()
                )));
            }
            prepared
        } else {
            let field = gxtb_h0_anisotropy_field(structure)?;
            let (_h1_integrals, matrix) =
                build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                    acp_basis,
                    structure,
                    field.view(),
                )?;
            matrix
        };
        // The physical periodic ACP has its own Gaussian-complete image support.
        if h_eht.dim() != h_h1_anisotropy.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron H0 dimensions {:?} and H1-anisotropy dimensions {:?} do not match",
                h_eht.dim(),
                h_h1_anisotropy.dim()
            )));
        }

        if retain_component_planes {
            let h_acp = if let Some(source) = prepared_finite_acp_source {
                if acp_contraction != GxtbPbcAcpContraction::SumOverlapThenContract {
                    return Err(Error::InvalidInput(
                        "prepared ACP source requires the projector-product contraction".into(),
                    ));
                }
                source.hamiltonian()?
            } else if acp_contraction == GxtbPbcAcpContraction::SumOverlapThenContract {
                AcpModel::new(AcpParameters::from_gxtb_tables())?
                    .projector_source(
                        structure,
                        acp_basis,
                        state.coordination_numbers().internal(),
                    )?
                    .hamiltonian()?
            } else {
                self.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                    structure,
                    acp_basis,
                    state,
                    translations.view(),
                    acp_contraction,
                )?
            };
            if h_eht.dim() != h_acp.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB one-electron H0 dimensions {:?} and ACP dimensions {:?} do not match",
                    h_eht.dim(),
                    h_acp.dim()
                )));
            }
            let mut hamiltonian = h_eht.clone();
            hamiltonian += &h_h1_anisotropy;
            hamiltonian += &h_acp;
            Ok(Hamiltonian {
                h_eht,
                h_h1_anisotropy,
                h_acp,
                hamiltonian,
            })
        } else {
            let mut hamiltonian = h_eht;
            hamiltonian += &h_h1_anisotropy;
            drop(h_h1_anisotropy);
            if let Some(source) = prepared_finite_acp_source {
                if acp_contraction != GxtbPbcAcpContraction::SumOverlapThenContract {
                    return Err(Error::InvalidInput(
                        "prepared ACP source requires the projector-product contraction".into(),
                    ));
                }
                source.accumulate_hamiltonian_into(&mut hamiltonian)?;
            } else if acp_contraction == GxtbPbcAcpContraction::SumOverlapThenContract {
                AcpModel::new(AcpParameters::from_gxtb_tables())?
                    .projector_source(
                        structure,
                        acp_basis,
                        state.coordination_numbers().internal(),
                    )?
                    .accumulate_hamiltonian_into(&mut hamiltonian)?;
            } else {
                let h_acp = self
                    .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                        structure,
                        acp_basis,
                        state,
                        translations.view(),
                        acp_contraction,
                    )?;
                if hamiltonian.dim() != h_acp.dim() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB one-electron H0 dimensions {:?} and ACP dimensions {:?} do not match",
                        hamiltonian.dim(),
                        h_acp.dim()
                    )));
                }
                hamiltonian += &h_acp;
            }
            Ok(Hamiltonian {
                h_eht: Array2::zeros((0, 0)),
                h_h1_anisotropy: Array2::zeros((0, 0)),
                h_acp: Array2::zeros((0, 0)),
                hamiltonian,
            })
        }
    }

    pub fn repulsion_charge_potential(
        &self,
        input: RepulsionInput<'_>,
        cache: &mut RuntimeCache,
        potential: &mut [Real],
    ) -> Result<()> {
        self.update_repulsion(input, cache)?;
        repulsion_charge_potential(
            self.atom_map.atomic_numbers(),
            self.repulsion.element.charge_law(),
            input.charges,
            &mut cache.repulsion,
            potential,
        );
        Ok(())
    }

    /// Exact tangent of [`Self::repulsion_charge_potential`] along `charge_response`.
    pub fn repulsion_charge_potential_response(
        &self,
        input: RepulsionInput<'_>,
        charge_response: &[Real],
        cache: &mut RuntimeCache,
        potential: &mut [Real],
    ) -> Result<()> {
        self.update_repulsion(input, cache)?;
        repulsion_charge_potential_response(
            self.atom_map.atomic_numbers(),
            self.repulsion.element.charge_law(),
            input.charges,
            charge_response,
            &mut cache.repulsion,
            potential,
        );
        Ok(())
    }

    fn validate_repulsion_input(&self, input: &RepulsionInput<'_>) -> Result<()> {
        self.validate_repulsion_parts(
            input.positions,
            input.translations,
            input.coordination_numbers,
            input.charges,
        )
    }

    fn validate_repulsion_parts(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Result<()> {
        let natoms = self.atom_map.natoms();
        if positions.nrows() != natoms || positions.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion positions must be {natoms}x3, got {}x{}",
                positions.nrows(),
                positions.ncols()
            )));
        }
        if translations.ncols() != 3 {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion translations must have 3 columns, got {}",
                translations.ncols()
            )));
        }
        if coordination_numbers.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion needs {natoms} coordination numbers, got {}",
                coordination_numbers.len()
            )));
        }
        if charges.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB repulsion needs {natoms} charges, got {}",
                charges.len()
            )));
        }
        if !positions.iter().all(|value| value.is_finite())
            || !translations.iter().all(|value| value.is_finite())
            || !coordination_numbers.iter().all(|value| value.is_finite())
            || !charges.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "g-xTB repulsion input contains non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_pre_scf_state(&self, state: &AtomicEnvironment) -> Result<()> {
        if state.atomic_numbers() != self.atom_map.atomic_numbers() {
            return Err(Error::InvalidInput(
                "g-xTB pre-SCF state atomic numbers do not match model atom map".to_string(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn gxtb_h0_shell_selfenergy_from_internal_cn(
    h0: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    state: &AtomicEnvironment,
) -> Result<Vec<Real>> {
    let coordination_numbers = state.coordination_numbers().internal();
    if coordination_numbers.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 internal CN length {} does not match atom count {}",
            coordination_numbers.len(),
            structure.natoms
        )));
    }

    let mut shell_selfenergy = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let type_idx = *basis.atom_types.get(iat).ok_or_else(|| {
            Error::InvalidInput(format!("g-xTB H0 basis missing atom type for atom {iat}"))
        })?;
        let shell_start = *basis.ish_at.get(iat).ok_or_else(|| {
            Error::InvalidInput(format!("g-xTB H0 basis missing shell start for atom {iat}"))
        })?;
        let shell_count = *basis.nsh_at.get(iat).ok_or_else(|| {
            Error::InvalidInput(format!("g-xTB H0 basis missing shell count for atom {iat}"))
        })?;
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            if shell >= basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 basis shell index {shell} for atom {iat} is out of bounds"
                )));
            }
            if local_shell >= h0.selfenergy.nrows()
                || local_shell >= h0.kcn.nrows()
                || type_idx >= h0.selfenergy.ncols()
                || type_idx >= h0.kcn.ncols()
            {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 table shape does not cover atom {iat}, local shell {local_shell}, type {type_idx}"
                )));
            }
            shell_selfenergy[shell] = h0.selfenergy[[local_shell, type_idx]]
                - h0.kcn[[local_shell, type_idx]] * coordination_numbers[iat];
        }
    }

    Ok(shell_selfenergy)
}

#[cfg(test)]
mod tests;
