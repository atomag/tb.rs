// This file is part of tb.rs.
// SPDX-License-Identifier: LGPL-3.0-or-later

//! g-xTB model wiring.
//!
//! The public API uses `gxtb`; binary symbol names with `new_gxtb_*` stay only in
//! analysis documents and decompiler artifacts.

use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::cutoff::bounded_lattice_translations_for_cutoff;
use crate::disp::d4::D4Dispersion;
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::multicharge::eeqbc2025::{
    Eeqbc2025Cache, Eeqbc2025Input, Eeqbc2025Model, Eeqbc2025Parameters,
    Eeqbc2025PeriodicSolveInput, Eeqbc2025SolveInput,
};
use crate::repulsion::gxtb::{
    repulsion_charge_potential, repulsion_energy, repulsion_energy_atomwise,
    repulsion_gradient_sigma, update_repulsion_cache, GxtbRepulsionCache, GxtbRepulsionChargeLaw,
    GxtbRepulsionDamping, GxtbRepulsionInverseKernel, GxtbRepulsionPairParameters,
    GxtbRepulsionParameters,
};
use crate::scf::coulomb_boundary::uses_legacy_shell_coulomb_for_structure;
use crate::scf::fock::{
    build_restricted_fock_upper_from_scratch_integrals_cached, prepare_shell_potential_for_fock,
};
use crate::scf::geometry::{
    build_integral_bundle_and_local_centered_vector_matrix_for_structure,
    build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers,
    build_integral_bundle_for_structure,
};
use crate::scf::guess::{
    initial_guess_gxtb_eeqbc_seed, reference_electron_count, reference_electron_occupation,
};
use crate::scf::shell_coulomb::shell_coulomb_potential;
use crate::scf::spin::validate_spin_occupation_model;
#[cfg(feature = "runtime-diagnostics")]
use crate::time::Instant;
use crate::xtb::acp::{AcpModel, AcpParameters, AcpProjectorSource, GxtbPbcAcpContraction};
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_exchange::{
    gxtb_apply_exchange_sources_to_spin_fock, GxtbExchangeSourceGeneratorOutput, GxtbMfxDenseFock,
    GxtbMfxKernelParameters, GxtbMfxOfxDenseFock, GxtbOfxDenseFock,
};
use crate::xtb::gxtb_shell_tb::{
    gxtb_atom_shell_overlap_potential_to_fock, GxtbShellTbEnergy, GxtbShellTbRuntime,
};
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::{
    apply_gxtb_h0_local_centered_anisotropy_field, gxtb_h0_binary_anisotropy_field,
    CoreHamiltonian, HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charges, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers_with_translations,
    qvszp_effective_charges, QvszpBasisTable, QvszpEffectiveChargeParameters,
};
use crate::{scf::potential::ScfPotentialScratch, wavefunction::Wavefunction};
use mctc::data::{covalent_radius_full, electronegativity};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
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
const INTERNAL_CN_KCN: Real = 2.068;
const INTERNAL_CN_CUTOFF: Real = 25.0;
const INTERNAL_CN_EPSILON: Real = 1.0e-12;
const D4S_REV_CN_CUTOFF: Real = 30.0;
const D4S_REV_CN_RADIUS_SCALE: Real = 4.0 / 3.0;
const D4S_REV_CN_MAX_ATOMIC_NUMBER: usize = 103;

/// Atom indexing used by the g-xTB model for a fixed element sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxtbAtomMap {
    atomic_numbers: Vec<usize>,
    unique_atomic_numbers: Vec<usize>,
    element_ids: Vec<usize>,
}

impl GxtbAtomMap {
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
pub struct GxtbElementRepulsionParameters {
    pub rep_alpha: Vec<Real>,
    pub rep_cn: Vec<Real>,
    pub rep_zeff: Vec<Real>,
    pub rep_q: Vec<Real>,
    pub rep_roffset: Vec<Real>,
    pub rep_k1: Vec<Real>,
    pub rep_rvdw_scale: Vec<Real>,
}

impl GxtbElementRepulsionParameters {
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
        GxtbRepulsionChargeLaw::decompiled_linear(self.rep_zeff.as_slice(), self.rep_q.as_slice())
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
pub struct GxtbRepulsionModel {
    pub element: GxtbElementRepulsionParameters,
    pub parameters: GxtbRepulsionParameters,
}

impl GxtbRepulsionModel {
    pub fn new(
        element: GxtbElementRepulsionParameters,
        parameters: GxtbRepulsionParameters,
    ) -> Self {
        Self {
            element,
            parameters,
        }
    }

    pub fn from_gxtb_tables_for_elements(unique_atomic_numbers: &[usize]) -> Result<Self> {
        let element = GxtbElementRepulsionParameters::from_gxtb_tables();
        let parameters = element
            .pair_parameters_for_elements(unique_atomic_numbers, DEFAULT_REPULSION_CUTOFF)?;
        Ok(Self::new(element, parameters))
    }

    fn validate_atom_map(&self, atom_map: &GxtbAtomMap) -> Result<()> {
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
pub struct GxtbRepulsionInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: &'a [Real],
    pub charges: &'a [Real],
}

/// Pre-SCF geometry input for solving the g-xTB EEQBC state.
#[derive(Debug, Clone, Copy)]
pub struct GxtbPrescfInput<'a> {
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
pub struct GxtbCoordinationNumberInput<'a> {
    pub eeqbc: &'a [Real],
    pub qvszp: &'a [Real],
    pub internal: &'a [Real],
    pub d4s_rev: &'a [Real],
}

/// Owned g-xTB CN state with one array per paper-defined CN parametrization.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbCoordinationNumbers {
    eeqbc: Array1<Real>,
    qvszp: Array1<Real>,
    internal: Arc<Array1<Real>>,
    d4s_rev: Array1<Real>,
}

impl GxtbCoordinationNumbers {
    fn from_input_with_internal_owner(
        input: GxtbCoordinationNumberInput<'_>,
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
}

/// Borrowed input for constructing the typed g-xTB pre-SCF state.
#[derive(Debug, Clone, Copy)]
pub struct GxtbPreScfInput<'a> {
    pub positions: ArrayView2<'a, Real>,
    pub translations: ArrayView2<'a, Real>,
    pub coordination_numbers: GxtbCoordinationNumberInput<'a>,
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
pub struct GxtbPreScfState {
    atomic_numbers: Vec<usize>,
    positions: Array2<Real>,
    translations: Array2<Real>,
    coordination_numbers: GxtbCoordinationNumbers,
    qvszp_charges: Array1<Real>,
    eeqbc_charges: Array1<Real>,
    qvszp_effective_charges: Array1<Real>,
    h0_qvszp_effective_charges: Array1<Real>,
}

impl GxtbPreScfState {
    pub fn atomic_numbers(&self) -> &[usize] {
        &self.atomic_numbers
    }

    pub fn positions(&self) -> ArrayView2<'_, Real> {
        self.positions.view()
    }

    pub fn translations(&self) -> ArrayView2<'_, Real> {
        self.translations.view()
    }

    pub fn coordination_numbers(&self) -> &GxtbCoordinationNumbers {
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

    pub fn repulsion_input(&self) -> GxtbRepulsionInput<'_> {
        GxtbRepulsionInput {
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
/// generated from the supplied lattice and bounded by `cutoff` in bohr.  This is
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

    let rows = bounded_lattice_translations_for_cutoff(structure, cutoff)?;
    let mut translations = Array2::zeros((rows.len(), 3));
    for (row, translation) in rows.iter().enumerate() {
        translations[[row, 0]] = translation[0];
        translations[[row, 1]] = translation[1];
        translations[[row, 2]] = translation[2];
    }
    Ok(translations)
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
) -> Result<GxtbInternalCoordinationDerivatives> {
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

    Ok(GxtbInternalCoordinationDerivatives {
        coordination_numbers: Arc::new(cn),
        cartesian_derivatives: dcndr,
        lattice_derivatives: dcnd_l,
    })
}

#[inline]
fn gxtb_internal_erf_count(distance: Real, covalent_radius: Real) -> Real {
    0.5 * (1.0 + libm::erf(-INTERNAL_CN_KCN * (distance - covalent_radius) / covalent_radius))
}

#[inline]
fn gxtb_internal_erf_count_derivative(distance: Real, covalent_radius: Real) -> Real {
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
    dftd4::get_coordination_number(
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
pub struct GxtbModelCache {
    pub eeqbc2025: Eeqbc2025Cache,
    pub repulsion: GxtbRepulsionCache,
}

impl GxtbModelCache {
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
pub struct GxtbOneElectronHamiltonian {
    /// Extended-Hueckel reference Hamiltonian from SI Sec. 1.7 Eq. 64.
    pub h_eht: Array2<Real>,
    /// Recovered binary `addanisotropich1_` one-electron H0 anisotropy matrix.
    pub h_h1_anisotropy: Array2<Real>,
    /// Atomic correction potential from SI Sec. 1.8 Eqs. 75c and 78c.
    pub h_acp: Array2<Real>,
    /// Combined one-electron matrix `H_EHT + H_H1_aniso + H_ACP`.
    pub hamiltonian: Array2<Real>,
}

impl GxtbOneElectronHamiltonian {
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
pub enum GxtbDerivativeCapability {
    EnergyOnly,
    NuclearDerivatives,
}

/// Select which pre-SCF planes are constructed and retained.
///
/// Public model/audit APIs keep the full component ledger. Normal calculator
/// ownership needs only the final one-electron matrix and the normal q-vSZP SCF
/// integrals, so it must avoid producing H0 multipoles and diagnostic matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GxtbPreScfRetention {
    FullLedger,
    RuntimeCompact,
}

impl GxtbPreScfRetention {
    const fn retains_diagnostic_planes(self) -> bool {
        matches!(self, Self::FullLedger)
    }
}

/// One immutable owner for the internal g-xTB CN values and both nuclear
/// derivative tensors.
///
/// Derivative-capable preparation installs the same CN allocation in
/// [`GxtbPreScfState`], so SCF and final response consumers do not retain a
/// second value vector or repeat the geometry traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbInternalCoordinationDerivatives {
    coordination_numbers: Arc<Array1<Real>>,
    cartesian_derivatives: Array3<Real>,
    lattice_derivatives: Array3<Real>,
}

impl GxtbInternalCoordinationDerivatives {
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

impl GxtbDerivativeCapability {
    /// Return whether this prepared capability serves `requested`.
    pub const fn supports(self, requested: Self) -> bool {
        matches!(
            (self, requested),
            (Self::NuclearDerivatives, _) | (Self::EnergyOnly, Self::EnergyOnly)
        )
    }

    pub const fn for_nuclear_derivatives(required: bool) -> Self {
        if required {
            Self::NuclearDerivatives
        } else {
            Self::EnergyOnly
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
pub struct GxtbPreparedPreScfComponents {
    /// Derivative products retained while constructing this prepared graph.
    pub derivative_capability: GxtbDerivativeCapability,
    /// Shared internal-CN values and derivatives for derivative-capable
    /// production preparation.
    pub internal_coordination_derivatives: Option<GxtbInternalCoordinationDerivatives>,
    /// Solved EEQBC charge state plus all SI Sec. 1.4 CN channels.
    pub state: GxtbPreScfState,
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
    pub one_electron: GxtbOneElectronHamiltonian,
    /// Atom-resolved main-text Eq. 13 / SI Eq. 15 frozen-core increments.
    pub atomic_increment_energies: Array1<Real>,
    /// Atom-resolved SI Sec. 1.6 charge-dependent g-xTB repulsion.
    pub repulsion_energies: Array1<Real>,
    /// Main-text Eq. 13 / SI Eq. 15 frozen-core atomic increment sum.
    pub atomic_increment_energy: Real,
    /// SI Sec. 1.6 charge-dependent g-xTB repulsion sum from the pre-SCF EEQBC state.
    pub repulsion_energy: Real,
}

/// Source used for one-electron response replay at a fixed geometry/CN boundary.
///
/// Recovery ledger, 2026-07:
/// - Recovered: q-vSZP effective-charge response from the SI Sec. 1.2 descriptor,
///   the distinct H0-scaled q-vSZP descriptor for SI Sec. 1.7, ACP CN scaling from
///   SI Sec. 1.8 Eq. 80, and EHT shell-energy/CN plus shell-polynomial response
///   from SI Sec. 1.7 Eqs. 65-67.
/// - Not promoted: dynamic rebasing of the live SCF AO basis/overlap.  The paper
///   defines the production q-vSZP descriptor from the EEQBC pre-SCF charge model,
///   so accepted-density replay is a parity/audit surface unless a binary fixture
///   proves that the released executable rebuilds the one-electron basis inside
///   the SCF loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbOneElectronResponseReplaySource {
    /// Production pre-SCF source: EEQBC charges feed both q_A and q_A^EEQBC.
    PreScfEeqbc,
    /// Audit source: accepted Mulliken charges replace only the q-vSZP `q_A`
    /// descriptor in SI Sec. 1.2 Eq. 28; `q_A^EEQBC` remains the pre-SCF EEQBC
    /// source. This isolates the ordinary q-vSZP charge response.
    AcceptedDensityQvszpChargeOnly,
    /// Audit source: accepted Mulliken charges replace only the `q_A^EEQBC`
    /// descriptor in the CN-charge product of SI Sec. 1.2 Eq. 28; the ordinary
    /// q-vSZP `q_A` source remains pre-SCF EEQBC.
    AcceptedDensityEeqbcDescriptorChargeOnly,
    /// Fixed-density audit source: accepted Mulliken atom charges feed both
    /// `q_A` and `q_A^EEQBC` to expose the complete one-electron response at the
    /// same density.
    AcceptedDensityMullikenAtomCharges,
}

impl GxtbOneElectronResponseReplaySource {
    pub fn label(self) -> &'static str {
        match self {
            Self::PreScfEeqbc => "prescf_eeqbc",
            Self::AcceptedDensityQvszpChargeOnly => "accepted_density_qvszp_charge_only",
            Self::AcceptedDensityEeqbcDescriptorChargeOnly => {
                "accepted_density_eeqbc_descriptor_charge_only"
            }
            Self::AcceptedDensityMullikenAtomCharges => "accepted_density_mulliken_atom_charges",
        }
    }
}

/// Replayed q-vSZP/EHT/ACP one-electron boundary for a selected atom-charge state.
///
/// This keeps the geometry-derived CN channels fixed and changes only the charge
/// source used by the q-vSZP effective-charge descriptors.  It is intentionally
/// separate from `GxtbPreparedPreScfComponents` so tests and parity probes can
/// compare pre-SCF and accepted-density sources without silently changing the live
/// calculator semantics.
#[derive(Debug, Clone)]
pub struct GxtbOneElectronResponseReplay {
    pub source: GxtbOneElectronResponseReplaySource,
    pub state: GxtbPreScfState,
    pub h0_basis: BasisSet,
    pub acp_basis: BasisSet,
    pub integrals: HamiltonianIntegrals,
    pub scf_integrals: HamiltonianIntegrals,
    pub one_electron: GxtbOneElectronHamiltonian,
}

/// Recovered q-vSZP/H0 source-generator boundary.
///
/// This diagnostic object keeps the pre-SCF q-vSZP descriptors and the EHT/H0
/// matrix source together.  The binary-relevant split is:
///
/// - normal q-vSZP effective charges and basis for ordinary q-vSZP consumers;
/// - H0-scaled q-vSZP effective charges and basis for the EHT/H0 producer;
/// - CN-shifted shell self-energies for SI Sec. 1.7 Eq. 65;
/// - the final one-electron matrix assembled as `H_EHT + H_ACP`.
#[derive(Debug, Clone)]
pub struct GxtbQvszpH0GeneratorOutput {
    /// Solved EEQBC charge state plus q-vSZP/internal/D4 coordination channels.
    pub state: GxtbPreScfState,
    /// Normal source-backed q-vSZP AO basis.
    pub qvszp_basis: BasisSet,
    /// H0-adapted q-vSZP AO basis used by the recovered EHT/H0 generator.
    pub h0_basis: BasisSet,
    /// Normal descriptor q-vSZP basis used by the recovered ACP source path.
    pub acp_basis: BasisSet,
    /// H0-basis overlap, dipole and quadrupole integral bundle.
    pub integrals: HamiltonianIntegrals,
    /// Normal q-vSZP overlap, dipole and quadrupole bundle for dynamic Fock terms.
    pub scf_integrals: HamiltonianIntegrals,
    /// CN-shifted shell energies `h_l - k_l^CN CN_A` used by H0 assembly.
    pub h0_shell_selfenergy: Vec<Real>,
    /// Recovered one-electron output boundary.
    pub one_electron: GxtbOneElectronHamiltonian,
}

/// Recovered fixed-density g-xTB source buffers at the pre-Fock handoff.
#[derive(Debug, Clone)]
pub struct GxtbFixedDensityRecoveredComponentSources {
    pub atomic_charges: Array1<Real>,
    pub shell_charges: Array1<Real>,
    pub dipoles: Array2<Real>,
    pub quadrupoles_fortran: Array2<Real>,
    pub scalar_atom_potential: Array1<Real>,
    pub scalar_shell_potential_before_atom_spread: Array1<Real>,
    pub scalar_shell_potential_after_atom_spread: Array1<Real>,
    pub dipole_potential: Array2<Real>,
    pub quadrupole_potential_internal: Array2<Real>,
    pub exchange_source: GxtbExchangeSourceGeneratorOutput,
    pub exchange_fock: Array2<Real>,
}

/// Stepwise fixed-density Fock assembly replay for g-xTB source diagnostics.
#[derive(Debug, Clone)]
pub struct GxtbFixedDensityComponentFockAssembly {
    pub one_electron: Array2<Real>,
    pub after_scalar_overlap: Array2<Real>,
    pub after_dipole: Array2<Real>,
    pub after_quadrupole: Array2<Real>,
    pub exchange_fock: Array2<Real>,
    pub total: Array2<Real>,
}

#[derive(Debug, Clone)]
pub struct GxtbFixedDensityRecoveredFullFockReplay {
    pub sources: GxtbFixedDensityRecoveredComponentSources,
    pub assembly: GxtbFixedDensityComponentFockAssembly,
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
/// `total_energy_without_recovered_kfock`. Local TB source ownership follows the recovered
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
    pub total_energy_without_recovered_kfock: Real,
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
pub struct GxtbOneElectronEnergy {
    /// `E_EHT = Tr(H_EHT o P)` from SI Sec. 1.7 Eq. 63.
    pub e_eht: Real,
    /// `E_H1_aniso = Tr(H_H1_aniso o P)` from the recovered binary H0 addend.
    pub e_h1_anisotropy: Real,
    /// `E_ACP = Tr(H_ACP o P)` from SI Sec. 1.8 Eq. 75c.
    pub e_acp: Real,
    /// Combined one-electron contribution `E_EHT + E_H1_aniso + E_ACP`.
    pub total: Real,
}

impl GxtbOneElectronHamiltonian {
    /// Contract `H_EHT`, recovered H1-anisotropy, and `H_ACP` with an AO density matrix.
    ///
    /// The SI writes one-electron energies as Hadamard trace contractions,
    /// `Tr(H o P)`.  This helper keeps the Eq. 15 components and the recovered
    /// binary-only H0 anisotropy surface visible while returning their combined
    /// one-electron contribution for later SCF wiring.
    pub fn energy(&self, density: ArrayView2<'_, Real>) -> Result<GxtbOneElectronEnergy> {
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
        Ok(GxtbOneElectronEnergy {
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
pub struct GxtbModel {
    atom_map: GxtbAtomMap,
    eeqbc2025: Eeqbc2025Model,
    eeqbc2025_parameters: Eeqbc2025Parameters,
    repulsion: GxtbRepulsionModel,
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

impl GxtbModel {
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
        let atom_map = GxtbAtomMap::from_structure(structure)?;
        let eeqbc2025 = Eeqbc2025Model::from_structure(structure)?;
        let repulsion =
            GxtbRepulsionModel::from_gxtb_tables_for_elements(atom_map.unique_atomic_numbers())?;
        repulsion.validate_atom_map(&atom_map)?;
        Ok(Self {
            atom_map,
            eeqbc2025,
            eeqbc2025_parameters,
            repulsion,
        })
    }

    pub fn from_repulsion_model(
        structure: &Structure,
        repulsion: GxtbRepulsionModel,
    ) -> Result<Self> {
        let atom_map = GxtbAtomMap::from_structure(structure)?;
        let eeqbc2025 = Eeqbc2025Model::from_structure(structure)?;
        repulsion.validate_atom_map(&atom_map)?;
        Ok(Self {
            atom_map,
            eeqbc2025,
            // Match production binary qeff / SCF-S ownership; see `from_gxtb_tables`.
            eeqbc2025_parameters: Eeqbc2025Parameters::gxtb_2025(),
            repulsion,
        })
    }

    pub fn new_cache(&self) -> GxtbModelCache {
        GxtbModelCache::new(self.atom_map.natoms())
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
    ) -> Result<GxtbPreparedPreScfComponents> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            structure,
            total_charge,
            GxtbDerivativeCapability::NuclearDerivatives,
        )
    }

    /// Prepare g-xTB pre-SCF components with an explicit derivative capability.
    pub fn prepare_pre_scf_components_with_gxtb_defaults_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: GxtbDerivativeCapability,
    ) -> Result<GxtbPreparedPreScfComponents> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
            structure,
            total_charge,
            derivative_capability,
            GxtbPreScfRetention::FullLedger,
        )
    }

    /// Prepare only the quantities owned by the live calculator/SCF runtime.
    pub(crate) fn prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: GxtbDerivativeCapability,
    ) -> Result<GxtbPreparedPreScfComponents> {
        self.prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
            structure,
            total_charge,
            derivative_capability,
            GxtbPreScfRetention::RuntimeCompact,
        )
    }

    fn prepare_pre_scf_components_with_gxtb_defaults_for_capability_and_retention(
        &self,
        structure: &Structure,
        total_charge: Real,
        derivative_capability: GxtbDerivativeCapability,
        retention: GxtbPreScfRetention,
    ) -> Result<GxtbPreparedPreScfComponents> {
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
    ) -> Result<GxtbPreparedPreScfComponents> {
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
    ) -> Result<GxtbPreparedPreScfComponents> {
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
    pub fn qvszp_h0_source_generator_with_gxtb_defaults(
        &self,
        structure: &Structure,
        total_charge: Real,
    ) -> Result<GxtbQvszpH0GeneratorOutput> {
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
    pub fn qvszp_h0_source_generator_with_explicit_translations(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
    ) -> Result<GxtbQvszpH0GeneratorOutput> {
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

        Ok(GxtbQvszpH0GeneratorOutput {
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
    pub fn one_electron_response_replay_from_charge_sources(
        &self,
        structure: &Structure,
        template_state: &GxtbPreScfState,
        qvszp_charges: &[Real],
        eeqbc_descriptor_charges: &[Real],
        source: GxtbOneElectronResponseReplaySource,
    ) -> Result<GxtbOneElectronResponseReplay> {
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
            GxtbCoordinationNumberInput {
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
        let one_electron = self
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
                structure,
                &h0_basis,
                integrals.clone(),
                &acp_basis,
                &state,
                translations.view(),
            )?;

        Ok(GxtbOneElectronResponseReplay {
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
    pub fn one_electron_response_replay_from_atom_charges(
        &self,
        structure: &Structure,
        template_state: &GxtbPreScfState,
        atom_charges: &[Real],
        source: GxtbOneElectronResponseReplaySource,
    ) -> Result<GxtbOneElectronResponseReplay> {
        self.one_electron_response_replay_from_charge_sources(
            structure,
            template_state,
            atom_charges,
            atom_charges,
            source,
        )
    }

    /// Replay the one-electron source using the accepted SCF atom-charge vector.
    pub fn one_electron_response_replay_from_wavefunction(
        &self,
        structure: &Structure,
        template_state: &GxtbPreScfState,
        wfn: &Wavefunction,
    ) -> Result<GxtbOneElectronResponseReplay> {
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
            GxtbOneElectronResponseReplaySource::AcceptedDensityMullikenAtomCharges,
        )
    }

    /// Replay q-vSZP one-electron response with separate `q_A` and
    /// `q_A^EEQBC` accepted-density substitutions.
    ///
    /// This is the source-split comparison requested after dynamic rebasing was
    /// rejected by the binary call path.  The returned order is stable:
    /// q-vSZP charge only, EEQBC descriptor charge only, then both channels.
    pub fn one_electron_response_replay_charge_source_split_from_wavefunction(
        &self,
        structure: &Structure,
        template_state: &GxtbPreScfState,
        wfn: &Wavefunction,
    ) -> Result<Vec<GxtbOneElectronResponseReplay>> {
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
                GxtbOneElectronResponseReplaySource::AcceptedDensityQvszpChargeOnly,
            )?,
            self.one_electron_response_replay_from_charge_sources(
                structure,
                template_state,
                template_state.qvszp_charges(),
                atom_charges,
                GxtbOneElectronResponseReplaySource::AcceptedDensityEeqbcDescriptorChargeOnly,
            )?,
            self.one_electron_response_replay_from_charge_sources(
                structure,
                template_state,
                atom_charges,
                atom_charges,
                GxtbOneElectronResponseReplaySource::AcceptedDensityMullikenAtomCharges,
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
    ) -> Result<GxtbPreparedPreScfComponents> {
        self.prepare_pre_scf_components_with_explicit_translations_for_capability(
            structure,
            total_charge,
            translations,
            GxtbDerivativeCapability::NuclearDerivatives,
        )
    }

    /// Prepare g-xTB pre-SCF components for an image set and derivative capability.
    pub fn prepare_pre_scf_components_with_explicit_translations_for_capability(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
        derivative_capability: GxtbDerivativeCapability,
    ) -> Result<GxtbPreparedPreScfComponents> {
        self.prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
            structure,
            total_charge,
            translations,
            derivative_capability,
            GxtbPreScfRetention::FullLedger,
        )
    }

    fn prepare_pre_scf_components_with_explicit_translations_for_capability_and_retention(
        &self,
        structure: &Structure,
        total_charge: Real,
        translations: ArrayView2<'_, Real>,
        derivative_capability: GxtbDerivativeCapability,
        retention: GxtbPreScfRetention,
    ) -> Result<GxtbPreparedPreScfComponents> {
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
            GxtbPrescfInput {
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
        let ((integrals, prepared_h_eht), (scf_integrals, prepared_h1_anisotropy)) = if structure
            .periodic
            == PeriodicBoundary::None
        {
            let h0_result = match retention {
                GxtbPreScfRetention::FullLedger => h0.build_gxtb_overlap_and_hamiltonian_fused(
                    structure,
                    &h0_basis,
                    &shell_selfenergy,
                )?,
                GxtbPreScfRetention::RuntimeCompact => (
                    HamiltonianIntegrals::empty(),
                    h0.build_gxtb_hamiltonian_only_at_cutoff(
                        structure,
                        &h0_basis,
                        &shell_selfenergy,
                        h0_basis.realspace_cutoff(None),
                    )?,
                ),
            };
            mark_stage!("h0_integrals_and_eht");
            let scf_integrals = build_integral_bundle_for_structure(&acp_basis, structure)?;
            mark_stage!("scf_integrals");
            let field = gxtb_h0_binary_anisotropy_field(structure)?;
            let mut matrix = Array2::zeros((acp_basis.nao(), acp_basis.nao()));
            apply_gxtb_h0_local_centered_anisotropy_field(
                &mut matrix,
                &acp_basis,
                structure,
                field.view(),
                &scf_integrals,
            )?;
            mark_stage!("h1_from_scf_integrals");
            (h0_result, (scf_integrals, matrix))
        } else {
            // Checked-in tblite constructs the periodic adjacency boundary
            // from the normal calculator basis and passes it into H0.
            let integral_cutoff = acp_basis.realspace_cutoff(None);
            let field = gxtb_h0_binary_anisotropy_field(structure)?;
            match retention {
                GxtbPreScfRetention::FullLedger => {
                    let h0_result = h0.build_integrals_and_hamiltonian_fused_at_cutoff(
                        structure,
                        &h0_basis,
                        Some(&shell_selfenergy),
                        integral_cutoff,
                        None,
                    )?;
                    mark_stage!("h0_integrals_and_eht");
                    let scf_result =
                        build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                            &acp_basis,
                            structure,
                            field.view(),
                        )?;
                    mark_stage!("scf_integrals_and_h1");
                    (h0_result, scf_result)
                }
                GxtbPreScfRetention::RuntimeCompact => {
                    let thread_budget = algebra::threading::requested_thread_budget().unwrap_or(1);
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
                        let scf_result =
                            build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                                &acp_basis,
                                structure,
                                field.view(),
                            )?;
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
                            let scf_result = build_integral_bundle_and_local_centered_vector_matrix_for_structure_with_workers(
                                &acp_basis,
                                structure,
                                field.view(),
                                normal_workers,
                            );
                            let h_eht = h0_task.join().map_err(|_| {
                                Error::InvalidInput(
                                    "periodic g-xTB H0 preparation task panicked".into(),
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
        let acp_contraction = GxtbPbcAcpContraction::binary_for_structure(structure);
        let acp_source = if structure.periodic == PeriodicBoundary::None {
            let model = AcpModel::new(AcpParameters::from_gxtb_tables())?;
            // Keep only the forward projector source across SCF. Cartesian and
            // q-vSZP derivatives depend on the accepted density and are
            // evaluated by the weighted post-SCF traversal instead of being
            // recorded into a phase-spanning derivative tape here.
            Some(model.projector_source(
                structure,
                &acp_basis,
                state.coordination_numbers().internal(),
            )?)
        } else {
            None
        };
        mark_stage!("acp_source");
        let one_electron = self
            .one_electron_hamiltonian_from_pre_scf_state_with_prepared_acp_source(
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
        let integrals = if retention.retains_diagnostic_planes() {
            integrals
        } else {
            HamiltonianIntegrals::empty()
        };
        let atomic_increment_energies = self.atomic_increment_energies()?;
        let atomic_increment_energy = atomic_increment_energies.sum();
        let mut repulsion_energies = Array1::zeros(structure.natoms);
        self.repulsion_energy_atomwise(
            state.repulsion_input(),
            &mut cache,
            repulsion_energies
                .as_slice_mut()
                .expect("owned g-xTB repulsion energy array is contiguous"),
        )?;
        let repulsion_energy = repulsion_energies.sum();
        mark_stage!("atomic_repulsion");

        #[cfg(feature = "runtime-diagnostics")]
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_PRESCF_TIMING name=total total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }

        Ok(GxtbPreparedPreScfComponents {
            derivative_capability,
            internal_coordination_derivatives,
            state,
            h0_basis,
            acp_basis,
            integrals,
            scf_integrals,
            acp_source,
            one_electron,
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

    pub fn repulsion(&self) -> &GxtbRepulsionModel {
        &self.repulsion
    }

    pub fn eeqbc2025(&self) -> &Eeqbc2025Model {
        &self.eeqbc2025
    }

    pub fn eeqbc2025_parameters(&self) -> &Eeqbc2025Parameters {
        &self.eeqbc2025_parameters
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
        cache: &mut GxtbModelCache,
    ) -> Result<()> {
        self.eeqbc2025.preprocess(input, &mut cache.eeqbc2025)
    }

    pub fn solve_eeqbc2025(
        &self,
        input: GxtbPrescfInput<'_>,
        cache: &mut GxtbModelCache,
    ) -> Result<()> {
        self.eeqbc2025.solve_charges(
            Eeqbc2025SolveInput {
                positions: input.positions,
                translations: input.translations,
                external_potential: input.external_potential,
                total_charge: input.total_charge,
            },
            &self.eeqbc2025_parameters,
            &mut cache.eeqbc2025,
        )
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
        input: GxtbPrescfInput<'_>,
        cache: &mut GxtbModelCache,
    ) -> Result<()> {
        self.atom_map.validate_structure(structure)?;
        if structure.periodic == PeriodicBoundary::None {
            return self.solve_eeqbc2025(input, cache);
        }

        let positions = input.positions.to_owned();
        let lattice = gxtb_lattice_matrix(structure)?;
        let external_potential = input.external_potential.map(|values| values.to_vec());
        self.eeqbc2025.solve_charges_periodic(
            Eeqbc2025PeriodicSolveInput {
                positions: positions.view(),
                lattice: lattice.view(),
                periodic: gxtb_periodic_flags(structure.periodic),
                external_potential: external_potential.as_deref(),
                total_charge: input.total_charge,
            },
            &self.eeqbc2025_parameters,
            &mut cache.eeqbc2025,
        )
    }

    pub fn pre_scf_state(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_numbers: GxtbCoordinationNumberInput<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
    ) -> Result<GxtbPreScfState> {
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

    pub fn pre_scf_state_from_input(&self, input: GxtbPreScfInput<'_>) -> Result<GxtbPreScfState> {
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
        cache: &GxtbModelCache,
    ) -> Result<GxtbPreScfState> {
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
            GxtbCoordinationNumberInput {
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
        cache: &GxtbModelCache,
    ) -> Result<GxtbPreScfState> {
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
        cache: &GxtbModelCache,
    ) -> Result<GxtbPreScfState> {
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
        cache: &GxtbModelCache,
    ) -> Result<GxtbPreScfState> {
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
        cache: &GxtbModelCache,
        derivative_capability: GxtbDerivativeCapability,
    ) -> Result<(GxtbPreScfState, Option<GxtbInternalCoordinationDerivatives>)> {
        let positions = self.positions_from_structure(structure)?;
        let qvszp_coordination_numbers =
            qvszp_coordination_numbers_with_translations(structure, translations)?;
        let d4s_rev_coordination_numbers =
            gxtb_d4s_rev_coordination_numbers(structure, translations)?;
        let internal_derivatives = match derivative_capability {
            GxtbDerivativeCapability::EnergyOnly => None,
            GxtbDerivativeCapability::NuclearDerivatives => Some(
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
            GxtbCoordinationNumberInput {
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
                .map(GxtbInternalCoordinationDerivatives::shared_coordination_numbers),
        )?;
        Ok((state, internal_derivatives))
    }

    fn pre_scf_state_from_parts(
        &self,
        positions: ArrayView2<'_, Real>,
        translations: ArrayView2<'_, Real>,
        coordination_number_input: GxtbCoordinationNumberInput<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
        qvszp_effective_charge_parameters: &[QvszpEffectiveChargeParameters],
    ) -> Result<GxtbPreScfState> {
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
        coordination_number_input: GxtbCoordinationNumberInput<'_>,
        qvszp_charges: &[Real],
        eeqbc_charges: &[Real],
        qvszp_effective_charge_parameters: &[QvszpEffectiveChargeParameters],
        internal_owner: Option<Arc<Array1<Real>>>,
    ) -> Result<GxtbPreScfState> {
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

        let coordination_numbers = GxtbCoordinationNumbers::from_input_with_internal_owner(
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

        Ok(GxtbPreScfState {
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
        input: GxtbRepulsionInput<'_>,
        cache: &mut GxtbModelCache,
    ) -> Result<()> {
        self.validate_repulsion_input(&input)?;
        update_repulsion_cache(
            input.positions,
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            input.coordination_numbers,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            input.translations,
            &self.repulsion.parameters,
            &mut cache.repulsion,
        );
        Ok(())
    }

    pub fn repulsion_energy_atomwise(
        &self,
        input: GxtbRepulsionInput<'_>,
        cache: &mut GxtbModelCache,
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
        input: GxtbRepulsionInput<'_>,
        cache: &mut GxtbModelCache,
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
        cache: &mut GxtbModelCache,
    ) -> Result<Real> {
        let GxtbModelCache {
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
        update_repulsion_cache(
            positions,
            self.atom_map.element_ids(),
            self.atom_map.atomic_numbers(),
            coordination_numbers,
            self.repulsion.element.rep_alpha.as_slice(),
            self.repulsion.element.rep_cn.as_slice(),
            translations,
            &self.repulsion.parameters,
            repulsion,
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
        state: &GxtbPreScfState,
        cache: &mut GxtbModelCache,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_energy(state.repulsion_input(), cache)
    }

    pub fn repulsion_energy_from_pre_scf_state_with_charges(
        &self,
        state: &GxtbPreScfState,
        charges: &[Real],
        cache: &mut GxtbModelCache,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_energy(
            GxtbRepulsionInput {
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
        state: &GxtbPreScfState,
        coordination_derivatives: ArrayView3<'_, Real>,
        coordination_strain_derivatives: ArrayView3<'_, Real>,
        charges: &[Real],
        cache: &mut GxtbModelCache,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        let natoms = self.atom_map.natoms();
        let zero_charge_derivatives = Array3::<Real>::zeros((3, natoms, natoms));
        let zero_charge_strain_derivatives = Array3::<Real>::zeros((3, 3, natoms));
        Ok(repulsion_gradient_sigma(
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
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repulsion_gradient_sigma_from_pre_scf_state_with_derivatives(
        &self,
        state: &GxtbPreScfState,
        coordination_derivatives: ArrayView3<'_, Real>,
        coordination_strain_derivatives: ArrayView3<'_, Real>,
        charge_derivatives: ArrayView3<'_, Real>,
        charge_strain_derivatives: ArrayView3<'_, Real>,
        cache: &mut GxtbModelCache,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<Real> {
        self.validate_pre_scf_state(state)?;
        Ok(repulsion_gradient_sigma(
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
        ))
    }

    /// Add the g-xTB repulsion charge potential using pre-SCF geometry/CN state.
    ///
    /// The closed `get_potential` path uses the same internal CN channel as
    /// non-gradient repulsion energy, but the charges come from the current SCF
    /// wavefunction (`wfn%qat`), not from the pre-SCF EEQBC seed.
    pub fn repulsion_charge_potential_from_pre_scf_state_with_charges(
        &self,
        state: &GxtbPreScfState,
        charges: &[Real],
        cache: &mut GxtbModelCache,
        potential: &mut [Real],
    ) -> Result<()> {
        self.validate_pre_scf_state(state)?;
        self.repulsion_charge_potential(
            GxtbRepulsionInput {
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
    ) -> Result<BasisSet> {
        let table = gxtb_qvszp_basis_table();
        self.qvszp_descriptor_basis_set_from_pre_scf_state(structure, &table, state)
    }

    pub fn h0_qvszp_basis_set_from_pre_scf_state(
        &self,
        structure: &Structure,
        table: &QvszpBasisTable,
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
    ) -> Result<GxtbShellTbRuntime> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbShellTbRuntime::from_gxtb_tables_with_translations(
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
        state: &GxtbPreScfState,
    ) -> Result<GxtbAnisotropicElectrostatics> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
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
        state: &GxtbPreScfState,
        reference_distances: ArrayView2<'_, Real>,
        parameters: GxtbMfxKernelParameters,
    ) -> Result<GxtbMfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbMfxDenseFock::from_gxtb_tables(structure, basis, reference_distances, parameters)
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
        state: &GxtbPreScfState,
    ) -> Result<GxtbMfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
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
        state: &GxtbPreScfState,
        fock_exchange_fraction: Real,
    ) -> Result<GxtbOfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbOfxDenseFock::from_gxtb_tables(structure, basis, fock_exchange_fraction)
    }

    /// Build the dense OFX contribution with recovered g-xTB defaults.
    ///
    /// The x64 `add_exchange` constructor passes `alpha = 0.15`; that scalar is
    /// used to scale the recovered one-center `Lambda` table.
    pub fn ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &GxtbPreScfState,
    ) -> Result<GxtbOfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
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
        state: &GxtbPreScfState,
        reference_distances: ArrayView2<'_, Real>,
        parameters: GxtbMfxKernelParameters,
        fock_exchange_fraction: Real,
    ) -> Result<GxtbMfxOfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbMfxOfxDenseFock::from_gxtb_tables(
            structure,
            basis,
            reference_distances,
            parameters,
            fock_exchange_fraction,
        )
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
        state: &GxtbPreScfState,
    ) -> Result<GxtbMfxOfxDenseFock> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
    }

    pub(crate) fn fixed_density_wavefunction_from_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        density: ArrayView2<'_, Real>,
    ) -> Result<Wavefunction> {
        let nao = basis.nao();
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density source density has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        let mut wfn = Wavefunction::new(basis, structure)?;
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
    ) -> Result<Wavefunction> {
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
        let mut wfn = Wavefunction::new(basis, structure)?;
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
        state: &GxtbPreScfState,
        one_electron: &GxtbOneElectronHamiltonian,
        wfn: &Wavefunction,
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
        let spin = GxtbSpinPolarization::from_gxtb_tables(structure, basis)?;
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

        let total_energy_without_recovered_kfock = eeht.energy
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
        let total_energy = total_energy_without_recovered_kfock + ekfock.energy;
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
            total_energy_without_recovered_kfock,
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
        state: &GxtbPreScfState,
        one_electron: &GxtbOneElectronHamiltonian,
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
        state: &GxtbPreScfState,
        one_electron: &GxtbOneElectronHamiltonian,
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
        wfn: &Wavefunction,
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
            .first_order()
            .offsite_potential_from_kernel(basis, runtime.second_order_cache().amat())?;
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
            .accumulate_binary_shell_resolved_potential_into(
                basis,
                qsh.view(),
                e4_shell_potential.view_mut(),
            )?;
        let e4_energy = runtime
            .fourth_order()
            .binary_shell_resolved_energy(basis, qsh.view())?;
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
    pub fn fixed_density_released_exchange_component_from_spin_densities_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
        wfn: &Wavefunction,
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
            exchange_weights.recovered_kfock_hadamard * exchange_energy.recovered_kfock_hadamard,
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
        state: &GxtbPreScfState,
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

    fn fixed_density_component_sources_from_wavefunction_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &GxtbPreScfState,
        wfn: &Wavefunction,
        include_legacy_shell_coulomb_scalar: bool,
        include_repulsion_scalar: bool,
        include_aes_scalar: bool,
        include_dispersion_potential: bool,
    ) -> Result<GxtbFixedDensityRecoveredComponentSources> {
        self.atom_map.validate_structure(structure)?;
        self.validate_pre_scf_state(state)?;

        let mut potential = ScfPotentialScratch::new(structure, basis, 1);
        if include_legacy_shell_coulomb_scalar {
            let h0 = CoreHamiltonian::new_gxtb(structure, basis)?;
            if uses_legacy_shell_coulomb_for_structure(&h0, structure) {
                let legacy_shell_coulomb = shell_coulomb_potential(structure, basis, wfn);
                for ish in 0..basis.nsh.min(legacy_shell_coulomb.len()) {
                    potential.vsh[[ish, 0]] += legacy_shell_coulomb[ish];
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
            let ctx = Context::default();
            let d4 = D4Dispersion::from_gxtb_binary_wired(structure);
            let mut d4_cache = ContainerCache::new();
            d4.update(structure, &mut d4_cache)?;
            let mut d4_atom_potential = Array1::<Real>::zeros(structure.natoms);
            d4.get_potential_into(&ctx, structure, &mut d4_cache, wfn, &mut d4_atom_potential)?;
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

        Ok(GxtbFixedDensityRecoveredComponentSources {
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
    pub fn fixed_density_component_sources_from_pre_scf_seed_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &GxtbPreScfState,
    ) -> Result<GxtbFixedDensityRecoveredComponentSources> {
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

    pub fn fixed_density_component_sources_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &GxtbPreScfState,
        density: ArrayView2<'_, Real>,
    ) -> Result<GxtbFixedDensityRecoveredComponentSources> {
        let wfn =
            self.fixed_density_wavefunction_from_density(structure, basis, integrals, density)?;
        self.fixed_density_component_sources_from_wavefunction_source_state(
            structure, basis, integrals, state, &wfn, true, true, true, true,
        )
    }

    pub fn fixed_density_component_sources_from_pre_scf_mixed_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &GxtbPreScfState,
        density: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        dipoles: ArrayView2<'_, Real>,
        quadrupoles_fortran: ArrayView2<'_, Real>,
    ) -> Result<GxtbFixedDensityRecoveredComponentSources> {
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

    pub fn fixed_density_fock_from_recovered_mixed_source_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        state: &GxtbPreScfState,
        one_electron: ArrayView2<'_, Real>,
        density: ArrayView2<'_, Real>,
        atomic_charges: ArrayView1<'_, Real>,
        shell_charges: ArrayView1<'_, Real>,
        dipoles: ArrayView2<'_, Real>,
        quadrupoles_fortran: ArrayView2<'_, Real>,
    ) -> Result<GxtbFixedDensityRecoveredFullFockReplay> {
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

        Ok(GxtbFixedDensityRecoveredFullFockReplay {
            sources,
            assembly: GxtbFixedDensityComponentFockAssembly {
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
        state: &GxtbPreScfState,
        wfn: &Wavefunction,
        runtime: &mut GxtbShellTbRuntime,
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
        state: &GxtbPreScfState,
        wfn: &Wavefunction,
        runtime: &mut GxtbShellTbRuntime,
    ) -> Result<GxtbShellTbEnergy> {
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
        state: &GxtbPreScfState,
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
        state: &GxtbPreScfState,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            structure,
            basis,
            state,
            translations,
            GxtbPbcAcpContraction::binary_for_structure(structure),
        )
    }

    /// Build the g-xTB ACP matrix using an explicit PBC contraction policy.
    ///
    /// Use `Binary3dStubZero` only for xtb-binary parity recovery. The explicit
    /// `SumOverlapThenContract` policy remains the paper-aligned Gamma-point
    /// extension of the SI Eq. 78c auxiliary-overlap product.
    pub fn acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        state: &GxtbPreScfState,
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
    /// `one_electron_hamiltonian_from_pre_scf_state_with_acp_basis` with the
    /// normal q-vSZP descriptor basis.
    pub fn one_electron_hamiltonian_from_pre_scf_state(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        state: &GxtbPreScfState,
    ) -> Result<GxtbOneElectronHamiltonian> {
        self.one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            structure, basis, integrals, basis, state,
        )
    }

    /// Build `H_EHT + H_ACP` with separate binary-observed AO bases.
    ///
    /// The recovered `get_acp` call uses the normal q-vSZP descriptor callback
    /// basis for ACP, while H0/EHT uses the H0-adapted q-vSZP basis. The two
    /// matrices are added only after their AO dimensions are checked.
    pub fn one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &GxtbPreScfState,
    ) -> Result<GxtbOneElectronHamiltonian> {
        let translations = gxtb_lattice_translations(structure, h0_basis.realspace_cutoff(None))?;
        self.one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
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

    /// The default ACP contraction is binary-facing: finite systems use the
    /// finite ACP projector generator, while periodic systems use the recovered
    /// zero ACP gate. Use the `_and_acp_contraction` variant to request a
    /// paper/Gamma lattice contraction explicitly.
    pub fn one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &GxtbPreScfState,
        translations: ArrayView2<'_, Real>,
    ) -> Result<GxtbOneElectronHamiltonian> {
        self
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
                structure,
                h0_basis,
                integrals,
                acp_basis,
                state,
                translations,
                GxtbPbcAcpContraction::binary_for_structure(structure),
            )
    }

    /// Build `H_EHT + H_ACP` with a selectable periodic ACP contraction.
    pub fn one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &GxtbPreScfState,
        translations: ArrayView2<'_, Real>,
        acp_contraction: GxtbPbcAcpContraction,
    ) -> Result<GxtbOneElectronHamiltonian> {
        self.one_electron_hamiltonian_from_pre_scf_state_with_prepared_acp_source(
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
    fn one_electron_hamiltonian_from_pre_scf_state_with_prepared_acp_source(
        &self,
        structure: &Structure,
        h0_basis: &BasisSet,
        integrals: &HamiltonianIntegrals,
        acp_basis: &BasisSet,
        state: &GxtbPreScfState,
        translations: ArrayView2<'_, Real>,
        acp_contraction: GxtbPbcAcpContraction,
        prepared_finite_acp_source: Option<&AcpProjectorSource>,
        prepared_h_eht: Option<Array2<Real>>,
        prepared_h1_anisotropy: Option<Array2<Real>>,
        retain_component_planes: bool,
    ) -> Result<GxtbOneElectronHamiltonian> {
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
        let released_periodic_owner = structure.periodic != PeriodicBoundary::None
            && acp_contraction == GxtbPbcAcpContraction::Binary3dStubZero;
        if released_periodic_owner {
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
            if structure.periodic != PeriodicBoundary::None && !released_periodic_owner {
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
        } else if released_periodic_owner {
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
            let field = gxtb_h0_binary_anisotropy_field(structure)?;
            let (_h1_integrals, matrix) =
                build_integral_bundle_and_local_centered_vector_matrix_for_structure(
                    acp_basis,
                    structure,
                    field.view(),
                )?;
            matrix
        };
        // The released periodic ACP owner is identically zero. Runtime compact
        // preparation can omit both its computation and its dense zero matrix.
        let h_acp = if !retain_component_planes && released_periodic_owner {
            None
        } else if let Some(source) = prepared_finite_acp_source {
            if structure.periodic != PeriodicBoundary::None
                || acp_contraction != GxtbPbcAcpContraction::SumOverlapThenContract
            {
                return Err(Error::InvalidInput(
                    "prepared finite ACP source cannot be used with a periodic/non-finite contraction"
                        .to_string(),
                ));
            }
            Some(source.hamiltonian()?)
        } else {
            Some(
                self.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                    structure,
                    acp_basis,
                    state,
                    translations.view(),
                    acp_contraction,
                )?,
            )
        };
        if h_eht.dim() != h_h1_anisotropy.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-electron H0 dimensions {:?} and H1-anisotropy dimensions {:?} do not match",
                h_eht.dim(),
                h_h1_anisotropy.dim()
            )));
        }
        if let Some(h_acp) = h_acp.as_ref() {
            if h_eht.dim() != h_acp.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB one-electron H0 dimensions {:?} and ACP dimensions {:?} do not match",
                    h_eht.dim(),
                    h_acp.dim()
                )));
            }
        }

        if retain_component_planes {
            let h_acp = h_acp.expect("full one-electron ledger requires an ACP component plane");
            let mut hamiltonian = h_eht.clone();
            hamiltonian += &h_h1_anisotropy;
            hamiltonian += &h_acp;
            Ok(GxtbOneElectronHamiltonian {
                h_eht,
                h_h1_anisotropy,
                h_acp,
                hamiltonian,
            })
        } else {
            let mut hamiltonian = h_eht;
            hamiltonian += &h_h1_anisotropy;
            if let Some(h_acp) = h_acp.as_ref() {
                hamiltonian += h_acp;
            }
            Ok(GxtbOneElectronHamiltonian {
                h_eht: Array2::zeros((0, 0)),
                h_h1_anisotropy: Array2::zeros((0, 0)),
                h_acp: Array2::zeros((0, 0)),
                hamiltonian,
            })
        }
    }

    pub fn repulsion_charge_potential(
        &self,
        input: GxtbRepulsionInput<'_>,
        cache: &mut GxtbModelCache,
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

    fn validate_repulsion_input(&self, input: &GxtbRepulsionInput<'_>) -> Result<()> {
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

    fn validate_pre_scf_state(&self, state: &GxtbPreScfState) -> Result<()> {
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
    state: &GxtbPreScfState,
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
mod tests {
    use super::{
        gxtb_h0_shell_selfenergy_from_internal_cn, gxtb_lattice_matrix, gxtb_lattice_translations,
        gxtb_periodic_flags, GxtbCoordinationNumberInput, GxtbDerivativeCapability,
        GxtbElementRepulsionParameters, GxtbModel, GxtbPreScfInput, GxtbPrescfInput,
        GxtbRepulsionInput, GxtbRepulsionModel,
    };
    #[cfg(feature = "fixtures")]
    use crate::adjlist::AdjacencyList;
    use crate::coulomb::shell::shell_coulomb_cache;
    #[cfg(feature = "fixtures")]
    use crate::cutoff::lattice_points_for_structure_cutoff;
    use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
    use crate::repulsion::gxtb::{
        repulsion_charge_potential, repulsion_energy_atomwise, update_repulsion_cache,
        GxtbRepulsionCache, GxtbRepulsionChargeLaw, GxtbRepulsionDamping,
        GxtbRepulsionInverseKernel, GxtbRepulsionPairParameters, GxtbRepulsionParameters,
    };
    use crate::scf::potential::ScfPotentialScratch;
    use crate::wavefunction::Wavefunction;
    use crate::xtb::acp::GxtbPbcAcpContraction;
    use crate::xtb::gxtb_shell_tb::{
        GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb, GxtbSecondOrderShellTb,
        GxtbTb1DiscontinuityMode, GxtbThirdOrderShellTb,
    };
    use crate::xtb::gxtb_xtb_param_data;
    use crate::xtb::h0::CoreHamiltonian;
    use crate::xtb::qvszp::{
        gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
        gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers, qvszp_effective_charge,
        QvszpBasisTable, QvszpEffectiveChargeParameters, QvszpElementBasis, QvszpPrimitive,
        QvszpShell, QvszpStandaloneScalingParameters,
    };
    use mctc::env::Real;
    #[cfg(feature = "fixtures")]
    use mctc::io::{read_structure, CoordinateUnit};
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array2};
    #[cfg(feature = "fixtures")]
    use std::path::PathBuf;

    #[test]
    #[cfg(feature = "fixtures")]
    fn released_mno2_h0_uses_normal_qvszp_periodic_boundary() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/component_boundary/mno2_h0_periodic_cutoff_topology.json"
        ))
        .expect("released MnO2 H0 cutoff fixture");
        assert_eq!(
            fixture["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity_systems/MnO2_pyrolusite.poscar");
        let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom)
            .expect("read MnO2 parity structure");
        structure.num_unpaired = 6;
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build MnO2 g-xTB model");
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .expect("prepare MnO2 pre-SCF components");

        let released_cutoff = fixture["released"]["integral_cutoff_bohr"]
            .as_f64()
            .expect("released cutoff");
        let normal_cutoff = prepared.acp_basis.realspace_cutoff(None);
        let adapted_cutoff = prepared.h0_basis.realspace_cutoff(None);
        assert!(
            (normal_cutoff - released_cutoff).abs() <= 5.0e-13,
            "normal q-vSZP cutoff {normal_cutoff:.16e} does not reproduce released {released_cutoff:.16e}"
        );
        assert!(
            adapted_cutoff - normal_cutoff > 0.5,
            "test must distinguish the wider H0-adapted cutoff: normal={normal_cutoff:.16e}, adapted={adapted_cutoff:.16e}"
        );

        let adjacency_count = |cutoff: Real| {
            let translations = lattice_points_for_structure_cutoff(&structure, cutoff)
                .expect("build MnO2 lattice points");
            AdjacencyList::from_structure_with_cartesian_translations(
                &structure,
                &translations,
                cutoff,
                false,
            )
            .nlat()
            .len()
        };
        assert_eq!(
            adjacency_count(normal_cutoff),
            fixture["released"]["call_count"].as_u64().unwrap() as usize,
            "normal q-vSZP boundary must reproduce the released diat_trafo call count"
        );
        assert_eq!(
            adjacency_count(adapted_cutoff),
            fixture["rust_reproduction"]["h0_adapted_boundary_call_count"]
                .as_u64()
                .unwrap() as usize,
            "fixture must remain sensitive to the formerly wider H0 boundary"
        );

        for entry in fixture["released"]["selected_final_h0_entries"]
            .as_array()
            .expect("selected released H0 entries")
        {
            let row = entry["row"].as_u64().unwrap() as usize;
            let column = entry["column"].as_u64().unwrap() as usize;
            let expected = entry["value"].as_f64().unwrap();
            let actual = prepared.one_electron.hamiltonian[[row, column]];
            assert!(
                (actual - expected).abs() <= 2.0e-14,
                "MnO2 final H0[{row},{column}] mismatch: Rust={actual:.16e}, released={expected:.16e}"
            );
        }
    }

    fn matrix_frobenius_diff(
        lhs: ndarray::ArrayView2<'_, Real>,
        rhs: ndarray::ArrayView2<'_, Real>,
    ) -> Real {
        assert_eq!(lhs.dim(), rhs.dim());
        lhs.iter()
            .zip(rhs.iter())
            .map(|(lhs, rhs)| {
                let diff = lhs - rhs;
                diff * diff
            })
            .sum::<Real>()
            .sqrt()
    }

    fn assert_symmetric_matrix(matrix: ndarray::ArrayView2<'_, Real>, tol: Real) {
        assert_eq!(matrix.nrows(), matrix.ncols());
        for row in 0..matrix.nrows() {
            for col in 0..row {
                assert!(
                    (matrix[[row, col]] - matrix[[col, row]]).abs() <= tol,
                    "matrix is not symmetric at ({row},{col})"
                );
            }
        }
    }

    fn test_structure() -> Structure {
        Structure::new(
            vec![Element::Hydrogen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
        )
        .unwrap()
    }

    #[test]
    fn derivative_capability_streams_acp_response_without_retained_tape() {
        let structure = test_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let energy = model
            .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
                &structure,
                structure.total_charge,
                GxtbDerivativeCapability::EnergyOnly,
            )
            .expect("prepare energy-only components");
        let derivatives = model
            .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
                &structure,
                structure.total_charge,
                GxtbDerivativeCapability::NuclearDerivatives,
            )
            .expect("prepare derivative-ready components");
        let legacy = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .expect("prepare legacy components");

        assert_eq!(
            energy.derivative_capability,
            GxtbDerivativeCapability::EnergyOnly
        );
        assert_eq!(
            derivatives.derivative_capability,
            GxtbDerivativeCapability::NuclearDerivatives
        );
        assert_eq!(
            legacy.derivative_capability,
            GxtbDerivativeCapability::NuclearDerivatives
        );
        assert_eq!(energy.acp_source, derivatives.acp_source);
        assert_eq!(energy.one_electron, derivatives.one_electron);
    }

    #[test]
    fn derivative_capability_owns_one_internal_cn_derivative_bundle() {
        let structure = test_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let energy = model
            .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
                &structure,
                structure.total_charge,
                GxtbDerivativeCapability::EnergyOnly,
            )
            .expect("prepare energy-only components");
        let derivatives = model
            .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
                &structure,
                structure.total_charge,
                GxtbDerivativeCapability::NuclearDerivatives,
            )
            .expect("prepare derivative-ready components");

        assert!(energy.internal_coordination_derivatives.is_none());
        let bundle = derivatives
            .internal_coordination_derivatives
            .as_ref()
            .expect("derivative-ready preparation must retain one internal-CN bundle");
        assert_eq!(
            bundle.coordination_numbers(),
            derivatives.state.coordination_numbers().internal()
        );
        assert_eq!(bundle.cartesian_derivatives().dim(), (3, 2, 2));
        assert_eq!(bundle.lattice_derivatives().dim(), (3, 3, 2));
    }

    fn magnetite_fe3o4_pbc_structure() -> Structure {
        let a = 15.8;
        let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let mut structure = Structure::new(
            vec![
                Element::Iron,
                Element::Iron,
                Element::Iron,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);
        structure.num_unpaired = 4;
        structure
    }

    fn sorted_translation_rows(translations: ndarray::ArrayView2<'_, Real>) -> Vec<[i64; 3]> {
        let mut rows = translations
            .rows()
            .into_iter()
            .map(|row| {
                [
                    (row[0] * 1.0e9).round() as i64,
                    (row[1] * 1.0e9).round() as i64,
                    (row[2] * 1.0e9).round() as i64,
                ]
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    }

    fn pair_parameters() -> GxtbRepulsionPairParameters {
        GxtbRepulsionPairParameters {
            r_offset: 0.1,
            inverse: GxtbRepulsionInverseKernel {
                first_order: 0.3,
                scale: 1.2,
                second_order: 0.07,
                third_order: 0.011,
                fourth_order: 0.001,
            },
            damping: GxtbRepulsionDamping {
                primary_exponent: 1.5,
                secondary_exponent: 2.068,
                secondary_alpha_scale: 0.73,
                secondary_weight: 2.0,
            },
        }
    }

    fn repulsion_model() -> GxtbRepulsionModel {
        let mut rep_alpha = vec![0.0; 8];
        let mut rep_cn = vec![0.0; 8];
        let mut rep_zeff = vec![0.0; 8];
        let mut rep_q = vec![0.0; 8];
        rep_alpha[0] = 0.6;
        rep_cn[0] = 0.2;
        rep_zeff[0] = 1.5;
        rep_q[0] = 0.2;
        rep_alpha[7] = 0.9;
        rep_cn[7] = 0.3;
        rep_zeff[7] = 8.0;
        rep_q[7] = 0.4;

        GxtbRepulsionModel::new(
            GxtbElementRepulsionParameters::new(rep_alpha, rep_cn, rep_zeff, rep_q).unwrap(),
            GxtbRepulsionParameters {
                pairs: Array2::from_elem((2, 2), pair_parameters()),
                cutoff: 5.0,
            },
        )
    }

    fn qvszp_effective_charge_parameters() -> Vec<QvszpEffectiveChargeParameters> {
        let mut parameters = vec![QvszpEffectiveChargeParameters::default(); 8];
        parameters[0] = QvszpEffectiveChargeParameters {
            k0: 1.0,
            k1: 0.5,
            k2: 0.25,
            k3: 2.0,
        };
        parameters[7] = QvszpEffectiveChargeParameters {
            k0: 0.75,
            k1: -0.2,
            k2: 0.1,
            k3: -0.4,
        };
        parameters
    }

    fn small_qvszp_table() -> QvszpBasisTable {
        QvszpBasisTable {
            elements: vec![
                QvszpElementBasis {
                    atomic_number: 1,
                    scaling: QvszpStandaloneScalingParameters::default(),
                    shells: vec![QvszpShell {
                        angular: 0,
                        primitives: vec![
                            QvszpPrimitive {
                                exponent: 1.0,
                                coefficient: 0.7,
                                charge_coefficient: 0.2,
                            },
                            QvszpPrimitive {
                                exponent: 2.0,
                                coefficient: 0.3,
                                charge_coefficient: -0.1,
                            },
                        ],
                    }],
                },
                QvszpElementBasis {
                    atomic_number: 8,
                    scaling: QvszpStandaloneScalingParameters::default(),
                    shells: vec![
                        QvszpShell {
                            angular: 0,
                            primitives: vec![
                                QvszpPrimitive {
                                    exponent: 3.0,
                                    coefficient: 0.4,
                                    charge_coefficient: 0.05,
                                },
                                QvszpPrimitive {
                                    exponent: 5.0,
                                    coefficient: 0.2,
                                    charge_coefficient: 0.03,
                                },
                            ],
                        },
                        QvszpShell {
                            angular: 1,
                            primitives: vec![
                                QvszpPrimitive {
                                    exponent: 1.5,
                                    coefficient: 0.6,
                                    charge_coefficient: -0.02,
                                },
                                QvszpPrimitive {
                                    exponent: 2.5,
                                    coefficient: 0.1,
                                    charge_coefficient: 0.04,
                                },
                            ],
                        },
                    ],
                },
            ],
        }
    }

    #[test]
    fn pre_scf_state_keeps_qvszp_and_internal_cn_channels_separate() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let eeqbc_cn = [0.11, 0.22];
        let qvszp_cn = [4.0, 9.0];
        let internal_cn = [0.25, 0.81];
        let d4s_rev_cn = [1.5, 1.6];
        let qvszp_charges = [0.2, -0.3];
        let eeqbc_charges = [0.05, -0.1];
        let qvszp_parameters = qvszp_effective_charge_parameters();

        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &eeqbc_cn,
                    qvszp: &qvszp_cn,
                    internal: &internal_cn,
                    d4s_rev: &d4s_rev_cn,
                },
                qvszp_charges: &qvszp_charges,
                eeqbc_charges: &eeqbc_charges,
                qvszp_effective_charge_parameters: &qvszp_parameters,
            })
            .expect("build typed g-xTB pre-SCF state");

        assert_eq!(state.coordination_numbers().eeqbc(), &eeqbc_cn);
        assert_eq!(state.coordination_numbers().qvszp(), &qvszp_cn);
        assert_eq!(state.coordination_numbers().internal(), &internal_cn);
        assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);
        assert_eq!(state.eeqbc_charges(), &eeqbc_charges);

        let expected_h = qvszp_effective_charge(
            qvszp_charges[0],
            qvszp_cn[0],
            eeqbc_charges[0],
            qvszp_parameters[0],
        );
        let expected_o = qvszp_effective_charge(
            qvszp_charges[1],
            qvszp_cn[1],
            eeqbc_charges[1],
            qvszp_parameters[7],
        );
        assert!((state.qvszp_effective_charges()[0] - expected_h).abs() < 1.0e-14);
        assert!((state.qvszp_effective_charges()[1] - expected_o).abs() < 1.0e-14);

        let h0_h_parameters = gxtb_h0_qvszp_effective_charge_parameters(1, qvszp_parameters[0])
            .expect("H H0 q-vSZP parameters");
        let h0_o_parameters = gxtb_h0_qvszp_effective_charge_parameters(8, qvszp_parameters[7])
            .expect("O H0 q-vSZP parameters");
        let expected_h_h0 = qvszp_effective_charge(
            qvszp_charges[0],
            qvszp_cn[0],
            eeqbc_charges[0],
            h0_h_parameters,
        );
        let expected_o_h0 = qvszp_effective_charge(
            qvszp_charges[1],
            qvszp_cn[1],
            eeqbc_charges[1],
            h0_o_parameters,
        );
        assert!((state.h0_qvszp_effective_charges()[0] - expected_h_h0).abs() < 1.0e-14);
        assert!((state.h0_qvszp_effective_charges()[1] - expected_o_h0).abs() < 1.0e-14);
        assert_ne!(
            state.qvszp_effective_charges()[0],
            state.h0_qvszp_effective_charges()[0],
            "H0 q-vSZP effective charges must be stored separately from normal q-vSZP"
        );

        let mut state_cache = model.new_cache();
        let state_energy = model
            .repulsion_energy_from_pre_scf_state(&state, &mut state_cache)
            .unwrap();

        let mut direct_cache = model.new_cache();
        let direct_energy = model
            .repulsion_energy(
                GxtbRepulsionInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    coordination_numbers: &internal_cn,
                    charges: &eeqbc_charges,
                },
                &mut direct_cache,
            )
            .unwrap();
        assert!((state_energy - direct_energy).abs() < 1.0e-14);
    }

    #[test]
    fn pre_scf_state_uses_extracted_qvszp_parameters_by_default() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let coordination_numbers = GxtbCoordinationNumberInput {
            eeqbc: &[0.11, 0.22],
            qvszp: &[4.0, 9.0],
            internal: &[0.25, 0.81],
            d4s_rev: &[1.5, 1.6],
        };
        let qvszp_charges = [0.2, -0.3];
        let eeqbc_charges = [0.05, -0.1];
        let parameters = gxtb_qvszp_effective_charge_parameters();

        let default_state = model
            .pre_scf_state(
                positions.view(),
                translations.view(),
                coordination_numbers,
                &qvszp_charges,
                &eeqbc_charges,
            )
            .expect("build pre-SCF state from extracted q-vSZP tables");
        let explicit_state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers,
                qvszp_charges: &qvszp_charges,
                eeqbc_charges: &eeqbc_charges,
                qvszp_effective_charge_parameters: &parameters,
            })
            .expect("build pre-SCF state with explicit extracted q-vSZP tables");

        assert_eq!(
            default_state.qvszp_effective_charges(),
            explicit_state.qvszp_effective_charges()
        );
        assert_eq!(
            default_state.h0_qvszp_effective_charges(),
            explicit_state.h0_qvszp_effective_charges()
        );
    }

    #[test]
    fn pre_scf_state_lowers_qvszp_basis_from_effective_charges() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let qvszp_parameters = qvszp_effective_charge_parameters();
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &[0.25, 0.81],
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &qvszp_parameters,
            })
            .expect("build typed g-xTB pre-SCF state");
        let table = small_qvszp_table();

        let basis = model
            .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower q-vSZP basis from typed pre-SCF state");
        let direct = table
            .gxtb_basis_set(&structure, state.qvszp_effective_charges())
            .expect("direct q-vSZP lowering from state qeff");

        assert_eq!(basis.atomic_numbers, direct.atomic_numbers);
        assert_eq!(basis.nsh_at, direct.nsh_at);
        assert_eq!(
            basis.cgtos[0][0].coefficients,
            direct.cgtos[0][0].coefficients
        );
        assert_eq!(
            basis.cgtos[1][0].coefficients,
            direct.cgtos[1][0].coefficients
        );
    }

    #[test]
    fn pre_scf_state_lowers_h0_qvszp_basis_from_h0_effective_charges() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let qvszp_parameters = qvszp_effective_charge_parameters();
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &[0.25, 0.81],
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &qvszp_parameters,
            })
            .expect("build typed g-xTB pre-SCF state");
        let table = small_qvszp_table();

        let h0_basis = model
            .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower H0-adapted q-vSZP basis from typed pre-SCF state");
        let direct = table
            .gxtb_h0_basis_set(&structure, state.h0_qvszp_effective_charges())
            .expect("direct H0 q-vSZP lowering from state qeff");
        let normal = model
            .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower normal q-vSZP basis from typed pre-SCF state");

        assert_eq!(h0_basis.atomic_numbers, direct.atomic_numbers);
        assert_eq!(h0_basis.nsh_at, vec![1, 2]);
        assert_eq!(h0_basis.nsh, 3);
        assert_eq!(h0_basis.nao, 5);
        let h0_h_shells = h0_basis.get_atom_shells(0);
        let h0_o_shells = h0_basis.get_atom_shells(1);
        let direct_h_shells = direct.get_atom_shells(0);
        let direct_o_shells = direct.get_atom_shells(1);
        let normal_h_shells = normal.get_atom_shells(0);
        assert_eq!(
            h0_h_shells[0].cgto.exponents,
            direct_h_shells[0].cgto.exponents
        );
        assert_eq!(
            h0_o_shells[1].cgto.exponents,
            direct_o_shells[1].cgto.exponents
        );
        assert!(
            (h0_h_shells[0].cgto.exponents[0]
                - normal_h_shells[0].cgto.exponents[0]
                    * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[0][0])
                .abs()
                < 1.0e-14
        );
        assert_ne!(
            h0_h_shells[0].cgto.coefficients, normal_h_shells[0].cgto.coefficients,
            "H0 q-vSZP basis must use H0-scaled effective charges, not normal q-vSZP qeff"
        );
    }

    #[test]
    fn pre_scf_state_lowers_generated_gxtb_qvszp_bases_by_default() {
        let structure = test_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let parameters = gxtb_qvszp_effective_charge_parameters();
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &[0.25, 0.81],
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &parameters,
            })
            .expect("build typed g-xTB pre-SCF state");
        let table = gxtb_qvszp_basis_table();

        let default_normal = model
            .qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower default normal q-vSZP basis");
        let explicit_normal = model
            .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower explicit normal q-vSZP basis");
        assert_eq!(default_normal.nsh_at, explicit_normal.nsh_at);
        assert_eq!(default_normal.nao_sh, explicit_normal.nao_sh);
        assert_eq!(
            default_normal.cgtos[0][0].coefficients,
            explicit_normal.cgtos[0][0].coefficients
        );

        let default_descriptor = model
            .qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower default descriptor q-vSZP basis");
        let explicit_descriptor = model
            .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower explicit descriptor q-vSZP basis");
        assert_eq!(default_descriptor.nsh_at, explicit_descriptor.nsh_at);
        assert_eq!(
            default_descriptor.cgtos[1][0].coefficients,
            explicit_descriptor.cgtos[1][0].coefficients
        );

        let default_h0 = model
            .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower default H0 q-vSZP basis");
        let explicit_h0 = model
            .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
            .expect("lower explicit H0 q-vSZP basis");
        assert_eq!(default_h0.nsh_at, explicit_h0.nsh_at);
        assert_eq!(default_h0.nao_sh, explicit_h0.nao_sh);
        assert_eq!(default_h0.cgtos.len(), explicit_h0.cgtos.len());
        for (default_atom, explicit_atom) in default_h0.cgtos.iter().zip(explicit_h0.cgtos.iter()) {
            assert_eq!(default_atom.len(), explicit_atom.len());
            for (default_shell, explicit_shell) in default_atom.iter().zip(explicit_atom.iter()) {
                assert_eq!(default_shell.exponents, explicit_shell.exponents);
                assert_eq!(default_shell.coefficients, explicit_shell.coefficients);
            }
        }
        assert_ne!(
            default_h0.cgtos[0][0].coefficients, default_normal.cgtos[0][0].coefficients,
            "default H0 basis must stay separate from normal q-vSZP"
        );
    }

    #[test]
    fn model_adds_shell_tb_potentials_from_pre_scf_internal_cn_and_wavefunction_charges() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let internal_cn = [0.25, 0.81];
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &internal_cn,
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &qvszp_effective_charge_parameters(),
            })
            .expect("build g-xTB pre-SCF state");
        let basis = model
            .qvszp_basis_set_from_pre_scf_state(&structure, &small_qvszp_table(), &state)
            .expect("lower normal q-vSZP basis");

        let mut wfn = Wavefunction::new(&basis, &structure).expect("wavefunction");
        wfn.qat[0] = array![0.2, -0.2];
        wfn.qsh[0] = array![0.2, -0.08, -0.12];

        let mut runtime = model
            .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
            .expect("build g-xTB shell TB runtime");
        let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
        model
            .add_shell_tb_potential_from_pre_scf_state(
                &structure,
                &basis,
                &state,
                &wfn,
                &mut runtime,
                &mut potential,
            )
            .expect("add g-xTB shell TB potential");

        let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            &structure,
            &basis,
            &internal_cn,
            GxtbTb1DiscontinuityMode::BinaryHalf,
        )
        .expect("reference first-order shell TB");
        let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &internal_cn)
            .expect("reference second-order shell TB");
        let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &internal_cn)
            .expect("reference third-order shell TB");
        let tb4 = GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis)
            .expect("reference fourth-order atom TB");
        let mut tb2_cache =
            shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis).unwrap();

        let mut expected_vat = ndarray::Array1::zeros(structure.natoms);
        let mut expected_vsh = ndarray::Array1::zeros(basis.nsh);
        let mut tb1_atom = ndarray::Array1::zeros(structure.natoms);
        tb1.accumulate_onsite_potential_into(
            &basis,
            wfn.qat[0].view(),
            wfn.qsh[0].view(),
            tb1_atom.view_mut(),
            expected_vsh.view_mut(),
        )
        .unwrap();
        expected_vat += &tb1_atom;
        let offsite = tb1
            .offsite_potential_from_kernel(&basis, tb2_cache.amat())
            .expect("first-order offsite shell potential");
        expected_vsh += &offsite;
        tb2_cache
            .accumulate_potential_into(&wfn.qsh[0], expected_vsh.view_mut())
            .expect("second-order shell potential");
        let mut tb3_shell = ndarray::Array1::zeros(basis.nsh);
        // Released finite TB3 suppresses SI Eq. 138 atom writeback.
        tb3.accumulate_potential_released_finite_into(
            &basis,
            wfn.qsh[0].view(),
            tb3_shell.view_mut(),
        )
        .expect("third-order released shell potential");
        expected_vsh += &tb3_shell;
        tb4.accumulate_binary_shell_resolved_potential_into(
            &basis,
            wfn.qsh[0].view(),
            expected_vsh.view_mut(),
        )
        .expect("fourth-order shell-resolved potential");
        for iat in 0..structure.natoms {
            assert!(
                (potential.vat[[iat, 0]] - expected_vat[iat]).abs() < 1.0e-12,
                "TB1 atom potential mismatch at atom {iat}: actual {}, expected {}",
                potential.vat[[iat, 0]],
                expected_vat[iat]
            );
        }
        for ish in 0..basis.nsh {
            assert!(
                (potential.vsh[[ish, 0]] - expected_vsh[ish]).abs() < 1.0e-12,
                "g-xTB shell TB potential mismatch at shell {ish}: actual {}, expected {}",
                potential.vsh[[ish, 0]],
                expected_vsh[ish]
            );
        }
    }

    #[test]
    fn model_evaluates_shell_tb_energy_from_pre_scf_internal_cn_and_wavefunction_charges() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let internal_cn = [0.25, 0.81];
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &internal_cn,
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &qvszp_effective_charge_parameters(),
            })
            .expect("build g-xTB pre-SCF state");
        let basis = model
            .qvszp_basis_set_from_pre_scf_state(&structure, &small_qvszp_table(), &state)
            .expect("lower normal q-vSZP basis");
        let mut wfn = Wavefunction::new(&basis, &structure).expect("wavefunction");
        wfn.qat[0] = array![0.2, -0.2];
        wfn.qsh[0] = array![0.2, -0.08, -0.12];

        let mut runtime = model
            .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
            .expect("build g-xTB shell TB runtime");
        let energy = model
            .shell_tb_energy_from_pre_scf_state(&structure, &basis, &state, &wfn, &mut runtime)
            .expect("evaluate g-xTB shell TB energy");

        let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            &structure,
            &basis,
            &internal_cn,
            GxtbTb1DiscontinuityMode::BinaryHalf,
        )
        .expect("reference first-order shell TB");
        let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &internal_cn)
            .expect("reference second-order shell TB");
        let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &internal_cn)
            .expect("reference third-order shell TB");
        let tb4 = GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis)
            .expect("reference fourth-order atom TB");
        let mut tb2_cache =
            shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis).unwrap();
        let offsite_potential = tb1
            .offsite_potential_from_kernel(&basis, tb2_cache.amat())
            .expect("first-order offsite shell potential");
        let expected_onsite = tb1
            .onsite_energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
            .unwrap();
        let expected_offsite = tb1
            .offsite_energy_from_potential(wfn.qsh[0].view(), offsite_potential.view())
            .unwrap();
        let expected_second_order = tb2_cache.energy(&wfn.qsh[0]).unwrap();
        let expected_third_order = tb3
            .energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
            .unwrap();
        let expected_fourth_order = tb4
            .binary_shell_resolved_energy(&basis, wfn.qsh[0].view())
            .unwrap();

        assert!(
            (energy.first_order_onsite - expected_onsite).abs() < 1.0e-12,
            "TB1 onsite energy mismatch: actual {}, expected {}",
            energy.first_order_onsite,
            expected_onsite
        );
        assert!(
            (energy.first_order_offsite - expected_offsite).abs() < 1.0e-12,
            "TB1 offsite energy mismatch: actual {}, expected {}",
            energy.first_order_offsite,
            expected_offsite
        );
        assert!(
            (energy.second_order - expected_second_order).abs() < 1.0e-12,
            "TB2 energy mismatch: actual {}, expected {}",
            energy.second_order,
            expected_second_order
        );
        assert!(
            (energy.third_order - expected_third_order).abs() < 1.0e-12,
            "TB3 energy mismatch: actual {}, expected {}",
            energy.third_order,
            expected_third_order
        );
        assert!(
            (energy.fourth_order - expected_fourth_order).abs() < 1.0e-12,
            "TB4 energy mismatch: actual {}, expected {}",
            energy.fourth_order,
            expected_fourth_order
        );
        assert!(
            (energy.total
                - (expected_onsite
                    + expected_offsite
                    + expected_second_order
                    + expected_third_order
                    + expected_fourth_order))
                .abs()
                < 1.0e-12,
            "total shell TB energy mismatch: actual {}, expected {}",
            energy.total,
            expected_onsite
                + expected_offsite
                + expected_second_order
                + expected_third_order
                + expected_fourth_order
        );
    }

    #[test]
    fn model_builds_aes_from_pre_scf_state_with_gxtb_defaults() {
        let structure = test_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let parameters = gxtb_qvszp_effective_charge_parameters();
        let state = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0, 9.0],
                    internal: &[0.25, 0.81],
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &parameters,
            })
            .expect("build typed g-xTB pre-SCF state");

        let aes = model
            .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("build SI Eq. 116 AES model from pre-SCF state");
        assert_eq!(
            aes.reference_distances().dim(),
            (structure.natoms, structure.natoms)
        );
        assert_eq!(aes.dipole_response_scales().len(), structure.natoms);
        let h_expected = 1.0
            + crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[0]
                * ((0.25_f64 + 1.0e-12).sqrt() - 1.0e-6);
        let o_expected = 1.0
            + crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[7]
                * ((0.81_f64 + 1.0e-12).sqrt() - 1.0e-6);
        assert!((aes.dipole_response_scales()[0] - h_expected).abs() < 1.0e-15);
        assert!((aes.dipole_response_scales()[1] - o_expected).abs() < 1.0e-15);
        assert_eq!(
            aes.term_weights(),
            crate::xtb::gxtb_aes::GxtbAesTermWeights::all_paper_terms()
        );
        assert_eq!(aes.fock_term_weights().dipole_quadrupole, 1.0);
        assert_eq!(aes.fock_term_weights().quadrupole_quadrupole, 1.0);
    }

    #[test]
    fn pre_scf_state_rejects_wrong_cn_channel_shape() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let qvszp_parameters = qvszp_effective_charge_parameters();

        let err = model
            .pre_scf_state_from_input(GxtbPreScfInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: GxtbCoordinationNumberInput {
                    eeqbc: &[0.11, 0.22],
                    qvszp: &[4.0],
                    internal: &[0.25, 0.81],
                    d4s_rev: &[1.5, 1.6],
                },
                qvszp_charges: &[0.2, -0.3],
                eeqbc_charges: &[0.05, -0.1],
                qvszp_effective_charge_parameters: &qvszp_parameters,
            })
            .expect_err("wrong q-vSZP CN length must not be accepted");

        assert!(err.to_string().contains("q-vSZP coordination numbers"));
    }

    #[test]
    fn model_repulsion_uses_explicit_charge_state() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let mut cache = model.new_cache();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let coordination_numbers = [0.25, 0.81];
        let eeqbc_charges = [0.5, -0.25];
        let input = GxtbRepulsionInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: &coordination_numbers,
            charges: &eeqbc_charges,
        };

        let mut atomwise_energy: [Real; 2] = [1.0, -2.0];
        model
            .repulsion_energy_atomwise(input, &mut cache, &mut atomwise_energy)
            .unwrap();

        let mut direct_cache = GxtbRepulsionCache::new(2);
        update_repulsion_cache(
            positions.view(),
            model.element_ids(),
            model.atomic_numbers(),
            &coordination_numbers,
            model.repulsion().element.rep_alpha.as_slice(),
            model.repulsion().element.rep_cn.as_slice(),
            translations.view(),
            &model.repulsion().parameters,
            &mut direct_cache,
        );
        let mut direct_energy: [Real; 2] = [1.0, -2.0];
        repulsion_energy_atomwise(
            model.atomic_numbers(),
            GxtbRepulsionChargeLaw::decompiled_linear(
                model.repulsion().element.rep_zeff.as_slice(),
                model.repulsion().element.rep_q.as_slice(),
            ),
            &eeqbc_charges,
            &mut direct_cache,
            &mut direct_energy,
        );

        for (actual, expected) in atomwise_energy.iter().zip(direct_energy.iter()) {
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "model energy mismatch: actual={actual}, expected={expected}"
            );
        }

        let mut potential = [10.0, 20.0];
        model
            .repulsion_charge_potential(input, &mut cache, &mut potential)
            .unwrap();
        let mut direct_potential = [10.0, 20.0];
        repulsion_charge_potential(
            model.atomic_numbers(),
            GxtbRepulsionChargeLaw::decompiled_linear(
                model.repulsion().element.rep_zeff.as_slice(),
                model.repulsion().element.rep_q.as_slice(),
            ),
            &eeqbc_charges,
            &mut direct_cache,
            &mut direct_potential,
        );

        for (actual, expected) in potential.iter().zip(direct_potential.iter()) {
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "model potential mismatch: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn model_cache_owns_eeqbc2025_runtime_state() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let cache = model.new_cache();

        assert_eq!(model.eeqbc2025().atomic_numbers(), model.atomic_numbers());
        assert_eq!(cache.eeqbc2025.charges.len(), model.atomic_numbers().len());
        assert_eq!(cache.eeqbc2025.amat.dim(), (3, 3));
        assert_eq!(cache.eeqbc2025.cmat.dim(), (3, 3));
        assert_eq!(model.eeqbc2025_parameters().elements.len(), 103);
    }

    #[test]
    fn model_updates_eeqbc2025_preprocessing_state() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let coordination_numbers = [0.25, 0.81];
        let mut cache = model.new_cache();

        model
            .update_eeqbc2025(
                crate::multicharge::eeqbc2025::Eeqbc2025Input {
                    positions: positions.view(),
                    translations: translations.view(),
                    coordination_numbers: &coordination_numbers,
                    total_charge: 1.0,
                },
                &mut cache,
            )
            .unwrap();

        assert_eq!(
            cache.eeqbc2025.coordination_numbers.as_slice().unwrap(),
            &coordination_numbers
        );
        assert_eq!(cache.eeqbc2025.total_charge, 1.0);
    }

    #[test]
    fn model_solves_eeqbc2025_and_feeds_repulsion_from_cache() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let mut cache = model.new_cache();

        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut cache,
            )
            .unwrap();

        assert!((cache.eeqbc2025.charges.sum()).abs() < 1.0e-12);
        assert!(cache
            .eeqbc2025
            .coordination_numbers
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(cache
            .eeqbc2025
            .charges
            .iter()
            .all(|value| value.is_finite()));

        let energy = model
            .repulsion_energy_from_eeqbc_state(positions.view(), translations.view(), &mut cache)
            .unwrap();

        let mut direct_cache = model.new_cache();
        let direct_input = GxtbRepulsionInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: cache.eeqbc2025.coordination_numbers.as_slice().unwrap(),
            charges: cache.eeqbc2025.charges.as_slice().unwrap(),
        };
        let direct_energy = model
            .repulsion_energy(direct_input, &mut direct_cache)
            .unwrap();

        assert!((energy - direct_energy).abs() < 1.0e-14);
    }

    #[test]
    fn model_builds_pre_scf_state_from_solved_eeqbc_and_qvszp_cn() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let mut cache = model.new_cache();
        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut cache,
            )
            .unwrap();
        let qvszp_cn = qvszp_coordination_numbers(&structure).unwrap();
        let internal_cn = [0.41, 0.52, 0.63];
        let d4s_rev_cn = [1.1, 1.2, 1.3];

        let state = model
            .pre_scf_state_from_solved_eeqbc(
                positions.view(),
                translations.view(),
                qvszp_cn.as_slice().unwrap(),
                &internal_cn,
                &d4s_rev_cn,
                &cache,
            )
            .expect("build g-xTB pre-SCF state from solved EEQBC cache");

        let eeqbc_charges = cache.eeqbc2025.charges.as_slice().unwrap();
        let eeqbc_cn = cache.eeqbc2025.coordination_numbers.as_slice().unwrap();
        assert_eq!(state.qvszp_charges(), eeqbc_charges);
        assert_eq!(state.eeqbc_charges(), eeqbc_charges);
        assert_eq!(state.coordination_numbers().eeqbc(), eeqbc_cn);
        assert_eq!(
            state.coordination_numbers().qvszp(),
            qvszp_cn.as_slice().unwrap()
        );
        assert_eq!(state.coordination_numbers().internal(), &internal_cn);
        assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);

        let parameters = gxtb_qvszp_effective_charge_parameters();
        let expected_o = qvszp_effective_charge(
            eeqbc_charges[0],
            qvszp_cn[0],
            eeqbc_charges[0],
            parameters[7],
        );
        assert!(
            (state.qvszp_effective_charges()[0] - expected_o).abs() < 1.0e-14,
            "production pre-SCF should use solved EEQBC charges as q-vSZP q input"
        );
    }

    #[test]
    fn model_builds_pre_scf_state_from_solved_eeqbc_and_ref_qvszp_cn() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let mut cache = model.new_cache();
        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: positions.view(),
                    translations: translations.view(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut cache,
            )
            .unwrap();
        let internal_cn = [0.41, 0.52, 0.63];
        let d4s_rev_cn = [1.1, 1.2, 1.3];

        let state = model
            .pre_scf_state_from_solved_eeqbc_with_source_qvszp_cn(
                &structure,
                translations.view(),
                &internal_cn,
                &d4s_rev_cn,
                &cache,
            )
            .expect("build g-xTB pre-SCF state with ref/qvSZP CN");
        let qvszp_cn = qvszp_coordination_numbers(&structure).unwrap();

        assert_eq!(
            state.coordination_numbers().qvszp(),
            qvszp_cn.as_slice().unwrap(),
            "production q-vSZP CN should come from ref/qvSZP ncoord_basq"
        );
        assert_eq!(state.coordination_numbers().internal(), &internal_cn);
        assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);
        assert_eq!(
            state.qvszp_charges(),
            cache.eeqbc2025.charges.as_slice().unwrap()
        );
    }

    #[test]
    fn model_prepares_finite_prescf_component_bundle_without_gfn_fallbacks() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();

        let prepared = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB pre-SCF component bundle");

        assert_eq!(prepared.state.atomic_numbers(), model.atomic_numbers());
        assert_eq!(
            prepared.state.coordination_numbers().internal().len(),
            structure.natoms
        );
        assert_eq!(
            prepared.h0_basis.nao(),
            prepared.one_electron.hamiltonian.nrows()
        );
        assert_eq!(
            prepared.acp_basis.nao(),
            prepared.one_electron.hamiltonian.nrows()
        );
        assert!(prepared
            .one_electron
            .hamiltonian
            .iter()
            .all(|value| value.is_finite()));
        assert!(prepared.repulsion_energy.is_finite());
        assert!(
            prepared.repulsion_energy > 0.0,
            "g-xTB prepared bundle should include charge-dependent repulsion"
        );
        assert!(
            (prepared.atomic_increment_energy - model.atomic_increment_energy().unwrap()).abs()
                < 1.0e-14,
            "prepared bundle should carry the SI Eq. 15 atomic increment"
        );
        assert_eq!(prepared.atomic_increment_energies.len(), structure.natoms);
        assert_eq!(prepared.repulsion_energies.len(), structure.natoms);
        assert!(
            (prepared.atomic_increment_energies.sum() - prepared.atomic_increment_energy).abs()
                < 1.0e-14,
            "prepared bundle atomwise increment should sum to the scalar increment"
        );
        assert!(
            (prepared.repulsion_energies.sum() - prepared.repulsion_energy).abs() < 1.0e-14,
            "prepared bundle atomwise repulsion should sum to the scalar repulsion"
        );

        let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
        let shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(
            &h0,
            &prepared.h0_basis,
            &structure,
            &prepared.state,
        )
        .unwrap();
        let (full_h0_integrals, full_h_eht) = h0
            .build_integrals_and_hamiltonian_fused_with_metadata_cache(
                &structure,
                &prepared.h0_basis,
                Some(&shell_selfenergy),
                None,
            )
            .unwrap();
        let overlap_only_error = prepared
            .integrals
            .overlap
            .iter()
            .zip(full_h0_integrals.overlap.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        let overlap_only_h_eht_error = prepared
            .one_electron
            .h_eht
            .iter()
            .zip(full_h_eht.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            overlap_only_error <= 2.0e-14 && overlap_only_h_eht_error <= 2.0e-14,
            "overlap-only H0 setup differs from full fused traversal: overlap={overlap_only_error:.16e} H_EHT={overlap_only_h_eht_error:.16e}"
        );
        assert!(
            prepared.integrals.multipole_blocks.is_empty(),
            "H0-adapted setup must not retain unused dipole/quadrupole blocks"
        );

        let mut manual_cache = model.new_cache();
        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: prepared.state.positions(),
                    translations: prepared.state.translations(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut manual_cache,
            )
            .unwrap();
        let manual_state = model
            .pre_scf_state_from_solved_eeqbc_with_source_coordination_numbers(
                &structure,
                prepared.state.translations(),
                &manual_cache,
            )
            .unwrap();
        let manual_repulsion = model
            .repulsion_energy_from_pre_scf_state(&manual_state, &mut manual_cache)
            .unwrap();
        assert!(
            (prepared.repulsion_energy - manual_repulsion).abs() < 1.0e-14,
            "prepared bundle repulsion should come from the g-xTB pre-SCF state"
        );

        let independent_one_electron = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
                &structure,
                &prepared.h0_basis,
                prepared.integrals.clone(),
                &prepared.acp_basis,
                &prepared.state,
                prepared.state.translations(),
            )
            .expect("rebuild finite H1 through the independent fused image traversal");
        let h1_error = prepared
            .one_electron
            .h_h1_anisotropy
            .iter()
            .zip(independent_one_electron.h_h1_anisotropy.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        let h_eht_error = prepared
            .one_electron
            .h_eht
            .iter()
            .zip(independent_one_electron.h_eht.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            h_eht_error <= 2.0e-14,
            "fused finite H0 traversal and independent two-stage H_EHT disagree: {h_eht_error:.16e}"
        );
        assert!(
            h1_error <= 2.0e-14,
            "cached finite multipoles and independent image traversal disagree for H1: {h1_error:.16e}"
        );
    }

    #[test]
    fn model_prepares_periodic_unrestricted_prescf_component_bundle_for_fe3o4() {
        let structure = magnetite_fe3o4_pbc_structure();
        assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
        assert_eq!(structure.num_unpaired, 4);

        let translations = gxtb_lattice_translations(&structure, 30.0)
            .expect("construct g-xTB periodic image list");
        assert!(
            translations.nrows() > 1,
            "PBC Fe3O4 must use image translations, got only {:?}",
            translations
        );
        assert_eq!(translations.ncols(), 3);
        assert_eq!(translations.row(0).to_vec(), vec![0.0, 0.0, 0.0]);

        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let finite_err = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect_err("finite constructor must reject PBC");
        assert!(finite_err.to_string().contains("finite g-xTB pre-SCF"));

        let prepared = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare periodic g-xTB pre-SCF component bundle");
        assert_eq!(prepared.state.atomic_numbers(), model.atomic_numbers());
        assert_eq!(prepared.state.translations().nrows(), translations.nrows());
        assert!(prepared.h0_basis.nao() > 0);
        assert_eq!(
            prepared.h0_basis.nao(),
            prepared.one_electron.hamiltonian.nrows()
        );
        assert_eq!(
            prepared.acp_basis.nao(),
            prepared.one_electron.hamiltonian.nrows()
        );
        assert!(prepared
            .one_electron
            .hamiltonian
            .iter()
            .all(|value| value.is_finite()));
        assert!(prepared
            .state
            .coordination_numbers()
            .qvszp()
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(prepared
            .state
            .coordination_numbers()
            .internal()
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(prepared
            .state
            .coordination_numbers()
            .d4s_rev()
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(prepared.repulsion_energy.is_finite());
        assert_eq!(prepared.atomic_increment_energies.len(), structure.natoms);
        assert_eq!(prepared.repulsion_energies.len(), structure.natoms);
        assert!(
            !prepared.integrals.multipole_blocks.is_empty(),
            "full-ledger periodic preparation must retain H0 multipoles"
        );

        let runtime = model
            .prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
                &structure,
                0.0,
                GxtbDerivativeCapability::NuclearDerivatives,
            )
            .expect("prepare runtime-compact periodic g-xTB components");
        assert!(runtime.integrals.overlap.is_empty());
        assert!(runtime.integrals.multipole_blocks.is_empty());
        assert!(runtime.one_electron.h_eht.is_empty());
        assert!(runtime.one_electron.h_h1_anisotropy.is_empty());
        assert!(runtime.one_electron.h_acp.is_empty());
        let runtime_h0_error = matrix_frobenius_diff(
            runtime.one_electron.hamiltonian.view(),
            prepared.one_electron.hamiltonian.view(),
        );
        assert!(
            runtime_h0_error <= 2.0e-14,
            "runtime-compact and full-ledger periodic H0 differ: {runtime_h0_error:.16e}"
        );
        let runtime_overlap_error = matrix_frobenius_diff(
            runtime.scf_integrals.overlap.view(),
            prepared.scf_integrals.overlap.view(),
        );
        assert!(
            runtime_overlap_error <= 2.0e-14,
            "runtime-compact and full-ledger normal overlap differ: {runtime_overlap_error:.16e}"
        );
        assert_eq!(
            runtime.scf_integrals.multipole_blocks.len(),
            prepared.scf_integrals.multipole_blocks.len()
        );

        // The optimized preparation path supplies H_EHT and H1 directly from
        // their fused integral producers. Replay the former helper fallback to
        // pin exact numerical ownership while keeping duplicate traversals out
        // of the production path.
        let fallback_integrals = crate::scf::geometry::build_integral_bundle_for_structure(
            &prepared.h0_basis,
            &structure,
        )
        .expect("build former periodic H0 input bundle");
        let fallback_one_electron = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
                &structure,
                &prepared.h0_basis,
                fallback_integrals,
                &prepared.acp_basis,
                &prepared.state,
                prepared.state.translations(),
                GxtbPbcAcpContraction::Binary3dStubZero,
            )
            .expect("replay former periodic one-electron fallback");
        for (label, actual, expected) in [
            (
                "H_EHT",
                prepared.one_electron.h_eht.view(),
                fallback_one_electron.h_eht.view(),
            ),
            (
                "H1 anisotropy",
                prepared.one_electron.h_h1_anisotropy.view(),
                fallback_one_electron.h_h1_anisotropy.view(),
            ),
            (
                "H_ACP",
                prepared.one_electron.h_acp.view(),
                fallback_one_electron.h_acp.view(),
            ),
            (
                "assembled one-electron Hamiltonian",
                prepared.one_electron.hamiltonian.view(),
                fallback_one_electron.hamiltonian.view(),
            ),
        ] {
            let error = matrix_frobenius_diff(actual, expected);
            assert!(
                error <= 2.0e-14,
                "optimized periodic {label} differs from the former fallback: {error:.16e}"
            );
        }

        let prepared_default = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("default g-xTB pre-SCF constructor must dispatch to PBC");
        assert_eq!(
            prepared_default.state.translations().nrows(),
            prepared.state.translations().nrows()
        );
        assert_eq!(
            prepared_default.state.coordination_numbers().internal(),
            prepared.state.coordination_numbers().internal()
        );
    }

    #[test]
    fn gxtb_lattice_translations_follow_cutoff_module_for_skew_slab() {
        let lattice = Lattice::new(Matrix3::new(
            100.0, 99.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 100.0,
        ));
        let structure = Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(lattice, PeriodicBoundary::Slab);

        let translations =
            gxtb_lattice_translations(&structure, 5.0).expect("g-xTB translation set");
        let expected_rows = crate::cutoff::bounded_lattice_translations_for_cutoff(&structure, 5.0)
            .expect("cutoff translation set");
        let expected = Array2::from_shape_vec(
            (expected_rows.len(), 3),
            expected_rows
                .iter()
                .flat_map(|row| row.iter().copied())
                .collect(),
        )
        .expect("expected translation matrix");

        assert_eq!(
            sorted_translation_rows(translations.view()),
            sorted_translation_rows(expected.view())
        );
    }

    #[test]
    fn periodic_prescf_uses_wigner_seitz_eeqbc_basis_producer_for_fe3o4() {
        let structure = magnetite_fe3o4_pbc_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare periodic g-xTB state with EEQBC/q-vSZP producer");

        let positions = model.positions_from_structure(&structure).unwrap();
        let lattice = gxtb_lattice_matrix(&structure).unwrap();
        let mut direct_periodic = model.new_cache();
        model
            .eeqbc2025()
            .solve_charges_periodic(
                Eeqbc2025PeriodicSolveInput {
                    positions: positions.view(),
                    lattice: lattice.view(),
                    periodic: gxtb_periodic_flags(structure.periodic),
                    external_potential: None,
                    total_charge: 0.0,
                },
                model.eeqbc2025_parameters(),
                &mut direct_periodic.eeqbc2025,
            )
            .expect("direct periodic EEQBC solve");

        for (actual, expected) in prepared
            .state
            .eeqbc_charges()
            .iter()
            .zip(direct_periodic.eeqbc2025.charges.iter())
        {
            assert!(
                (actual - expected).abs() < 1.0e-12,
                "prepared q-vSZP producer must use periodic EEQBC charges: actual={actual}, expected={expected}"
            );
        }

        let mut finite_like = model.new_cache();
        model
            .solve_eeqbc2025(
                GxtbPrescfInput {
                    positions: positions.view(),
                    translations: prepared.state.translations(),
                    external_potential: None,
                    total_charge: 0.0,
                },
                &mut finite_like,
            )
            .expect("legacy explicit-image finite EEQBC solve");
        let charge_delta = prepared
            .state
            .eeqbc_charges()
            .iter()
            .zip(finite_like.eeqbc2025.charges.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .sum::<Real>();
        assert!(
            charge_delta > 1.0e-8,
            "periodic EEQBC producer must be distinguishable from the legacy finite explicit-image solve"
        );

        assert!(prepared
            .state
            .qvszp_effective_charges()
            .iter()
            .all(|value| value.is_finite()));
        assert!(prepared
            .state
            .h0_qvszp_effective_charges()
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn qvszp_h0_source_generator_reassembles_finite_water_boundary() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();

        let recovered = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
            .expect("recover finite q-vSZP/H0 source generator");
        let prepared = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite pre-SCF reference path");

        assert_eq!(
            recovered.state.atomic_numbers(),
            prepared.state.atomic_numbers()
        );
        assert_eq!(
            recovered.state.qvszp_effective_charges(),
            prepared.state.qvszp_effective_charges()
        );
        assert_eq!(
            recovered.state.h0_qvszp_effective_charges(),
            prepared.state.h0_qvszp_effective_charges()
        );
        assert_eq!(recovered.qvszp_basis.nao(), recovered.h0_basis.nao());
        assert_eq!(
            recovered.h0_basis.nao(),
            recovered.one_electron.hamiltonian.nrows()
        );
        assert_eq!(
            recovered.h0_shell_selfenergy.len(),
            recovered.h0_basis.nsh,
            "CN-shifted H0 shell energies must be shell-resolved"
        );

        let qeff_delta = recovered
            .state
            .qvszp_effective_charges()
            .iter()
            .zip(recovered.state.h0_qvszp_effective_charges().iter())
            .map(|(normal, h0)| (normal - h0).abs())
            .sum::<Real>();
        assert!(
            qeff_delta > 1.0e-6,
            "H0 q-vSZP parameter scaling must produce a distinct qeff channel"
        );

        let recomposed = &(&recovered.one_electron.h_eht + &recovered.one_electron.h_h1_anisotropy)
            + &recovered.one_electron.h_acp;
        assert!(
            matrix_frobenius_diff(recomposed.view(), recovered.one_electron.hamiltonian.view())
                < 1.0e-14,
            "one-electron boundary must be H_EHT + released static H1 + H_ACP"
        );
        assert!(
            matrix_frobenius_diff(
                recovered.one_electron.h_eht.view(),
                prepared.one_electron.h_eht.view()
            ) < 1.0e-14,
            "recovered H0 generator must match prepared finite H_EHT"
        );
        assert_symmetric_matrix(recovered.one_electron.h_eht.view(), 1.0e-12);
    }

    #[test]
    fn qvszp_h0_source_generator_exercises_fe3o4_pbc_spin_boundary() {
        let structure = magnetite_fe3o4_pbc_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let recovered = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
            .expect("recover Fe3O4 PBC q-vSZP/H0 source generator");
        let central = model
            .qvszp_h0_source_generator_with_explicit_translations(
                &structure,
                0.0,
                array![[0.0, 0.0, 0.0]].view(),
            )
            .expect("recover central-image Fe3O4 q-vSZP/H0 source generator");

        assert_eq!(structure.num_unpaired, 4);
        assert!(
            recovered.state.translations().nrows() > 1,
            "Fe3O4 PBC generator must carry explicit image translations"
        );
        assert!(recovered
            .state
            .qvszp_effective_charges()
            .iter()
            .all(|value| value.is_finite()));
        assert!(recovered
            .state
            .h0_qvszp_effective_charges()
            .iter()
            .all(|value| value.is_finite()));
        assert!(recovered
            .h0_shell_selfenergy
            .iter()
            .all(|value| value.is_finite()));
        assert_eq!(
            recovered.h0_basis.nao(),
            recovered.one_electron.h_eht.nrows()
        );
        assert_symmetric_matrix(recovered.one_electron.h_eht.view(), 1.0e-10);

        let pbc_h0_delta = matrix_frobenius_diff(
            recovered.one_electron.h_eht.view(),
            central.one_electron.h_eht.view(),
        );
        assert!(
            pbc_h0_delta > 1.0e-8,
            "Fe3O4 periodic q-vSZP/H0 source must differ from the central-image H0 path"
        );
    }

    #[test]
    fn one_electron_eht_acp_uses_explicit_pbc_images_for_fe3o4() {
        let structure = magnetite_fe3o4_pbc_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = gxtb_lattice_translations(&structure, 30.0)
            .expect("construct g-xTB periodic image list");
        let central = array![[0.0, 0.0, 0.0]];

        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .expect("prepare PBC state and one-electron bundle");

        let paper_periodic_one = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
                &structure,
                &prepared.h0_basis,
                prepared.integrals.clone(),
                &prepared.acp_basis,
                &prepared.state,
                translations.view(),
                GxtbPbcAcpContraction::SumOverlapThenContract,
            )
            .expect("build paper-periodic one-electron bundle from same PBC state");
        let central_one = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
                &structure,
                &prepared.h0_basis,
                prepared.integrals.clone(),
                &prepared.acp_basis,
                &prepared.state,
                central.view(),
                GxtbPbcAcpContraction::SumOverlapThenContract,
            )
            .expect("build paper-central one-electron bundle from same PBC state");

        let acp_central_direct = model
            .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                &structure,
                &prepared.acp_basis,
                &prepared.state,
                central.view(),
                GxtbPbcAcpContraction::SumOverlapThenContract,
            )
            .expect("build paper-central ACP directly");
        let acp_legacy = model
            .acp_hamiltonian_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
            .expect("build legacy finite-cell ACP");
        assert!(
            matrix_frobenius_diff(acp_central_direct.view(), acp_legacy.view()) < 1.0e-12,
            "explicit zero-translation paper ACP must replay the finite-cell overlap-product producer"
        );
        assert!(
            prepared
                .one_electron
                .h_acp
                .iter()
                .all(|value| *value == 0.0),
            "binary-facing PBC ACP default must remain the recovered zero gate"
        );

        let eht_delta =
            matrix_frobenius_diff(paper_periodic_one.h_eht.view(), central_one.h_eht.view());
        let acp_delta =
            matrix_frobenius_diff(paper_periodic_one.h_acp.view(), central_one.h_acp.view());
        assert!(
            eht_delta > 1.0e-8,
            "periodic EHT image producer should modify Fe3O4 H_EHT; delta={eht_delta:e}"
        );
        assert!(
            acp_delta > 1.0e-8,
            "paper-periodic ACP image producer should modify Fe3O4 H_ACP; delta={acp_delta:e}"
        );

        assert_symmetric_matrix(paper_periodic_one.h_eht.view(), 1.0e-10);
        assert_symmetric_matrix(paper_periodic_one.h_acp.view(), 1.0e-10);
        assert!(paper_periodic_one
            .hamiltonian
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn binary_observed_pbc_acp_stub_zero_for_fe3o4() {
        let structure = magnetite_fe3o4_pbc_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let translations = gxtb_lattice_translations(&structure, 30.0)
            .expect("construct g-xTB periodic image list");

        let prepared = model
            .prepare_pre_scf_components_with_explicit_translations(
                &structure,
                0.0,
                translations.view(),
            )
            .expect("prepare PBC state and one-electron bundle");

        let binary_acp = model
            .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                &structure,
                &prepared.acp_basis,
                &prepared.state,
                translations.view(),
                GxtbPbcAcpContraction::Binary3dStubZero,
            )
            .expect("build binary-stub ACP");
        assert!(
            binary_acp.iter().all(|value| *value == 0.0),
            "recovered Fe3O4/PBC binary ACP path must be an exact zero matrix"
        );

        let paper_acp = model
            .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
                &structure,
                &prepared.acp_basis,
                &prepared.state,
                translations.view(),
                GxtbPbcAcpContraction::SumOverlapThenContract,
            )
            .expect("build paper-default ACP");
        let paper_norm = matrix_frobenius_diff(paper_acp.view(), binary_acp.view());
        assert!(
            paper_norm > 1.0e-6,
            "paper-default periodic ACP should remain distinct from binary-stub parity mode"
        );

        let binary_one = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_translations_and_acp_contraction(
                &structure,
                &prepared.h0_basis,
                prepared.integrals.clone(),
                &prepared.acp_basis,
                &prepared.state,
                translations.view(),
                GxtbPbcAcpContraction::Binary3dStubZero,
            )
            .expect("build one-electron bundle with binary-stub ACP");
        assert!(
            matrix_frobenius_diff(binary_one.h_acp.view(), binary_acp.view()) < 1.0e-14,
            "one-electron binary-stub ACP must use the explicit zero matrix"
        );
        assert!(
            matrix_frobenius_diff(
                binary_one.hamiltonian.view(),
                (&binary_one.h_eht + &binary_one.h_h1_anisotropy).view(),
            ) < 1.0e-14,
            "with binary-stub ACP, H_total must equal H_EHT plus released static H1"
        );
    }

    #[test]
    fn model_repulsion_rejects_missing_charge_state() {
        let structure = test_structure();
        let model = GxtbModel::from_repulsion_model(&structure, repulsion_model()).unwrap();
        let mut cache = model.new_cache();
        let positions = model.positions_from_structure(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let coordination_numbers = [0.25, 0.81];
        let eeqbc_charges = [0.5];
        let input = GxtbRepulsionInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: &coordination_numbers,
            charges: &eeqbc_charges,
        };

        let err = model
            .repulsion_energy(input, &mut cache)
            .expect_err("missing repulsion charges must not use an alternate charge source");
        assert!(err.to_string().contains("charges"));
    }

    #[test]
    fn binary_repulsion_tables_cover_h_to_lr_and_match_spot_values() {
        use crate::xtb::gxtb_param_data::{
            MAX_ELEM, REP_ALPHA, REP_CN, REP_K1, REP_Q, REP_ROFFSET, REP_RVDW_SCALE, REP_ZEFF,
        };

        assert_eq!(MAX_ELEM, 103);
        assert_eq!(REP_ZEFF.len(), MAX_ELEM);
        assert_eq!(REP_ROFFSET.len(), MAX_ELEM);
        assert_eq!(REP_Q.len(), MAX_ELEM);
        assert_eq!(REP_K1.len(), MAX_ELEM);
        assert_eq!(REP_CN.len(), MAX_ELEM);
        assert_eq!(REP_ALPHA.len(), MAX_ELEM);
        assert_eq!(REP_RVDW_SCALE.len(), MAX_ELEM);

        let h = 0;
        let o = 7;
        let lr = 102;
        assert!((REP_ZEFF[h] - 1.1651363509999999).abs() < 1.0e-15);
        assert!((REP_ROFFSET[h] - 0.26050950699999997).abs() < 1.0e-15);
        assert!((REP_Q[h] - -0.0081209590000000005).abs() < 1.0e-15);
        assert!((REP_K1[h] - -0.3590022732).abs() < 1.0e-15);
        assert!((REP_CN[h] - -0.053167981199999999).abs() < 1.0e-15);
        assert!((REP_ALPHA[h] - 2.3064151254).abs() < 1.0e-15);
        assert!((REP_RVDW_SCALE[h] - 0.5291772109044924).abs() < 1.0e-15);

        assert!((REP_ZEFF[o] - 2.7937777511999999).abs() < 1.0e-15);
        assert!((REP_ROFFSET[o] - 0.46724014990000001).abs() < 1.0e-15);
        assert!((REP_Q[o] - -0.0193806701).abs() < 1.0e-15);
        assert!((REP_K1[o] - 0.055733706899999999).abs() < 1.0e-15);
        assert!((REP_CN[o] - -0.040498226999999998).abs() < 1.0e-15);
        assert!((REP_ALPHA[o] - 1.6076347345999999).abs() < 1.0e-15);
        assert!((REP_RVDW_SCALE[o] - 0.5715113877768518).abs() < 1.0e-15);

        assert!((REP_ZEFF[lr] - 5.2393061513000001).abs() < 1.0e-15);
        assert!((REP_ROFFSET[lr] - 0.4006046553).abs() < 1.0e-15);
        assert!((REP_Q[lr] - 0.031643432300000003).abs() < 1.0e-15);
        assert!((REP_K1[lr] - 1.2036730171000001).abs() < 1.0e-15);
        assert!((REP_CN[lr] - -0.070746801499999998).abs() < 1.0e-15);
        assert!((REP_ALPHA[lr] - 0.94867339939999995).abs() < 1.0e-15);
        assert!((REP_RVDW_SCALE[lr] - 0.5291772109044924).abs() < 1.0e-15);

        let parameters = GxtbElementRepulsionParameters::from_gxtb_tables();
        assert_eq!(parameters.rep_alpha.as_slice(), REP_ALPHA);
        assert_eq!(parameters.rep_cn.as_slice(), REP_CN);
        assert_eq!(parameters.rep_zeff.as_slice(), REP_ZEFF);
        assert_eq!(parameters.rep_q.as_slice(), REP_Q);
    }

    #[test]
    fn default_repulsion_model_uses_binary_pair_tables_for_water_elements() {
        let model = GxtbRepulsionModel::from_gxtb_tables_for_elements(&[1, 8]).unwrap();
        let hh = model.parameters.pairs[[0, 0]];
        let oh = model.parameters.pairs[[0, 1]];
        let oo = model.parameters.pairs[[1, 1]];

        assert!((model.parameters.cutoff - 25.0).abs() < 1.0e-15);
        assert!((hh.r_offset - 0.26050950699999997).abs() < 1.0e-15);
        assert!((oh.r_offset - 0.34888465300304494).abs() < 1.0e-15);
        assert!((oo.r_offset - 0.46724014990000001).abs() < 1.0e-15);

        assert!((oh.inverse.first_order - -0.15163428315).abs() < 1.0e-15);
        assert!((oh.inverse.second_order - 0.010321192036916525).abs() < 1.0e-15);
        assert!((oh.inverse.scale - 2.263872).abs() < 1.0e-15);
        assert!((oh.inverse.third_order - 0.011095539524126988).abs() < 1.0e-15);
        assert!((oh.inverse.fourth_order - 0.011607795128002491).abs() < 1.0e-15);

        assert!((oh.damping.primary_exponent - 1.5).abs() < 1.0e-15);
        assert!((oh.damping.secondary_alpha_scale - 0.73).abs() < 1.0e-15);
        assert!((oh.damping.secondary_weight - 0.0046511298).abs() < 1.0e-15);
        assert!((oh.damping.secondary_exponent - 2.0).abs() < 1.0e-15);

        assert_eq!(model.parameters.pairs[[1, 0]], oh);
    }

    #[test]
    fn model_from_gxtb_tables_uses_structure_element_order() {
        let structure = test_structure();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();

        assert_eq!(model.atomic_numbers(), &[1, 8]);
        assert_eq!(model.unique_atomic_numbers(), &[1, 8]);
        assert_eq!(model.element_ids(), &[0, 1]);
        assert!(
            (model.repulsion().parameters.pairs[[0, 1]].inverse.scale - 2.263872).abs() < 1.0e-15
        );
    }
}
