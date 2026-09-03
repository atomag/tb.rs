//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

#![allow(deprecated)]

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::ceh::diat_trafo::{diat_trafo_grad_tblite_source, diat_trafo_released_gxtb};
use crate::cutoff::lattice_translations_for_cutoff;
use crate::integral::multipole::{
    multipole_cgto_into, shift_operator_values as shift_multipole_operator_values,
    MultipoleCgtoWorkspace,
};
use crate::integral::multipole_grad::{
    multipole_coefficient_derivative_h0_weighted_contract_spd,
    multipole_grad_cgto_h0_weighted_contract_generic_into,
    multipole_grad_cgto_h0_weighted_contract_spd_into, multipole_grad_cgto_released_gxtb,
    MultipoleGradH0DirectWorkspace, MultipoleGradH0Workspace,
};
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, overlap_cgto,
    overlap_grad_and_both_coefficient_derivatives_cgto_released_gxtb,
    overlap_grad_cgto_released_gxtb, overlap_left_and_right_coefficient_derivatives_cgto, LMAP, LX,
    MAXL, MAXL2, MLAO, MSAO, SMAP, SQRT_PI3,
};
use crate::parallel::{balanced_ranges, thread_count};
use crate::periodic_pair::{PeriodicPair, PeriodicPairList};
use crate::scf::potential::FinalizedScfPotential;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use crate::xtb::{gfn2_basis_data, gfn2_h0_data, gxtb_param_data, gxtb_xtb_param_data};
use mctc::data::{atomic_radius, covalent_radius_full, pauling_en};
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2, Array3, Array4, ArrayView1, ArrayView2};
use sha2::{Digest, Sha256};
use std::mem::size_of;
use std::ops::Range;
use std::time::Duration;

use crate::time::Instant;

pub(crate) use crate::electronic::integrals::SparseMultipoleFockDescriptor;
#[doc(hidden)]
#[deprecated(since = "0.1.0", note = "use tb::electronic integral contracts")]
pub use crate::electronic::integrals::{
    AoShellBlockSpan, HamiltonianIntegrals, MultipoleFockRef, ShellColumnIndex,
    SparseMultipoleBlock,
};
#[cfg(test)]
use crate::electronic::integrals::{MullikenProjectionCache, SparseIntegralKernelCache};

include!("h0/integrals.rs");

/// Core Hamiltonian containing TB parameters
///
/// Reference: tblite/src/tblite/xtb/h0.f90 (tb_hamiltonian type)
#[derive(Debug, Clone)]
pub struct CoreHamiltonian {
    /// Internal method tag for behavior that differs by xTB flavor.
    method: CoreMethod,

    /// Number of unique element types
    pub ntyp: usize,
    /// Maximum number of shells per element
    pub mshell: usize,
    /// Mapping from Element to type index
    pub element_map: Vec<Element>,

    // Self-energy (atomic levels)
    /// Self-energy for each shell and element type [mshell, ntyp]
    pub selfenergy: Array2<Real>,

    // CN-dependent shifts
    /// Coordination number shift [mshell, ntyp]
    pub kcn: Array2<Real>,
    /// Energy shift for EN-weighted CN [mshell, ntyp]
    pub kcn_en: Array2<Real>,

    // Charge-dependent shifts
    /// First-order charge shift [mshell, ntyp]
    pub kq1: Array2<Real>,
    /// Second-order charge shift [mshell, ntyp]
    pub kq2: Array2<Real>,

    // Hamiltonian scaling
    /// Off-diagonal scaling [mshell, mshell, ntyp, ntyp]
    pub hscale: Array4<Real>,
    /// Square-root distance scaling polynomial slot [mshell, ntyp].
    ///
    /// This is the legacy GFN `get_shpoly` slot. The closed g-xTB spec maps this
    /// slot to `tblite_xtb_spec_mp_get_shpoly_`, which zero-fills the array.
    pub shpoly: Array2<Real>,
    /// Linear distance scaling polynomial slot [mshell, ntyp].
    ///
    /// The closed generic H0 object stores this after `shpoly`; g-xTB fills it
    /// through `get_shpoly2`.
    pub shpoly2: Array2<Real>,
    /// Quadratic-distance scaling polynomial slot [mshell, ntyp].
    ///
    /// The closed generic H0 object stores this after `shpoly2`; g-xTB fills it
    /// through `get_shpoly4`.
    pub shpoly4: Array2<Real>,

    // Atomic radii
    /// Atomic radii for each element type `[ntyp]`.
    pub rad: Array1<Real>,

    // Reference occupations
    /// Reference occupation for each shell [mshell, ntyp]
    pub refocc: Array2<Real>,

    // Diatomic scaling (sigma, pi, delta)
    /// Sigma scaling [ntyp, ntyp]
    pub ksig: Array2<Real>,
    /// Pi scaling [ntyp, ntyp]
    pub kpi: Array2<Real>,
    /// Delta scaling [ntyp, ntyp]
    pub kdel: Array2<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoreMethod {
    Gfn2,
    Gxtb,
}

impl CoreHamiltonian {
    /// Compact bit-exact provenance digest for prepared-graph validation.
    ///
    /// The digest covers every field that can affect H0 construction, including
    /// array shapes and exact IEEE-754 payload bits. Retaining only the digest
    /// avoids keeping a second full Hamiltonian parameter graph solely to detect
    /// mutation of the public calculator model.
    pub(crate) fn provenance_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tb.rs/CoreHamiltonian/provenance/v1");

        let method_tag = match self.method {
            CoreMethod::Gfn2 => 0_u8,
            CoreMethod::Gxtb => 3_u8,
        };
        hasher.update([method_tag]);
        update_digest_usize(&mut hasher, self.ntyp);
        update_digest_usize(&mut hasher, self.mshell);

        hasher.update(b"element_map");
        update_digest_usize(&mut hasher, self.element_map.len());
        for element in &self.element_map {
            update_digest_usize(&mut hasher, usize::from(element.atomic_number()));
        }

        macro_rules! digest_real_array {
            ($label:literal, $array:expr) => {{
                hasher.update($label.as_bytes());
                update_digest_usize(&mut hasher, $array.ndim());
                for &extent in $array.shape() {
                    update_digest_usize(&mut hasher, extent);
                }
                for &value in $array.iter() {
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }};
        }

        digest_real_array!("selfenergy", self.selfenergy);
        digest_real_array!("kcn", self.kcn);
        digest_real_array!("kcn_en", self.kcn_en);
        digest_real_array!("kq1", self.kq1);
        digest_real_array!("kq2", self.kq2);
        digest_real_array!("hscale", self.hscale);
        digest_real_array!("shpoly", self.shpoly);
        digest_real_array!("shpoly2", self.shpoly2);
        digest_real_array!("shpoly4", self.shpoly4);
        digest_real_array!("rad", self.rad);
        digest_real_array!("refocc", self.refocc);
        digest_real_array!("ksig", self.ksig);
        digest_real_array!("kpi", self.kpi);
        digest_real_array!("kdel", self.kdel);

        hasher.finalize().into()
    }
}

fn update_digest_usize(hasher: &mut Sha256, value: usize) {
    hasher.update(value.to_le_bytes());
}

include!("h0/parameters.rs");

include!("h0/anisotropy.rs");

include!("h0/diatomic.rs");

include!("h0/assembly.rs");
include!("h0/derivative_methods.rs");

include!("h0/derivatives.rs");

impl HamiltonianSpec for CoreHamiltonian {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_selfenergy(element_type, shell) as f64
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.apply_cn_shift(element_type, shell, cn as Real) as f64
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.apply_cn_en_shift(element_type, shell, cn as Real, en as Real) as f64
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.kq1[[shell, element_type]] as f64 * q
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.kq2[[shell, element_type]] as f64 * q * q
    }

    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_i.atomic_number()
                )
            });
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_j.atomic_number()
                )
            });
        self.get_hscale(type_i, type_j, shell_i, shell_j) as f64
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_shpoly(element_type, shell) as f64
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element.atomic_number()
                )
            });
        self.get_reference_occ(element_type, shell) as f64
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_i.atomic_number()
                )
            });
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or_else(|| {
                panic!(
                    "Hamiltonian has no parameters for atomic number {}",
                    element_j.atomic_number()
                )
            });
        self.get_diatomic_scale(type_i, type_j, bond_type) as f64
    }
}

#[cfg(test)]
#[path = "test_hamiltonian.rs"]
mod test_hamiltonian;

#[cfg(test)]
mod tests;
