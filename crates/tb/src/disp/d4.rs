//! D4 dispersion correction implementation (direct translation from Fortran)
//!
//! Reference: tblite/src/tblite/disp/d4.f90
//!
//! This module provides the self-consistent DFT-D4 dispersion correction,
//! exactly as implemented in the Fortran tblite library.

use std::borrow::Cow;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, Array4, ArrayView2, ArrayViewMut2, Axis};

use crate::container::ContainerCache;
use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::pairwise::row_major;
use crate::scf::info::PotentialInfo;
use crate::wavefunction::Wavefunction;

#[cfg(test)]
thread_local! {
    static D4_NONSC_ATOMWISE_ENERGY_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static D4_NONSC_DERIVATIVE_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_d4_nonsc_call_counts_for_tests() {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(|calls| calls.set(0));
    D4_NONSC_DERIVATIVE_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(crate) fn d4_nonsc_atomwise_energy_call_count_for_tests() -> usize {
    D4_NONSC_ATOMWISE_ENERGY_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn d4_nonsc_derivative_call_count_for_tests() -> usize {
    D4_NONSC_DERIVATIVE_CALLS.with(std::cell::Cell::get)
}

// Re-exports from dftd4
// Crate-private D4 facilities; other tb modules use this owner instead of
// depending on dftd4 directly.
pub(crate) use dftd4::charges::{solve_eeq2019_charges, solve_eeq_charges};
pub use dftd4::damping::RationalDampingParameters;
pub use dftd4::dispersion::RealspaceCutoff;
pub use dftd4::model::{
    dzeta, weight_cn, zeta, D4Model, D4QMod, D4SModel, DispersionModel, GxtbD4SRevModel,
};
pub(crate) use dftd4::ncoord::{get_coordination_number, get_coordination_number_d4};

/// Legacy paper-constructor DFT-revD4 C6 scale.
pub const GXTB_D4SREV_S6: Real = 1.0;
/// Legacy paper-constructor DFT-revD4 C8 scale.
pub const GXTB_D4SREV_S8: Real = 8.530_249_686_8;
/// Legacy paper-constructor DFT-revD4 damping parameter.
pub const GXTB_D4SREV_A1: Real = 0.539_521_924_2;
/// Legacy paper-constructor DFT-revD4 damping shift.
pub const GXTB_D4SREV_A2: Real = 0.0;
/// Legacy paper-constructor DFT-revD4 ATM scale.
pub const GXTB_D4SREV_S9: Real = 1.826_410_691;

/// Released x86-64 g-xTB D4S-rev screened-damping C6 scale.
pub const GXTB_BINARY_D4_S6: Real = 1.0;
/// Released x86-64 g-xTB D4S-rev screened-damping C8 scale.
pub const GXTB_BINARY_D4_S8: Real = 0.0;
/// Released x86-64 g-xTB screened-damping linear radius coefficient.
pub const GXTB_BINARY_D4_A1: Real = 0.0;
/// Released x86-64 g-xTB screened-damping radius shift.
pub const GXTB_BINARY_D4_A2: Real = 8.530_249_686_8;
/// Released x86-64 g-xTB D4S-rev three-body scale.
pub const GXTB_BINARY_D4_S9: Real = 1.826_410_691;
/// Released x86-64 g-xTB screened-damping error-function steepness.
pub const GXTB_BINARY_D4_SCREENING_BETA: Real = 0.539_521_924_2;
/// Released x86-64 g-xTB screened-damping reference-radius scale.
pub const GXTB_BINARY_D4_SCREENING_RS: Real = 0.654;
/// Released x64 g-xTB binary-wired dispersion object: damping exponent.
pub const GXTB_BINARY_D4_ALP: Real = 16.0;
/// Released x64 g-xTB binary-wired dispersion object: CN cutoff.
pub const GXTB_BINARY_D4_CUTOFF_CN: Real = 30.0;
/// Released x86-64 g-xTB binary-wired dispersion object: two-body cutoff.
pub const GXTB_BINARY_D4_CUTOFF_DISP2: Real = 50.0;
/// Released x86-64 g-xTB binary-wired dispersion object: three-body cutoff.
pub const GXTB_BINARY_D4_CUTOFF_DISP3: Real = 25.0;

/// Legacy D4S-rev scale retained for paper-constructor diagnostics.
pub const GXTB_D4SREV_BINARY_PAIR_SCALE: Real = 1.0;
/// Legacy D4S-rev scale retained for paper-constructor diagnostics.
pub const GXTB_D4SREV_BINARY_THREE_BODY_SCALE: Real = 1.0;

/// Runtime-visible g-xTB D4S-rev paper term and scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbD4SRevRuntimeTerm {
    pub name: &'static str,
    pub equation: &'static str,
    pub scale: Real,
    pub reason: &'static str,
}

/// Backward-compatible alias for older tests and callers that tracked inactive
/// D4S-rev branches before the binary call-site recovery.
pub type GxtbD4SRevInactiveTerm = GxtbD4SRevRuntimeTerm;

const GXTB_D4SREV_RUNTIME_TERMS: [GxtbD4SRevRuntimeTerm; 2] = [
    GxtbD4SRevRuntimeTerm {
        name: "d4srev_eq161_two_body",
        equation: "g-xTB SI Eq. 161",
        scale: GXTB_D4SREV_BINARY_PAIR_SCALE,
        reason: "The paper D4S-rev constructor keeps the two-body Eq. 161 contribution active; the released-binary parity path is represented by the separate standard-D4 constructor.",
    },
    GxtbD4SRevRuntimeTerm {
        name: "d4srev_eq161_atm",
        equation: "g-xTB SI Eq. 161",
        scale: GXTB_D4SREV_BINARY_THREE_BODY_SCALE,
        reason: "The paper D4S-rev constructor keeps the ATM Eq. 161 contribution active; the released-binary parity path is represented by the separate standard-D4 constructor.",
    },
];

/// D4S-rev paper terms that are active in the equation-level constructor.
pub fn gxtb_d4srev_runtime_terms() -> &'static [GxtbD4SRevRuntimeTerm] {
    &GXTB_D4SREV_RUNTIME_TERMS
}

/// D4S-rev paper terms that remain zero-scaled in the equation-level constructor.
pub fn gxtb_d4srev_inactive_terms() -> &'static [GxtbD4SRevInactiveTerm] {
    &[]
}

//============================================================================
// Backward Compatibility: D4Parameters
//============================================================================

/// D4 dispersion correction parameters
#[derive(Debug, Clone, PartialEq)]
pub struct D4Parameters {
    /// C6 scaling factor
    pub s6: f64,
    /// C8 scaling factor
    pub s8: f64,
    /// Damping parameters
    pub damping: RationalDampingParameters,
}

impl Default for D4Parameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 0.0,
            damping: RationalDampingParameters::default(),
        }
    }
}

impl D4Parameters {
    /// Create new D4 parameters with given values
    pub fn new(s6: f64, s8: f64, damping: RationalDampingParameters) -> Self {
        Self { s6, s8, damping }
    }

    /// GFN2-xTB D4 parameters (official parameters from dftd4)
    pub const GFN2_XTB: Self = Self {
        s6: 1.0000,
        s8: 2.7000,
        damping: RationalDampingParameters {
            s6: 1.0000,
            s8: 2.7000,
            s9: 5.0000,
            a1: 0.5200,
            a2: 5.0000,
            alp: 16.0,
        },
    };
    /// Combine top-level scaling factors with damping parameters.
    fn damping(&self) -> RationalDampingParameters {
        let mut damping = self.damping;
        damping.s6 = self.s6;
        damping.s8 = self.s8;
        damping
    }
}

/// Label for self-consistent DFT-D4 dispersion
const LABEL: &str = "self-consistent DFT-D4 dispersion";

//============================================================================
// Dispersion Cache
//============================================================================

/// Cached data between different dispersion runs
///
/// Reference: tblite/disp/d4.f90::dispersion_cache
#[derive(Debug, Clone)]
pub struct DispersionCache {
    /// Coordination numbers for each atom
    pub cn: Vec<Real>,
    /// Derivative of coordination number w.r.t. positions [3, nat, nat]
    pub dcndr: Array3<Real>,
    /// Derivative of coordination number w.r.t. lattice [3, 3, nat]
    pub dcnd_l: Array3<Real>,
    /// Dense dispersion matrix [mref, nat, mref, nat].
    ///
    /// Only required for multi-coupling D4S. Standard GFN2-D4 (`ncoup == 1`)
    /// uses `disp_kernel` instead to avoid storing the reference-reference axes.
    pub dispmat: Option<Array4<Real>>,
    /// Scalar pair dispersion kernel [nat, nat] for standard D4.
    ///
    /// The omitted reference-reference block is reconstructed from
    /// `DispersionModel::get_c6_ref` during the matrix-vector product.
    pub disp_kernel: Option<Array2<Real>>,
    /// Reusable standard-D4 species contraction scratch [mref, nat].
    ///
    /// This avoids heap allocation during the repeated SCF matvec. It stores
    /// one target-species contraction at a time, not all species.
    pub disp_contract: Option<Array2<Real>>,
    /// D4-model element index per atom, refreshed during geometry update.
    ///
    /// Keeping this in the cache avoids allocating and searching the model
    /// element list on every SCF potential matvec.
    pub element_indices: Vec<usize>,
    /// Atom indices grouped by D4-model element index.
    ///
    /// This lets the factorized matvec write only the atoms that belong to the
    /// current target species, without a branch over all atoms.
    pub species_atoms: Vec<Vec<usize>>,
    /// Exact nonzero atom-pair blocks of the dense multi-coupling tensor.
    ///
    /// D4S-rev retains a dense reference tensor for released parity, but its
    /// distance cutoff leaves whole `(iref,jref)` atom-pair blocks exactly
    /// zero.  Recording those blocks during the geometry update avoids
    /// revisiting them in every SCC energy/potential contraction.
    pub active_dispersion_partners: Vec<Vec<usize>>,
    /// Lattice translations used for the two-body dispersion pair traversal.
    ///
    /// `update_with_cache` already builds these points to form the SCF
    /// dispersion kernel. Retaining them avoids rebuilding the same translation
    /// list in the self-consistent gradient path.
    pub disp_lattice_points: Option<Array2<Real>>,
    /// Potential vectors [mref, nat, ncoup]
    pub vvec: Option<Array3<Real>>,
    /// Weighted references [mref, nat, ncoup]
    pub gwvec: Option<Array3<Real>>,
    /// Derivative of weighted references w.r.t. charge [mref, nat, ncoup]
    pub dgwdq: Option<Array3<Real>>,
    /// Debug-only counter for D4 SCF potential calls
    pub debug_potential_calls: usize,

    //========================================================================
    // SCC Iteration Cache - avoids recomputation for same charge vector
    //========================================================================
    /// The charge vector that produced the cached state (pub for testing)
    pub cached_q: Option<Vec<Real>>,
    /// Whether `gwvec` matches the current `cached_q`
    pub cached_weights_valid: bool,
    /// Cached gwdcn for current q (derivative of weighted refs w.r.t. CN) (pub for testing)
    pub cached_gwdcn: Option<Array3<Real>>,
    /// Cached C6 matrix (pub for testing)
    pub cached_c6: Option<Array2<Real>>,
    /// Cached dc6/dcn (pub for testing)
    pub cached_dc6dcn: Option<Array2<Real>>,
    /// Cached dc6/dq (pub for testing)
    pub cached_dc6dq: Option<Array2<Real>>,
    /// Whether `gwdcn`/`dgwdq` match the current `cached_q`
    pub cached_weight_derivatives_valid: bool,
    /// Whether the cached derivative-side SCC state matches `cached_q`
    pub cached_gradient_state_valid: bool,
    /// Whether `vvec` stores the full cached `D * gwvec` product for `cached_q`
    pub cached_full_vvec_valid: bool,
    /// Self-consistent two-body energy for `cached_q`.
    ///
    /// The D4S-rev potential traverses the same `(i,j,iref,jref)` tensor as
    /// the subsequent SCF energy.  Retaining the scalar accumulated during
    /// that traversal prevents a second full tensor pass in every SCC cycle.
    pub cached_scf_energy: Option<Real>,
    /// Atom-resolved self-consistent potential for `cached_q`.
    ///
    /// SCF evaluates the accepted-density energy before the next iteration's
    /// potential.  Computing this vector beside that energy lets the next
    /// Fock build consume the same tensor traversal instead of repeating it.
    pub cached_scf_potential: Option<Array1<Real>>,
    /// Last allocated model coupling dimension
    pub last_ncoup: usize,
}

/// Debug snapshot for a single SCC D4 evaluation at a fixed charge state.
#[derive(Debug, Clone)]
pub struct D4DebugState {
    pub q: Array1<Real>,
    pub gwvec: Array2<Real>,
    pub gwdcn: Array2<Real>,
    pub dgwdq: Array2<Real>,
    pub c6: Array2<Real>,
    pub dc6dcn: Array2<Real>,
    pub dc6dq: Array2<Real>,
    pub vvec: Array2<Real>,
    pub vvec_eff: Array2<Real>,
    pub vat: Array1<Real>,
    pub pair_gradient: Array2<Real>,
    pub pair_sigma: Array2<Real>,
    pub dedcn: Array1<Real>,
    pub chain_gradient: Array2<Real>,
    pub chain_sigma: Array2<Real>,
}

/// Binary-audit source state for the g-xTB DFT-revD4 branch.
///
/// This object exposes the complete self-consistent two-body source path
/// (charge-dependent reference weights, C6 matrix, pair kernel contraction,
/// and atomic dispersion potential) and the non-self-consistent ATM addend.
/// The dense D4S-rev g-xTB path has `ncoup = nat`, so the reference weights
/// are indexed as `(reference, atom, coupled_atom)`.
/// Geometry/CN-static factorization of the self-consistent D4S-rev pair term.
///
/// For atom `i`, the D4S-rev reference weights separate exactly as
/// `g_{ri,j}(q_i) = f_{ri,j} N_i(q_i)`, where `N_i(q)` is the element-specific
/// tanh numerator and `f` contains the normalized CN weight and reference-charge
/// denominator. Contracting all reference indices once therefore leaves a
/// compact atom-pair matrix suitable for one resident GPU matvec per SCF cycle.
#[cfg(feature = "webgpu")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbD4SRevResidentF32 {
    pub(crate) kernel_matrix: Vec<f32>,
    /// Per atom `[a, b, c, d]` for `N(q) = a + b*tanh(c*q + d)`.
    pub(crate) charge_parameters: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct D4SRevSourceState {
    pub q: Array1<Real>,
    pub coordination_numbers: Array1<Real>,
    pub gwvec: Array3<Real>,
    pub gwdcn: Array3<Real>,
    pub dgwdq: Array3<Real>,
    pub c6: Array2<Real>,
    pub dc6dcn: Array2<Real>,
    pub dc6dq: Array2<Real>,
    pub two_body_energy: Real,
    pub atom_potential: Array1<Real>,
    pub atm_energy: Real,
    pub atm_atomwise_energy: Array1<Real>,
    pub total_energy: Real,
}

/// Named finite-coordinate owners of released D4S-rev at fixed atom charge.
#[derive(Debug, Clone)]
pub struct D4SRevFixedChargeDerivativeComponents {
    pub two_body_pair_gradient: Array2<Real>,
    pub two_body_pair_sigma: Array2<Real>,
    pub two_body_cn_gradient: Array2<Real>,
    pub two_body_cn_sigma: Array2<Real>,
    pub two_body_charge_potential: Array1<Real>,
    /// Explicit ATM distance derivative before CN response contractions.
    pub atm_pair_gradient: Array2<Real>,
    /// Explicit ATM lattice derivative before CN response contractions.
    pub atm_pair_sigma: Array2<Real>,
    /// ATM CN response contracted with Cartesian CN derivatives.
    pub atm_cn_gradient: Array2<Real>,
    /// ATM CN response contracted with lattice CN derivatives.
    pub atm_cn_sigma: Array2<Real>,
    /// Uncontracted ATM energy derivative with respect to the D4S-rev CN.
    ///
    /// This is the source vector consumed by both CN-response contractions.
    pub atm_dedcn: Array1<Real>,
    /// D4S-rev coordination numbers used to construct the ATM C6 coefficients.
    pub coordination_numbers: Array1<Real>,
    /// Cartesian CN Jacobian consumed by `atm_dedcn`.
    pub coordination_cartesian_derivatives: Array3<Real>,
    /// Lattice CN Jacobian consumed by `atm_dedcn`.
    pub coordination_lattice_derivatives: Array3<Real>,
    /// Complete ATM gradient (`atm_pair_gradient + atm_cn_gradient`).
    pub atm_gradient: Array2<Real>,
    /// Complete ATM raw sigma (`atm_pair_sigma + atm_cn_sigma`).
    pub atm_sigma: Array2<Real>,
    pub two_body_energy: Real,
    pub atm_energy: Real,
}

impl DispersionCache {
    /// Create new empty dispersion cache
    pub fn new(natoms: usize) -> Self {
        Self {
            cn: vec![0.0; natoms],
            dcndr: Array3::zeros((3, natoms, natoms)),
            dcnd_l: Array3::zeros((3, 3, natoms)),
            dispmat: None,
            disp_kernel: None,
            disp_contract: None,
            element_indices: Vec::new(),
            species_atoms: Vec::new(),
            active_dispersion_partners: Vec::new(),
            disp_lattice_points: None,
            vvec: None,
            gwvec: None,
            dgwdq: None,
            debug_potential_calls: 0,
            cached_q: None,
            cached_weights_valid: false,
            cached_gwdcn: None,
            cached_c6: None,
            cached_dc6dcn: None,
            cached_dc6dq: None,
            cached_weight_derivatives_valid: false,
            cached_gradient_state_valid: false,
            cached_full_vvec_valid: false,
            cached_scf_energy: None,
            cached_scf_potential: None,
            last_ncoup: 0,
        }
    }

    /// Invalidate the charge-keyed cache when charges change
    fn invalidate_q_cache(&mut self) {
        self.cached_q = None;
        self.cached_weights_valid = false;
        self.cached_weight_derivatives_valid = false;
        self.cached_gradient_state_valid = false;
        self.cached_full_vvec_valid = false;
        self.cached_scf_energy = None;
        self.cached_scf_potential = None;
    }

    /// Check if the given charge vector matches the cached charge vector
    fn q_matches_cache(&self, q: &[Real]) -> bool {
        self.cached_q
            .as_ref()
            .map(|cached| cached.as_slice() == q)
            .unwrap_or(false)
    }

    /// Ensure geometry and reference-weight storage has the correct dimensions.
    ///
    /// Derivative, C6, and standard-D4 matvec buffers are allocated by the
    /// paths that consume them rather than by every geometry update.
    pub fn ensure_allocated(&mut self, mref: usize, nat: usize, ncoup: usize) {
        if ncoup == 1 {
            let dense_kernel_valid = self
                .disp_kernel
                .as_ref()
                .map(|a| a.shape() == [nat, nat])
                .unwrap_or(false);
            if !dense_kernel_valid {
                self.disp_kernel = Some(Array2::zeros((nat, nat)));
                self.cached_full_vvec_valid = false;
            }
            if self
                .disp_contract
                .as_ref()
                .map(|a| a.shape() != [mref, nat])
                .unwrap_or(true)
            {
                self.disp_contract = Some(Array2::zeros((mref, nat)));
                self.cached_full_vvec_valid = false;
            }
            // Free the dense 4-D tensor on the standard D4 path.  It is exactly
            // factored as K_ij * C6ref_ab(zi,zj), so keeping it only duplicates
            // reference-reference axes and dominates memory for large systems.
            self.dispmat = None;
        } else {
            let dense_shape_changed = self
                .dispmat
                .as_ref()
                .map(|a| a.shape() != [mref, nat, mref, nat])
                .unwrap_or(true);
            if dense_shape_changed {
                self.dispmat = Some(Array4::zeros((mref, nat, mref, nat)));
                self.cached_full_vvec_valid = false;
                self.element_indices.clear();
                self.species_atoms.clear();
                self.active_dispersion_partners.clear();
            }
            self.disp_kernel = None;
            self.disp_contract = None;
            self.vvec = None;
        }
        if self
            .gwvec
            .as_ref()
            .map(|a| a.shape() != [mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.gwvec = Some(Array3::zeros((mref, nat, ncoup)));
            self.cached_full_vvec_valid = false;
        }
        self.last_ncoup = ncoup;
    }

    fn ensure_weight_derivatives_allocated(&mut self, mref: usize, nat: usize, ncoup: usize) {
        if self
            .dgwdq
            .as_ref()
            .map(|a| a.shape() != [mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.dgwdq = Some(Array3::zeros((mref, nat, ncoup)));
        }
        if self
            .cached_gwdcn
            .as_ref()
            .map(|a| a.shape() != [mref, nat, ncoup])
            .unwrap_or(true)
        {
            self.cached_gwdcn = Some(Array3::zeros((mref, nat, ncoup)));
        }
    }

    fn ensure_atomic_c6_derivatives_allocated(&mut self, nat: usize) {
        if self
            .cached_c6
            .as_ref()
            .map(|a| a.shape() != [nat, nat])
            .unwrap_or(true)
        {
            self.cached_c6 = Some(Array2::zeros((nat, nat)));
        }
        if self
            .cached_dc6dcn
            .as_ref()
            .map(|a| a.shape() != [nat, nat])
            .unwrap_or(true)
        {
            self.cached_dc6dcn = Some(Array2::zeros((nat, nat)));
        }
        if self
            .cached_dc6dq
            .as_ref()
            .map(|a| a.shape() != [nat, nat])
            .unwrap_or(true)
        {
            self.cached_dc6dq = Some(Array2::zeros((nat, nat)));
        }
    }

    fn ensure_standard_vvec_allocated(&mut self, mref: usize, nat: usize) {
        if self
            .vvec
            .as_ref()
            .map(|array| array.shape() != [mref, nat, 1])
            .unwrap_or(true)
        {
            self.vvec = Some(Array3::zeros((mref, nat, 1)));
            self.cached_full_vvec_valid = false;
        }
    }
}

impl DispersionCache {
    /// Ensure weighted reference coefficients are present for `q`.
    ///
    /// The Fortran implementation has separate weights-only and derivative
    /// branches. Keeping that split here avoids computing `gwdcn`/`dgwdq` for
    /// scalar energy calls while still centralizing charge-key invalidation.
    fn ensure_weight_state(
        &mut self,
        model: &dyn DispersionModel,
        structure: &Structure,
        q: &[Real],
        derivatives: bool,
    ) -> bool {
        let nat = structure.natoms;
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();

        if !self.q_matches_cache(q) {
            self.invalidate_q_cache();
            self.cached_q = Some(q.to_vec());
        }
        self.ensure_allocated(mref, nat, ncoup);
        if derivatives {
            self.ensure_weight_derivatives_allocated(mref, nat, ncoup);
        }

        if self.cached_weights_valid && (!derivatives || self.cached_weight_derivatives_valid) {
            return true;
        }

        let gwvec = self.gwvec.as_mut().expect("gwvec must be allocated");
        self.cached_full_vvec_valid = false;

        if derivatives {
            let gwdcn = self
                .cached_gwdcn
                .as_mut()
                .expect("cached_gwdcn must be allocated");
            let dgwdq = self.dgwdq.as_mut().expect("dgwdq must be allocated");
            model.weight_references(structure, &self.cn, q, gwvec, Some(gwdcn), Some(dgwdq));
            self.cached_weight_derivatives_valid = true;
        } else {
            model.weight_references(structure, &self.cn, q, gwvec, None, None);
        }

        self.cached_weights_valid = true;
        false
    }

    /// Ensure the full derivative-side D4 state is computed for the given
    /// charge vector. A charge cache hit is only valid when the derivative
    /// tensors were built for the same `cached_q`.
    /// Otherwise, recomputes and caches the values.
    /// Returns true if cache was valid (no recomputation needed), false if recomputed.
    fn ensure_q_state(
        &mut self,
        model: &dyn DispersionModel,
        structure: &Structure,
        q: &[Real],
    ) -> bool {
        let nat = structure.natoms;

        if self.cached_gradient_state_valid && self.q_matches_cache(q) {
            return true;
        }

        self.ensure_weight_state(model, structure, q, true);
        self.ensure_atomic_c6_derivatives_allocated(nat);
        if self.cached_gradient_state_valid {
            return true;
        }

        let gwvec = self.gwvec.as_mut().expect("gwvec must be allocated");
        let gwdcn = self
            .cached_gwdcn
            .as_mut()
            .expect("cached_gwdcn must be allocated");
        let dgwdq = self.dgwdq.as_mut().expect("dgwdq must be allocated");
        let c6 = self
            .cached_c6
            .as_mut()
            .expect("cached_c6 must be allocated");
        let dc6dcn = self
            .cached_dc6dcn
            .as_mut()
            .expect("cached_dc6dcn must be allocated");
        let dc6dq = self
            .cached_dc6dq
            .as_mut()
            .expect("cached_dc6dq must be allocated");

        model.get_atomic_c6(
            structure,
            gwvec,
            Some(gwdcn),
            Some(dgwdq),
            c6,
            Some(dc6dcn),
            Some(dc6dq),
        );
        self.cached_gradient_state_valid = true;

        false
    }

    /// Get references to cached D4 state. Must call ensure_q_state first.
    fn get_cached_state(&self) -> (&Array2<Real>, &Array2<Real>, &Array2<Real>) {
        (
            self.cached_c6
                .as_ref()
                .expect("cached_c6 must be allocated"),
            self.cached_dc6dcn
                .as_ref()
                .expect("cached_dc6dcn must be allocated"),
            self.cached_dc6dq
                .as_ref()
                .expect("cached_dc6dq must be allocated"),
        )
    }
}

//============================================================================
// D4 Dispersion Type
//============================================================================

/// D4-family dispersion model variant.
#[derive(Debug)]
pub enum D4DispersionModel {
    /// Standard D4 model.
    D4(D4Model),
    /// Smooth D4S model.
    D4S(D4SModel),
    /// g-xTB D4S-rev model.
    D4SRev(GxtbD4SRevModel),
}

/// Parameters of the released D4 screened two-body damping kernel.
///
/// The x86-64 virtual dispatch target is
/// `dftd4_damping_screened::get_2b_damp`, whose two inverse-power factors
/// share the screened distance
/// `r + (a1*r0 + a2) * (1 + erf(-beta*(r-rs*r0))) / 2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenedDampingParameters {
    pub s6: Real,
    pub s8: Real,
    pub s9: Real,
    pub a1: Real,
    pub a2: Real,
    pub beta: Real,
    pub rs: Real,
    pub alp: Real,
}

impl D4DispersionModel {
    fn as_model(&self) -> &dyn DispersionModel {
        match self {
            Self::D4(model) => model,
            Self::D4S(model) => model,
            Self::D4SRev(model) => model,
        }
    }

    fn as_d4(&self) -> Option<&D4Model> {
        match self {
            Self::D4(model) => Some(model),
            Self::D4S(_) => None,
            Self::D4SRev(_) => None,
        }
    }
}

/// Container for self-consistent D4 dispersion interactions
///
/// Reference: tblite/disp/d4.f90::d4_dispersion
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtmGradientMultiplicity {
    /// Preserve `dftd4/damping/atm.f90`, which omits `triple_scale` only from
    /// the primitive-cell Cartesian gradient.
    ReleasedDftd4Source,
    /// Differentiate the SI Eq. 161 energy with the same unordered-triple
    /// multiplicity used by its energy, CN adjoint, and lattice derivative.
    PaperVariational,
}

#[derive(Debug)]
pub struct D4Dispersion {
    /// Parameters (backward compatibility)
    params: D4Parameters,
    /// Instance of the actual D4 dispersion model
    pub model: D4DispersionModel,
    /// Rational damping parameters
    pub param: RationalDampingParameters,
    /// Released screened pair damping, when this is the D4S-rev constructor.
    screened_pair: Option<ScreenedDampingParameters>,
    atm_gradient_multiplicity: AtmGradientMultiplicity,
    /// Selected real space cutoffs for this instance
    pub cutoff: RealspaceCutoff,
}

impl D4Dispersion {
    //========================================================================
    // Constructors (Backward Compatible)
    //========================================================================

    /// Create new D4 dispersion correction (backward compatible)
    pub fn new(params: D4Parameters, structure: &Structure, qmod: Option<D4QMod>) -> Self {
        let model = D4Model::new(structure, qmod);
        let param = params.damping();
        let cutoff = RealspaceCutoff {
            cn: 30.0,
            disp2: 60.0,
            disp3: 25.0,
        };

        Self {
            params,
            model: D4DispersionModel::D4(model),
            param,
            screened_pair: None,
            atm_gradient_multiplicity: AtmGradientMultiplicity::ReleasedDftd4Source,
            cutoff,
        }
    }

    /// Create D4 dispersion with default parameters
    pub fn default(structure: &Structure) -> Self {
        Self::new(D4Parameters::default(), structure, None)
    }

    /// Create D4 dispersion from GFN2 structure-based setup
    pub fn from_gfn2(structure: &Structure) -> Self {
        // Fortran parity: tblite GFN2 uses D4 parameters s6=1.0, s8=2.7, a1=0.52, a2=5.0, s9=5.0.
        Self::new_fortran(structure, 1.0, 2.7, 0.52, 5.0, 5.0)
    }
    /// Create the production g-xTB D4S-rev object.
    ///
    /// The scalar parameters and damping remain those captured from the
    /// released executable. The periodic ATM Cartesian derivative follows the
    /// SI Eq. 161 energy multiplicity so the production energy is variational.
    pub fn from_gxtb(structure: &Structure) -> Self {
        let mut dispersion = Self::from_gxtb_binary_wired(structure);
        dispersion.atm_gradient_multiplicity = AtmGradientMultiplicity::PaperVariational;
        dispersion
    }

    /// Create the dispersion object used by the released x86-64 standalone g-xTB
    /// executable.
    ///
    /// The exact call site invokes `new_d4srev_dispersion`, and its two-body
    /// damping virtual dispatch resolves to `dftd4_damping_screened`, not the
    /// generic rational/BJ implementation.
    pub fn from_gxtb_binary_wired(structure: &Structure) -> Self {
        let model = GxtbD4SRevModel::new(structure);
        let param = RationalDampingParameters {
            s6: GXTB_BINARY_D4_S6,
            s8: GXTB_BINARY_D4_S8,
            s9: GXTB_BINARY_D4_S9,
            a1: GXTB_BINARY_D4_A1,
            a2: GXTB_BINARY_D4_A2,
            alp: GXTB_BINARY_D4_ALP,
        };
        let screened_pair = ScreenedDampingParameters {
            s6: GXTB_BINARY_D4_S6,
            s8: GXTB_BINARY_D4_S8,
            s9: GXTB_BINARY_D4_S9,
            a1: GXTB_BINARY_D4_A1,
            a2: GXTB_BINARY_D4_A2,
            beta: GXTB_BINARY_D4_SCREENING_BETA,
            rs: GXTB_BINARY_D4_SCREENING_RS,
            alp: GXTB_BINARY_D4_ALP,
        };
        let cutoff = RealspaceCutoff {
            cn: GXTB_BINARY_D4_CUTOFF_CN,
            disp2: GXTB_BINARY_D4_CUTOFF_DISP2,
            disp3: GXTB_BINARY_D4_CUTOFF_DISP3,
        };

        Self {
            params: D4Parameters::new(GXTB_BINARY_D4_S6, GXTB_BINARY_D4_S8, param),
            model: D4DispersionModel::D4SRev(model),
            param,
            screened_pair: Some(screened_pair),
            atm_gradient_multiplicity: AtmGradientMultiplicity::ReleasedDftd4Source,
            cutoff,
        }
    }

    //========================================================================
    // New Fortran-style Constructors
    //========================================================================

    /// Create a new instance of a self-consistent D4 dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::new_d4_dispersion
    pub fn new_fortran(
        structure: &Structure,
        s6: Real,
        s8: Real,
        a1: Real,
        a2: Real,
        s9: Real,
    ) -> Self {
        let model = D4Model::new(structure, Some(D4QMod::Gfn2));
        let param = RationalDampingParameters {
            s6,
            s8,
            s9,
            a1,
            a2,
            alp: 16.0,
        };
        let cutoff = RealspaceCutoff {
            cn: 30.0,
            disp2: 50.0,
            disp3: 25.0,
        };

        Self {
            params: D4Parameters::new(s6, s8, param),
            model: D4DispersionModel::D4(model),
            param,
            screened_pair: None,
            atm_gradient_multiplicity: AtmGradientMultiplicity::ReleasedDftd4Source,
            cutoff,
        }
    }

    /// Create a new instance of a smooth self-consistent D4S dispersion correction.
    ///
    /// Reference: tblite/disp/d4.f90::new_d4s_dispersion
    pub fn new_d4s_dispersion(
        structure: &Structure,
        s6: Real,
        s8: Real,
        a1: Real,
        a2: Real,
        s9: Real,
    ) -> Self {
        let model = D4SModel::new(structure, Some(D4QMod::Gfn2));
        let param = RationalDampingParameters {
            s6,
            s8,
            s9,
            a1,
            a2,
            alp: 16.0,
        };
        let cutoff = RealspaceCutoff {
            cn: 30.0,
            disp2: 50.0,
            disp3: 25.0,
        };

        Self {
            params: D4Parameters::new(s6, s8, param),
            model: D4DispersionModel::D4S(model),
            param,
            screened_pair: None,
            atm_gradient_multiplicity: AtmGradientMultiplicity::ReleasedDftd4Source,
            cutoff,
        }
    }

    /// Create a new instance of g-xTB self-consistent D4S-rev dispersion.
    ///
    /// g-xTB SI Sec. 1.17 Eq. 170 defines the DFT-revD4 BJ damping without an
    /// `a2` shift, so the Rust constructor pins `a2 = 0`. The SI Eq. 161 ATM
    /// term is controlled by `s9`; callers that need a binary-parity mode with
    /// ATM disabled should pass `s9 = 0` instead of removing the term from code.
    pub fn new_d4srev_dispersion(
        structure: &Structure,
        s6: Real,
        s8: Real,
        a1: Real,
        s9: Real,
    ) -> Self {
        let model = GxtbD4SRevModel::new(structure);
        let param = RationalDampingParameters {
            s6,
            s8,
            s9,
            a1,
            a2: 0.0,
            alp: 16.0,
        };
        let cutoff = RealspaceCutoff {
            cn: 30.0,
            disp2: 50.0,
            disp3: 25.0,
        };

        Self {
            params: D4Parameters::new(s6, s8, param),
            model: D4DispersionModel::D4SRev(model),
            param,
            screened_pair: None,
            atm_gradient_multiplicity: AtmGradientMultiplicity::PaperVariational,
            cutoff,
        }
    }

    //========================================================================
    // Public Accessors
    //========================================================================

    /// Get the D4 model reference
    pub fn model(&self) -> &D4Model {
        self.model
            .as_d4()
            .expect("D4Dispersion::model is only available for standard D4")
    }

    /// Get the parameters reference (backward compatibility)
    pub fn params(&self) -> &D4Parameters {
        &self.params
    }

    //========================================================================
    // Core Methods (Direct Fortran Translation)
    //========================================================================

    fn ensure_cache<'a>(
        &self,
        structure: &Structure,
        cache: &'a mut ContainerCache,
    ) -> Result<&'a mut DispersionCache> {
        let need_reset = match cache.raw.as_mut() {
            Some(raw) => match raw.downcast_mut::<DispersionCache>() {
                Some(existing) => existing.cn.len() != structure.natoms,
                None => true,
            },
            None => true,
        };
        if need_reset {
            cache.label = Some(LABEL.to_string());
            cache.raw = Some(Box::new(DispersionCache::new(structure.natoms)));
        }
        cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .ok_or_else(|| {
                Error::InvalidInput("failed to access D4 dispersion cache container".to_string())
            })
    }

    fn require_cache<'a>(&self, cache: &'a mut ContainerCache) -> Result<&'a mut DispersionCache> {
        cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "D4 cache not initialized; call dispersion.update before get_energy/get_potential"
                        .to_string(),
                )
            })
    }

    /// Compute D4 non-self-consistent contribution (Fortran get_engrad analogue).
    ///
    /// Reference: tblite/disp/d4.f90::get_dispersion_nonsc
    /// and dftd4/damping/atm.f90::get_atm_dispersion_energy
    fn compute_nonsc_energy(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<Real> {
        Ok(self.compute_nonsc_energies(structure, d4_cache)?.sum())
    }

    /// Compute atom-resolved D4 non-self-consistent contribution.
    fn compute_nonsc_energies(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<Array1<Real>> {
        #[cfg(test)]
        D4_NONSC_ATOMWISE_ENERGY_CALLS.with(|calls| calls.set(calls.get() + 1));

        let nat = structure.natoms;
        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok(Array1::zeros(nat));
        }

        // Fortran: weight_references(..., qat=0) and get_atomic_c6(...)
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let mut gwvec = Array3::zeros((mref, nat, ncoup));
        let q0 = vec![0.0; nat];
        model.weight_references(structure, &d4_cache.cn, &q0, &mut gwvec, None, None);

        let mut c6 = Array2::zeros((nat, nat));
        model.get_atomic_c6(structure, &gwvec, None, None, &mut c6, None, None);

        // Fortran: get_lattice_points(..., cutoff%disp3, lattr)
        let periodic = match structure.periodic {
            mctc::io::PeriodicBoundary::None => [false, false, false],
            mctc::io::PeriodicBoundary::Chain => [true, false, false],
            mctc::io::PeriodicBoundary::Slab => [true, true, false],
            mctc::io::PeriodicBoundary::Bulk => [true, true, true],
        };
        let lat_arr = if let Some(lat) = &structure.lattice {
            let mut arr = ndarray::Array2::zeros((3, 3));
            for i in 0..3 {
                for j in 0..3 {
                    arr[(i, j)] = lat.vectors[(i, j)];
                }
            }
            arr
        } else {
            ndarray::Array2::eye(3)
        };
        let trans =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp3)?;

        // Fortran: get_atm_dispersion_energy loop nest with triple scaling.
        let cutoff2 = self.cutoff.disp3 * self.cutoff.disp3;
        let ntrans = trans.shape()[1];
        let element_indices = self.model.as_model().element_indices(structure);
        let model = self.model.as_model();

        let mut energies = Array1::zeros(nat);

        for iat in 0..nat {
            let izp = element_indices[iat];
            let pos_i = structure.positions[iat];

            for jat in 0..=iat {
                let jzp = element_indices[jat];
                let pos_j = structure.positions[jat];
                let c6ij = c6[[jat, iat]];
                let rdamp_ij = (3.0 * model.r4r2()[jzp] * model.r4r2()[izp]).sqrt();

                for jtr in 0..ntrans {
                    let vij_x = pos_j.x + trans[[0, jtr]] - pos_i.x;
                    let vij_y = pos_j.y + trans[[1, jtr]] - pos_i.y;
                    let vij_z = pos_j.z + trans[[2, jtr]] - pos_i.z;
                    let r2ij = vij_x * vij_x + vij_y * vij_y + vij_z * vij_z;
                    if r2ij > cutoff2 || r2ij < f64::EPSILON {
                        continue;
                    }

                    for kat in 0..=jat {
                        let kzp = element_indices[kat];
                        let pos_k = structure.positions[kat];

                        let c6ik = c6[[kat, iat]];
                        let c6jk = c6[[kat, jat]];
                        let c9 = -(c6ij * c6ik * c6jk).abs().sqrt();

                        let rdamp_ik = (3.0 * model.r4r2()[kzp] * model.r4r2()[izp]).sqrt();
                        let rdamp_jk = (3.0 * model.r4r2()[kzp] * model.r4r2()[jzp]).sqrt();
                        let rational_r0 = (self.param.a1 * rdamp_ij + self.param.a2)
                            * (self.param.a1 * rdamp_ik + self.param.a2)
                            * (self.param.a1 * rdamp_jk + self.param.a2);
                        let triple = triple_scale(iat, jat, kat);

                        for ktr in 0..ntrans {
                            let vik_x = pos_k.x + trans[[0, ktr]] - pos_i.x;
                            let vik_y = pos_k.y + trans[[1, ktr]] - pos_i.y;
                            let vik_z = pos_k.z + trans[[2, ktr]] - pos_i.z;
                            let r2ik = vik_x * vik_x + vik_y * vik_y + vik_z * vik_z;
                            if r2ik > cutoff2 || r2ik < f64::EPSILON {
                                continue;
                            }

                            let vjk_x = pos_k.x + trans[[0, ktr]] - pos_j.x - trans[[0, jtr]];
                            let vjk_y = pos_k.y + trans[[1, ktr]] - pos_j.y - trans[[1, jtr]];
                            let vjk_z = pos_k.z + trans[[2, ktr]] - pos_j.z - trans[[2, jtr]];
                            let r2jk = vjk_x * vjk_x + vjk_y * vjk_y + vjk_z * vjk_z;
                            if r2jk > cutoff2 || r2jk < f64::EPSILON {
                                continue;
                            }

                            let r2 = r2ij * r2ik * r2jk;
                            let r1 = r2.sqrt();
                            let r3 = r2 * r1;
                            let r5 = r3 * r2;

                            let fdmp = if let Some(screened) = self.screened_pair.as_ref() {
                                let screened_edge = |r2: Real, r0: Real| {
                                    let distance = r2.sqrt();
                                    let screen = 0.5
                                        * (1.0
                                            + libm::erf(
                                                -screened.beta * (distance - screened.rs * r0),
                                            ));
                                    let denominator =
                                        distance + (screened.a1 * r0 + screened.a2) * screen;
                                    (distance / denominator).powi(3)
                                };
                                screened.s9
                                    * screened_edge(r2ij, rdamp_ij)
                                    * screened_edge(r2ik, rdamp_ik)
                                    * screened_edge(r2jk, rdamp_jk)
                            } else {
                                self.param.s9
                                    / (1.0 + 6.0 * (rational_r0 / r1).powf(self.param.alp / 3.0))
                            };
                            let ang = 0.375
                                * (r2ij + r2jk - r2ik)
                                * (r2ij - r2jk + r2ik)
                                * (-r2ij + r2jk + r2ik)
                                / r5
                                + 1.0 / r3;
                            let rr = ang * fdmp;
                            let de = rr * c9 * triple;

                            energies[iat] -= de / 3.0;
                            energies[jat] -= de / 3.0;
                            energies[kat] -= de / 3.0;
                        }
                    }
                }
            }
        }
        let energy = energies.sum();

        if diagnostic_env_var_os!("TB_DEBUG_D4_NONSC").is_some() {
            let cn_norm = d4_cache.cn.iter().map(|v| v * v).sum::<Real>().sqrt();
            let c6_norm = c6.iter().map(|v| v * v).sum::<Real>().sqrt();
            let c6_max = c6.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            eprintln!(
                "DBG_D4_NONSC cn_norm={:.12} c6_norm={:.12} c6_max={:.12} ntrans={} energy={:.12}",
                cn_norm, c6_norm, c6_max, ntrans, energy
            );
        }

        Ok(energies)
    }

    /// Compute the non-self-consistent ATM contribution together with
    /// its gradient, stress, and CN chain-rule term.
    ///
    /// Reference:
    /// - tblite/src/tblite/disp/d4.f90::get_dispersion_nonsc
    /// - tblite/subprojects/dftd4/src/dftd4/damping/atm.f90::get_atm_dispersion_derivs
    fn compute_nonsc_gradient_sigma(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        let (energy, _energies, pair_gradient, pair_sigma, cn_gradient, cn_sigma, _) =
            self.compute_nonsc_gradient_sigma_components(structure, d4_cache, false)?;
        let gradient = pair_gradient + cn_gradient;
        let sigma = pair_sigma + cn_sigma;
        Ok((energy, gradient, sigma))
    }

    fn compute_nonsc_gradient_sigma_atomwise(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let (energy, energies, pair_gradient, pair_sigma, cn_gradient, cn_sigma, _) =
            self.compute_nonsc_gradient_sigma_components(structure, d4_cache, true)?;
        let gradient = pair_gradient + cn_gradient;
        let sigma = pair_sigma + cn_sigma;
        Ok((
            energy,
            energies.unwrap_or_else(|| Array1::zeros(nat)),
            gradient,
            sigma,
        ))
    }

    fn compute_nonsc_gradient_sigma_components(
        &self,
        structure: &Structure,
        d4_cache: &DispersionCache,
        collect_atomwise: bool,
    ) -> Result<(
        Real,
        Option<Array1<Real>>,
        Array2<Real>,
        Array2<Real>,
        Array2<Real>,
        Array2<Real>,
        Array1<Real>,
    )> {
        let nat = structure.natoms;
        let energies = collect_atomwise.then(|| Array1::zeros(nat));
        let pair_gradient = Array2::zeros((nat, 3));
        let pair_sigma = Array2::zeros((3, 3));
        let mut cn_gradient = Array2::zeros((nat, 3));
        let mut cn_sigma = Array2::zeros((3, 3));

        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok((
                0.0,
                energies,
                pair_gradient,
                pair_sigma,
                cn_gradient,
                cn_sigma,
                Array1::zeros(nat),
            ));
        }

        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let q0 = vec![0.0; nat];
        let mut gwvec = Array3::zeros((mref, nat, ncoup));
        let mut gwdcn = Array3::zeros((mref, nat, ncoup));
        let mut gwdq = Array3::zeros((mref, nat, ncoup));
        model.weight_references(
            structure,
            &d4_cache.cn,
            &q0,
            &mut gwvec,
            Some(&mut gwdcn),
            Some(&mut gwdq),
        );

        let mut c6 = Array2::zeros((nat, nat));
        let mut dc6dcn = Array2::zeros((nat, nat));
        let mut dc6dq = Array2::zeros((nat, nat));
        model.get_atomic_c6(
            structure,
            &gwvec,
            Some(&gwdcn),
            Some(&gwdq),
            &mut c6,
            Some(&mut dc6dcn),
            Some(&mut dc6dq),
        );

        let periodic = match structure.periodic {
            mctc::io::PeriodicBoundary::None => [false, false, false],
            mctc::io::PeriodicBoundary::Chain => [true, false, false],
            mctc::io::PeriodicBoundary::Slab => [true, true, false],
            mctc::io::PeriodicBoundary::Bulk => [true, true, true],
        };
        let lat_arr = if let Some(lat) = &structure.lattice {
            let mut arr = ndarray::Array2::zeros((3, 3));
            for i in 0..3 {
                for j in 0..3 {
                    arr[(i, j)] = lat.vectors[(i, j)];
                }
            }
            arr
        } else {
            ndarray::Array2::eye(3)
        };
        let trans =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp3)?;

        let (energy, energies, pair_gradient, pair_sigma, dedcn) = self.get_atm_dispersion_derivs(
            structure,
            &trans,
            &c6,
            &dc6dcn,
            &dc6dq,
            collect_atomwise,
        )?;

        for iat in 0..nat {
            for jat in 0..nat {
                for cart in 0..3 {
                    cn_gradient[[iat, cart]] += dedcn[jat] * d4_cache.dcndr[[cart, iat, jat]];
                }
            }
            for row in 0..3 {
                for col in 0..3 {
                    cn_sigma[[row, col]] += d4_cache.dcnd_l[[row, col, iat]] * dedcn[iat];
                }
            }
        }

        Ok((
            energy,
            energies,
            pair_gradient,
            pair_sigma,
            cn_gradient,
            cn_sigma,
            dedcn,
        ))
    }

    fn get_atm_dispersion_derivs(
        &self,
        structure: &Structure,
        trans: &Array2<Real>,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        dc6dq: &Array2<Real>,
        collect_atomwise: bool,
    ) -> Result<(
        Real,
        Option<Array1<Real>>,
        Array2<Real>,
        Array2<Real>,
        Array1<Real>,
    )> {
        #[cfg(test)]
        D4_NONSC_DERIVATIVE_CALLS.with(|calls| calls.set(calls.get() + 1));

        let nat = structure.natoms;
        let mut energy = 0.0;
        let mut energies = collect_atomwise.then(|| Array1::zeros(nat));
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut dedcn = Array1::zeros(nat);
        if nat < 2 || self.param.s9.abs() < f64::EPSILON {
            return Ok((energy, energies, gradient, sigma, dedcn));
        }

        let cutoff2 = self.cutoff.disp3 * self.cutoff.disp3;
        let ntrans = trans.shape()[1];
        let element_indices = self.model.as_model().element_indices(structure);
        let model = self.model.as_model();

        for iat in 0..nat {
            let izp = element_indices[iat];
            let pos_i = structure.positions[iat];
            for jat in 0..=iat {
                let jzp = element_indices[jat];
                let pos_j = structure.positions[jat];
                let c6ij = c6[[jat, iat]];
                let r0ij = self.param.a1 * (3.0 * model.r4r2()[jzp] * model.r4r2()[izp]).sqrt()
                    + self.param.a2;

                for jtr in 0..ntrans {
                    let vij = [
                        pos_j.x + trans[[0, jtr]] - pos_i.x,
                        pos_j.y + trans[[1, jtr]] - pos_i.y,
                        pos_j.z + trans[[2, jtr]] - pos_i.z,
                    ];
                    let r2ij = dot3(vij, vij);
                    if r2ij > cutoff2 || r2ij < f64::EPSILON {
                        continue;
                    }

                    for kat in 0..=jat {
                        let kzp = element_indices[kat];
                        let pos_k = structure.positions[kat];
                        let c6ik = c6[[kat, iat]];
                        let c6jk = c6[[kat, jat]];
                        let c9 = -(c6ij * c6ik * c6jk).abs().sqrt();
                        let rdamp_ij = (3.0 * model.r4r2()[jzp] * model.r4r2()[izp]).sqrt();
                        let rdamp_ik = (3.0 * model.r4r2()[kzp] * model.r4r2()[izp]).sqrt();
                        let rdamp_jk = (3.0 * model.r4r2()[kzp] * model.r4r2()[jzp]).sqrt();
                        let shifted_r0ik = self.param.a1 * rdamp_ik + self.param.a2;
                        let shifted_r0jk = self.param.a1 * rdamp_jk + self.param.a2;
                        let rational_r0 = r0ij * shifted_r0ik * shifted_r0jk;
                        let triple = triple_scale(iat, jat, kat);

                        for ktr in 0..ntrans {
                            let vik = [
                                pos_k.x + trans[[0, ktr]] - pos_i.x,
                                pos_k.y + trans[[1, ktr]] - pos_i.y,
                                pos_k.z + trans[[2, ktr]] - pos_i.z,
                            ];
                            let r2ik = dot3(vik, vik);
                            if r2ik > cutoff2 || r2ik < f64::EPSILON {
                                continue;
                            }

                            let vjk = [
                                pos_k.x + trans[[0, ktr]] - pos_j.x - trans[[0, jtr]],
                                pos_k.y + trans[[1, ktr]] - pos_j.y - trans[[1, jtr]],
                                pos_k.z + trans[[2, ktr]] - pos_j.z - trans[[2, jtr]],
                            ];
                            let r2jk = dot3(vjk, vjk);
                            if r2jk > cutoff2 || r2jk < f64::EPSILON {
                                continue;
                            }

                            let r2 = r2ij * r2ik * r2jk;
                            let r1 = r2.sqrt();
                            let r3 = r2 * r1;
                            let r5 = r3 * r2;
                            let (fdmp, dfdmp_ij, dfdmp_ik, dfdmp_jk) = if let Some(screened) =
                                self.screened_pair.as_ref()
                            {
                                // Released D4S-rev ATM uses the raw pair rdamp in
                                // the error-function screen.  Return each edge and
                                // `-r * d(fdmp)/dr`, the scaled radial derivative
                                // consumed by the historical ATM prefactor shape.
                                let screened_edge = |r2: Real, rdamp: Real| {
                                    let distance = r2.sqrt();
                                    let argument =
                                        -screened.beta * (distance - screened.rs * rdamp);
                                    let screen = 0.5 * (1.0 + libm::erf(argument));
                                    let screen_derivative = -screened.beta
                                        * (-argument * argument).exp()
                                        / std::f64::consts::PI.sqrt();
                                    let shift = screened.a1 * rdamp + screened.a2;
                                    let denominator = distance + shift * screen;
                                    let denominator_derivative = 1.0 + shift * screen_derivative;
                                    let edge = (distance / denominator).powi(3);
                                    let scaled_log_derivative = -3.0
                                        * (1.0 - distance * denominator_derivative / denominator);
                                    (edge, scaled_log_derivative)
                                };
                                let (edge_ij, scale_ij) = screened_edge(r2ij, rdamp_ij);
                                let (edge_ik, scale_ik) = screened_edge(r2ik, rdamp_ik);
                                let (edge_jk, scale_jk) = screened_edge(r2jk, rdamp_jk);
                                let damping = screened.s9 * edge_ij * edge_ik * edge_jk;
                                (
                                    damping,
                                    damping * scale_ij,
                                    damping * scale_ik,
                                    damping * scale_jk,
                                )
                            } else {
                                let power = (rational_r0 / r1).powf(self.param.alp / 3.0);
                                let base = 1.0 / (1.0 + 6.0 * power);
                                let damping = self.param.s9 * base;
                                let scaled =
                                    -2.0 * self.param.s9 * self.param.alp * power * base * base;
                                (damping, scaled, scaled, scaled)
                            };
                            let ang = 0.375
                                * (r2ij + r2jk - r2ik)
                                * (r2ij - r2jk + r2ik)
                                * (-r2ij + r2jk + r2ik)
                                / r5
                                + 1.0 / r3;
                            let rr = ang * fdmp;
                            let dang_ij = -0.375
                                * (r2ij.powi(3)
                                    + r2ij.powi(2) * (r2jk + r2ik)
                                    + r2ij
                                        * (3.0 * r2jk * r2jk
                                            + 2.0 * r2jk * r2ik
                                            + 3.0 * r2ik * r2ik)
                                    - 5.0 * (r2jk - r2ik).powi(2) * (r2jk + r2ik))
                                / r5;
                            let dang_ik = -0.375
                                * (r2ik.powi(3)
                                    + r2ik.powi(2) * (r2jk + r2ij)
                                    + r2ik
                                        * (3.0 * r2jk * r2jk
                                            + 2.0 * r2jk * r2ij
                                            + 3.0 * r2ij * r2ij)
                                    - 5.0 * (r2jk - r2ij).powi(2) * (r2jk + r2ij))
                                / r5;
                            let dang_jk = -0.375
                                * (r2jk.powi(3)
                                    + r2jk.powi(2) * (r2ik + r2ij)
                                    + r2jk
                                        * (3.0 * r2ik * r2ik
                                            + 2.0 * r2ik * r2ij
                                            + 3.0 * r2ij * r2ij)
                                    - 5.0 * (r2ik - r2ij).powi(2) * (r2ik + r2ij))
                                / r5;

                            let gradient_triple = match self.atm_gradient_multiplicity {
                                AtmGradientMultiplicity::ReleasedDftd4Source => 1.0,
                                AtmGradientMultiplicity::PaperVariational => triple,
                            };
                            let pref_ij = c9 * (-dang_ij * fdmp + ang * dfdmp_ij) / r2ij;
                            let pref_ik = c9 * (-dang_ik * fdmp + ang * dfdmp_ik) / r2ik;
                            let pref_jk = c9 * (-dang_jk * fdmp + ang * dfdmp_jk) / r2jk;
                            let d_gij = [pref_ij * vij[0], pref_ij * vij[1], pref_ij * vij[2]];
                            let d_gik = [pref_ik * vik[0], pref_ik * vik[1], pref_ik * vik[2]];
                            let d_gjk = [pref_jk * vjk[0], pref_jk * vjk[1], pref_jk * vjk[2]];

                            let d_e = rr * c9 * triple;
                            energy -= d_e;
                            if let Some(energies) = energies.as_mut() {
                                let atom_energy = d_e / 3.0;
                                energies[iat] -= atom_energy;
                                energies[jat] -= atom_energy;
                                energies[kat] -= atom_energy;
                            }

                            for cart in 0..3 {
                                gradient[[iat, cart]] -=
                                    gradient_triple * (d_gij[cart] + d_gik[cart]);
                                gradient[[jat, cart]] +=
                                    gradient_triple * (d_gij[cart] - d_gjk[cart]);
                                gradient[[kat, cart]] +=
                                    gradient_triple * (d_gik[cart] + d_gjk[cart]);
                            }

                            for row in 0..3 {
                                for col in 0..3 {
                                    sigma[[row, col]] += triple
                                        * (d_gij[row] * vij[col]
                                            + d_gik[row] * vik[col]
                                            + d_gjk[row] * vjk[col]);
                                }
                            }

                            let c6ij_inv = 1.0 / c6ij;
                            let c6ik_inv = 1.0 / c6ik;
                            let c6jk_inv = 1.0 / c6jk;
                            dedcn[iat] -= 0.5
                                * d_e
                                * (dc6dcn[[iat, jat]] * c6ij_inv + dc6dcn[[iat, kat]] * c6ik_inv);
                            dedcn[jat] -= 0.5
                                * d_e
                                * (dc6dcn[[jat, iat]] * c6ij_inv + dc6dcn[[jat, kat]] * c6jk_inv);
                            dedcn[kat] -= 0.5
                                * d_e
                                * (dc6dcn[[kat, iat]] * c6ik_inv + dc6dcn[[kat, jat]] * c6jk_inv);

                            let _ = dc6dq[[iat, jat]] * c6ij_inv
                                + dc6dq[[iat, kat]] * c6ik_inv
                                + dc6dq[[jat, iat]] * c6ij_inv
                                + dc6dq[[jat, kat]] * c6jk_inv
                                + dc6dq[[kat, iat]] * c6ik_inv
                                + dc6dq[[kat, jat]] * c6jk_inv;
                        }
                    }
                }
            }
        }

        Ok((energy, energies, gradient, sigma, dedcn))
    }

    /// Update dispersion cache
    ///
    /// Reference: tblite/disp/d4.f90::update
    pub fn update_with_cache(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<()> {
        let collect_timing = diagnostic_env_var_os!("TB_DEBUG_D4_UPDATE_TIMING").is_some();
        let total_started = collect_timing.then(crate::time::Instant::now);
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let nat = structure.natoms;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let d4_cache = self.ensure_cache(structure, cache)?;

        // Ensure cache arrays are allocated
        d4_cache.ensure_allocated(mref, nat, ncoup);

        // Helper to convert Option<Lattice> to ndarray Array2
        let get_lat_arr = |lat_opt: &Option<mctc::io::Lattice>| -> ndarray::Array2<Real> {
            if let Some(lat) = lat_opt {
                let mut arr = ndarray::Array2::zeros((3, 3));
                for i in 0..3 {
                    for j in 0..3 {
                        arr[(i, j)] = lat.vectors[(i, j)];
                    }
                }
                arr
            } else {
                // Default identity-like lattice for non-periodic
                ndarray::Array2::eye(3)
            }
        };

        // Get periodicity from structure
        let periodic = match structure.periodic {
            mctc::io::PeriodicBoundary::None => [false, false, false],
            mctc::io::PeriodicBoundary::Chain => [true, false, false],
            mctc::io::PeriodicBoundary::Slab => [true, true, false],
            mctc::io::PeriodicBoundary::Bulk => [true, true, true],
        };
        let lat_arr = get_lat_arr(&structure.lattice);

        // Get lattice points for CN calculation
        let lattr =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.cn)?;

        // Calculate coordination numbers with derivatives
        let (cn, dcndr, dcnd_l) =
            self.get_coordination_number_with_derivatives(structure, &lattr)?;
        d4_cache.cn = cn;
        d4_cache.dcndr = dcndr;
        d4_cache.dcnd_l = dcnd_l;
        d4_cache.debug_potential_calls = 0;
        d4_cache.invalidate_q_cache();
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_D4_UPDATE_BUCKET name=setup_and_cn total_ms={:.6}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }

        let stage_started = collect_timing.then(crate::time::Instant::now);
        // Get lattice points for dispersion matrix
        let lattr_disp =
            crate::cutoff::get_lattice_points_cutoff(&periodic, lat_arr.view(), self.cutoff.disp2)?;
        d4_cache.disp_lattice_points = Some(lattr_disp.clone());

        let element_indices = model.element_indices(structure);
        let species_atoms = species_atoms_for_indices(&element_indices, model.unique_vec().len());

        // Calculate dispersion storage.  Standard D4 needs only the scalar pair
        // kernel K_ij; the reference C6 block is applied lazily in the matvec.
        if ncoup == 1 {
            if d4_cache.disp_kernel.is_none() {
                d4_cache.disp_kernel = Some(Array2::zeros((structure.natoms, structure.natoms)));
            }
            if let Some(ref mut kernel) = d4_cache.disp_kernel {
                get_dispersion_kernel_with_indices(
                    structure,
                    model,
                    &self.param,
                    &lattr_disp,
                    self.cutoff.disp2,
                    &element_indices,
                    kernel,
                );
            }
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
        } else if let Some(ref mut dispmat) = d4_cache.dispmat {
            d4_cache.element_indices = element_indices;
            d4_cache.species_atoms = species_atoms;
            if let Some(screened) = self.screened_pair.as_ref() {
                get_screened_dispersion_matrix(
                    structure,
                    model,
                    screened,
                    &lattr_disp,
                    self.cutoff.disp2,
                    dispmat,
                );
            } else {
                get_dispersion_matrix(
                    structure,
                    model,
                    &self.param,
                    &lattr_disp,
                    self.cutoff.disp2,
                    dispmat,
                );
            }
            let mut active_dispersion_partners = vec![Vec::new(); nat];
            for iat in 0..nat {
                let izp = d4_cache.element_indices[iat];
                for jat in 0..nat {
                    let jzp = d4_cache.element_indices[jat];
                    let mut active = false;
                    'reference_pairs: for iref in 0..model.get_ref_count(izp).min(mref) {
                        for jref in 0..model.get_ref_count(jzp).min(mref) {
                            if dispmat[[iref, iat, jref, jat]] != 0.0 {
                                active = true;
                                break 'reference_pairs;
                            }
                        }
                    }
                    if active {
                        active_dispersion_partners[iat].push(jat);
                    }
                }
            }
            if diagnostic_env_var_os!("TB_DEBUG_D4_ACTIVE_PAIRS").is_some() {
                let active = active_dispersion_partners
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>();
                eprintln!(
                    "DBG_D4_ACTIVE_PAIRS nat={nat} active={active} dense={} fraction={:.6}",
                    nat * nat,
                    active as Real / (nat * nat).max(1) as Real
                );
            }
            d4_cache.active_dispersion_partners = active_dispersion_partners;
        }

        debug_print_d4_cache_if_requested(d4_cache);
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_D4_UPDATE_BUCKET name=dispersion_storage total_ms={:.6}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_D4_UPDATE_TIMING total_ms={:.6}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }

        Ok(())
    }

    /// Calculate coordination numbers with derivatives
    ///
    /// Reference: tblite/disp/d4.f90::update (CN calculation part)
    fn get_coordination_number_with_derivatives(
        &self,
        structure: &Structure,
        trans: &ndarray::Array2<Real>,
    ) -> Result<(Vec<Real>, Array3<Real>, Array3<Real>)> {
        let nat = structure.natoms;

        if nat == 0 {
            return Ok((
                Vec::new(),
                Array3::zeros((3, 0, 0)),
                Array3::zeros((3, 3, 0)),
            ));
        }

        let max_atomic_number = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .max()
            .unwrap_or(1);

        let at: Vec<usize> = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .collect();

        let mut xyz = ndarray::Array2::zeros((3, nat));
        for iat in 0..nat {
            xyz[[0, iat]] = structure.positions[iat].x;
            xyz[[1, iat]] = structure.positions[iat].y;
            xyz[[2, iat]] = structure.positions[iat].z;
        }

        // Fortran parity: use the D4 model-specific rcov/en arrays populated by
        // new_d4_model, indexed by atomic number.
        let mut rcov = vec![0.0; max_atomic_number + 1];
        let mut en = vec![0.0; max_atomic_number + 1];
        let model = self.model.as_model();
        for (idx, &z) in model.unique_vec().iter().enumerate() {
            let zi = z as usize;
            if zi <= max_atomic_number {
                rcov[zi] = model.rcov()[idx];
                en[zi] = model.en()[idx];
            }
        }

        let mut cn = ndarray::Array1::zeros(nat);
        let mut dcndr = ndarray::Array3::zeros((3, nat, nat));
        let mut dcnd_l = ndarray::Array3::zeros((3, 3, nat));

        if matches!(self.model, D4DispersionModel::D4SRev(_)) {
            // Released new_d4srev_dispersion calls mctc_ncoord::new_ncoord
            // with cn_count%erf=3 and no electronegativity array.
            dftd4::ncoord::get_coordination_number_erf(
                nat,
                &at,
                &xyz,
                trans,
                self.cutoff.cn,
                &rcov,
                &mut cn,
                Some(&mut dcndr),
                Some(&mut dcnd_l),
            );
        } else {
            dftd4::ncoord::get_coordination_number(
                nat,
                &at,
                &xyz,
                trans,
                self.cutoff.cn,
                &rcov,
                &en,
                &mut cn,
                Some(&mut dcndr),
                Some(&mut dcnd_l),
            );
        }

        Ok((cn.to_vec(), dcndr, dcnd_l))
    }

    #[cfg(test)]
    fn get_max_ref(&self) -> usize {
        self.model.as_model().get_max_ref()
    }

    /// Compute a debug snapshot for SCC D4 at an explicit atom-charge state.
    /// Expose the full g-xTB DFT-revD4 source path for an explicit charge vector.
    ///
    /// The returned state is intentionally aligned with the closed-binary contract:
    /// two-body DFT-revD4 is self-consistent and contributes an atom-resolved
    /// scalar potential, while the ATM three-body term is evaluated at zero
    /// charge and has no Fock/potential contribution.
    pub fn d4srev_source_state_from_charge(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        q: &Array1<Real>,
    ) -> Result<D4SRevSourceState> {
        let nat = structure.natoms;
        if q.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4S-rev explicit charge vector has length {}, expected {}",
                q.len(),
                nat
            )));
        }

        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();

        let mut gwvec = Array3::zeros((mref, nat, ncoup));
        let mut gwdcn = Array3::zeros((mref, nat, ncoup));
        let mut dgwdq = Array3::zeros((mref, nat, ncoup));
        model.weight_references(
            structure,
            &d4_cache.cn,
            q.as_slice().unwrap_or(&[]),
            &mut gwvec,
            Some(&mut gwdcn),
            Some(&mut dgwdq),
        );

        let mut c6 = Array2::zeros((nat, nat));
        let mut dc6dcn = Array2::zeros((nat, nat));
        let mut dc6dq = Array2::zeros((nat, nat));
        model.get_atomic_c6(
            structure,
            &gwvec,
            Some(&gwdcn),
            Some(&dgwdq),
            &mut c6,
            Some(&mut dc6dcn),
            Some(&mut dc6dq),
        );

        let mut two_body_energy = 0.0;
        let mut atom_potential = Array1::zeros(nat);

        if ncoup == 1 {
            let element_indices = model.element_indices(structure);
            let mut scratch = Array2::zeros((mref, nat));
            let mut vvec = Array2::zeros((mref, nat));
            if let Some(ref kernel) = d4_cache.disp_kernel {
                apply_dispersion_kernel_factorized_into(
                    model,
                    &element_indices,
                    kernel,
                    gwvec.index_axis(Axis(2), 0),
                    1.0,
                    scratch.view_mut(),
                    vvec.view_mut(),
                );
            } else if let Some(ref dispmat) = d4_cache.dispmat {
                apply_dispmat_fortran(dispmat, gwvec.index_axis(Axis(2), 0), 1.0, vvec.view_mut());
            } else {
                return Err(Error::InvalidInput(
                    "D4 source state requested before pair kernel construction".to_string(),
                ));
            }

            for iat in 0..nat {
                for iref in 0..mref {
                    two_body_energy += 0.5 * vvec[[iref, iat]] * gwvec[[iref, iat, 0]];
                    atom_potential[iat] += vvec[[iref, iat]] * dgwdq[[iref, iat, 0]];
                }
            }
        } else {
            let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "D4S-rev dense dispersion matrix cache not available after update".to_string(),
                )
            })?;
            let fallback_indices;
            let element_indices = if d4_cache.element_indices.len() == nat {
                d4_cache.element_indices.as_slice()
            } else {
                fallback_indices = model.element_indices(structure);
                fallback_indices.as_slice()
            };

            for iat in 0..nat {
                let izp = element_indices[iat];
                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    for iref in 0..model.get_ref_count(izp).min(mref) {
                        for jref in 0..model.get_ref_count(jzp).min(mref) {
                            let kernel = dispmat[[iref, iat, jref, jat]];
                            let left = gwvec[[iref, iat, jat]];
                            let right = gwvec[[jref, jat, iat]];
                            two_body_energy += 0.5 * kernel * left * right;
                            atom_potential[iat] += kernel * dgwdq[[iref, iat, jat]] * right;
                        }
                    }
                }
            }
        }

        let atm_atomwise_energy = self.compute_nonsc_energies(structure, d4_cache)?;
        let atm_energy = atm_atomwise_energy.sum();
        let total_energy = two_body_energy + atm_energy;

        Ok(D4SRevSourceState {
            q: q.clone(),
            coordination_numbers: Array1::from_vec(d4_cache.cn.clone()),
            gwvec,
            gwdcn,
            dgwdq,
            c6,
            dc6dcn,
            dc6dq,
            two_body_energy,
            atom_potential,
            atm_energy,
            atm_atomwise_energy,
            total_energy,
        })
    }

    /// Collapse the complete D4S-rev reference-pair contraction into an
    /// atom-pair matrix while retaining the exact per-cycle charge dependence.
    #[cfg(feature = "webgpu")]
    pub(crate) fn prepare_d4srev_resident_f32(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<GxtbD4SRevResidentF32> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        let model = match &self.model {
            D4DispersionModel::D4SRev(model) => model,
            _ => {
                return Err(Error::InvalidInput(
                    "resident g-xTB dispersion requires the D4S-rev model".to_string(),
                ));
            }
        };
        let nat = structure.natoms;
        if nat == 0 || nat > 256 || model.ncoup != nat {
            return Err(Error::InvalidInput(format!(
                "resident D4S-rev factorization requires 1..=256 coupled atoms, got nat={nat} ncoup={}",
                model.ncoup
            )));
        }
        let mref = model.get_max_ref();
        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident D4S-rev factorization requires the prepared dense reference-pair matrix"
                    .to_string(),
            )
        })?;
        if dispmat.dim() != (mref, nat, mref, nat) {
            return Err(Error::InvalidInput(format!(
                "resident D4S-rev reference-pair matrix has shape {:?}, expected ({mref}, {nat}, {mref}, {nat})",
                dispmat.dim()
            )));
        }

        let element_indices = model.element_indices(structure);
        let zero_charge = vec![0.0; nat];
        let mut zero_weights = Array3::zeros((mref, nat, nat));
        model.weight_references(
            structure,
            &d4_cache.cn,
            &zero_charge,
            &mut zero_weights,
            None,
            None,
        );

        let mut charge_parameters = Vec::with_capacity(nat);
        let mut zero_numerator = Vec::with_capacity(nat);
        for &species in &element_indices {
            let parameters = model.tanh_params[species];
            let numerator = parameters[0] + parameters[1] * parameters[3].tanh();
            if !numerator.is_finite() || numerator.abs() <= 64.0 * Real::EPSILON {
                return Err(Error::InvalidInput(format!(
                    "resident D4S-rev zero-charge numerator is singular for species index {species}"
                )));
            }
            let packed = parameters.map(|value| value as f32);
            if !packed.iter().all(|value| value.is_finite()) {
                return Err(Error::InvalidInput(
                    "resident D4S-rev charge parameters exceed finite f32 range".to_string(),
                ));
            }
            charge_parameters.push(packed);
            zero_numerator.push(numerator);
        }

        let mut kernel_matrix = vec![0.0_f32; nat * nat];
        for iat in 0..nat {
            let izp = element_indices[iat];
            let nref_i = model.get_ref_count(izp).min(mref);
            for jat in 0..nat {
                let jzp = element_indices[jat];
                let nref_j = model.get_ref_count(jzp).min(mref);
                let mut value = 0.0;
                let mut correction = 0.0;
                for iref in 0..nref_i {
                    let left = zero_weights[[iref, iat, jat]] / zero_numerator[iat];
                    for jref in 0..nref_j {
                        let right = zero_weights[[jref, jat, iat]] / zero_numerator[jat];
                        let term = dispmat[[iref, iat, jref, jat]] * left * right;
                        let adjusted = term - correction;
                        let updated = value + adjusted;
                        correction = (updated - value) - adjusted;
                        value = updated;
                    }
                }
                let packed = (value - correction) as f32;
                if !packed.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "resident D4S-rev atom-pair factor ({iat}, {jat}) exceeds finite f32 range"
                    )));
                }
                kernel_matrix[iat * nat + jat] = packed;
            }
        }

        Ok(GxtbD4SRevResidentF32 {
            kernel_matrix,
            charge_parameters,
        })
    }

    /// Return the released erf-count D4S-rev coordination numbers.
    pub fn d4srev_coordination_numbers(&self, structure: &Structure) -> Result<Array1<Real>> {
        let mut cache = ContainerCache::new();
        self.update_with_cache(structure, &mut cache)?;
        Ok(Array1::from_vec(self.require_cache(&mut cache)?.cn.clone()))
    }

    /// Evaluate only the D4S-rev two-body scalar for explicit charge and CN.
    ///
    /// Geometry controls the pair kernel; the caller-provided CN and charge
    /// control the reference weights. This makes the pair, CN, and accepted-
    /// charge chains independently central-differenceable.
    pub fn d4srev_two_body_energy_from_charge_and_coordination(
        &self,
        structure: &Structure,
        q: &Array1<Real>,
        coordination_numbers: &Array1<Real>,
    ) -> Result<Real> {
        let nat = structure.natoms;
        if q.len() != nat || coordination_numbers.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4S-rev explicit scalar needs nat={nat} charge/CN vectors, got q={} cn={}",
                q.len(),
                coordination_numbers.len()
            )));
        }
        let mut cache = ContainerCache::new();
        self.update_with_cache(structure, &mut cache)?;
        let d4_cache = self.require_cache(&mut cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let mut weights = Array3::zeros((mref, nat, ncoup));
        model.weight_references(
            structure,
            coordination_numbers.as_slice().unwrap_or(&[]),
            q.as_slice().unwrap_or(&[]),
            &mut weights,
            None,
            None,
        );

        if ncoup == 1 {
            let element_indices = model.element_indices(structure);
            let mut scratch = Array2::zeros((mref, nat));
            let mut potential = Array2::zeros((mref, nat));
            if let Some(kernel) = d4_cache.disp_kernel.as_ref() {
                apply_dispersion_kernel_factorized_into(
                    model,
                    &element_indices,
                    kernel,
                    weights.index_axis(Axis(2), 0),
                    1.0,
                    scratch.view_mut(),
                    potential.view_mut(),
                );
            } else if let Some(dispmat) = d4_cache.dispmat.as_ref() {
                apply_dispmat_fortran(
                    dispmat,
                    weights.index_axis(Axis(2), 0),
                    1.0,
                    potential.view_mut(),
                );
            } else {
                return Err(Error::InvalidInput(
                    "D4S-rev two-body scalar is missing its pair kernel".to_string(),
                ));
            }
            return Ok(0.5
                * potential
                    .iter()
                    .zip(weights.index_axis(Axis(2), 0).iter())
                    .map(|(potential, weight)| potential * weight)
                    .sum::<Real>());
        }

        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput("D4S-rev dense pair kernel is missing".to_string())
        })?;
        let element_indices = model.element_indices(structure);
        let mut energy = 0.0;
        for iat in 0..nat {
            let izp = element_indices[iat];
            for jat in 0..nat {
                let jzp = element_indices[jat];
                for iref in 0..model.get_ref_count(izp).min(mref) {
                    for jref in 0..model.get_ref_count(jzp).min(mref) {
                        energy += 0.5
                            * dispmat[[iref, iat, jref, jat]]
                            * weights[[iref, iat, jat]]
                            * weights[[jref, jat, iat]];
                    }
                }
            }
        }
        Ok(energy)
    }

    /// Evaluate the named analytic D4S-rev coordinate owners at fixed charge.
    pub fn d4srev_fixed_charge_derivative_components(
        &self,
        structure: &Structure,
        q: &Array1<Real>,
    ) -> Result<D4SRevFixedChargeDerivativeComponents> {
        let mut cache = ContainerCache::new();
        let source = self.d4srev_source_state_from_charge(structure, &mut cache, q)?;
        let debug = self.debug_state_from_charge(structure, &mut cache, q)?;
        let d4_cache = self.require_cache(&mut cache)?;
        let (_, _, atm_pair_gradient, atm_pair_sigma, atm_cn_gradient, atm_cn_sigma, atm_dedcn) =
            self.compute_nonsc_gradient_sigma_components(structure, d4_cache, false)?;
        let atm_gradient = &atm_pair_gradient + &atm_cn_gradient;
        let atm_sigma = &atm_pair_sigma + &atm_cn_sigma;
        Ok(D4SRevFixedChargeDerivativeComponents {
            two_body_pair_gradient: debug.pair_gradient,
            two_body_pair_sigma: debug.pair_sigma,
            two_body_cn_gradient: debug.chain_gradient,
            two_body_cn_sigma: debug.chain_sigma,
            two_body_charge_potential: source.atom_potential,
            atm_pair_gradient,
            atm_pair_sigma,
            atm_cn_gradient,
            atm_cn_sigma,
            atm_dedcn,
            coordination_numbers: Array1::from_vec(d4_cache.cn.clone()),
            coordination_cartesian_derivatives: d4_cache.dcndr.clone(),
            coordination_lattice_derivatives: d4_cache.dcnd_l.clone(),
            atm_gradient,
            atm_sigma,
            two_body_energy: source.two_body_energy,
            atm_energy: source.atm_energy,
        })
    }

    pub fn debug_state_from_charge(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        q: &Array1<Real>,
    ) -> Result<D4DebugState> {
        let nat = structure.natoms;
        if q.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 explicit charge vector has length {}, expected {}",
                q.len(),
                nat
            )));
        }
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();

        let mut gwvec3 = Array3::zeros((mref, nat, ncoup));
        let mut gwdcn3 = Array3::zeros((mref, nat, ncoup));
        let mut dgwdq3 = Array3::zeros((mref, nat, ncoup));
        model.weight_references(
            structure,
            &d4_cache.cn,
            q.as_slice().unwrap_or(&[]),
            &mut gwvec3,
            Some(&mut gwdcn3),
            Some(&mut dgwdq3),
        );

        let mut c6 = Array2::zeros((nat, nat));
        let mut dc6dcn = Array2::zeros((nat, nat));
        let mut dc6dq = Array2::zeros((nat, nat));
        model.get_atomic_c6(
            structure,
            &gwvec3,
            Some(&gwdcn3),
            Some(&dgwdq3),
            &mut c6,
            Some(&mut dc6dcn),
            Some(&mut dc6dq),
        );

        let mut vvec = Array2::zeros((mref, nat));
        if ncoup == 1 {
            let element_indices = model.element_indices(structure);
            let mut scratch = Array2::zeros((mref, nat));
            if let Some(ref kernel) = d4_cache.disp_kernel {
                apply_dispersion_kernel_factorized_into(
                    model,
                    &element_indices,
                    kernel,
                    gwvec3.index_axis(Axis(2), 0),
                    1.0,
                    scratch.view_mut(),
                    vvec.view_mut(),
                );
            } else if let Some(ref dispmat) = d4_cache.dispmat {
                apply_dispmat_fortran(dispmat, gwvec3.index_axis(Axis(2), 0), 1.0, vvec.view_mut());
            }
        }
        let gwvec = gwvec3.index_axis(Axis(2), 0).to_owned();
        let gwdcn = gwdcn3.index_axis(Axis(2), 0).to_owned();
        let dgwdq = dgwdq3.index_axis(Axis(2), 0).to_owned();
        let vvec_eff = &vvec * &dgwdq;
        let vat = vvec_eff.sum_axis(ndarray::Axis(0));

        let (pair_gradient, pair_sigma, dedcn) = self.get_dispersion2_derivs(
            structure,
            &c6,
            &dc6dcn,
            d4_cache.disp_lattice_points.as_ref(),
        )?;
        let mut chain_gradient = Array2::zeros((nat, 3));
        let mut chain_sigma = Array2::zeros((3, 3));
        for iat in 0..nat {
            for jat in 0..nat {
                for cart in 0..3 {
                    chain_gradient[[iat, cart]] += dedcn[jat] * d4_cache.dcndr[[cart, iat, jat]];
                }
            }
            for row in 0..3 {
                for col in 0..3 {
                    chain_sigma[[row, col]] += d4_cache.dcnd_l[[row, col, iat]] * dedcn[iat];
                }
            }
        }

        Ok(D4DebugState {
            q: q.clone(),
            gwvec,
            gwdcn,
            dgwdq,
            c6,
            dc6dcn,
            dc6dq,
            vvec,
            vvec_eff,
            vat,
            pair_gradient,
            pair_sigma,
            dedcn,
            chain_gradient,
            chain_sigma,
        })
    }

    /// Calculate pairwise D4 derivatives from the rational damping expression.
    ///
    /// Reference:
    /// - tblite/subprojects/dftd4/src/dftd4/damping/rational.f90::get_dispersion_derivs
    /// - tblite/src/tblite/disp/d4.f90::get_gradient
    fn get_dispersion2_derivs(
        &self,
        structure: &Structure,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        disp_lattice_points: Option<&Array2<Real>>,
    ) -> Result<(Array2<Real>, Array2<Real>, Array1<Real>)> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut dedcn = Array1::zeros(nat);
        self.get_dispersion2_derivs_into(
            structure,
            c6,
            dc6dcn,
            disp_lattice_points,
            &mut gradient,
            &mut sigma,
            &mut dedcn,
        )?;
        Ok((gradient, sigma, dedcn))
    }

    fn get_dispersion2_derivs_into(
        &self,
        structure: &Structure,
        c6: &Array2<Real>,
        dc6dcn: &Array2<Real>,
        disp_lattice_points: Option<&Array2<Real>>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        dedcn: &mut Array1<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;
        let debug_pair_split = d4_pair_split_debug_enabled();
        let mut self_sigma = if debug_pair_split {
            Some(Array2::zeros((3, 3)))
        } else {
            None
        };
        let mut cross_sigma = if debug_pair_split {
            Some(Array2::zeros((3, 3)))
        } else {
            None
        };
        let mut self_dedcn = if debug_pair_split {
            Some(Array1::zeros(nat))
        } else {
            None
        };
        let mut cross_dedcn = if debug_pair_split {
            Some(Array1::zeros(nat))
        } else {
            None
        };

        if nat < 2 {
            return Ok(());
        }

        // Get element indices
        let element_indices = self.model.as_model().element_indices(structure);
        let model = self.model.as_model();
        let nid = model.unique_vec().len();

        // Get lattice points
        let periodic = match structure.periodic {
            mctc::io::PeriodicBoundary::None => [false, false, false],
            mctc::io::PeriodicBoundary::Chain => [true, false, false],
            mctc::io::PeriodicBoundary::Slab => [true, true, false],
            mctc::io::PeriodicBoundary::Bulk => [true, true, true],
        };

        // Helper to convert Option<Lattice> to ndarray Array2
        let get_lat_arr = |lat_opt: &Option<mctc::io::Lattice>| -> ndarray::Array2<Real> {
            if let Some(lat) = lat_opt {
                let mut arr = ndarray::Array2::zeros((3, 3));
                for i in 0..3 {
                    for j in 0..3 {
                        arr[(i, j)] = lat.vectors[(i, j)];
                    }
                }
                arr
            } else {
                ndarray::Array2::eye(3)
            }
        };

        let lattr_storage;
        let lattr = if let Some(cached) = disp_lattice_points {
            cached
        } else {
            let lat_arr = get_lat_arr(&structure.lattice);
            lattr_storage = crate::cutoff::get_lattice_points_cutoff(
                &periodic,
                lat_arr.view(),
                self.cutoff.disp2,
            )?;
            &lattr_storage
        };

        let n_trans = lattr.shape()[1];
        let cutoff2 = self.cutoff.disp2 * self.cutoff.disp2;

        // Translate dftd4::rational::get_dispersion_derivs directly.
        for iat in 0..nat {
            let izp = element_indices[iat];
            if izp >= nid {
                continue;
            }

            for jat in 0..=iat {
                let jzp = element_indices[jat];
                if jzp >= nid {
                    continue;
                }

                let rrij = 3.0 * model.r4r2()[izp] * model.r4r2()[jzp];
                let reference_radius = rrij.sqrt();
                let r0ij = self.param.a1 * reference_radius + self.param.a2;
                let c6ij = c6[[jat, iat]];

                for jtr in 0..n_trans {
                    let pos_i = structure.positions[iat];
                    let pos_j = structure.positions[jat];
                    let vec_x = pos_i.x - (pos_j.x + lattr[[0, jtr]]);
                    let vec_y = pos_i.y - (pos_j.y + lattr[[1, jtr]]);
                    let vec_z = pos_i.z - (pos_j.z + lattr[[2, jtr]]);

                    let r2 = vec_x * vec_x + vec_y * vec_y + vec_z * vec_z;
                    if r2 > cutoff2 || r2 < f64::EPSILON {
                        continue;
                    }

                    let (edisp, gdisp) = if let Some(screened) = self.screened_pair.as_ref() {
                        // The released D4S-rev pair energy is evaluated at the
                        // erf-screened distance
                        //
                        //   R = r + (a1 * r_ref + a2) * screen(r).
                        //
                        // `gdisp` is twice d(edisp)/d(r^2), matching the
                        // historical rational-gradient accumulation below.
                        let distance = r2.sqrt();
                        let argument = -screened.beta * (distance - screened.rs * reference_radius);
                        let screen = 0.5 * (1.0 + libm::erf(argument));
                        let screen_derivative = -screened.beta * (-argument * argument).exp()
                            / std::f64::consts::PI.sqrt();
                        let shifted_radius = screened.a1 * reference_radius + screened.a2;
                        let screened_distance = distance + shifted_radius * screen;
                        let screened_distance_derivative = 1.0 + shifted_radius * screen_derivative;
                        let inverse = 1.0 / screened_distance;
                        let inverse2 = inverse * inverse;
                        let inverse6 = inverse2 * inverse2 * inverse2;
                        let inverse8 = inverse6 * inverse2;
                        let value = screened.s6 * inverse6 + screened.s8 * rrij * inverse8;
                        let radial_derivative = screened_distance_derivative
                            * (-6.0 * screened.s6 * inverse6 * inverse
                                - 8.0 * screened.s8 * rrij * inverse8 * inverse);
                        (value, radial_derivative / distance)
                    } else {
                        let t6 = 1.0 / (r2.powi(3) + r0ij.powi(6));
                        let t8 = 1.0 / (r2.powi(4) + r0ij.powi(8));
                        let d6 = -6.0 * r2.powi(2) * t6 * t6;
                        let d8 = -8.0 * r2.powi(3) * t8 * t8;
                        (
                            self.param.s6 * t6 + self.param.s8 * rrij * t8,
                            self.param.s6 * d6 + self.param.s8 * rrij * d8,
                        )
                    };

                    let d_g = [
                        -c6ij * gdisp * vec_x,
                        -c6ij * gdisp * vec_y,
                        -c6ij * gdisp * vec_z,
                    ];

                    let mut d_s = [[0.0; 3]; 3];
                    for row in 0..3 {
                        d_s[row][0] = 0.5 * d_g[row] * vec_x;
                        d_s[row][1] = 0.5 * d_g[row] * vec_y;
                        d_s[row][2] = 0.5 * d_g[row] * vec_z;
                    }

                    dedcn[iat] -= dc6dcn[[iat, jat]] * edisp;
                    if let Some(ref mut values) = self_dedcn {
                        if iat == jat {
                            values[iat] -= dc6dcn[[iat, jat]] * edisp;
                        } else {
                            cross_dedcn.as_mut().unwrap()[iat] -= dc6dcn[[iat, jat]] * edisp;
                        }
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            sigma[[row, col]] += d_s[row][col];
                            if let Some(ref mut values) = self_sigma {
                                if iat == jat {
                                    values[[row, col]] += d_s[row][col];
                                } else {
                                    cross_sigma.as_mut().unwrap()[[row, col]] += d_s[row][col];
                                }
                            }
                        }
                    }

                    if iat != jat {
                        dedcn[jat] -= dc6dcn[[jat, iat]] * edisp;
                        if let Some(ref mut values) = cross_dedcn {
                            values[jat] -= dc6dcn[[jat, iat]] * edisp;
                        }
                        gradient[[iat, 0]] += d_g[0];
                        gradient[[iat, 1]] += d_g[1];
                        gradient[[iat, 2]] += d_g[2];
                        gradient[[jat, 0]] -= d_g[0];
                        gradient[[jat, 1]] -= d_g[1];
                        gradient[[jat, 2]] -= d_g[2];
                        for row in 0..3 {
                            for col in 0..3 {
                                sigma[[row, col]] += d_s[row][col];
                                if let Some(ref mut values) = cross_sigma {
                                    values[[row, col]] += d_s[row][col];
                                }
                            }
                        }
                    }
                }
            }
        }

        if debug_pair_split {
            debug_print_d4_gradient_if_requested(
                "pair_self",
                &Array2::zeros((nat, 3)),
                self_sigma.as_ref().unwrap(),
                self_dedcn.as_ref(),
            );
            debug_print_d4_gradient_if_requested(
                "pair_cross",
                gradient,
                cross_sigma.as_ref().unwrap(),
                cross_dedcn.as_ref(),
            );
        }

        Ok(())
    }
}

//============================================================================
// Standalone Functions (Direct Fortran Translation)
//============================================================================

/// Fortran triple energy scaling used in ATM loops.
///
/// Reference: dftd4/damping/atm.f90::triple_scale
#[inline]
fn triple_scale(ii: usize, jj: usize, kk: usize) -> Real {
    if ii == jj {
        if ii == kk {
            1.0 / 6.0
        } else {
            0.5
        }
    } else if ii != kk && jj != kk {
        1.0
    } else {
        0.5
    }
}

#[inline]
fn dot3(a: [Real; 3], b: [Real; 3]) -> Real {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn apply_dispmat_fortran(
    dispmat: &Array4<Real>,
    gwvec: ArrayView2<'_, Real>,
    alpha: Real,
    mut vvec: ArrayViewMut2<'_, Real>,
) {
    let mref = dispmat.shape()[0];
    let nat = dispmat.shape()[1];
    vvec.fill(0.0);

    // Match Fortran wrap_dgemv422 logical column order:
    // J = jref + mref * jat, so jref varies fastest within each atom block.
    for jat in 0..nat {
        for jref in 0..mref {
            let x = gwvec[[jref, jat]];
            for iat in 0..nat {
                for iref in 0..mref {
                    vvec[[iref, iat]] += alpha * dispmat[[iref, iat, jref, jat]] * x;
                }
            }
        }
    }
}

fn species_atoms_for_indices(element_indices: &[usize], nspecies: usize) -> Vec<Vec<usize>> {
    let mut species_atoms = vec![Vec::new(); nspecies];
    for (iat, &zp) in element_indices.iter().enumerate() {
        if let Some(atoms) = species_atoms.get_mut(zp) {
            atoms.push(iat);
        }
    }
    species_atoms
}

/// Apply the standard-D4 factored dispersion operator without materializing
/// the dense [mref, nat, mref, nat] tensor.
///
/// The dense tensor constructed by `get_dispersion_matrix` has the form
///
/// `D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b]`.
///
/// We first contract the small reference block for each possible target
/// species, then apply the scalar pair kernel.  This is mathematically the
/// same operation as `apply_dispmat_fortran`, but it stores only K and changes
/// the work from O(N^2 m^2) to O(U N m^2 + N^2 m), where U is the number of
/// unique species in the D4 model.
fn apply_dispersion_kernel_factorized_into(
    disp: &dyn DispersionModel,
    element_indices: &[usize],
    kernel: &Array2<Real>,
    gwvec: ArrayView2<'_, Real>,
    alpha: Real,
    scratch: ArrayViewMut2<'_, Real>,
    vvec: ArrayViewMut2<'_, Real>,
) {
    let species_atoms = species_atoms_for_indices(element_indices, disp.unique_vec().len());
    apply_dispersion_kernel_factorized_with_species_into(
        disp,
        element_indices,
        &species_atoms,
        kernel,
        gwvec,
        alpha,
        scratch,
        vvec,
    );
}

fn apply_dispersion_kernel_factorized_with_species_into(
    disp: &dyn DispersionModel,
    element_indices: &[usize],
    species_atoms: &[Vec<usize>],
    kernel: &Array2<Real>,
    gwvec: ArrayView2<'_, Real>,
    alpha: Real,
    mut scratch: ArrayViewMut2<'_, Real>,
    mut vvec: ArrayViewMut2<'_, Real>,
) {
    let nat = element_indices.len();
    let mref = gwvec.shape()[0];

    debug_assert_eq!(kernel.shape(), &[nat, nat]);
    debug_assert_eq!(gwvec.shape(), &[mref, nat]);
    debug_assert_eq!(scratch.shape(), &[mref, nat]);
    debug_assert_eq!(vvec.shape(), &[mref, nat]);
    debug_assert_eq!(species_atoms.len(), disp.unique_vec().len());

    if let (Some(kernel_slice), Some(gw_slice), Some(scratch_slice), Some(vvec_slice)) = (
        kernel.as_slice_memory_order(),
        gwvec.as_slice_memory_order(),
        scratch.as_slice_memory_order_mut(),
        vvec.as_slice_memory_order_mut(),
    ) {
        apply_dispersion_kernel_factorized_slices(
            disp,
            element_indices,
            species_atoms,
            kernel_slice,
            gw_slice,
            alpha,
            scratch_slice,
            vvec_slice,
            nat,
            mref,
        );
        return;
    }

    vvec.fill(0.0);

    if nat == 0 || mref == 0 {
        return;
    }

    for (target_zp, target_atoms) in species_atoms.iter().enumerate() {
        if target_atoms.is_empty() {
            continue;
        }

        let nref_target = disp.get_ref_count(target_zp).min(mref);
        for jat in 0..nat {
            let source_zp = element_indices[jat];
            let nref_source = disp.get_ref_count(source_zp).min(mref);
            for iref in 0..nref_target {
                let mut acc = 0.0;
                for jref in 0..nref_source {
                    acc += disp.get_c6_ref(target_zp, source_zp, iref, jref) * gwvec[[jref, jat]];
                }
                scratch[[iref, jat]] = acc;
            }
        }

        for &iat in target_atoms {
            for iref in 0..nref_target {
                let mut acc = 0.0;
                for jat in 0..nat {
                    acc += kernel[[iat, jat]] * scratch[[iref, jat]];
                }
                vvec[[iref, iat]] = alpha * acc;
            }
        }
    }
}

#[inline(always)]
fn apply_dispersion_kernel_factorized_slices(
    disp: &dyn DispersionModel,
    element_indices: &[usize],
    species_atoms: &[Vec<usize>],
    kernel: &[Real],
    gwvec: &[Real],
    alpha: Real,
    scratch: &mut [Real],
    vvec: &mut [Real],
    nat: usize,
    mref: usize,
) {
    debug_assert_eq!(kernel.len(), nat * nat);
    debug_assert_eq!(gwvec.len(), mref * nat);
    debug_assert_eq!(scratch.len(), mref * nat);
    debug_assert_eq!(vvec.len(), mref * nat);

    vvec.fill(0.0);

    if nat == 0 || mref == 0 {
        return;
    }

    for (target_zp, target_atoms) in species_atoms.iter().enumerate() {
        if target_atoms.is_empty() {
            continue;
        }

        let nref_target = disp.get_ref_count(target_zp).min(mref);
        for jat in 0..nat {
            let source_zp = element_indices[jat];
            let nref_source = disp.get_ref_count(source_zp).min(mref);
            for iref in 0..nref_target {
                let mut acc = 0.0;
                for jref in 0..nref_source {
                    acc += disp.get_c6_ref(target_zp, source_zp, iref, jref)
                        * gwvec[row_major(jref, jat, nat)];
                }
                scratch[row_major(iref, jat, nat)] = acc;
            }
        }

        for &iat in target_atoms {
            let kernel_row = &kernel[row_major(iat, 0, nat)..row_major(iat + 1, 0, nat)];
            for iref in 0..nref_target {
                let scratch_row = &scratch[row_major(iref, 0, nat)..row_major(iref + 1, 0, nat)];
                let mut acc = 0.0;
                for jat in 0..nat {
                    acc += kernel_row[jat] * scratch_row[jat];
                }
                vvec[row_major(iref, iat, nat)] = alpha * acc;
            }
        }
    }
}

fn apply_standard_d4_cached_kernel_into(
    model: &dyn DispersionModel,
    structure: &Structure,
    cache: &mut DispersionCache,
) -> Result<()> {
    cache.ensure_standard_vvec_allocated(model.get_max_ref(), structure.natoms);
    if cache.element_indices.len() != structure.natoms
        || cache.species_atoms.len() != model.unique_vec().len()
    {
        cache.element_indices = model.element_indices(structure);
        cache.species_atoms =
            species_atoms_for_indices(&cache.element_indices, model.unique_vec().len());
    }

    let DispersionCache {
        disp_kernel,
        disp_contract,
        vvec,
        gwvec,
        element_indices,
        species_atoms,
        ..
    } = cache;

    let gwvec = gwvec
        .as_ref()
        .expect("D4 cache allocation must provide gwvec")
        .index_axis(Axis(2), 0);
    let scratch = disp_contract
        .as_mut()
        .expect("D4 cache allocation must provide disp_contract");
    let vvec = vvec
        .as_mut()
        .expect("D4 cache allocation must provide vvec");

    if let Some(kernel) = disp_kernel.as_ref() {
        apply_dispersion_kernel_factorized_with_species_into(
            model,
            element_indices,
            species_atoms,
            kernel,
            gwvec,
            1.0,
            scratch.view_mut(),
            vvec.index_axis_mut(Axis(2), 0),
        );
        return Ok(());
    }

    Err(Error::InvalidInput(
        "D4 dispersion kernel cache not available after update".to_string(),
    ))
}

/// Calculate the scalar pair dispersion kernel K_ij for standard D4.
///
/// This is the geometry/damping part of `get_dispersion_matrix`.  The dense
/// reference block is not stored because standard D4 has exactly
/// `D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b]`.
#[inline(always)]
pub fn get_dispersion_kernel_entry(
    mol: &Structure,
    disp: &dyn DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    element_indices: &[usize],
    iat: usize,
    jat: usize,
) -> Real {
    let cutoff2 = cutoff * cutoff;
    let izp = element_indices[iat];
    let jzp = element_indices[jat];
    let rrij = 3.0 * disp.r4r2()[izp] * disp.r4r2()[jzp];
    let r0ij = param.a1 * rrij.sqrt() + param.a2;
    let r0ij6 = r0ij.powi(6);
    let r0ij8 = r0ij.powi(8);
    let pos_i = mol.positions[iat];
    let pos_j = mol.positions[jat];
    let n_trans = trans.shape()[1];
    let mut d_e = 0.0;

    for jtr in 0..n_trans {
        let vec_x = pos_i.x - (pos_j.x + trans[[0, jtr]]);
        let vec_y = pos_i.y - (pos_j.y + trans[[1, jtr]]);
        let vec_z = pos_i.z - (pos_j.z + trans[[2, jtr]]);
        let r2 = vec_x * vec_x + vec_y * vec_y + vec_z * vec_z;

        if r2 > cutoff2 || r2 < f64::EPSILON {
            continue;
        }

        let t6 = 1.0 / (r2.powi(3) + r0ij6);
        let t8 = 1.0 / (r2.powi(4) + r0ij8);
        d_e -= param.s6 * t6 + param.s8 * rrij * t8;
    }

    d_e
}

/// Calculate the scalar pair dispersion kernel K_ij for standard D4.
///
/// This is the geometry/damping part of `get_dispersion_matrix`.  The dense
/// reference block is not stored because standard D4 has exactly
/// `D[a,i,b,j] = K[i,j] * C6ref[Z_i,Z_j,a,b]`.
pub fn get_dispersion_kernel(
    mol: &Structure,
    disp: &dyn DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    kernel: &mut ndarray::Array2<Real>,
) {
    let element_indices = disp.element_indices(mol);
    get_dispersion_kernel_with_indices(mol, disp, param, trans, cutoff, &element_indices, kernel);
}

pub fn get_dispersion_kernel_with_indices(
    mol: &Structure,
    disp: &dyn DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    element_indices: &[usize],
    kernel: &mut ndarray::Array2<Real>,
) {
    let nat = mol.natoms;
    debug_assert_eq!(element_indices.len(), nat);
    kernel.fill(0.0);

    for iat in 0..nat {
        for jat in 0..=iat {
            let d_e = get_dispersion_kernel_entry(
                mol,
                disp,
                param,
                trans,
                cutoff,
                element_indices,
                iat,
                jat,
            );
            kernel[[iat, jat]] = d_e;
            kernel[[jat, iat]] = d_e;
        }
    }
}

/// Calculate the dispersion matrix
///
/// Reference: tblite/disp/d4.f90::get_dispersion_matrix
///
/// # Arguments
/// * `mol` - Molecular structure
/// * `disp` - D4 dispersion model
/// * `param` - Damping parameters
/// * `trans` - Lattice points [3, n_trans]
/// * `cutoff` - Real space cutoff
/// * `dispmat` - Output dispersion matrix [mref, nat, mref, nat]
pub fn get_dispersion_matrix(
    mol: &Structure,
    disp: &dyn DispersionModel,
    param: &RationalDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    dispmat: &mut ndarray::Array4<Real>,
) {
    let nat = mol.natoms;
    let cutoff2 = cutoff * cutoff;

    dispmat.fill(0.0);

    // Follow the D4Model internal element ordering to keep reference indices
    // consistent with c6/ref/r4r2 tables.
    let element_indices = disp.element_indices(mol);

    // Fortran: do iat = 1, mol%nat
    for iat in 0..nat {
        let izp = element_indices[iat];

        // Fortran: do jat = 1, iat
        for jat in 0..=iat {
            let jzp = element_indices[jat];

            // Fortran: rrij = 3*r4r2(izp)*r4r2(jzp)
            let rrij = 3.0 * disp.r4r2()[izp] * disp.r4r2()[jzp];

            // Fortran: r0ij = param%a1 * sqrt(rrij) + param%a2
            let r0ij = param.a1 * rrij.sqrt() + param.a2;

            let mut d_e = 0.0;

            // Fortran: do jtr = 1, size(trans, 2)
            let n_trans = trans.shape()[1];
            for jtr in 0..n_trans {
                // Fortran: vec(:) = mol%xyz(:, iat) - (mol%xyz(:, jat) + trans(:, jtr))
                let pos_i = mol.positions[iat];
                let pos_j = mol.positions[jat];
                let vec_x = pos_i.x - (pos_j.x + trans[[0, jtr]]);
                let vec_y = pos_i.y - (pos_j.y + trans[[1, jtr]]);
                let vec_z = pos_i.z - (pos_j.z + trans[[2, jtr]]);

                // Fortran: r2 = vec(1)*vec(1) + vec(2)*vec(2) + vec(3)*vec(3)
                let r2 = vec_x * vec_x + vec_y * vec_y + vec_z * vec_z;

                // Fortran: if (r2 > cutoff2 .or. r2 < epsilon(1.0_wp)) cycle
                if r2 > cutoff2 || r2 < f64::EPSILON {
                    continue;
                }

                // Fortran: t6 = 1.0_wp/(r2**3 + r0ij**6)
                let t6 = 1.0 / (r2.powi(3) + r0ij.powi(6));

                // Fortran: t8 = 1.0_wp/(r2**4 + r0ij**8)
                let t8 = 1.0 / (r2.powi(4) + r0ij.powi(8));

                // Fortran: edisp = param%s6*t6 + param%s8*rrij*t8
                let edisp = param.s6 * t6 + param.s8 * rrij * t8;

                // Fortran: dE = dE - edisp
                d_e -= edisp;
            }

            // Fortran: do iref = 1, disp%ref(izp)
            let nref_i = disp.get_ref_count(izp);
            let nref_j = disp.get_ref_count(jzp);
            let mref = dispmat.shape()[0];

            for iref in 0..nref_i.min(mref) {
                for jref in 0..nref_j.min(mref) {
                    // Fortran: dispmat(iref, iat, jref, jat) = dE * disp%c6(iref, jref, izp, jzp)
                    let c6_ref = disp.get_c6_ref(izp, jzp, iref, jref);
                    dispmat[[iref, iat, jref, jat]] = d_e * c6_ref;

                    // Fortran: dispmat(jref, jat, iref, iat) = dE * disp%c6(jref, iref, jzp, izp)
                    let c6_ref_sym = disp.get_c6_ref(jzp, izp, jref, iref);
                    dispmat[[jref, jat, iref, iat]] = d_e * c6_ref_sym;
                }
            }
        }
    }
}

/// Construct the dense D4S-rev pair matrix with the released screened kernel.
fn get_screened_dispersion_matrix(
    mol: &Structure,
    disp: &dyn DispersionModel,
    param: &ScreenedDampingParameters,
    trans: &ndarray::Array2<Real>,
    cutoff: Real,
    dispmat: &mut ndarray::Array4<Real>,
) {
    let nat = mol.natoms;
    let cutoff2 = cutoff * cutoff;
    dispmat.fill(0.0);

    let element_indices = disp.element_indices(mol);
    let mref = dispmat.shape()[0];

    for iat in 0..nat {
        let izp = element_indices[iat];
        for jat in 0..=iat {
            let jzp = element_indices[jat];
            let rrij = 3.0 * disp.r4r2()[izp] * disp.r4r2()[jzp];
            let reference_radius = rrij.sqrt();
            let shifted_radius = param.a1 * reference_radius + param.a2;
            let mut pair_kernel = 0.0;

            for jtr in 0..trans.shape()[1] {
                let pos_i = mol.positions[iat];
                let pos_j = mol.positions[jat];
                let dx = pos_i.x - (pos_j.x + trans[[0, jtr]]);
                let dy = pos_i.y - (pos_j.y + trans[[1, jtr]]);
                let dz = pos_i.z - (pos_j.z + trans[[2, jtr]]);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < f64::EPSILON {
                    continue;
                }

                let distance = r2.sqrt();
                let screen =
                    0.5 * (1.0 + libm::erf(-param.beta * (distance - param.rs * reference_radius)));
                let screened_distance = distance + shifted_radius * screen;
                let inverse2 = 1.0 / (screened_distance * screened_distance);
                let inverse6 = inverse2 * inverse2 * inverse2;
                let inverse8 = inverse6 * inverse2;
                pair_kernel -= param.s6 * inverse6 + param.s8 * rrij * inverse8;
            }

            let nref_i = disp.get_ref_count(izp).min(mref);
            let nref_j = disp.get_ref_count(jzp).min(mref);
            for iref in 0..nref_i {
                for jref in 0..nref_j {
                    dispmat[[iref, iat, jref, jat]] =
                        pair_kernel * disp.get_c6_ref(izp, jzp, iref, jref);
                    dispmat[[jref, jat, iref, iat]] =
                        pair_kernel * disp.get_c6_ref(jzp, izp, jref, iref);
                }
            }
        }
    }
}

fn slice_norm(values: &[Real]) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn array2_norm(values: &Array2<Real>) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn array4_norm(values: &Array4<Real>) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn slice_value(values: &[Real], idx: usize) -> Real {
    values.get(idx).copied().unwrap_or(0.0)
}

fn array2_value(values: &Array2<Real>, row: usize, col: usize) -> Real {
    values.get((row, col)).copied().unwrap_or(0.0)
}

fn array4_value(values: &Array4<Real>, i: usize, j: usize, k: usize, l: usize) -> Real {
    values.get((i, j, k, l)).copied().unwrap_or(0.0)
}

fn debug_print_d4_cache_if_requested(cache: &DispersionCache) {
    if diagnostic_env_var_os!("TB_DEBUG_D4_CACHE").is_none() {
        return;
    }
    if let Some(dispmat) = cache.dispmat.as_ref() {
        eprintln!(
            "DBG_D4_CACHE iter=0 storage=dense cn_norm={:.12e} cn1={:.12e} cn2={:.12e} dm_norm={:.12e} dm1111={:.12e} dm1112={:.12e} dm1121={:.12e} dm2222={:.12e}",
            slice_norm(&cache.cn),
            slice_value(&cache.cn, 0),
            slice_value(&cache.cn, 1),
            array4_norm(dispmat),
            array4_value(dispmat, 0, 0, 0, 0),
            array4_value(dispmat, 0, 0, 0, 1),
            array4_value(dispmat, 0, 0, 1, 0),
            array4_value(dispmat, 1, 1, 1, 1),
        );
        return;
    }
    if let Some(kernel) = cache.disp_kernel.as_ref() {
        eprintln!(
            "DBG_D4_CACHE iter=0 storage=kernel cn_norm={:.12e} cn1={:.12e} cn2={:.12e} k_norm={:.12e} k11={:.12e} k12={:.12e} k21={:.12e} k22={:.12e}",
            slice_norm(&cache.cn),
            slice_value(&cache.cn, 0),
            slice_value(&cache.cn, 1),
            array2_norm(kernel),
            array2_value(kernel, 0, 0),
            array2_value(kernel, 0, 1),
            array2_value(kernel, 1, 0),
            array2_value(kernel, 1, 1),
        );
    }
}

fn debug_print_d4_potential_if_requested(
    iter: usize,
    q: &[Real],
    gwvec: &Array2<Real>,
    dgwdq: &Array2<Real>,
    vvec: &Array2<Real>,
    potential: &Array1<Real>,
) {
    if diagnostic_env_var_os!("TB_DEBUG_D4_POT").is_none() {
        return;
    }
    eprintln!(
        "DBG_D4_POT iter={} q_norm={:.12e} q1={:.12e} q2={:.12e} gw_norm={:.12e} gw11={:.12e} gw21={:.12e} dq_norm={:.12e} dq11={:.12e} dq21={:.12e} vv_norm={:.12e} vv11={:.12e} vv21={:.12e} vat_norm={:.12e} vat1={:.12e} vat2={:.12e}",
        iter,
        slice_norm(q),
        slice_value(q, 0),
        slice_value(q, 1),
        array2_norm(gwvec),
        array2_value(gwvec, 0, 0),
        array2_value(gwvec, 1, 0),
        array2_norm(dgwdq),
        array2_value(dgwdq, 0, 0),
        array2_value(dgwdq, 1, 0),
        array2_norm(vvec),
        array2_value(vvec, 0, 0),
        array2_value(vvec, 1, 0),
        slice_norm(potential.as_slice().unwrap_or(&[])),
        potential.get(0).copied().unwrap_or(0.0),
        potential.get(1).copied().unwrap_or(0.0),
    );
}

fn debug_print_d4_deriv_if_requested(
    q: &Array1<Real>,
    gwdcn: &Array2<Real>,
    dc6dcn: &Array2<Real>,
    dc6dq: &Array2<Real>,
    dedcn: &Array1<Real>,
    pair_sigma: &Array2<Real>,
    chain_sigma: &Array2<Real>,
) {
    if diagnostic_env_var_os!("TB_DEBUG_D4_DERIV").is_none() {
        return;
    }
    eprintln!(
        "DBG_D4_DERIV q_norm={:.12e} q1={:.12e} q2={:.12e} gcn_norm={:.12e} gcn11={:.12e} gcn21={:.12e} dc6cn_norm={:.12e} dc611={:.12e} dc612={:.12e} dc621={:.12e} dc6q_norm={:.12e} dc6q11={:.12e} dedcn_norm={:.12e} dedcn1={:.12e} dedcn2={:.12e} pair_sigma_norm={:.12e} pair_s11={:.12e} chain_sigma_norm={:.12e} chain_s11={:.12e}",
        slice_norm(q.as_slice().unwrap_or(&[])),
        q.get(0).copied().unwrap_or(0.0),
        q.get(1).copied().unwrap_or(0.0),
        array2_norm(gwdcn),
        array2_value(gwdcn, 0, 0),
        array2_value(gwdcn, 1, 0),
        array2_norm(dc6dcn),
        array2_value(dc6dcn, 0, 0),
        array2_value(dc6dcn, 0, 1),
        array2_value(dc6dcn, 1, 0),
        array2_norm(dc6dq),
        array2_value(dc6dq, 0, 0),
        slice_norm(dedcn.as_slice().unwrap_or(&[])),
        dedcn.get(0).copied().unwrap_or(0.0),
        dedcn.get(1).copied().unwrap_or(0.0),
        array2_norm(pair_sigma),
        array2_value(pair_sigma, 0, 0),
        array2_norm(chain_sigma),
        array2_value(chain_sigma, 0, 0),
    );
}

fn debug_print_d4_gradient_if_requested(
    stage: &str,
    gradient: &Array2<Real>,
    sigma: &Array2<Real>,
    dedcn: Option<&Array1<Real>>,
) {
    if diagnostic_env_var_os!("TB_DEBUG_D4_GRAD").is_none() {
        return;
    }

    let dedcn_slice;
    let dedcn_values = if let Some(values) = dedcn {
        values.as_slice().unwrap_or(&[])
    } else {
        dedcn_slice = [];
        &dedcn_slice
    };

    eprintln!(
        "DBG_D4_GRAD stage={} grad_norm={:.12e} g11={:.12e} sigma_norm={:.12e} s11={:.12e} dedcn_norm={:.12e} dedcn1={:.12e} dedcn2={:.12e}",
        stage,
        array2_norm(gradient),
        array2_value(gradient, 0, 0),
        array2_norm(sigma),
        array2_value(sigma, 0, 0),
        slice_norm(dedcn_values),
        slice_value(dedcn_values, 0),
        slice_value(dedcn_values, 1),
    );
}

fn d4_pair_split_debug_enabled() -> bool {
    diagnostic_env_var_os!("TB_DEBUG_D4_PAIR_SPLIT").is_some()
}

fn d4_gradient_debug_enabled() -> bool {
    diagnostic_env_var_os!("TB_DEBUG_D4_GRAD").is_some()
}

fn d4_deriv_debug_enabled() -> bool {
    diagnostic_env_var_os!("TB_DEBUG_D4_DERIV").is_some()
}

fn wavefunction_charge_slice<'a>(wavefunction: &'a Wavefunction, nat: usize) -> Cow<'a, [Real]> {
    let Some(qat) = wavefunction.qat.first() else {
        return Cow::Owned(vec![0.0; nat]);
    };
    if qat.len() != nat {
        return Cow::Owned(vec![0.0; nat]);
    }
    if let Some(slice) = qat.as_slice_memory_order() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(qat.iter().copied().collect())
    }
}

fn d2zeta_dq2(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
    if qmod < 0.0 || qmod.abs() <= Real::EPSILON {
        return 0.0;
    }

    let exp_term = (c * (1.0 - qref / qmod)).exp();
    let prefactor = a * c * qref * exp_term;
    let inv_q = 1.0 / qmod;
    let first_log_derivative = prefactor * inv_q * inv_q;
    let second_log_term = prefactor * (2.0 * inv_q.powi(3) - c * qref * inv_q.powi(4));
    zeta(a, c, qref, qmod) * (first_log_derivative * first_log_derivative + second_log_term)
}

fn accumulate_d4_cn_chain_rule(
    d4_cache: &DispersionCache,
    dedcn: &Array1<Real>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    let nat = dedcn.len();
    for iat in 0..nat {
        for jat in 0..nat {
            for cart in 0..3 {
                gradient[[iat, cart]] += dedcn[jat] * d4_cache.dcndr[[cart, iat, jat]];
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += d4_cache.dcnd_l[[row, col, iat]] * dedcn[iat];
            }
        }
    }
}

//============================================================================
// DispersionType Trait Implementation
//============================================================================

impl DispersionType for D4Dispersion {
    fn rebuilt_for_geometry(&self, structure: &Structure) -> Result<Box<dyn DispersionType>> {
        if !matches!(self.model, D4DispersionModel::D4SRev(_)) {
            return Err(Error::InvalidInput(
                "only the g-xTB D4S-rev model can be rebuilt for a g-xTB geometry".to_string(),
            ));
        }
        let mut rebuilt = Self::from_gxtb(structure);
        rebuilt.params = self.params.clone();
        rebuilt.param = self.param;
        rebuilt.screened_pair = self.screened_pair;
        rebuilt.atm_gradient_multiplicity = self.atm_gradient_multiplicity;
        rebuilt.cutoff = self.cutoff;
        Ok(Box::new(rebuilt))
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    fn update(&self, structure: &Structure, cache: &mut ContainerCache) -> Result<()> {
        self.update_with_cache(structure, cache)
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Real> {
        // Ensure the D4 cache is initialized for subsequent SCF calls.
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        self.compute_nonsc_energy(structure, d4_cache)
    }

    fn get_engrad_nonsc_energies(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Array1<Real>> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        self.compute_nonsc_energies(structure, d4_cache)
    }

    fn get_engrad_nonsc_atomwise(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>)> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        let energies = self.compute_nonsc_energies(structure, d4_cache)?;
        Ok((energies.sum(), energies))
    }

    fn get_engrad_nonsc_sigma(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        let (_energy, gradient, sigma) = self.compute_nonsc_gradient_sigma(structure, d4_cache)?;
        Ok((gradient, sigma))
    }

    fn get_engrad_nonsc_full(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        self.compute_nonsc_gradient_sigma(structure, d4_cache)
    }

    fn get_engrad_nonsc_full_atomwise(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        self.update_with_cache(structure, cache)?;
        let d4_cache = self.require_cache(cache)?;
        self.compute_nonsc_gradient_sigma_atomwise(structure, d4_cache)
    }

    /// Evaluate selfconsistent energy of the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_energy
    fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Real> {
        let mut energy = 0.0;
        self.get_energy_into(ctx, structure, cache, wavefunction, &mut energy)?;
        Ok(energy)
    }

    fn get_energy_into(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        energy: &mut Real,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(());
        }

        let d4_cache = self.require_cache(cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let q = wavefunction_charge_slice(wavefunction, nat);
        // SCF asks for the accepted-density energy before it asks for that
        // density's next potential. Build charge derivatives here so both
        // scalars can share one D4 tensor traversal.
        d4_cache.ensure_weight_state(model, structure, q.as_ref(), true);
        if let Some(cached_energy) = d4_cache.cached_scf_energy {
            *energy += cached_energy;
            return Ok(());
        }

        if ncoup == 1 {
            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }

            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let dgwdq = d4_cache
                .dgwdq
                .as_ref()
                .expect("D4 cache allocation must provide dgwdq");
            let mut computed_energy = 0.0;
            let mut computed_potential = Array1::<Real>::zeros(nat);
            for iat in 0..nat {
                for iref in 0..mref {
                    computed_energy += 0.5 * vvec[[iref, iat, 0]] * gwvec[[iref, iat, 0]];
                    computed_potential[iat] += vvec[[iref, iat, 0]] * dgwdq[[iref, iat, 0]];
                }
            }
            d4_cache.cached_scf_energy = Some(computed_energy);
            d4_cache.cached_scf_potential = Some(computed_potential);
            *energy += computed_energy;
            return Ok(());
        }

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput("D4 dispersion matrix cache not available after update".to_string())
        })?;
        let dgwdq = d4_cache
            .dgwdq
            .as_ref()
            .expect("D4 cache allocation must provide dgwdq");
        let fallback_indices;
        let element_indices = if d4_cache.element_indices.len() == nat {
            d4_cache.element_indices.as_slice()
        } else {
            fallback_indices = model.element_indices(structure);
            fallback_indices.as_slice()
        };
        if d4_cache.active_dispersion_partners.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
                d4_cache.active_dispersion_partners.len()
            )));
        }
        let mut computed_energy = 0.0;
        let mut computed_potential = Array1::<Real>::zeros(nat);
        for iat in 0..nat {
            let izp = element_indices[iat];
            for &jat in &d4_cache.active_dispersion_partners[iat] {
                let jzp = element_indices[jat];
                for iref in 0..model.get_ref_count(izp).min(mref) {
                    for jref in 0..model.get_ref_count(jzp).min(mref) {
                        let dispersion_element = dispmat[[iref, iat, jref, jat]];
                        let partner_weight = gwvec[[jref, jat, iat]];
                        computed_energy +=
                            0.5 * dispersion_element * gwvec[[iref, iat, jat]] * partner_weight;
                        computed_potential[iat] +=
                            dispersion_element * dgwdq[[iref, iat, jat]] * partner_weight;
                    }
                }
            }
        }
        d4_cache.cached_scf_energy = Some(computed_energy);
        d4_cache.cached_scf_potential = Some(computed_potential);
        *energy += computed_energy;
        Ok(())
    }

    fn get_energy_energies(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(Array1::zeros(nat));
        }
        let d4_cache = self.require_cache(cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let q = wavefunction_charge_slice(wavefunction, nat);
        d4_cache.ensure_weight_state(model, structure, q.as_ref(), false);

        let mut energies = Array1::zeros(nat);

        if ncoup == 1 {
            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }

            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            for iat in 0..nat {
                for iref in 0..mref {
                    energies[iat] += 0.5 * vvec[[iref, iat, 0]] * gwvec[[iref, iat, 0]];
                }
            }
            return Ok(energies);
        }

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
            Error::InvalidInput("D4 dispersion matrix cache not available after update".to_string())
        })?;
        let fallback_indices;
        let element_indices = if d4_cache.element_indices.len() == nat {
            d4_cache.element_indices.as_slice()
        } else {
            fallback_indices = model.element_indices(structure);
            fallback_indices.as_slice()
        };
        if d4_cache.active_dispersion_partners.len() != nat {
            return Err(Error::InvalidInput(format!(
                "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
                d4_cache.active_dispersion_partners.len()
            )));
        }
        for iat in 0..nat {
            let izp = element_indices[iat];
            for &jat in &d4_cache.active_dispersion_partners[iat] {
                let jzp = element_indices[jat];
                for iref in 0..model.get_ref_count(izp).min(mref) {
                    for jref in 0..model.get_ref_count(jzp).min(mref) {
                        energies[iat] += 0.5
                            * dispmat[[iref, iat, jref, jat]]
                            * gwvec[[iref, iat, jat]]
                            * gwvec[[jref, jat, iat]];
                    }
                }
            }
        }
        Ok(energies)
    }

    /// Evaluate gradient contributions from the selfconsistent dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_gradient
    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<Real>> {
        Ok(self
            .get_gradient_sigma(ctx, structure, cache, wavefunction)?
            .0)
    }

    fn get_gradient_sigma_into(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(());
        }

        let d4_cache = self.require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, nat);
        let model = self.model.as_model();
        d4_cache.ensure_q_state(model, structure, q.as_ref());
        let (c6, dc6dcn, dc6dq) = d4_cache.get_cached_state();
        let gradient_debug = d4_gradient_debug_enabled();
        let deriv_debug = d4_deriv_debug_enabled();
        let pair_debug = gradient_debug || deriv_debug;

        let mut dedcn = Array1::zeros(nat);
        if pair_debug {
            let mut pair_gradient = Array2::zeros((nat, 3));
            let mut pair_sigma = Array2::zeros((3, 3));
            self.get_dispersion2_derivs_into(
                structure,
                c6,
                dc6dcn,
                d4_cache.disp_lattice_points.as_ref(),
                &mut pair_gradient,
                &mut pair_sigma,
                &mut dedcn,
            )?;
            debug_print_d4_gradient_if_requested("pair", &pair_gradient, &pair_sigma, Some(&dedcn));
            *gradient += &pair_gradient;
            *sigma += &pair_sigma;

            let mut chain_gradient = Array2::zeros((nat, 3));
            let mut chain_sigma = Array2::zeros((3, 3));
            accumulate_d4_cn_chain_rule(d4_cache, &dedcn, &mut chain_gradient, &mut chain_sigma);
            *gradient += &chain_gradient;
            *sigma += &chain_sigma;

            let gwdcn = d4_cache
                .cached_gwdcn
                .as_ref()
                .expect("cached_gwdcn must be allocated");
            let gwdcn0 = gwdcn.index_axis(Axis(2), 0).to_owned();
            debug_print_d4_gradient_if_requested(
                "chain",
                &chain_gradient,
                &chain_sigma,
                Some(&dedcn),
            );
            debug_print_d4_gradient_if_requested("total", gradient, sigma, Some(&dedcn));
            if deriv_debug {
                let q_owned = Array1::from_vec(q.into_owned());
                debug_print_d4_deriv_if_requested(
                    &q_owned,
                    &gwdcn0,
                    dc6dcn,
                    dc6dq,
                    &dedcn,
                    &pair_sigma,
                    &chain_sigma,
                );
            }
        } else {
            self.get_dispersion2_derivs_into(
                structure,
                c6,
                dc6dcn,
                d4_cache.disp_lattice_points.as_ref(),
                gradient,
                sigma,
                &mut dedcn,
            )?;
            accumulate_d4_cn_chain_rule(d4_cache, &dedcn, gradient, sigma);
        }

        Ok(())
    }

    fn get_gradient_sigma(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        self.get_gradient_sigma_into(
            ctx,
            structure,
            cache,
            wavefunction,
            &mut gradient,
            &mut sigma,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate charge dependent potential shift from the dispersion correction
    ///
    /// Reference: tblite/disp/d4.f90::get_potential
    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>> {
        let nat = structure.natoms;
        let mut potential = Array1::zeros(nat);
        self.accumulate_potential_into(structure, cache, wavefunction, &mut potential)?;
        Ok(potential)
    }

    fn get_potential_into(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        self.accumulate_potential_into(structure, cache, wavefunction, potential)
    }

    fn get_potential_response_into(
        &self,
        _ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        base_wavefunction: &Wavefunction,
        response_wavefunction: &Wavefunction,
        potential: &mut Array1<Real>,
    ) -> Result<bool> {
        self.accumulate_potential_response_into(
            structure,
            cache,
            base_wavefunction,
            response_wavefunction,
            potential,
        )
    }
}

impl D4Dispersion {
    fn accumulate_potential_response_into(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        base_wavefunction: &Wavefunction,
        response_wavefunction: &Wavefunction,
        potential: &mut Array1<Real>,
    ) -> Result<bool> {
        let nat = structure.natoms;
        let active_nat = nat.min(potential.len());
        if active_nat < 2 {
            return Ok(true);
        }

        let Some(model) = self.model.as_d4() else {
            return Ok(false);
        };
        if model.ncoup != 1 {
            return Ok(false);
        }

        let d4_cache = self.require_cache(cache)?;
        if d4_cache.disp_kernel.is_none() {
            return Err(Error::InvalidInput(
                "D4 dispersion kernel cache not available after update".to_string(),
            ));
        }

        let q = wavefunction_charge_slice(base_wavefunction, nat);
        let dq = wavefunction_charge_slice(response_wavefunction, nat);
        let q = q.as_ref();
        let dq = dq.as_ref();
        d4_cache.ensure_weight_state(model, structure, q, true);
        if !d4_cache.cached_full_vvec_valid {
            apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
            d4_cache.cached_full_vvec_valid = true;
        }

        let mref = model.get_max_ref();
        let fallback_indices;
        let element_indices = if d4_cache.element_indices.len() == nat {
            d4_cache.element_indices.as_slice()
        } else {
            fallback_indices = model.element_indices(structure);
            fallback_indices.as_slice()
        };
        let fallback_species_atoms;
        let species_atoms = if d4_cache.species_atoms.len() == model.unique_vec.len() {
            d4_cache.species_atoms.as_slice()
        } else {
            fallback_species_atoms =
                species_atoms_for_indices(element_indices, model.unique_vec.len());
            fallback_species_atoms.as_slice()
        };

        let gwvec = d4_cache
            .gwvec
            .as_ref()
            .expect("D4 cache allocation must provide gwvec");
        let dgwdq = d4_cache
            .dgwdq
            .as_ref()
            .expect("D4 cache allocation must provide dgwdq");
        let vvec = d4_cache
            .vvec
            .as_ref()
            .expect("D4 cache allocation must provide vvec");
        let kernel = d4_cache
            .disp_kernel
            .as_ref()
            .expect("standard D4 response requires scalar kernel cache");

        let mut dgwvec = Array2::<Real>::zeros((mref, nat));
        let mut d2gwdq = Array2::<Real>::zeros((mref, nat));
        for iat in 0..nat {
            let izp = element_indices[iat];
            let zi = model.zeff[izp];
            let gi = model.eta[izp] * model.gc;
            let qmod = q[iat] + zi;
            let qstep = dq[iat];
            for iref in 0..model.get_ref_count(izp).min(mref) {
                dgwvec[[iref, iat]] = dgwdq[[iref, iat, 0]] * qstep;
                let qref = model.q[iref][izp] + zi;
                let zeta_value = zeta(model.ga, gi, qref, qmod);
                let gwk = if zeta_value.abs() > Real::EPSILON {
                    gwvec[[iref, iat, 0]] / zeta_value
                } else {
                    0.0
                };
                d2gwdq[[iref, iat]] = gwk * d2zeta_dq2(model.ga, gi, qref, qmod) * qstep;
            }
        }

        let mut dvvec = Array2::<Real>::zeros((mref, nat));
        let mut scratch = Array2::<Real>::zeros((mref, nat));
        apply_dispersion_kernel_factorized_with_species_into(
            model,
            element_indices,
            species_atoms,
            kernel,
            dgwvec.view(),
            1.0,
            scratch.view_mut(),
            dvvec.view_mut(),
        );

        for iat in 0..active_nat {
            let izp = element_indices[iat];
            for iref in 0..model.get_ref_count(izp).min(mref) {
                potential[iat] += dvvec[[iref, iat]] * dgwdq[[iref, iat, 0]]
                    + vvec[[iref, iat, 0]] * d2gwdq[[iref, iat]];
            }
        }

        Ok(true)
    }

    fn accumulate_potential_into(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        let nat = structure.natoms.min(potential.len());
        if nat < 2 {
            return Ok(());
        }

        let d4_cache = self.require_cache(cache)?;
        let model = self.model.as_model();
        let mref = model.get_max_ref();
        let ncoup = model.ncoup();
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);

        // First check that the geometry-side dispersion storage exists and
        // compute weight references if needed.
        let storage_exists = if ncoup == 1 {
            d4_cache.disp_kernel.is_some()
        } else {
            d4_cache.dispmat.is_some()
        };

        if !storage_exists {
            return Err(Error::InvalidInput(
                "D4 dispersion cache not available after update".to_string(),
            ));
        }

        d4_cache.debug_potential_calls += 1;
        let debug_iter = d4_cache.debug_potential_calls;

        d4_cache.ensure_weight_state(model, structure, q.as_ref(), true);
        if let Some(cached_potential) = d4_cache.cached_scf_potential.as_ref() {
            if cached_potential.len() >= nat {
                for iat in 0..nat {
                    potential[iat] += cached_potential[iat];
                }
                return Ok(());
            }
        }
        // Now cache is guaranteed to have valid gwvec, gwdcn, dgwdq.
        if ncoup > 1 {
            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");
            let dgwdq = d4_cache
                .dgwdq
                .as_ref()
                .expect("D4 cache allocation must provide dgwdq");
            let dispmat = d4_cache.dispmat.as_ref().expect("dispmat must exist");
            let fallback_indices;
            let element_indices = if d4_cache.element_indices.len() == structure.natoms {
                d4_cache.element_indices.as_slice()
            } else {
                fallback_indices = model.element_indices(structure);
                fallback_indices.as_slice()
            };
            if d4_cache.active_dispersion_partners.len() != structure.natoms {
                return Err(Error::InvalidInput(format!(
                    "D4 multi-coupling active-pair cache has {} rows, expected {}",
                    d4_cache.active_dispersion_partners.len(),
                    structure.natoms
                )));
            }
            let mut computed_energy = 0.0;
            let mut computed_potential = Array1::<Real>::zeros(nat);
            for iat in 0..nat {
                let izp = element_indices[iat];
                for &jat in &d4_cache.active_dispersion_partners[iat] {
                    let jzp = element_indices[jat];
                    for iref in 0..model.get_ref_count(izp).min(mref) {
                        for jref in 0..model.get_ref_count(jzp).min(mref) {
                            let dispersion_element = dispmat[[iref, iat, jref, jat]];
                            let partner_weight = gwvec[[jref, jat, iat]];
                            let potential_value =
                                dispersion_element * dgwdq[[iref, iat, jat]] * partner_weight;
                            potential[iat] += potential_value;
                            computed_potential[iat] += potential_value;
                            computed_energy +=
                                0.5 * dispersion_element * gwvec[[iref, iat, jat]] * partner_weight;
                        }
                    }
                }
            }
            if nat == structure.natoms {
                d4_cache.cached_scf_energy = Some(computed_energy);
                d4_cache.cached_scf_potential = Some(computed_potential);
            }
        } else {
            if !d4_cache.cached_full_vvec_valid {
                apply_standard_d4_cached_kernel_into(model, structure, d4_cache)?;
                d4_cache.cached_full_vvec_valid = true;
            }
            let dgwdq = d4_cache
                .dgwdq
                .as_ref()
                .expect("D4 cache allocation must provide dgwdq");
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");
            let mut computed_energy = 0.0;
            let mut computed_potential = Array1::<Real>::zeros(nat);
            for iat in 0..nat {
                for iref in 0..mref {
                    let potential_value = vvec[[iref, iat, 0]] * dgwdq[[iref, iat, 0]];
                    potential[iat] += potential_value;
                    computed_potential[iat] += potential_value;
                    computed_energy += 0.5 * vvec[[iref, iat, 0]] * gwvec[[iref, iat, 0]];
                }
            }
            if nat == structure.natoms {
                d4_cache.cached_scf_energy = Some(computed_energy);
                d4_cache.cached_scf_potential = Some(computed_potential);
            }
        }

        if ncoup == 1 && diagnostic_env_var_os!("TB_DEBUG_D4_POT").is_some() {
            let gwvec = d4_cache
                .gwvec
                .as_ref()
                .expect("D4 cache allocation must provide gwvec");
            let dgwdq = d4_cache
                .dgwdq
                .as_ref()
                .expect("D4 cache allocation must provide dgwdq");
            let vvec = d4_cache
                .vvec
                .as_ref()
                .expect("D4 cache allocation must provide vvec");
            let vvec0 = vvec.index_axis(Axis(2), 0);
            let dgwdq0 = dgwdq.index_axis(Axis(2), 0);
            let gwvec0 = gwvec.index_axis(Axis(2), 0);
            let vvec_eff = (&vvec0 * &dgwdq0).to_owned();
            debug_print_d4_potential_if_requested(
                debug_iter,
                q.as_ref(),
                &gwvec0.to_owned(),
                &dgwdq0.to_owned(),
                &vvec_eff,
                potential,
            );
        }

        Ok(())
    }
}

//============================================================================
// Tests
//============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_d4_new() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::default(&structure);

        assert!((d4.param.s6 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_d4_gfn2_params() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);

        assert!((d4.param.s6 - 1.0).abs() < 1e-10);
        assert!((d4.param.s8 - 2.7).abs() < 1e-10);
        assert!((d4.param.s9 - 5.0).abs() < 1e-10);
        assert!((d4.param.a1 - 0.52).abs() < 1e-10);
        assert!((d4.param.a2 - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_d4_cache_creation() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");

        assert_eq!(d4_cache.cn.len(), 2);
        assert_eq!(d4_cache.dcndr.shape(), &[3, 2, 2]);
        assert_eq!(d4_cache.dcnd_l.shape(), &[3, 3, 2]);
    }

    #[test]
    fn test_get_engrad_nonsc_full_matches_split_calls() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut split_cache = ContainerCache::new();
        let energy = d4
            .get_engrad_nonsc(&ctx, &structure, &mut split_cache)
            .unwrap();
        let (gradient, sigma) = d4
            .get_engrad_nonsc_sigma(&ctx, &structure, &mut split_cache)
            .unwrap();

        let mut combined_cache = ContainerCache::new();
        let (combined_energy, combined_gradient, combined_sigma) = d4
            .get_engrad_nonsc_full(&ctx, &structure, &mut combined_cache)
            .unwrap();

        assert!((combined_energy - energy).abs() < 1.0e-12);
        assert_eq!(combined_gradient, gradient);
        assert_eq!(combined_sigma, sigma);
    }

    #[test]
    fn test_get_engrad_nonsc_atomwise_uses_one_d4_traversal() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut split_cache = ContainerCache::new();
        let split_energy = d4
            .get_engrad_nonsc(&ctx, &structure, &mut split_cache)
            .unwrap();
        let split_energies = d4
            .get_engrad_nonsc_energies(&ctx, &structure, &mut split_cache)
            .unwrap();

        reset_d4_nonsc_call_counts_for_tests();
        let mut combined_cache = ContainerCache::new();
        let (energy, energies) = d4
            .get_engrad_nonsc_atomwise(&ctx, &structure, &mut combined_cache)
            .unwrap();

        assert_eq!(
            d4_nonsc_atomwise_energy_call_count_for_tests(),
            1,
            "combined D4 scalar and atomwise energy must traverse the ATM graph once"
        );
        assert!((energy - split_energy).abs() < 1.0e-12);
        assert_eq!(energies, split_energies);
        assert!((energy - energies.sum()).abs() < 1.0e-14);
    }

    #[test]
    fn test_get_engrad_nonsc_full_atomwise_uses_single_d4_traversal() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut split_cache = ContainerCache::new();
        let split_energies = d4
            .get_engrad_nonsc_energies(&ctx, &structure, &mut split_cache)
            .unwrap();
        let (split_energy, split_gradient, split_sigma) = d4
            .get_engrad_nonsc_full(&ctx, &structure, &mut split_cache)
            .unwrap();

        reset_d4_nonsc_call_counts_for_tests();
        let mut combined_cache = ContainerCache::new();
        let (energy, energies, gradient, sigma) = d4
            .get_engrad_nonsc_full_atomwise(&ctx, &structure, &mut combined_cache)
            .unwrap();

        assert_eq!(d4_nonsc_derivative_call_count_for_tests(), 1);
        assert_eq!(
            d4_nonsc_atomwise_energy_call_count_for_tests(),
            0,
            "D4 full atomwise path should not rerun the atomwise energy traversal"
        );
        assert!((energy - split_energy).abs() < 1.0e-12);
        assert_eq!(gradient, split_gradient);
        assert_eq!(sigma, split_sigma);
        assert_eq!(energies.len(), split_energies.len());
        for iat in 0..energies.len() {
            assert!((energies[iat] - split_energies[iat]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_d4_gradient_sigma_into_matches_wrapper() {
        use crate::wavefunction::Wavefunction;

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();
        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let (expected_gradient, expected_sigma) = d4
            .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
            .unwrap();

        let mut actual_gradient = Array2::zeros((structure.natoms, 3));
        let mut actual_sigma = Array2::zeros((3, 3));
        d4.get_gradient_sigma_into(
            &ctx,
            &structure,
            &mut cache,
            &wf,
            &mut actual_gradient,
            &mut actual_sigma,
        )
        .unwrap();

        assert_eq!(actual_gradient, expected_gradient);
        assert_eq!(actual_sigma, expected_sigma);
    }

    #[test]
    fn test_get_max_ref() {
        let elements = vec![Element::Hydrogen, Element::Carbon];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);

        let mref = d4.get_max_ref();
        assert!(mref >= 2, "mref should be at least 2, got {}", mref);
    }

    #[test]
    fn test_apply_dispmat_fortran_matches_flattened_fortran_gemv() {
        let mut dispmat = Array4::zeros((2, 2, 2, 2));
        let mut next = 1.0;
        for jat in 0..2 {
            for jref in 0..2 {
                for iat in 0..2 {
                    for iref in 0..2 {
                        dispmat[[iref, iat, jref, jat]] = next;
                        next += 1.0;
                    }
                }
            }
        }
        let gwvec = Array2::from_shape_vec((2, 2), vec![0.25, -0.5, 1.5, 2.0]).unwrap();
        let mut vvec = Array2::zeros((2, 2));
        apply_dispmat_fortran(&dispmat, gwvec.view(), 0.5, vvec.view_mut());

        let mut expected: Array2<Real> = Array2::zeros((2, 2));
        for jat in 0..2 {
            for jref in 0..2 {
                let x = gwvec[[jref, jat]];
                for iat in 0..2 {
                    for iref in 0..2 {
                        expected[[iref, iat]] += 0.5 * dispmat[[iref, iat, jref, jat]] * x;
                    }
                }
            }
        }

        assert_eq!(vvec, expected);
    }

    #[test]
    fn test_d4_standard_update_uses_kernel_not_dense_dispmat() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");

        assert!(
            d4_cache.disp_kernel.is_some(),
            "standard ncoup=1 D4 should store the scalar pair kernel"
        );
        assert!(
            d4_cache.dispmat.is_none(),
            "standard ncoup=1 D4 should not materialize the 4-D dispmat"
        );
        assert!(
            d4_cache.disp_contract.is_some(),
            "standard ncoup=1 D4 should keep reusable species-contraction scratch"
        );
    }

    #[test]
    fn test_d4_kernel_factorized_matvec_matches_dense_dispmat() {
        let elements = vec![
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.000, 0.000, 0.000),
            Point3::new(1.350, 0.100, 0.000),
            Point3::new(2.100, 1.100, 0.100),
            Point3::new(-0.500, 0.900, 0.200),
            Point3::new(-0.400, -0.900, -0.100),
            Point3::new(1.600, -0.800, 0.300),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");
        let model = d4.model.as_model();
        let mref = model.get_max_ref();
        let nat = structure.natoms;
        let q = vec![-0.2, 0.1, -0.15, 0.08, 0.12, 0.05];
        let mut gwvec3 = Array3::zeros((mref, nat, model.ncoup()));
        model.weight_references(&structure, &d4_cache.cn, &q, &mut gwvec3, None, None);
        let gwvec = gwvec3.index_axis(Axis(2), 0);

        let trans = Array2::zeros((3, 1));
        let mut dense = Array4::zeros((mref, nat, mref, nat));
        let mut kernel = Array2::zeros((nat, nat));
        get_dispersion_matrix(
            &structure,
            model,
            &d4.param,
            &trans,
            d4.cutoff.disp2,
            &mut dense,
        );
        get_dispersion_kernel(
            &structure,
            model,
            &d4.param,
            &trans,
            d4.cutoff.disp2,
            &mut kernel,
        );

        let mut dense_v = Array2::zeros((mref, nat));
        let mut kernel_v = Array2::zeros((mref, nat));
        let mut scratch = Array2::zeros((mref, nat));
        let element_indices = model.element_indices(&structure);
        apply_dispmat_fortran(&dense, gwvec, 1.0, dense_v.view_mut());
        apply_dispersion_kernel_factorized_into(
            model,
            &element_indices,
            &kernel,
            gwvec,
            1.0,
            scratch.view_mut(),
            kernel_v.view_mut(),
        );

        let max_diff = dense_v
            .iter()
            .zip(kernel_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = dense_v
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        assert!(
            max_diff <= 1.0e-12 * scale,
            "factorized D4 matvec differs from dense dispmat: max_diff={max_diff:e}, scale={scale:e}"
        );
    }

    #[test]
    fn test_d4_kernel_storage_has_expected_asymptotic_size() {
        let nat = 1000usize;
        let mref = 7usize;
        let dense_entries = mref * nat * mref * nat;
        let kernel_entries = nat * nat;
        assert_eq!(dense_entries / kernel_entries, 49);
        assert_eq!(dense_entries * std::mem::size_of::<Real>(), 392_000_000);
        assert_eq!(kernel_entries * std::mem::size_of::<Real>(), 8_000_000);
    }

    #[test]
    fn test_debug_state_from_charge_accepts_explicit_q() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let mut cache = ContainerCache::new();
        let q = Array1::from_vec(vec![0.1, -0.1]);
        let state = d4
            .debug_state_from_charge(&structure, &mut cache, &q)
            .unwrap();

        assert_eq!(state.q, q);
        assert_eq!(state.gwvec.shape(), &[d4.get_max_ref(), 2]);
        assert_eq!(state.dc6dcn.shape(), &[2, 2]);
        assert_eq!(state.vat.len(), 2);
        assert_eq!(state.dedcn.len(), 2);
    }

    /// Test that D4 charge-keyed caching works correctly.
    /// When get_energy, get_potential, and get_gradient are called
    /// with the same charge vector, weight_references and get_atomic_c6
    /// should only be called once.
    #[test]
    fn test_d4_cache_avoids_recomputation() {
        use crate::wavefunction::Wavefunction;

        // Create H2O structure
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        // Create wavefunction with test charges
        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();

        // Get the D4 cache and check initial state
        {
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            assert!(
                d4_cache.cached_q.is_none(),
                "Cache should be empty initially"
            );
        }

        // Call get_energy - this should populate the cache
        let energy = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();

        // Check that cache is now populated
        {
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            assert!(
                d4_cache.cached_q.is_some(),
                "Cache should be populated after get_energy"
            );
            assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
            assert!(d4_cache.gwvec.is_some(), "gwvec should be populated");
        }

        // Call get_potential with same q - should use cache
        let _potential = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();

        // Check that cache still has the same q (not invalidated)
        {
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
            assert!(
                d4_cache.cached_gwdcn.is_some(),
                "gwdcn should be populated after get_potential"
            );
            assert!(
                d4_cache.dgwdq.is_some(),
                "dgwdq should be populated after get_potential"
            );
        }

        // Call get_gradient with same q - should use cache
        let (gradient, _sigma) = d4
            .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
            .unwrap();

        // Check that cache still has the same q (not invalidated)
        {
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.5, 0.25, 0.25]);
            assert!(
                d4_cache.cached_c6.is_some(),
                "c6 should be populated after get_gradient"
            );
            assert!(
                d4_cache.cached_dc6dcn.is_some(),
                "dc6dcn should be populated after get_gradient"
            );
            assert!(
                d4_cache.cached_dc6dq.is_some(),
                "dc6dq should be populated after get_gradient"
            );
        }

        // Verify results are computed (energy should be meaningful)
        assert!(energy.abs() > 0.0, "Energy should be non-zero");
        // Gradient may be very small for this test case, but it should be computed
        assert_eq!(
            gradient.shape(),
            &[3, 3],
            "Gradient should have correct shape"
        );

        // Now test with different q - cache should be invalidated
        wf.qat = vec![Array1::from_vec(vec![-0.4, 0.2, 0.2])];

        // Call get_energy with different q - should invalidate and recompute
        let energy2 = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();

        // Check that cache has the new q
        {
            let d4_cache = cache
                .raw
                .as_mut()
                .and_then(|raw| raw.downcast_mut::<DispersionCache>())
                .expect("typed D4 cache");
            assert_eq!(d4_cache.cached_q.as_ref().unwrap(), &vec![-0.4, 0.2, 0.2]);
        }

        // Energy should be different with different charges
        assert!(
            (energy - energy2).abs() > 1e-10,
            "Energy should change with different q"
        );
    }

    /// Test that cached and uncached versions produce identical results
    #[test]
    fn test_d4_cached_vs_uncached_produces_same_results() {
        use crate::wavefunction::Wavefunction;

        // Create H2O structure
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        // Create wavefunction with test charges
        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        // Use a single cache - results should be computed first time
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();

        let energy = d4.get_energy(&ctx, &structure, &mut cache, &wf).unwrap();
        let potential = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();
        let (gradient, sigma) = d4
            .get_gradient_sigma(&ctx, &structure, &mut cache, &wf)
            .unwrap();

        // Create fresh cache and compute again - results should be identical
        let mut fresh_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut fresh_cache).unwrap();

        let energy_fresh = d4
            .get_energy(&ctx, &structure, &mut fresh_cache, &wf)
            .unwrap();
        let potential_fresh = d4
            .get_potential(&ctx, &structure, &mut fresh_cache, &wf)
            .unwrap();
        let (gradient_fresh, sigma_fresh) = d4
            .get_gradient_sigma(&ctx, &structure, &mut fresh_cache, &wf)
            .unwrap();

        // Compare results with tight tolerance
        assert!(
            (energy - energy_fresh).abs() < 1e-14,
            "Cached and uncached energy should match: {} vs {}",
            energy,
            energy_fresh
        );
        assert!(
            potential
                .iter()
                .zip(potential_fresh.iter())
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "Cached and uncached potential should match"
        );
        assert!(
            gradient
                .iter()
                .zip(gradient_fresh.iter())
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "Cached and uncached gradient should match"
        );
        assert!(
            sigma
                .iter()
                .zip(sigma_fresh.iter())
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "Cached and uncached sigma should match"
        );
    }

    #[test]
    fn test_d4_gradient_after_energy_cache_hit_matches_fresh_cache() {
        use crate::wavefunction::Wavefunction;

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        let mut cache_after_energy = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache_after_energy)
            .unwrap();
        let _energy = d4
            .get_energy(&ctx, &structure, &mut cache_after_energy, &wf)
            .unwrap();
        let (gradient_after_energy, sigma_after_energy) = d4
            .get_gradient_sigma(&ctx, &structure, &mut cache_after_energy, &wf)
            .unwrap();

        let mut fresh_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut fresh_cache).unwrap();
        let (gradient_fresh, sigma_fresh) = d4
            .get_gradient_sigma(&ctx, &structure, &mut fresh_cache, &wf)
            .unwrap();

        assert!(
            gradient_after_energy
                .iter()
                .zip(gradient_fresh.iter())
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "Energy-cache-hit gradient should match fresh-cache gradient"
        );
        assert!(
            sigma_after_energy
                .iter()
                .zip(sigma_fresh.iter())
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "Energy-cache-hit sigma should match fresh-cache sigma"
        );
    }

    #[test]
    fn test_d4_get_potential_into_matches_wrapper() {
        use crate::wavefunction::Wavefunction;

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let expected = d4.get_potential(&ctx, &structure, &mut cache, &wf).unwrap();

        let mut cache_into = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache_into).unwrap();
        let mut actual = Array1::from_elem(structure.natoms, 1.5);
        let baseline = actual.clone();
        d4.get_potential_into(&ctx, &structure, &mut cache_into, &wf, &mut actual)
            .unwrap();

        for iat in 0..structure.natoms {
            assert!((actual[iat] - baseline[iat] - expected[iat]).abs() < 1.0e-14);
        }
    }

    fn assert_gfn2_d4_potential_response_matches_finite_difference(
        label: &str,
        structure: Structure,
        q: Array1<Real>,
        dq: Array1<Real>,
    ) {
        use crate::wavefunction::Wavefunction;

        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut base_wf = Wavefunction::default();
        base_wf.qat = vec![q.clone()];
        let mut response_wf = Wavefunction::default();
        response_wf.qat = vec![dq.clone()];

        let mut response_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut response_cache)
            .unwrap();
        let mut actual = Array1::from_elem(structure.natoms, 1.25);
        let baseline = actual.clone();
        let handled = d4
            .get_potential_response_into(
                &ctx,
                &structure,
                &mut response_cache,
                &base_wf,
                &response_wf,
                &mut actual,
            )
            .unwrap();
        assert!(
            handled,
            "{label} standard GFN2 D4 must provide an analytic potential response"
        );

        let eps = 1.0e-6;
        let mut plus_wf = Wavefunction::default();
        plus_wf.qat = vec![&q + &(dq.mapv(|value| eps * value))];
        let mut minus_wf = Wavefunction::default();
        minus_wf.qat = vec![&q - &(dq.mapv(|value| eps * value))];

        let mut plus_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut plus_cache).unwrap();
        let plus = d4
            .get_potential(&ctx, &structure, &mut plus_cache, &plus_wf)
            .unwrap();
        let mut minus_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut minus_cache).unwrap();
        let minus = d4
            .get_potential(&ctx, &structure, &mut minus_cache, &minus_wf)
            .unwrap();

        for iat in 0..structure.natoms {
            let expected: Real = (plus[iat] - minus[iat]) / (2.0 * eps);
            let got: Real = actual[iat] - baseline[iat];
            let scale = expected.abs().max(got.abs()).max(1.0);
            assert!(
                (got - expected).abs() <= 5.0e-8 * scale,
                "{label} D4 potential response mismatch at atom {iat}: got={got:.16e} expected={expected:.16e}"
            );
        }
    }

    #[test]
    fn test_gfn2_d4_potential_response_matches_finite_difference() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        assert_gfn2_d4_potential_response_matches_finite_difference(
            "molecular water",
            Structure::new(elements, positions).unwrap(),
            Array1::from_vec(vec![-0.48, 0.21, 0.27]),
            Array1::from_vec(vec![0.08, -0.05, -0.03]),
        );
    }

    #[test]
    fn test_gfn2_d4_pbc_potential_response_matches_finite_difference() {
        assert_gfn2_d4_potential_response_matches_finite_difference(
            "periodic Fe3O4",
            magnetite_fe3o4_d4_pbc_structure(),
            Array1::from_vec(vec![0.45, 0.35, 0.25, -0.22, -0.20, -0.32, -0.31]),
            Array1::from_vec(vec![0.05, -0.04, 0.03, -0.02, 0.01, -0.015, -0.015]),
        );
    }

    #[test]
    fn test_d4_update_caches_geometry_side_work_for_scf_and_gradient() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);

        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = cache
            .raw
            .as_mut()
            .and_then(|raw| raw.downcast_mut::<DispersionCache>())
            .expect("typed D4 cache");

        assert_eq!(d4_cache.element_indices.len(), structure.natoms);
        assert_eq!(
            d4_cache.species_atoms.iter().flatten().count(),
            structure.natoms
        );
        assert!(
            d4_cache.disp_lattice_points.is_some(),
            "dispersion lattice translations should be retained for gradient reuse"
        );
    }

    #[test]
    fn test_d4_get_energy_into_accumulates_without_replacing_existing_value() {
        use crate::wavefunction::Wavefunction;

        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();

        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];

        let mut expected_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut expected_cache)
            .unwrap();
        let expected = d4
            .get_energy(&ctx, &structure, &mut expected_cache, &wf)
            .unwrap();

        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let mut actual = 1.25;
        d4.get_energy_into(&ctx, &structure, &mut cache, &wf, &mut actual)
            .unwrap();

        assert!((actual - 1.25 - expected).abs() < 1.0e-14);
    }

    fn charged_oxide_fragment_structure() -> Structure {
        let elements = vec![
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.000, 0.000, 0.000),
            Point3::new(1.720, 0.000, 0.000),
            Point3::new(-1.420, 1.080, 0.120),
            Point3::new(2.210, 0.790, -0.100),
            Point3::new(-1.850, 1.810, 0.350),
        ];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn o11_4_d4srev_atm_matches_component_central_difference() {
        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let d4_cache = d4.require_cache(&mut cache).unwrap();
        let (_, analytic, _) = d4
            .compute_nonsc_gradient_sigma(&structure, d4_cache)
            .unwrap();
        let zero_charge = Array1::<Real>::zeros(structure.natoms);
        const STEP: Real = 1.0e-5;
        let mut worst_error = 0.0_f64;
        let mut worst_case = None;
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_energy = d4
                    .d4srev_source_state_from_charge(
                        &plus,
                        &mut ContainerCache::new(),
                        &zero_charge,
                    )
                    .unwrap()
                    .atm_energy;
                let minus_energy = d4
                    .d4srev_source_state_from_charge(
                        &minus,
                        &mut ContainerCache::new(),
                        &zero_charge,
                    )
                    .unwrap()
                    .atm_energy;
                let numerical = (plus_energy - minus_energy) / (2.0 * STEP);
                let error = (analytic[[atom, cart]] - numerical).abs();
                if error > worst_error {
                    worst_error = error;
                    worst_case = Some((atom, cart, analytic[[atom, cart]], numerical));
                }
            }
        }
        eprintln!(
            "O11.4 D4S-rev ATM screened-rdamp derivative: error={worst_error:.16e} case={worst_case:?}"
        );
        assert!(
            worst_error <= 2.0e-6,
            "D4S-rev ATM derivative mismatch {worst_error:.16e} {worst_case:?}"
        );
    }

    fn magnetite_fe3o4_d4_pbc_structure() -> Structure {
        use mctc::io::{Lattice, PeriodicBoundary};
        use nalgebra::Matrix3;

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

    #[test]
    fn test_gxtb_d4srev_source_reassembles_pair_potential_and_atm() {
        use crate::wavefunction::Wavefunction;

        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let q = Array1::from_vec(vec![0.72, -0.43, -0.36, 0.05, 0.02]);

        let mut source_cache = ContainerCache::new();
        let source = d4
            .d4srev_source_state_from_charge(&structure, &mut source_cache, &q)
            .unwrap();

        assert_eq!(
            source.gwvec.shape(),
            &[
                d4.get_max_ref(),
                structure.natoms,
                d4.model.as_model().ncoup()
            ]
        );
        assert_eq!(source.dgwdq.shape(), source.gwvec.shape());
        assert_eq!(source.c6.shape(), &[structure.natoms, structure.natoms]);
        assert!(source.two_body_energy.is_finite());
        assert!(source.atm_energy.is_finite());
        assert!(source
            .atom_potential
            .iter()
            .any(|value| value.abs() > 1.0e-14));
        assert!((source.total_energy - source.two_body_energy - source.atm_energy).abs() < 1.0e-14);

        let ctx = Context::default();
        let mut wf = Wavefunction::default();
        wf.qat = vec![q.clone()];

        let mut pair_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut pair_cache).unwrap();
        let pair_energy = d4
            .get_energy(&ctx, &structure, &mut pair_cache, &wf)
            .unwrap();
        assert!(
            (pair_energy - source.two_body_energy).abs() < 2.0e-12,
            "D4S-rev source two-body energy does not reassemble get_energy: source={:.16e} get_energy={:.16e}",
            source.two_body_energy,
            pair_energy
        );

        let mut pot_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut pot_cache).unwrap();
        let potential = d4
            .get_potential(&ctx, &structure, &mut pot_cache, &wf)
            .unwrap();
        for iat in 0..structure.natoms {
            assert!(
                (potential[iat] - source.atom_potential[iat]).abs() < 2.0e-12,
                "D4S-rev atom potential mismatch at atom {iat}: source={:.16e} trait={:.16e}",
                source.atom_potential[iat],
                potential[iat]
            );
        }

        let mut atm_cache = ContainerCache::new();
        let atm = d4
            .get_engrad_nonsc(&ctx, &structure, &mut atm_cache)
            .unwrap();
        assert!(
            (atm - source.atm_energy).abs() < 2.0e-12,
            "D4S-rev ATM source does not match nonsc energy: source={:.16e} nonsc={:.16e}",
            source.atm_energy,
            atm
        );
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn test_gxtb_d4srev_resident_factorization_matches_full_reference_contraction() {
        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let mut prepared_cache = ContainerCache::new();
        let resident = d4
            .prepare_d4srev_resident_f32(&structure, &mut prepared_cache)
            .expect("prepare resident D4S-rev factorization");
        let charge_states = [
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.72, -0.43, -0.36, 0.05, 0.02],
            vec![-0.35, 0.18, 0.11, 0.04, 0.02],
        ];
        for charges in charge_states {
            let q = Array1::from_vec(charges.clone());
            let source = d4
                .d4srev_source_state_from_charge(&structure, &mut ContainerCache::new(), &q)
                .expect("evaluate full D4S-rev source contraction");
            let scale = resident
                .charge_parameters
                .iter()
                .zip(&charges)
                .map(|(p, &charge)| {
                    f64::from(p[0])
                        + f64::from(p[1]) * (f64::from(p[2]) * charge + f64::from(p[3])).tanh()
                })
                .collect::<Vec<_>>();
            let derivative = resident
                .charge_parameters
                .iter()
                .zip(&charges)
                .map(|(p, &charge)| {
                    let tangent = (f64::from(p[2]) * charge + f64::from(p[3])).tanh();
                    f64::from(p[1]) * f64::from(p[2]) * (1.0 - tangent * tangent)
                })
                .collect::<Vec<_>>();
            let mut energy = 0.0;
            let mut potential = vec![0.0; structure.natoms];
            for iat in 0..structure.natoms {
                let mut matvec = 0.0;
                for jat in 0..structure.natoms {
                    matvec += f64::from(resident.kernel_matrix[iat * structure.natoms + jat])
                        * scale[jat];
                }
                energy += 0.5 * scale[iat] * matvec;
                potential[iat] = derivative[iat] * matvec;
            }
            let energy_tolerance = 5.0e-6_f64.max(2.0e-5 * source.two_body_energy.abs());
            assert!(
                (energy - source.two_body_energy).abs() <= energy_tolerance,
                "resident D4S-rev energy mismatch: resident={energy:.16e} source={:.16e}",
                source.two_body_energy
            );
            for iat in 0..structure.natoms {
                let tolerance = 5.0e-6_f64.max(3.0e-5 * source.atom_potential[iat].abs());
                assert!(
                    (potential[iat] - source.atom_potential[iat]).abs() <= tolerance,
                    "resident D4S-rev potential mismatch at atom {iat}: resident={:.16e} source={:.16e}",
                    potential[iat],
                    source.atom_potential[iat]
                );
            }
        }
    }

    #[test]
    fn test_gxtb_d4srev_potential_caches_same_charge_two_body_energy() {
        use crate::wavefunction::Wavefunction;

        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let ctx = Context::default();
        let mut wf = Wavefunction::default();
        wf.qat = vec![Array1::from_vec(vec![0.72, -0.43, -0.36, 0.05, 0.02])];

        let mut direct_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut direct_cache).unwrap();
        let direct = d4
            .get_energy(&ctx, &structure, &mut direct_cache, &wf)
            .unwrap();
        assert!(direct_cache
            .raw
            .as_ref()
            .and_then(|raw| raw.downcast_ref::<DispersionCache>())
            .and_then(|cache| cache.cached_scf_potential.as_ref())
            .is_some());
        let potential_after_energy = d4
            .get_potential(&ctx, &structure, &mut direct_cache, &wf)
            .unwrap();

        let mut fused_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut fused_cache).unwrap();
        let direct_potential = d4
            .get_potential(&ctx, &structure, &mut fused_cache, &wf)
            .unwrap();
        assert!(potential_after_energy
            .iter()
            .zip(direct_potential.iter())
            .all(|(cached, direct)| (cached - direct).abs() < 2.0e-12));
        let cached_before_energy = fused_cache
            .raw
            .as_ref()
            .and_then(|raw| raw.downcast_ref::<DispersionCache>())
            .and_then(|cache| cache.cached_scf_energy);
        assert!(cached_before_energy.is_some());
        let fused = d4
            .get_energy(&ctx, &structure, &mut fused_cache, &wf)
            .unwrap();
        assert!(
            (direct - fused).abs() < 2.0e-12,
            "potential-cached D4S-rev energy differs from direct evaluation: direct={direct:.16e} fused={fused:.16e}"
        );

        wf.qat[0][0] += 0.03125;
        let _ = d4
            .get_potential(&ctx, &structure, &mut fused_cache, &wf)
            .unwrap();
        let changed_fused = d4
            .get_energy(&ctx, &structure, &mut fused_cache, &wf)
            .unwrap();
        let mut changed_direct_cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut changed_direct_cache)
            .unwrap();
        let changed_direct = d4
            .get_energy(&ctx, &structure, &mut changed_direct_cache, &wf)
            .unwrap();
        assert!(
            (changed_direct - changed_fused).abs() < 2.0e-12,
            "charge update reused a stale D4S-rev energy: direct={changed_direct:.16e} fused={changed_fused:.16e}"
        );
    }

    #[test]
    fn test_gxtb_d4srev_potential_is_charge_derivative_of_two_body_energy() {
        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let q = Array1::from_vec(vec![0.62, -0.39, -0.32, 0.07, 0.02]);

        let mut cache = ContainerCache::new();
        let source = d4
            .d4srev_source_state_from_charge(&structure, &mut cache, &q)
            .unwrap();

        let eps = 1.0e-6;
        for iat in 0..structure.natoms {
            let mut qp = q.clone();
            qp[iat] += eps;
            let mut qm = q.clone();
            qm[iat] -= eps;

            let mut cache_p = ContainerCache::new();
            let eplus = d4
                .d4srev_source_state_from_charge(&structure, &mut cache_p, &qp)
                .unwrap()
                .two_body_energy;
            let mut cache_m = ContainerCache::new();
            let eminus = d4
                .d4srev_source_state_from_charge(&structure, &mut cache_m, &qm)
                .unwrap()
                .two_body_energy;

            let numerical = (eplus - eminus) / (2.0 * eps);
            assert!(
                (numerical - source.atom_potential[iat]).abs() < 2.0e-7,
                "D4S-rev potential is not the pair-energy charge derivative at atom {iat}: numerical={numerical:.16e} analytic={:.16e}",
                source.atom_potential[iat]
            );
        }
    }

    #[test]
    fn test_gxtb_d4srev_atm_is_charge_independent_but_pair_path_is_not() {
        let structure = charged_oxide_fragment_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let q1 = Array1::from_vec(vec![0.55, -0.31, -0.27, 0.02, 0.01]);
        let q2 = Array1::from_vec(vec![0.20, -0.08, -0.05, -0.02, -0.05]);

        let mut cache1 = ContainerCache::new();
        let state1 = d4
            .d4srev_source_state_from_charge(&structure, &mut cache1, &q1)
            .unwrap();
        let mut cache2 = ContainerCache::new();
        let state2 = d4
            .d4srev_source_state_from_charge(&structure, &mut cache2, &q2)
            .unwrap();

        assert!(
            (state1.atm_energy - state2.atm_energy).abs() < 1.0e-14,
            "D4S-rev ATM branch is binary non-self-consistent and must not depend on q"
        );
        assert!(
            (state1.two_body_energy - state2.two_body_energy).abs() > 1.0e-10,
            "D4S-rev two-body branch should expose charge-dependent dynamic polarizabilities"
        );
        assert!(
            state1.atm_energy.abs() > 1.0e-12,
            "oxide fragment should exercise the nonzero ATM branch"
        );
    }

    fn displaced_nacl_d4_pbc_structure() -> Structure {
        use mctc::io::{Lattice, PeriodicBoundary};
        use nalgebra::Matrix3;

        const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
        let a = 5.64 * ANGSTROM_TO_BOHR;
        let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let mut positions = vec![
            Point3::new(0.5 * a, 0.0, 0.0),
            Point3::new(0.0, 0.5 * a, 0.0),
            Point3::new(0.0, 0.0, 0.5 * a),
            Point3::new(0.5 * a, 0.5 * a, 0.5 * a),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.5 * a, 0.5 * a),
            Point3::new(0.5 * a, 0.0, 0.5 * a),
            Point3::new(0.5 * a, 0.5 * a, 0.0),
        ];
        positions[0][2] += 0.10 * ANGSTROM_TO_BOHR;
        Structure::new(
            vec![
                Element::Sodium,
                Element::Sodium,
                Element::Sodium,
                Element::Sodium,
                Element::Chlorine,
                Element::Chlorine,
                Element::Chlorine,
                Element::Chlorine,
            ],
            positions,
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk)
    }

    #[test]
    fn gxtb_d4srev_periodic_atm_gradient_matches_energy_central_difference() {
        let structure = displaced_nacl_d4_pbc_structure();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let ctx = Context::default();

        let mut cache = ContainerCache::new();
        let (_, analytic, _) = d4
            .get_engrad_nonsc_full(&ctx, &structure, &mut cache)
            .unwrap();
        let released = D4Dispersion::from_gxtb_binary_wired(&structure);
        let mut released_cache = ContainerCache::new();
        let (_, released_gradient, _) = released
            .get_engrad_nonsc_full(&ctx, &structure, &mut released_cache)
            .unwrap();
        let paper_released_split = analytic
            .iter()
            .zip(released_gradient.iter())
            .map(|(paper, released)| (paper - released).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            paper_released_split > 1.0e-8,
            "periodic fixture must distinguish the SI Eq. 161 gradient from the named released-dftd4 derivative boundary"
        );

        let energy = |candidate: &Structure| {
            let model = D4Dispersion::from_gxtb(candidate);
            let mut candidate_cache = ContainerCache::new();
            model
                .get_engrad_nonsc(&ctx, candidate, &mut candidate_cache)
                .unwrap()
        };

        let step = 2.0e-4;
        let mut worst_error = 0.0_f64;
        let mut worst_case = None;
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += step;
                minus.positions[atom][cart] -= step;
                let numerical = (energy(&plus) - energy(&minus)) / (2.0 * step);
                let error = (analytic[[atom, cart]] - numerical).abs();
                if error > worst_error {
                    worst_error = error;
                    worst_case = Some((atom, cart, analytic[[atom, cart]], numerical));
                }
            }
        }

        eprintln!(
            "periodic g-xTB D4S-rev ATM derivative: error={worst_error:.16e} case={worst_case:?}"
        );
        assert!(
            worst_error <= 1.0e-8,
            "periodic g-xTB D4S-rev ATM derivative mismatch {worst_error:.16e} {worst_case:?}"
        );
    }

    #[test]
    fn gxtb_d4srev_periodic_fixed_charge_gradient_matches_energy_central_difference() {
        use crate::wavefunction::Wavefunction;

        let structure = displaced_nacl_d4_pbc_structure();
        let q = Array1::from_vec(vec![
            0.033, 0.032, 0.031, 0.030, -0.033, -0.032, -0.031, -0.030,
        ]);
        let mut wavefunction = Wavefunction::default();
        wavefunction.qat = vec![q.clone()];
        let ctx = Context::default();

        let d4 = D4Dispersion::from_gxtb(&structure);
        let mut cache = ContainerCache::new();
        d4.update_with_cache(&structure, &mut cache).unwrap();
        let analytic = d4
            .get_gradient(&ctx, &structure, &mut cache, &wavefunction)
            .unwrap()[[0, 2]];

        let energy = |candidate: &Structure| {
            let model = D4Dispersion::from_gxtb(candidate);
            let mut candidate_cache = ContainerCache::new();
            model
                .update_with_cache(candidate, &mut candidate_cache)
                .unwrap();
            let mut candidate_wavefunction = Wavefunction::default();
            candidate_wavefunction.qat = vec![q.clone()];
            model
                .get_energy(
                    &ctx,
                    candidate,
                    &mut candidate_cache,
                    &candidate_wavefunction,
                )
                .unwrap()
        };

        let step = 2.0e-4;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[0][2] += step;
        minus.positions[0][2] -= step;
        let numerical = (energy(&plus) - energy(&minus)) / (2.0 * step);
        let error = (analytic - numerical).abs();
        eprintln!(
            "periodic g-xTB D4 fixed-charge derivative step={step:.1e} analytic={analytic:.16e} numerical={numerical:.16e} error={error:.16e}"
        );
        assert!(
            error <= 1.0e-8,
            "periodic g-xTB D4 fixed-charge derivative is not variationally closed: {error:.16e}"
        );
    }

    #[test]
    fn test_gxtb_d4srev_fe3o4_pbc_exercises_periodic_source_path() {
        use mctc::io::PeriodicBoundary;

        let pbc = magnetite_fe3o4_d4_pbc_structure();
        let mut central = pbc.clone();
        central.periodic = PeriodicBoundary::None;
        central.lattice = None;

        let q = Array1::from_vec(vec![0.62, 0.44, 0.51, -0.40, -0.31, -0.46, -0.40]);

        let d4_pbc = D4Dispersion::from_gxtb(&pbc);
        let mut pbc_cache = ContainerCache::new();
        let pbc_state = d4_pbc
            .d4srev_source_state_from_charge(&pbc, &mut pbc_cache, &q)
            .unwrap();

        let d4_central = D4Dispersion::from_gxtb(&central);
        let mut central_cache = ContainerCache::new();
        let central_state = d4_central
            .d4srev_source_state_from_charge(&central, &mut central_cache, &q)
            .unwrap();

        assert_eq!(pbc_state.gwvec.shape()[2], d4_pbc.model.as_model().ncoup());
        assert!(pbc_state.two_body_energy.is_finite());
        assert!(pbc_state.atm_energy.is_finite());
        assert!(
            (pbc_state.two_body_energy - central_state.two_body_energy).abs() > 1.0e-10,
            "Fe3O4 PBC D4S-rev pair source should not collapse to a central-image shortcut"
        );
        assert!(
            (pbc_state.atm_energy - central_state.atm_energy).abs() > 1.0e-12,
            "Fe3O4 PBC D4S-rev ATM source should include periodic image triples"
        );
    }
}
